"""Eight-rank Qwen3.5-MoE training: TP=2, PP=2, EP=2 and native DDP."""

import argparse
import json
import os
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch as mock_patch

import torch
import torch.distributed as dist

import training_musa_adaptor as tma

tma.install()

from mcore_bridge.config import ModelConfig, hf_to_mcore_config  # noqa: E402
from mcore_bridge.model.modules.gated_delta_net import GatedDeltaNet  # noqa: E402
from mcore_bridge.model.register import get_mcore_model  # noqa: E402
from megatron.core import parallel_state  # noqa: E402
from megatron.core.distributed import (  # noqa: E402
    DistributedDataParallel,
    DistributedDataParallelConfig,
)
from megatron.core.distributed.finalize_model_grads import (  # noqa: E402
    finalize_model_grads,
)
from megatron.core.optimizer.optimizer import (  # noqa: E402
    Float16OptimizerWithFloat16Params,
)
from megatron.core.optimizer.optimizer_config import OptimizerConfig  # noqa: E402
from megatron.core.pipeline_parallel.schedules import (  # noqa: E402
    get_forward_backward_func,
)
from megatron.core.tensor_parallel.random import (  # noqa: E402
    model_parallel_cuda_manual_seed,
)
from qwen35_gdn_resume_smoke import cpu  # noqa: E402
from transformers import Qwen3_5MoeConfig  # noqa: E402

from training_musa_adaptor._engine import Engine  # noqa: E402
from training_musa_adaptor.patches.mcore_bridge import (  # noqa: E402
    qwen35_gdn_compile as patch,
)

# This worker explicitly installs the development patch after constructing its
# parallel model; unwrap only GDN so default registration does not double-wrap.
if tma.is_applied("mcore_bridge.qwen35.gdn.compile-helpers"):
    eager_forward = getattr(GatedDeltaNet.forward, "__wrapped__", None)
    if eager_forward is not None:
        GatedDeltaNet.forward = eager_forward


def make_config():
    hf = Qwen3_5MoeConfig(
        text_config={
            "hidden_size": 128,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "full_attention_interval": 2,
            "layer_types": ["linear_attention", "full_attention"] * 2,
            "vocab_size": 128,
            "max_position_embeddings": 128,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 64,
            "shared_expert_intermediate_size": 64,
        }
    )
    values = hf_to_mcore_config(hf)
    values.update(
        hf_config=hf,
        language_model_only=True,
        perform_initialization=True,
        bf16=True,
        params_dtype=torch.bfloat16,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        gradient_accumulation_fusion=False,
        tensor_model_parallel_size=2,
        pipeline_model_parallel_size=2,
        expert_model_parallel_size=2,
        sequence_parallel=True,
        moe_token_dispatcher_type="alltoall",
        moe_grouped_gemm=False,
        overlap_p2p_comm=False,
        batch_p2p_comm=True,
        deallocate_pipeline_outputs=False,
    )
    return ModelConfig(**values)


def forward_step(iterator, model):
    tokens, positions, labels = next(iterator)
    output = model(tokens, positions, labels=labels)
    return output, lambda value: (
        value.float().mean(),
        {"loss": value.detach().float().mean()},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    torch.musa.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("mccl", timeout=timedelta(seconds=600))
    assert dist.get_world_size() == 8
    engine = Engine()
    engine.register(patch.PATCHES)
    try:
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=2,
            pipeline_model_parallel_size=2,
            expert_model_parallel_size=2,
        )
        torch.manual_seed(20261030)
        model_parallel_cuda_manual_seed(20261030)
        config = make_config()
        (module,) = get_mcore_model(config)
        module = module.to("musa")
        model = DistributedDataParallel(
            config,
            DistributedDataParallelConfig(
                grad_reduce_in_fp32=True,
                overlap_grad_reduce=False,
                use_distributed_optimizer=False,
            ),
            module,
        )
        config.no_sync_func = model.no_sync
        config.finalize_model_grads_func = finalize_model_grads
        optimizer = Float16OptimizerWithFloat16Params(
            torch.optim.AdamW(module.parameters(), lr=0.001, foreach=False),
            OptimizerConfig(bf16=True, lr=0.001, clip_grad=0.0),
            None,
            None,
        )
        if not args.baseline:
            engine.install()
            assert engine.report()["patches"][0]["status"] == "applied"
        sp_state = [
            (part, part.sequence_parallel)
            for gdn in module.modules()
            if type(gdn) is GatedDeltaNet
            for part in gdn.modules()
            if hasattr(part, "sequence_parallel")
        ]
        with mock_patch.object(
            patch, "make_helpers", wraps=patch.make_helpers
        ) as factory:
            compile_supported = (
                parallel_state.get_pipeline_model_parallel_world_size() == 1
                and parallel_state.get_expert_model_parallel_world_size() == 1
            )
            for step in range(2):
                optimizer.zero_grad()
                model.zero_grad_buffer()
                torch.manual_seed(
                    20261030 + step + parallel_state.get_data_parallel_rank() * 31
                )
                batches = []
                for _ in range(4):
                    tokens = torch.randint(0, 128, (1, 128), device="musa")
                    batches.append(
                        (
                            tokens,
                            torch.arange(128, device="musa").unsqueeze(0),
                            torch.roll(tokens, -1, 1),
                        )
                    )
                losses = get_forward_backward_func()(
                    forward_step_func=forward_step,
                    data_iterator=iter(batches),
                    model=[model],
                    num_microbatches=4,
                    seq_length=128,
                    micro_batch_size=1,
                    forward_only=False,
                )
                assert all(
                    torch.isfinite(p.main_grad).all()
                    for p in module.parameters()
                    if hasattr(p, "main_grad")
                )
                assert factory.call_count == (
                    0 if args.baseline or not compile_supported else 1
                ), (
                    dist.get_rank(),
                    factory.call_count,
                )
                assert all(
                    part.sequence_parallel == before for part, before in sp_state
                )
                success, _, _ = optimizer.step()
                assert success
                print(
                    json.dumps(
                        {
                            "event": "GDN_PP_EP_STEP",
                            "rank": dist.get_rank(),
                            "step": step + 1,
                            "baseline": args.baseline,
                            "compile_bundles": factory.call_count,
                            "losses": [float(v["loss"]) for v in losses],
                        }
                    ),
                    flush=True,
                )
        directory = Path(args.output)
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": cpu(module.state_dict()),
                "optimizer": cpu(optimizer.state_dict()),
            },
            directory / f"rank-{dist.get_rank()}.pt",
        )
        print("GDN_PP_EP_PASS", dist.get_rank(), flush=True)
    finally:
        engine.uninstall()
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
