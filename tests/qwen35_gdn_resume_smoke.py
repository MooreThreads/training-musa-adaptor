"""Fresh-process GDN restart with optimizer/scheduler and per-rank RNG state."""

import argparse
import json
import os
import random
import tempfile
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

import training_musa_adaptor as tma

tma.install()

from mcore_bridge.model import get_model_meta  # noqa: E402
from mcore_bridge.model.modules.gated_delta_net import GatedDeltaNet  # noqa: E402
from megatron.core import parallel_state  # noqa: E402
from megatron.core.process_groups_config import ProcessGroupCollection  # noqa: E402
from megatron.core.tensor_parallel.random import (  # noqa: E402
    get_cuda_rng_tracker,
    model_parallel_cuda_manual_seed,
)
from megatron.core.transformer.spec_utils import build_module  # noqa: E402
from qwen35_mcore_attention_smoke import make_config  # noqa: E402

from training_musa_adaptor._engine import Engine  # noqa: E402
from training_musa_adaptor.patches.mcore_bridge import (  # noqa: E402
    qwen35_gdn_compile as patch,
)

# The resume worker owns a local Engine lifecycle; preserve other default
# patches while restoring the eager GDN method for its explicit comparison.
if tma.is_applied("mcore_bridge.qwen35.gdn.compile-helpers"):
    eager_forward = getattr(GatedDeltaNet.forward, "__wrapped__", None)
    if eager_forward is not None:
        GatedDeltaNet.forward = eager_forward


def cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu(v) for v in value)
    return value


def rng_state():
    return {
        "torch": torch.get_rng_state(),
        "musa": torch.musa.get_rng_state(),
        "tracker": cpu(get_cuda_rng_tracker().get_states()),
        "python": random.getstate(),
        "numpy": np.random.get_state(),
    }


def restore_rng(state):
    torch.set_rng_state(state["torch"])
    torch.musa.set_rng_state(state["musa"])
    get_cuda_rng_tracker().set_states(state["tracker"])
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])


def run(args, tp, rank):
    random.seed(20261030)
    np.random.seed(20261030)
    torch.manual_seed(20261030)
    model_parallel_cuda_manual_seed(20261030)
    config = make_config(2, False, tp, False)
    loader = get_model_meta(config.mcore_model_type).loader(config)
    spec = loader.get_transformer_layer_spec().layer_specs[0].submodules.self_attention
    model = build_module(
        spec,
        config=config,
        layer_number=1,
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
    ).to("musa")
    model.out_norm.zero_centered_gamma = False
    with torch.no_grad():
        model.out_norm.weight.fill_(1.0)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.001, weight_decay=0.1, foreach=False
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9)
    if args.master_optimizer:
        from megatron.core.optimizer.optimizer import Float16OptimizerWithFloat16Params
        from megatron.core.optimizer.optimizer_config import OptimizerConfig

        optimizer = Float16OptimizerWithFloat16Params(
            optimizer, OptimizerConfig(bf16=True, lr=0.001, clip_grad=0.0), None, None
        )
    engine = Engine()
    engine.register(patch.PATCHES)
    if not args.baseline:
        engine.install()
        assert engine.report()["patches"][0]["status"] == "applied", engine.report()
    start = 0
    if args.resume:
        saved = torch.load(
            Path(args.resume) / f"checkpoint-{rank}.pt",
            map_location="cpu",
            weights_only=False,
        )
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        restore_rng(saved["rng"])
        start = saved["step"]
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    try:
        for step in range(start, 4):
            optimizer.zero_grad(set_to_none=True)
            for _ in range(2):
                # Random input and an external dropout make RNG/restoration
                # observable without modifying GDN's own dropout contract.
                values = torch.randn(
                    128, 1, config.hidden_size, device="musa", dtype=torch.bfloat16
                )
                values = torch.nn.functional.dropout(
                    values, p=0.1, training=True
                ).requires_grad_()
                output, bias = torch.utils.checkpoint.checkpoint(
                    model, values, None, use_reentrant=False
                )
                assert bias is None
                loss = output.float().square().mean() / 2
                loss.backward()
            assert all(
                p.grad is not None and torch.isfinite(p.grad).all()
                for p in model.parameters()
            )
            optimizer.step()
            scheduler.step()
            if step == 1 and not args.resume:
                torch.save(
                    {
                        "step": step + 1,
                        "model": cpu(model.state_dict()),
                        "optimizer": cpu(optimizer.state_dict()),
                        "scheduler": scheduler.state_dict(),
                        "rng": rng_state(),
                    },
                    root / f"checkpoint-{rank}.pt",
                )
            print(
                json.dumps(
                    {
                        "event": "GDN_RESTART_STEP",
                        "compiled": not args.baseline,
                        "rank": rank,
                        "tp": tp,
                        "step": step + 1,
                        "loss": loss.item(),
                    }
                ),
                flush=True,
            )
        torch.save(
            {
                "model": cpu(model.state_dict()),
                "optimizer": cpu(optimizer.state_dict()),
                "scheduler": scheduler.state_dict(),
                "rng": rng_state(),
            },
            root / f"final-{rank}.pt",
        )
        print("GDN_RESTART_PASS", rank, flush=True)
    finally:
        engine.uninstall()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--resume")
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--master-optimizer", action="store_true")
    args = parser.parse_args()
    tp = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    torch.musa.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    with tempfile.TemporaryDirectory() as root:
        rendezvous = (
            {}
            if "RANK" in os.environ
            else dict(init_method=f"file://{root}/rdzv", rank=0, world_size=1)
        )
        dist.init_process_group("mccl", **rendezvous, timeout=timedelta(seconds=180))
        try:
            parallel_state.initialize_model_parallel(tensor_model_parallel_size=tp)
            run(args, tp, rank)
        finally:
            parallel_state.destroy_model_parallel()
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
