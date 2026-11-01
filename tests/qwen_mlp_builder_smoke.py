"""Execute the HF fallback dense MLP builder against a CPU FP64 reference."""

import tempfile
from datetime import timedelta

import torch

import training_musa_adaptor as tma

tma.install()

import torch.distributed as dist  # noqa: E402
from mcore_bridge.model import get_model_meta  # noqa: E402
from megatron.core import parallel_state  # noqa: E402
from megatron.core.extensions.transformer_engine import (  # noqa: E402
    TEColumnParallelLinear,
)
from megatron.core.process_groups_config import ProcessGroupCollection  # noqa: E402
from megatron.core.tensor_parallel.random import (  # noqa: E402
    model_parallel_cuda_manual_seed,
)
from qwen35_mcore_attention_smoke import make_config, relative  # noqa: E402

torch.cuda.set_device(0)
with tempfile.TemporaryDirectory() as root:
    dist.init_process_group(
        "nccl",
        init_method=f"file://{root}/rdzv",
        rank=0,
        world_size=1,
        timeout=timedelta(seconds=120),
    )
    try:
        parallel_state.initialize_model_parallel()
        model_parallel_cuda_manual_seed(20261029)
        config = make_config(2, False, 1, False)
        loader = get_model_meta(config.mcore_model_type).loader(config)
        assert type(loader).__module__ == "mcore_bridge.model.mm_gpts.qwen3_5"
        spec = loader.get_transformer_layer_spec().layer_specs[1].submodules.mlp
        mlp = spec(
            config=config,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            is_mtp_layer=False,
        ).to("musa")
        assert isinstance(mlp.linear_fc1, TEColumnParallelLinear)
        assert not hasattr(mlp.linear_fc1, "layer_norm_weight")
        x = torch.randn(
            32, 1, 128, device="musa", dtype=torch.bfloat16, requires_grad=True
        )
        x_ref, w1, w2 = [
            t.detach().to(device="cpu", dtype=torch.float64).requires_grad_()
            for t in (x, mlp.linear_fc1.weight, mlp.linear_fc2.weight)
        ]
        gate, values = torch.nn.functional.linear(x_ref, w1).chunk(2, dim=-1)
        expected = torch.nn.functional.linear(
            torch.nn.functional.silu(gate) * values, w2
        )
        actual, bias = mlp(x)
        assert bias is None
        upstream = torch.randn_like(actual)
        actual.backward(upstream)
        expected.backward(upstream.to(device="cpu", dtype=torch.float64))
        errors = {
            "output": relative(actual, expected),
            "dx": relative(x.grad, x_ref.grad),
            "dw1": relative(mlp.linear_fc1.weight.grad, w1.grad),
            "dw2": relative(mlp.linear_fc2.weight.grad, w2.grad),
        }
        print("QWEN_MLP_BUILDER_PASS", errors, flush=True)
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()
