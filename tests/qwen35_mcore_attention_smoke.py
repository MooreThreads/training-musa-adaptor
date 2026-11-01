"""Qwen3.5's actual mcore-bridge layer spec must reach MATE for D=256."""

import json
import os
import tempfile
from datetime import timedelta
from types import MethodType

import torch

import training_musa_adaptor as tma

tma.install()

import torch.distributed as dist  # noqa: E402
from mcore_bridge.config import ModelConfig, hf_to_mcore_config  # noqa: E402
from mcore_bridge.model import get_model_meta  # noqa: E402
from megatron.core import parallel_state  # noqa: E402
from megatron.core.extensions.transformer_engine import (  # noqa: E402
    TEDotProductAttention,
)
from megatron.core.tensor_parallel.random import (  # noqa: E402
    model_parallel_cuda_manual_seed,
)
from megatron.core.transformer.enums import AttnBackend, AttnMaskType  # noqa: E402
from megatron.core.transformer.spec_utils import build_module  # noqa: E402
from transformers import Qwen3_5Config, Qwen3_5MoeConfig  # noqa: E402

from training_musa_adaptor.ops.attention import dispatch_report  # noqa: E402


def reference(query, key, value, scale):
    q, k, v = (
        x.to(device="cpu", dtype=torch.float64).permute(1, 2, 0, 3)
        for x in (query, key, value)
    )
    k, v = (x.repeat_interleave(q.shape[1] // k.shape[1], dim=1) for x in (k, v))
    scores = (q @ k.transpose(-1, -2)) * scale
    mask = torch.ones(scores.shape[-2:], device="cpu", dtype=torch.bool).triu(1)
    result = scores.masked_fill(mask, float("-inf")).softmax(-1) @ v
    return result.permute(2, 0, 1, 3).reshape(query.shape[0], query.shape[1], -1)


def reference_core(
    self,
    query,
    key,
    value,
    attention_mask,
    attn_mask_type,
    attention_bias=None,
    packed_seq_params=None,
    num_splits=None,
):
    assert (
        attention_mask is None and attention_bias is None and packed_seq_params is None
    )
    assert attn_mask_type == AttnMaskType.causal
    scale = getattr(self, "softmax_scale", None) or query.shape[-1] ** -0.5
    return reference(query, key, value, scale).to(
        device=query.device, dtype=query.dtype
    )


def relative(got, expected):
    got, expected = (
        x.detach().to(device="cpu", dtype=torch.float64) for x in (got, expected)
    )
    assert torch.isfinite(got).all() and torch.isfinite(expected).all()
    denominator = expected.norm().clamp_min(1e-12)
    error = ((got - expected).norm() / denominator).item()
    assert error < 0.02, error
    return error


def make_config(kv_heads, recompute, tp, moe):
    hf_cls = Qwen3_5MoeConfig if moe else Qwen3_5Config
    hf = hf_cls(
        text_config={
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": kv_heads,
            "head_dim": 256,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "full_attention_interval": 2,
            "layer_types": ["linear_attention", "full_attention"],
            "vocab_size": 128,
            "max_position_embeddings": 128,
            **(
                {
                    "num_experts": 4,
                    "num_experts_per_tok": 2,
                    "moe_intermediate_size": 64,
                    "shared_expert_intermediate_size": 64,
                }
                if moe
                else {}
            ),
        }
    )
    values = hf_to_mcore_config(hf)
    values.update(
        hf_config=hf,
        language_model_only=True,
        perform_initialization=True,
        bf16=True,
        params_dtype=torch.bfloat16,
        attention_backend=AttnBackend.flash,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        gradient_accumulation_fusion=False,
        tensor_model_parallel_size=tp,
        recompute_granularity="selective" if recompute else None,
        recompute_modules=["core_attn"],
    )
    return ModelConfig(**values)


def run(kv_heads, recompute, tp, moe):
    config = make_config(kv_heads, recompute, tp, moe)
    loader = get_model_meta(config.mcore_model_type).loader(config)
    spec = loader.get_transformer_layer_spec().layer_specs[1].submodules.self_attention
    assert spec.submodules.core_attention is TEDotProductAttention
    # HF fallback norms are constructed on CPU; the training framework moves
    # the complete model to its device after construction. Do the same here.
    actual = build_module(spec, config=config, layer_number=2).to("musa")
    wanted = build_module(spec, config=config, layer_number=2).to("musa")
    wanted.load_state_dict(actual.state_dict(), strict=True)
    wanted.core_attention.forward = MethodType(reference_core, wanted.core_attention)
    assert isinstance(actual.core_attention, TEDotProductAttention)
    for parameter in actual.parameters():
        assert torch.isfinite(parameter).all()

    # Independently verify Q/K/V gradients on the actual core module selected
    # by the bridge's full-attention layer, not a separately constructed TE op.
    if not recompute:
        q = torch.randn(
            64, 1, 4 // tp, 256, device="musa", dtype=torch.bfloat16, requires_grad=True
        )
        k = torch.randn(
            64,
            1,
            kv_heads // tp,
            256,
            device="musa",
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        v = torch.randn_like(k, requires_grad=True)
        leaves = [
            x.detach().to(device="cpu", dtype=torch.float64).requires_grad_()
            for x in (q, k, v)
        ]
        output = actual.core_attention(q, k, v, None, AttnMaskType.causal)
        expected = reference(*leaves, 256**-0.5)
        upstream = torch.randn_like(output)
        output.backward(upstream)
        expected.backward(upstream.to(device="cpu", dtype=torch.float64))
        core_errors = {"output": relative(output, expected)}
        for name, x, y in zip(("dq", "dk", "dv"), (q, k, v), leaves, strict=True):
            core_errors[name] = relative(x.grad, y.grad)
    else:
        core_errors = None

    x = torch.randn(64, 1, 128, device="musa", dtype=torch.bfloat16, requires_grad=True)
    z = x.detach().clone().requires_grad_()
    actual.zero_grad(set_to_none=True)
    wanted.zero_grad(set_to_none=True)
    output, bias = actual(x, attention_mask=None)
    expected, expected_bias = wanted(z, attention_mask=None)
    assert bias is None and expected_bias is None
    upstream = torch.randn_like(output)
    output.backward(upstream)
    expected.backward(upstream)
    errors = {
        "output": relative(output, expected),
        "input_grad": relative(x.grad, z.grad),
    }
    parameter_errors = []
    for (name, param), (ref_name, ref_param) in zip(
        actual.named_parameters(), wanted.named_parameters(), strict=True
    ):
        assert (
            name == ref_name and param.grad is not None and ref_param.grad is not None
        )
        parameter_errors.append(relative(param.grad, ref_param.grad))
    errors["max_parameter_grad"] = max(parameter_errors)
    for model in (actual, wanted):
        torch.optim.SGD(model.parameters(), lr=0.01).step()
    errors["max_updated_parameter"] = max(
        relative(param, ref_param)
        for param, ref_param in zip(
            actual.parameters(), wanted.parameters(), strict=True
        )
    )
    report = dispatch_report()["megatron.te.attention.capability-dispatch"]
    assert report["implementation"] == "mate", report
    print(
        json.dumps(
            {
                "status": "QWEN35_MATE_PASS",
                "rank": dist.get_rank(),
                "tp": tp,
                "loader": f"{type(loader).__module__}.{type(loader).__name__}",
                "attention": f"{type(actual).__module__}.{type(actual).__name__}",
                "core_attention": f"{type(actual.core_attention).__module__}.{type(actual.core_attention).__name__}",
                "hf_model_type": config.hf_model_type,
                "head_dim": 256,
                "q_heads": 4,
                "kv_heads": kv_heads,
                "seq": 64,
                "recompute": recompute,
                "core_errors": core_errors,
                "module_errors": errors,
                "dispatch": report,
            }
        ),
        flush=True,
    )


def main():
    rank = int(os.environ.get("RANK", 0))
    tp = int(os.environ.get("WORLD_SIZE", 1))
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    with tempfile.TemporaryDirectory() as root:
        kwargs = (
            {}
            if "RANK" in os.environ
            else dict(init_method=f"file://{root}/rendezvous", rank=rank, world_size=tp)
        )
        dist.init_process_group("nccl", timeout=timedelta(seconds=180), **kwargs)
        try:
            parallel_state.initialize_model_parallel(tensor_model_parallel_size=tp)
            model_parallel_cuda_manual_seed(20261029)
            for moe in (False, True):
                for kv_heads, recompute in ((4, False), (2, False), (2, True)):
                    run(kv_heads, recompute, tp, moe)
        finally:
            parallel_state.destroy_model_parallel()
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
