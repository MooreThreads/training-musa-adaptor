"""Actual MATE packed backward JIT, including the deterministic split plan."""

import os
import tempfile

# Never let a previously compiled diagnostic kernel hide a broken DSL binding.
os.environ["TILELANG_CACHE_DIR"] = tempfile.mkdtemp(prefix="tma-mate-tir-")
print("fresh TileLang cache", os.environ["TILELANG_CACHE_DIR"], flush=True)

import torch  # noqa: E402
from flash_attn import flash_attn_varlen_func
from flash_gqa_smoke import check

import training_musa_adaptor as adaptor


def packed(q, k, v, *, implementation=flash_attn_varlen_func, **options):
    cu = torch.arange(q.shape[0] + 1, device=q.device, dtype=torch.int32) * q.shape[1]
    output = implementation(
        q.flatten(0, 1),
        k.flatten(0, 1),
        v.flatten(0, 1),
        cu,
        cu,
        q.shape[1],
        k.shape[1],
        **options,
    )
    return output.view_as(q)


def deterministic(q, k, v, **options):
    return packed(q, k, v, deterministic=True, **options)


def mate_packed(q, k, v, **options):
    from mate.mha_interface import flash_attn_varlen_func as mate_attention

    return packed(q, k, v, implementation=mate_attention, **options)


def unequal_lengths():
    source = [torch.randn(192, h, 256, dtype=torch.bfloat16) / 4 for h in (8, 2, 2)]
    reference = [t.double().requires_grad_() for t in source]
    outputs = []
    for start, end in ((0, 65), (65, 192)):
        q, k, v = [t[start:end].transpose(0, 1).unsqueeze(0) for t in reference]
        outputs.append(
            torch.nn.functional.scaled_dot_product_attention(
                q,
                k,
                v,
                is_causal=True,
                enable_gqa=True,
            )
            .squeeze(0)
            .transpose(0, 1)
        )
    expected = torch.cat(outputs)
    dy = torch.randn(source[0].shape, dtype=torch.bfloat16) / 32
    expected.backward(dy.double())
    actual = [t.to("musa").requires_grad_() for t in source]
    cu = torch.tensor([0, 65, 192], device="musa", dtype=torch.int32)
    output = flash_attn_varlen_func(*actual, cu, cu, 127, 127, causal=True)
    output.backward(dy.to("musa"))
    for value, target in zip(
        (output, *[t.grad for t in actual]),
        (expected, *[t.grad for t in reference]),
        strict=True,
    ):
        value, target = value.detach().float().cpu(), target.detach().float()
        assert torch.isfinite(value).all()
        assert float((value - target).norm() / target.norm()) < 0.02
        torch.testing.assert_close(value, target, atol=0.002, rtol=0.03)
    print("PASS unequal packed boundaries [0,65,192]", flush=True)


def main():
    torch.manual_seed(121)
    for batch, length, qheads, kvheads, dim, dtype, causal, impl in (
        (2, 128, 8, 2, 256, torch.bfloat16, True, packed),
        (1, 129, 24, 4, 256, torch.bfloat16, True, packed),
        (2, 127, 8, 8, 256, torch.bfloat16, False, packed),
        (2, 128, 8, 2, 256, torch.bfloat16, True, deterministic),
        (2, 128, 8, 2, 128, torch.bfloat16, True, mate_packed),
        (2, 127, 8, 8, 128, torch.float16, False, mate_packed),
    ):
        source = [
            torch.randn(batch, length, h, dim, dtype=dtype) / 4
            for h in (qheads, kvheads, kvheads)
        ]
        dy = torch.randn(source[0].shape, dtype=dtype) / 32
        check(source, dy, causal, implementation=impl)
    unequal_lengths()
    assert adaptor.is_applied("mate.tilelang.backward-tir-import")
    for plan in (
        "split",
        "split_dq",
        "split_dkdv",
        "unsplit",
        "unsplit_dq",
        "unsplit_dkdv",
    ):
        assert adaptor.is_applied(f"mate.tilelang.backward-copy-barrier.{plan}")
    import mate.flash_attention.tilelang._flash_attention_bwd_common as common
    import tilelang.language as language
    import tvm

    assert common.T is language
    assert common.tir.Cast is tvm.tirx.Cast
    assert common.tir.call_extern is tvm.tirx.call_extern
    assert "barrier" not in __import__("inspect").signature(language.copy).parameters
    print("PASS native global DSL retained; MATE backward patched", flush=True)


if __name__ == "__main__":
    main()
