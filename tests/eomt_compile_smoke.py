"""Full EomtAttention Inductor values, gradients and persistent-cache reuse."""

import copy
import sys

import torch
import torch_musa  # noqa: F401
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import EomtConfig
from transformers.models.eomt.modeling_eomt import EomtAttention


def main():
    torch.manual_seed(145)
    torch.backends.mudnn.allow_tf32 = False
    config = EomtConfig(hidden_size=16, num_attention_heads=4, attention_dropout=0.0)
    config._attn_implementation = "sdpa"
    length = 9 if "--new-shape" in sys.argv else 7
    for dtype in (torch.float16, torch.bfloat16):
        model = EomtAttention(config).eval().to(device="musa", dtype=dtype)
        reference = copy.deepcopy(model)
        compiled = torch.compile(model, fullgraph=True)
        x = torch.randn(2, length, 16, device="musa", dtype=dtype, requires_grad=True)
        xr = x.detach().clone().requires_grad_()
        mask = torch.ones(2, 4, length, length, device="musa", dtype=torch.float32)
        mask[..., 0] = -1e9
        with sdpa_kernel(SDPBackend.MATH), torch.autocast("musa", dtype=dtype):
            actual = compiled(x, mask)[0]
            expected = reference(xr, mask)[0]
        torch.testing.assert_close(actual, expected)
        actual.float().sum().backward()
        expected.float().sum().backward()
        torch.testing.assert_close(x.grad, xr.grad)
        for p, r in zip(model.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(p.grad, r.grad)
        with sdpa_kernel(SDPBackend.MATH), torch.autocast("musa", dtype=dtype):
            torch.testing.assert_close(compiled(x, mask)[0], expected)
        print(dtype, "EomtAttention fullgraph forward/backward/reuse PASS", flush=True)

    from torch._dynamo.utils import counters

    import training_musa_adaptor as tma

    assert tma.is_applied("torch.inductor.addmm-preserve-half-upcast")
    from training_musa_adaptor.patches.torch import inductor as repair

    assert repair._owned is not None
    assert any(
        ref() is not None and ref().extra_check is after
        for ref, before, after in repair._owned[3]
    )
    hits = counters["aot_autograd"]["autograd_cache_hit"]
    print("AOT cache hits", hits, flush=True)
    if "--expect-cache-hit" in sys.argv:
        assert hits >= 2, hits


if __name__ == "__main__":
    main()
