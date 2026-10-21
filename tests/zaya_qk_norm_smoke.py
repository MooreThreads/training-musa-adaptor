"""Zaya strided norm forward/backward, including zero and small norms."""

import copy
import inspect
import sys

import torch
import torch_musa  # noqa: F401

from training_musa_adaptor.patches.transformers.model_shapes import replace_zaya_qk_norm


def main():
    if not torch.musa.is_available():
        raise SystemExit(77)
    from transformers import ZayaConfig
    from transformers.models.zaya.modeling_zaya import ZayaQKNorm

    original = inspect.unwrap(ZayaQKNorm.forward)
    if "--native" in sys.argv:
        forward = original
    elif "--layout-only" in sys.argv:
        forward = replace_zaya_qk_norm(original)
    else:
        import training_musa_adaptor as adaptor

        assert adaptor.is_applied("transformers.zaya.qk-norm.precise-musa.torch29")
        forward = ZayaQKNorm.forward
    torch.manual_seed(143)
    cases = 0
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        cpu = ZayaQKNorm(ZayaConfig(head_dim=16, num_key_value_heads=2)).to(dtype)
        with torch.no_grad():
            cpu.temp.copy_(torch.tensor([0.5, 1.5], dtype=dtype))
        musa = copy.deepcopy(cpu).to("musa")
        for contiguous in (False, True):
            # Captured CCA output: BLHD=(13,7,2,16), strides=(224,1,112,7).
            q = torch.randn(13, 2, 16, 7, dtype=dtype).permute(0, 3, 1, 2)
            k = torch.randn(13, 2, 16, 7, dtype=dtype).permute(0, 3, 1, 2)
            q[0, 0].zero_()
            k[0, 1].mul_(1e-5)
            if contiguous:
                q, k = q.contiguous(), k.contiguous()
            q, k = q.requires_grad_(), k.requires_grad_()
            qm = q.detach().to("musa").requires_grad_()
            km = k.detach().to("musa").requires_grad_()
            assert qm.is_contiguous() == contiguous
            # Independent FP64 reference, retaining the original dtype's
            # clamp epsilon. In particular, do not amplify FP32 reference
            # reduction roundoff for small norms into the gradient oracle.
            eps = torch.finfo(dtype).eps
            q64, k64 = q.double(), k.double()
            expected = (
                q64
                * (
                    4.0
                    / torch.linalg.vector_norm(q64, dim=-1, keepdim=True).clamp_min(eps)
                ),
                k64
                * (
                    4.0
                    / torch.linalg.vector_norm(k64, dim=-1, keepdim=True).clamp_min(eps)
                )
                * cpu.temp.double()[None, None, :, None],
            )
            actual = forward(musa, qm, km)
            gradients = tuple(torch.randn(v.shape, dtype=dtype) / 16 for v in expected)
            for a, b in zip(actual, expected, strict=True):
                torch.testing.assert_close(a.cpu(), b.to(dtype))
            torch.autograd.backward(expected, tuple(v.double() for v in gradients))
            torch.autograd.backward(actual, tuple(v.to("musa") for v in gradients))
            for a, b in (
                (qm.grad, q.grad),
                (km.grad, k.grad),
                (musa.temp.grad, cpu.temp.grad),
            ):
                torch.testing.assert_close(a.cpu(), b)
            musa.zero_grad()
            cpu.zero_grad()
            cases += 1
            print(f"ZAYA case: {dtype}, contiguous={contiguous} passed", flush=True)
    print(f"ZAYA: {cases} dtype/layout cases, input/temperature gradients passed")


if __name__ == "__main__":
    main()
