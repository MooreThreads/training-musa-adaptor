"""Native BN layout repair preserves statistics and gradients."""

import copy
import inspect
import json

import torch
import torch_musa  # noqa: F401

from training_musa_adaptor.patches.transformers.model_shapes import (
    replace_patchtst_batchnorm_layout,
)


def main():
    if not torch.musa.is_available():
        raise SystemExit(77)
    from transformers import PatchTSTConfig
    from transformers.models.patchtst.modeling_patchtst import PatchTSTBatchNorm

    original = inspect.unwrap(PatchTSTBatchNorm.forward)
    wrapped = replace_patchtst_batchnorm_layout(original)
    torch.manual_seed(813)
    cases = []
    for dtype in (torch.float32,):
        for momentum in (0.1, None):
            cpu = PatchTSTBatchNorm(PatchTSTConfig(d_model=16)).to(
                dtype=dtype, device="cpu"
            )
            cpu.batchnorm.momentum = momentum
            musa = copy.deepcopy(cpu).to("musa")
            for training in (True, True, False):
                cpu.train(training)
                musa.train(training)
                x = torch.randn(3, 7, 16, dtype=dtype, device="cpu", requires_grad=True)
                y = x.detach().to("musa").requires_grad_()
                expected = original(cpu, x)
                actual = wrapped(musa, y)
                torch.testing.assert_close(actual.cpu(), expected)
                incoming = torch.randn_like(expected) / 8
                expected.backward(incoming)
                actual.backward(incoming.to("musa"))
                torch.testing.assert_close(y.grad.cpu(), x.grad)
                for a, b in zip(musa.parameters(), cpu.parameters(), strict=True):
                    torch.testing.assert_close(a.grad.cpu(), b.grad)
                for name in ("running_mean", "running_var", "num_batches_tracked"):
                    torch.testing.assert_close(
                        getattr(musa.batchnorm, name).cpu(),
                        getattr(cpu.batchnorm, name),
                    )
                musa.zero_grad()
                cpu.zero_grad()
            cases.append({"dtype": str(dtype), "momentum": momentum})
    print(json.dumps({"status": "passed", "cases": cases}))


if __name__ == "__main__":
    main()
