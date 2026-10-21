"""Real PatchTST binding and BN correctness for both automatic import orders."""

import copy
import inspect
import sys
from importlib.machinery import ModuleSpec


def main():
    order = sys.argv[1]
    # Import order is the behavior under test.
    # isort: off
    if order == "framework":
        from transformers.models.patchtst.modeling_patchtst import PatchTSTBatchNorm
        import torch
    else:
        import torch
        from transformers.models.patchtst.modeling_patchtst import PatchTSTBatchNorm
    from transformers import PatchTSTConfig
    import training_musa_adaptor as adaptor

    # isort: on

    patch_id = "transformers.patchtst.batchnorm.contiguous-input.torch29"
    assert adaptor.is_applied(patch_id)
    records = {row["id"]: row for row in adaptor.report()["patches"]}
    expected = "in-flight-import" if order == "framework" else "import"
    assert records[patch_id]["detail"] == f"trigger={expected}"
    module = sys.modules[PatchTSTBatchNorm.__module__]
    assert type(module.__spec__) is ModuleSpec and not module.__spec__._initializing
    assert not adaptor.activation.ENGINE._watcher._inflight
    original = inspect.unwrap(PatchTSTBatchNorm.forward)
    torch.manual_seed(813)
    for momentum in (0.1, None):
        cpu = PatchTSTBatchNorm(PatchTSTConfig(d_model=16)).cpu()
        cpu.batchnorm.momentum = momentum
        musa = copy.deepcopy(cpu).to("musa")
        calls = []
        handle = musa.batchnorm.register_forward_hook(
            lambda *args, calls=calls: calls.append(1)
        )
        for training in (True, True, False):
            cpu.train(training)
            musa.train(training)
            value = torch.randn(3, 7, 16, requires_grad=True)
            device_value = value.detach().to("musa").requires_grad_()
            reference = original(cpu, value)
            result = musa(device_value)
            torch.testing.assert_close(result.cpu(), reference)
            gradient = torch.randn_like(reference) / 8
            reference.backward(gradient)
            result.backward(gradient.to("musa"))
            torch.testing.assert_close(device_value.grad.cpu(), value.grad)
            for actual, expected in zip(
                musa.parameters(), cpu.parameters(), strict=True
            ):
                torch.testing.assert_close(actual.grad.cpu(), expected.grad)
            for name in ("running_mean", "running_var", "num_batches_tracked"):
                torch.testing.assert_close(
                    getattr(musa.batchnorm, name).cpu(), getattr(cpu.batchnorm, name)
                )
            cpu.zero_grad()
            musa.zero_grad()
        handle.remove()
        assert calls == [1, 1, 1]
    print(
        f"PASS order={order}: registered patch, outputs/gradients/statistics/hooks, restored spec"
    )


if __name__ == "__main__":
    main()
