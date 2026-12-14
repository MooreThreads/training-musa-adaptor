"""Fresh-process validation for translated DeepSpeed selection, pickle and vmap."""

import multiprocessing as mp
import os
import pickle
import sys
from unittest.mock import patch

import torch

# Pickle resolves torch.tensor by name before invoking the worker. Each fresh
# interpreter must therefore enter DeepSpeed's translation boundary first.
if __name__ in ("__main__", "__mp_main__"):
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        sys.exit(77)
    from deepspeed.runtime.zero import partition_parameters as zero


def _check_factory(factory):
    assert factory is torch.tensor is zero._orig_torch_tensor
    x = factory([1, 2], device="cuda")
    assert x.device.type == "musa" and x.tolist() == [1, 2]
    print(f"{mp.get_start_method()}: captured torch.tensor -> {x.device}", flush=True)


def _round_trip(method, factory):
    worker = mp.get_context(method).Process(target=_check_factory, args=(factory,))
    try:
        worker.start()
        worker.join(timeout=150)
        if worker.exitcode is None:
            raise TimeoutError(f"{method} tensor factory worker timed out")
        assert worker.exitcode == 0, (method, worker.exitcode)
    finally:
        if worker.is_alive():
            worker.kill()
            worker.join(timeout=10)
        worker.close()


if __name__ == "__main__":
    from deepspeed.accelerator import get_accelerator, is_current_accelerator_supported
    from deepspeed.accelerator import real_accelerator as real

    import training_musa_adaptor as adaptor
    from training_musa_adaptor.patches import deepspeed as repairs

    ds_ids = {p["id"]: p["status"] for p in adaptor.report()["patches"]}
    for suffix in (
        "accelerator.explicit-musa",
        "accelerator.supported-musa",
        "tensor-factory.pickle-name",
        "func.musa-batched-threshold-backward",
    ):
        assert ds_ids["deepspeed." + suffix] == "applied", (
            suffix,
            ds_ids["deepspeed." + suffix],
        )
    selected = get_accelerator()
    assert selected.device_name() == "musa" and is_current_accelerator_supported()
    for name in ("cpu", "unknown", "musa"):
        with (
            patch.dict(os.environ, DS_ACCELERATOR=name),
            patch.object(real, "ds_accelerator", None),
        ):
            if name == "unknown":
                try:
                    get_accelerator()
                except ValueError as e:
                    assert 'Value "unknown" is not supported' in str(e)
                else:
                    raise AssertionError("invalid selector accepted")
            else:
                accel = get_accelerator()
                assert accel.device_name() == name and get_accelerator() is accel
        assert get_accelerator() is selected

    assert os.environ["DS_ACCELERATOR"] == "musa"
    fn = zero._orig_torch_tensor
    assert fn is torch.tensor
    assert pickle.loads(pickle.dumps(fn)) is fn
    assert fn([1], device="cuda").device.type == "musa"
    # Never initialize the device runtime in the server before forking.
    mp.set_forkserver_preload([])
    for method in ("spawn", "forkserver"):
        _round_trip(method, fn)
    repairs.restore_tensor_pickle_name()
    assert torch.tensor is fn and fn.__qualname__ == "_VariableFunctionsClass.tensor"
    assert repairs.repair_tensor_pickle_name()
    fn.__qualname__ = "third_party_name"
    repairs.restore_tensor_pickle_name()
    assert fn.__qualname__ == "third_party_name"

    for device in ("cpu", "musa"):
        x = torch.tensor([-1.0, 0.0, 1.0, 4.0], device=device)
        grad = torch.arange(24.0, device=device).view(4, 6)[:, ::2]
        before = grad.clone()
        result = torch.vmap(
            lambda g, activation: torch.ops.aten.threshold_backward(g, activation, 0),
            in_dims=(1, None),
        )(grad, x)
        expected = torch.where(x.cpu() <= 0, 0.0, grad.cpu().t())
        torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
        torch.testing.assert_close(grad, before)
        j = torch.func.jacrev(torch.relu)(x)
        torch.testing.assert_close(j.cpu(), torch.diag((x.cpu() > 0).float()))
        torch.testing.assert_close(
            torch.func.grad(lambda z: z.relu().sum())(x), (x > 0).float()
        )

    # Native registration must be restored, and a foreign replacement must
    # retain ownership until its own library releases it.
    key = "FuncTorchBatched"
    op = "aten::threshold_backward"
    library = torch.library.Library("aten", "IMPL")
    library.impl("threshold_backward", lambda *args: None, key)
    try:
        try:
            repairs.uninstall_batched_threshold()
        except RuntimeError as error:
            assert "another registration owns" in str(error)
        else:
            raise AssertionError("overlapping registration was silently removed")
        assert __file__ in next(
            line
            for line in torch._C._dispatch_dump(op).splitlines()
            if line.startswith(key + ":")
        )
    finally:
        library._destroy()
    repairs.uninstall_batched_threshold()
    assert "BatchRulesBinaryOps.cpp:" in next(
        line
        for line in torch._C._dispatch_dump(op).splitlines()
        if line.startswith(key + ":")
    )
    print("passed", sys.version)
