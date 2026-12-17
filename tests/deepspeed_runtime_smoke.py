"""Two-rank acceptance of the DS v2 BLAS, quant-reduce and FP16 initializer repairs."""

import inspect
import os
from importlib.metadata import version
from types import SimpleNamespace
from unittest.mock import Mock, patch

import deepspeed
import torch
from deepspeed.inference.v2.kernels.core_ops import BlasLibLinear
from deepspeed.runtime.comm import coalesced_collectives as comm
from deepspeed.runtime.fp16.unfused_optimizer import FP16_UnfusedOptimizer
from packaging.version import Version

import training_musa_adaptor as adaptor


def check_blas(device):
    linear = BlasLibLinear(fp_dtype=torch.float32)
    x = torch.arange(12, dtype=torch.float32, device=device).view(2, 2, 3)
    w = torch.arange(15, dtype=x.dtype, device=device).view(3, 5).t()
    out = torch.empty((2, 2, 5), device=device)
    pointer = out.data_ptr()
    assert linear(output=out, hidden_states=x, weights=w) is out
    assert out.data_ptr() == pointer
    torch.testing.assert_close(out.cpu(), x.cpu() @ w.cpu().t(), rtol=0, atol=0)
    with patch.object(torch, "mm", side_effect=RuntimeError("GEMM failed")) as mm:
        try:
            linear(out, x, w)
        except RuntimeError as error:
            assert str(error) == "GEMM failed"
        else:
            raise AssertionError("kernel failure was suppressed")
        mm.assert_called_once()
    with patch.dict(linear.__dict__, {"inf_module": Mock()}):
        cpu = x.cpu()
        linear(cpu, cpu, cpu)
        linear.inf_module.blas_linear.assert_called_once_with(cpu, cpu, cpu)
    assert list(
        inspect.signature(BlasLibLinear.__init__, follow_wrapped=False).parameters
    ) == ["self", "fp_dtype"]


def check_quant_reduce(device, rank):
    from deepspeed.runtime.zero import stage3

    reduce = stage3.all_to_all_quant_reduce
    assert reduce is comm.all_to_all_quant_reduce
    assert list(inspect.signature(reduce, follow_wrapped=False).parameters) == [
        "tensors",
        "groups",
    ]
    inputs = [
        (torch.arange(n, device=device, dtype=torch.float32) + 2 * rank).view(shape)
        for n, shape in [(10, (10,)), (9, (3, 3))]
    ]
    with patch.object(
        comm.op_builder, "QuantizerBuilder", side_effect=RuntimeError("builder called")
    ) as build:
        outputs = reduce(tensors=inputs, groups={})
        assert len(outputs) == 2
        for output, n in zip(outputs, (10, 9), strict=True):
            expected = (torch.arange(n, dtype=torch.float32) + 1).chunk(2)[rank]
            torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
        build.assert_not_called()
        # An eligible second tensor must delegate the entire request before
        # reducing the first. No partial communication or kernel retry.
        with patch.object(comm, "reduce_scatter_coalesced") as partial:
            try:
                reduce([inputs[0], torch.ones(2, 4, device=device)], {})
            except RuntimeError as error:
                assert str(error) == "builder called"
            else:
                raise AssertionError("quantized path did not call the upstream builder")
            partial.assert_not_called()
            build.assert_called_once()


def check_initial_state(device):
    params = [
        torch.nn.Parameter(torch.tensor([1.0], dtype=torch.float16, device=d))
        for d in ("cpu", device)
    ]
    masters = [p.detach().float().clone().requires_grad_() for p in params]
    optimizer = torch.optim.SGD(masters, lr=0.25, momentum=0.5, weight_decay=0.125)
    owner = SimpleNamespace(
        fp16_groups=[params], fp32_groups=[masters], optimizer=optimizer
    )
    FP16_UnfusedOptimizer.initialize_optimizer_states(owner)
    for p, m in zip(params, masters, strict=True):
        assert p.grad is None and m.grad is None and m.device == p.device
        assert p.item() == 1 and m.item() == 0.96875
        assert optimizer.state[m]["momentum_buffer"].item() == 0.125


if __name__ == "__main__":
    rank = int(os.environ["LOCAL_RANK"])
    torch.musa.set_device(rank)
    deepspeed.init_distributed(dist_backend="mccl", auto_mpi_discovery=False)
    try:
        device = torch.device("musa", rank)
        states = {p["id"]: p for p in adaptor.report()["patches"]}
        for name in (
            "deepspeed.inference-v2.musa-blas-linear",
            "deepspeed.zero.musa-quant-reduce-fallback",
        ):
            assert states[name]["status"] == "applied", states[name]
        initializer = states["deepspeed.fp16.musa-initial-gradient-device"]
        if Version(version("deepspeed")) >= Version("0.20"):
            # Upstream now creates both FP16 and master gradients on param.device.
            assert initializer["status"] == "skipped", initializer
            assert "does not match" in initializer["detail"], initializer
        else:
            assert initializer["status"] == "applied", initializer
        check_blas(device)
        check_quant_reduce(device, rank)
        check_initial_state(device)
        print(f"rank {rank} passed", flush=True)
    finally:
        torch.distributed.destroy_process_group()
