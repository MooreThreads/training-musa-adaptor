"""Frozen projection gradients keep their values without broadcast-weight copies."""

import importlib.util
import inspect
import subprocess
import sys
from unittest.mock import Mock

import pytest
import torch

from tests.conftest import integration_env
from training_musa_adaptor._engine import compat
from training_musa_adaptor.patches.megatron import frozen_linear as patch


@pytest.mark.parametrize(
    "package,version,applied",
    [
        ("megatron-core", "0.3.0", False),
        ("megatron-core", "0.4.0", True),
        ("megatron-core", "0.7.0", True),
        ("megatron-core", "0.13.0", True),
        ("megatron-core", "0.16.1", True),
        ("megatron-core", "0.18.2", True),
        ("megatron-core", "0.19.0rc0", False),
        ("megatron-core", "0.19.0", False),
        ("megatron-core", None, False),
        ("torch-musa", "2.7.1", False),
        ("torch-musa", "2.9.0rc1", False),
        ("torch-musa", "2.9.0", True),
        ("torch-musa", "2.9.0.post1", True),
        ("torch-musa", "2.9.1", True),
        ("torch-musa", "2.10.0", False),
        ("torch-musa", None, False),
        ("torch", None, False),
    ],
)
def test_gate_preserves_descriptor_and_excluded_target(
    engine, stub_module, monkeypatch, package, version, applied
):
    versions = {
        "megatron-core": "0.16.1",
        "torch-musa": "2.9.0.post1",
        "torch": "2.9.0.post1",
    }
    versions[package] = version
    monkeypatch.setattr(compat, "distribution_version", versions.get)
    if version is None:
        import_name = compat._IMPORT_NAMES.get(package, package.replace("-", "_"))
        monkeypatch.setitem(sys.modules, import_name, None)
    monkeypatch.setattr(patch, "musa_available", lambda: True)

    class Frozen:
        @staticmethod
        def backward(ctx, grad_output):
            return grad_output, None

    raw = inspect.getattr_static(Frozen, "backward")
    stub_module("megatron.core.tensor_parallel.layers", LinearWithFrozenWeight=Frozen)
    engine.register(patch.PATCHES)
    engine.install()
    (record,) = engine.report()["patches"]
    assert record["status"] == ("applied" if applied else "skipped")
    current = inspect.getattr_static(Frozen, "backward")
    assert isinstance(current, staticmethod)
    if applied:
        assert current is not raw
        engine.install()
        assert inspect.getattr_static(Frozen, "backward") is current
    else:
        assert current is raw
        if version is None:
            assert record["detail"] == "patch declined to run"
        else:
            assert "version gate" in record["detail"]
    engine.uninstall()
    assert inspect.getattr_static(Frozen, "backward") is raw


def test_decline_cpu_identity_signature_and_native_error(monkeypatch):
    monkeypatch.setattr(compat, "distribution_version", lambda name: "2.9.0")
    original = Mock(return_value=object())
    monkeypatch.setattr(patch, "musa_available", lambda: False)
    assert patch.replace_backward(original) is None
    monkeypatch.setattr(patch, "musa_available", lambda: True)
    fn = patch.replace_backward(original)
    assert str(inspect.signature(fn, follow_wrapped=False)) == "(ctx, grad_output)"
    ctx = object()
    grad = torch.randn(1, 7, 11).transpose(0, 1)
    assert fn(ctx, grad) is original.return_value
    original.assert_called_once_with(ctx, grad)
    original.side_effect = RuntimeError("native backward failed")
    with pytest.raises(RuntimeError, match="native backward failed"):
        fn(ctx, grad)
    assert original.call_count == 2
    with pytest.raises(TypeError):
        fn(ctx, grad, unexpected=True)


DEVICE_SCRIPT = r"""
import inspect
from types import SimpleNamespace
from unittest.mock import patch as mock_patch
import torch
import torch_musa
if not torch.musa.is_available():
    raise SystemExit(77)
import training_musa_adaptor as tma
from megatron.core.tensor_parallel.layers import LinearWithFrozenWeight
from training_musa_adaptor.patches.megatron.frozen_linear import replace_backward

assert not tma.bootstrap_errors
assert tma.is_applied("megatron.tensor-parallel.frozen-linear.singleton-grad-stride")
assert isinstance(inspect.getattr_static(LinearWithFrozenWeight, "backward"), staticmethod)
torch.manual_seed(912)
for dtype in [torch.float32, torch.float16, torch.bfloat16]:
    s, v, h = 128, 1024, 256
    rtol, atol = {torch.float32: (2e-5, 2e-6), torch.float16: (0.002, 0.0002), torch.bfloat16: (0.02, 0.002)}[dtype]
    x_cpu = (torch.randn(s, 1, h) * 0.1).to(dtype)
    w_cpu = (torch.randn(v, h) * 0.1).to(dtype)
    g_cpu = (torch.randn(1, s, v) * 0.1).to(dtype).transpose(0, 1)
    x = x_cpu.to('musa').requires_grad_()
    w = w_cpu.to('musa')
    grad = g_cpu.to('musa')
    # Rebuild the reported singleton stride explicitly: device transfer may normalize it.
    grad = grad.reshape(1, s, v).transpose(0, 1)
    assert grad.is_contiguous() and grad.stride(0) != grad.stride(1)
    expected_y = torch.nn.functional.linear(x_cpu.double(), w_cpu.double()).to(dtype)
    expected_dx = (g_cpu.double().reshape(s, v) @ w_cpu.double()).reshape(s, 1, h).to(dtype)
    y = LinearWithFrozenWeight.apply(x, w, None, False, None)
    torch.testing.assert_close(y.cpu(), expected_y, rtol=rtol, atol=atol)
    torch.musa.synchronize()
    torch.musa.reset_peak_memory_stats()
    before = torch.musa.memory_allocated()
    y.backward(grad)
    torch.musa.synchronize()
    peak = torch.musa.max_memory_allocated() - before
    # The unfixed path materializes 64 MiB (128 * 1024 * 256 * 2) for bf16/fp16.
    assert peak < 16 * 1024**2, (dtype, peak)
    torch.testing.assert_close(x.grad.cpu(), expected_dx, rtol=rtol, atol=atol)
    assert w.grad is None
    print('NUMERICS', dtype, 'peak_bytes', peak, flush=True)

# Metadata normalization shares storage and does not touch saved tensors itself.
seen = []
def native(ctx, grad_output):
    seen.append(grad_output)
    return 'native result'
fn = replace_backward(native)
assert fn(object(), grad) == 'native result'
normalized = seen.pop()
assert normalized.shape == grad.shape and normalized.data_ptr() == grad.data_ptr()
assert normalized.stride(0) == normalized.stride(1)
torch.testing.assert_close(normalized, grad, rtol=0, atol=0)
# Other layouts, ranks and tensor subclasses retain object identity.
class SubTensor(torch.Tensor):
    pass
for value in [normalized, grad.expand(s, 2, v), grad.transpose(0, 2), grad[:0], grad.reshape(s, v), grad.as_subclass(SubTensor)]:
    fn(object(), value)
    assert seen.pop() is value

def failing(ctx, grad_output):
    seen.append(grad_output)
    raise RuntimeError('native MUSA failure')
try:
    replace_backward(failing)(object(), grad)
except RuntimeError as error:
    assert str(error) == 'native MUSA failure'
else:
    raise AssertionError('native error was swallowed')
assert len(seen) == 1

# Megatron decorates for CUDA; use that public spelling to exercise its AMP contract.
x = (torch.randn(9, 1, 16, device='musa') * 0.1).requires_grad_()
w = torch.randn(23, 16, device='musa') * 0.1
g = (torch.randn(1, 9, 23, device='musa') * 0.1).bfloat16().transpose(0, 1)
with torch.autocast('cuda', dtype=torch.bfloat16):
    out = LinearWithFrozenWeight.apply(x, w, None, False, None)
out.backward(g)
expected = (g.cpu().double().reshape(9, 23) @ w.cpu().bfloat16().double()).reshape(9, 1, 16).bfloat16().float()
torch.testing.assert_close(x.grad.cpu(), expected, rtol=0.02, atol=0.0002)

# The upstream backward retains AMP state and its original collective/result tuple.
x = torch.randn(7, 1, 8, device='musa', requires_grad=True)
w = torch.randn(11, 8, device='musa')
group = object()
grad = torch.randn(1, 7, 11, device='musa').transpose(0, 1)
with mock_patch('torch.distributed.all_reduce') as reduce:
    out = LinearWithFrozenWeight.apply(x, w, None, True, group)
    out.backward(grad)
    reduce.assert_called_once()
    assert reduce.call_args.kwargs == {'group': group}
    assert reduce.call_args.args[0].shape == x.shape
print('FROZEN_LINEAR_OK', flush=True)
"""


@pytest.mark.musa
def test_musa_native_backward_numerics_memory_and_passthrough():
    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    for gate in patch.PATCHES[0].version_gates:
        name, _ = compat.parse_version_gate(gate)
        if compat.distribution_version(name) is None:
            pytest.skip(f"{name} distribution metadata required by this patch")
        blocked, detail = compat.check_version_gate(gate)
        if blocked:
            pytest.skip(detail)
    result = subprocess.run(
        [sys.executable, "-c", DEVICE_SCRIPT],
        env=integration_env({"OMP_NUM_THREADS": "1"}),
        capture_output=True,
        text=True,
        timeout=180,
    )
    if result.returncode == 77:
        pytest.skip("no visible MUSA device")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "FROZEN_LINEAR_OK" in result.stdout
