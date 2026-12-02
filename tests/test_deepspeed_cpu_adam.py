"""Native CPU build selection, failure propagation and exact activation gates."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor._engine import compat as _compat
from training_musa_adaptor.patches import deepspeed as patches


def test_cpu_adam_jit_contract(monkeypatch):
    from deepspeed.ops.op_builder.builder import OpBuilder
    from torch.utils import cpp_extension

    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    cache = {}
    monkeypatch.setattr(OpBuilder, "_loaded_ops", cache)
    builder = SimpleNamespace(
        name="cpu_adam",
        error_log="unsupported compiler",
        is_compatible=Mock(return_value=True),
        cpu_arch=lambda: "-march=native",
        simd_width=lambda: "-D__AVX512__",
        strip_empty_entries=lambda xs: [x for x in xs if x],
        sources=lambda: ["csrc/adam/cpu_adam.cpp", "csrc/adam/cpu_adam_impl.cpp"],
        include_paths=lambda: ["csrc/includes"],
        deepspeed_src_path=lambda p: "/upstream/" + p,
        jit_mode=False,
    )
    native = Mock()
    wrapped = patches.replace_cpu_adam_jit_load(native)
    loader = Mock(return_value=object())
    monkeypatch.setattr(cpp_extension, "load", loader)
    monkeypatch.setenv("TORCH_CUDA_ARCH_LIST", "unchanged")
    module = wrapped(builder, False)
    assert cache == {"cpu_adam": module}
    kwargs = loader.call_args.kwargs
    assert kwargs["sources"] == [
        "/upstream/csrc/adam/cpu_adam.cpp",
        "/upstream/csrc/adam/cpu_adam_impl.cpp",
    ]
    assert kwargs["with_cuda"] is False
    assert kwargs["verbose"] is False
    assert "-D__DISABLE_CUDA__" in kwargs["extra_cflags"]
    assert kwargs["extra_ldflags"] == ["-fopenmp"]
    assert builder.jit_mode is False
    import os

    assert os.environ["TORCH_CUDA_ARCH_LIST"] == "unchanged"
    native.assert_not_called()
    cache.clear()
    loader.side_effect = RuntimeError("compile failed")
    with pytest.raises(RuntimeError, match="compile failed"):
        wrapped(builder)
    assert cache == {}
    builder.is_compatible.return_value = False
    loader.reset_mock()
    with pytest.raises(RuntimeError, match="unsupported compiler"):
        wrapped(builder)
    loader.assert_not_called()
    monkeypatch.setattr(torch.musa, "is_available", lambda: False)
    assert wrapped(builder, verbose=False) is native.return_value
    native.assert_called_once_with(builder, verbose=False)
    with pytest.raises(TypeError):
        wrapped(builder, invalid=True)


@pytest.mark.parametrize(
    "ds,musa,accepted",
    [
        # Only deepspeed is gated; the musa column is retained because the
        # harness still resolves torch-musa alongside it.
        ("0.19.7", "2.7.1", True),
        ("0.19.7+vendor", "2.7.1", True),
        ("0.19.7.post1", "2.7.1", True),  # post release stays inside the 0.19.7 line
        ("0.19.8", "2.7.1", False),  # flat cpu_adam.py removed; target gone upstream
        ("0.19.9", "2.7.1", False),  # installed editable tree, module absent
        ("0.19.3", "2.7.1", True),
        ("0.19.3+3791c4da", "2.7.1", True),
        ("0.19.2", "2.7.1", False),
        ("0.20.0", "2.7.1", False),
        ("0.19.3rc1", "2.7.1", False),
    ],
)
def test_cpu_adam_gate(engine, stub_module, monkeypatch, ds, musa, accepted):
    versions = {"deepspeed": ds, "torch-musa": musa}
    monkeypatch.setattr(_compat, "distribution_version", lambda n: versions[n])
    spec = next(p for p in patches.PATCHES if p.id == "deepspeed.cpu-adam.musa-cpu-jit")
    original = object()
    target = stub_module("cpu_adam_gate", jit_load=original)
    factory = Mock(return_value=object())
    engine.register([replace(spec, target="cpu_adam_gate:jit_load", replace=factory)])
    engine.install()
    if accepted:
        factory.assert_called_once_with(original)
        assert target.jit_load is factory.return_value
    else:
        factory.assert_not_called()
        record = engine.report()["patches"][0]
        assert record["status"] == "skipped"
        assert "does not match" in record["detail"]
        assert target.jit_load is original
