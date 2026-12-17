"""Unit tests for ``megatron.datasets.skip-compile-helpers-prebuilt``."""

from __future__ import annotations

import sys

import pytest

from training_musa_adaptor._engine import compat as _compat
from training_musa_adaptor.patches.megatron import training as training_patches


def _patch_by_id(module, patch_id: str):
    return next(p for p in module.PATCHES if p.id == patch_id)


def test_skip_compile_helpers_delegates_when_makefile_present(
    engine, stub_module, tmp_path, monkeypatch
):
    datasets_dir = tmp_path / "datasets"
    datasets_dir.mkdir()
    (datasets_dir / "Makefile").write_text("all:\n\t@true\n")
    utils_file = datasets_dir / "utils.py"
    utils_file.write_text("")

    calls: list[str] = []

    def compile_helpers():
        calls.append("upstream")
        return "built"

    mod = stub_module("megatron.core.datasets.utils", compile_helpers=compile_helpers)
    mod.__file__ = str(utils_file)
    compile_helpers.__module__ = mod.__name__
    stub_module("megatron.core.datasets.helpers_cpp")

    monkeypatch.setattr(_compat, "distribution_version", lambda name: "0.20.1")
    engine.register(
        [
            _patch_by_id(
                training_patches, "megatron.datasets.skip-compile-helpers-prebuilt"
            )
        ]
    )
    engine.install()

    assert mod.compile_helpers() == "built"
    assert calls == ["upstream"]
    engine.uninstall()
    assert mod.compile_helpers is compile_helpers


def test_skip_compile_helpers_skips_when_wheel_has_prebuilt_binary(
    engine, stub_module, tmp_path, monkeypatch
):
    datasets_dir = tmp_path / "datasets_wheel"
    datasets_dir.mkdir()
    utils_file = datasets_dir / "utils.py"
    utils_file.write_text("")

    calls: list[str] = []

    def compile_helpers():
        calls.append("upstream")
        raise AssertionError("should not invoke make -C")

    mod = stub_module("megatron.core.datasets.utils", compile_helpers=compile_helpers)
    mod.__file__ = str(utils_file)
    compile_helpers.__module__ = mod.__name__
    stub_module("megatron.core.datasets.helpers_cpp")

    patch = _patch_by_id(
        training_patches, "megatron.datasets.skip-compile-helpers-prebuilt"
    )
    # Megatron's sole caller (megatron/training/initialize.py:222) imports
    # compile_helpers lazily inside a function body, so rebind_prefixes stays empty.
    assert patch.rebind_prefixes == ()

    monkeypatch.setattr(_compat, "distribution_version", lambda name: "0.20.1")
    engine.register([patch])
    engine.install()

    # Lazy call-time import (mirroring megatron/training/initialize.py:222) sees wrapper.
    from megatron.core.datasets.utils import compile_helpers as lazy_compile_helpers

    assert lazy_compile_helpers is mod.compile_helpers
    assert lazy_compile_helpers() is None
    assert calls == []
    engine.uninstall()
    assert mod.compile_helpers is compile_helpers


def test_skip_compile_helpers_delegates_only_on_missing_helpers_cpp(
    engine, stub_module, tmp_path, monkeypatch
):
    datasets_dir = tmp_path / "datasets_broken"
    datasets_dir.mkdir()
    utils_file = datasets_dir / "utils.py"
    utils_file.write_text("")

    calls: list[str] = []

    def compile_helpers():
        calls.append("upstream")
        raise SystemExit(1)

    mod = stub_module("megatron.core.datasets.utils", compile_helpers=compile_helpers)
    mod.__file__ = str(utils_file)
    compile_helpers.__module__ = mod.__name__
    monkeypatch.delitem(
        sys.modules, "megatron.core.datasets.helpers_cpp", raising=False
    )

    exc_to_raise: list[BaseException] = [
        ModuleNotFoundError(
            "No module named 'megatron.core.datasets.helpers_cpp'",
            name="megatron.core.datasets.helpers_cpp",
        )
    ]

    def _fake_import_module(name, package=None):
        if name == "megatron.core.datasets.helpers_cpp":
            raise exc_to_raise[0]
        return __import__(name)

    monkeypatch.setattr("importlib.import_module", _fake_import_module)
    monkeypatch.setattr(_compat, "distribution_version", lambda name: "0.20.1")
    engine.register(
        [
            _patch_by_id(
                training_patches, "megatron.datasets.skip-compile-helpers-prebuilt"
            )
        ]
    )
    engine.install()

    # Case 1: helpers_cpp itself missing -> delegate to upstream compile_helpers.
    with pytest.raises(SystemExit):
        mod.compile_helpers()
    assert calls == ["upstream"]

    # Case 2: ABI / shared-library ImportError -> must NOT be swallowed into make -C.
    calls.clear()
    exc_to_raise[0] = ImportError("libmissing.so.1: cannot open shared object file")
    with pytest.raises(ImportError, match="libmissing.so.1"):
        mod.compile_helpers()
    assert calls == []

    # Case 3: transitive ModuleNotFoundError for a different module -> must propagate.
    exc_to_raise[0] = ModuleNotFoundError(
        "No module named 'pybind11_missing'", name="pybind11_missing"
    )
    with pytest.raises(ModuleNotFoundError, match="pybind11_missing"):
        mod.compile_helpers()
    assert calls == []

    engine.uninstall()
