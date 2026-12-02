"""Bounded stride metadata repair and owned extern registration."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor.patches.torch import bmm as patch


@pytest.mark.parametrize(
    "size,stride,expected",
    [
        ((8, 1, 16), (16, 0, 1), (16, 16, 1)),
        ((8, 16, 1), (16, 1, 0), (16, 1, 1)),
        ((1, 16, 9), (0, 1, 16), (144, 1, 16)),
        ((8, 1, 16), (0, 0, 1), (0, 16, 1)),
        ((8, 16, 9), (0, 1, 16), (0, 1, 16)),
        ((8, 1, 1), (1, 0, 0), (1, 1, 1)),
    ],
)
def test_only_unused_strides_change(size, stride, expected):
    assert patch.singleton_strides(size, stride) == expected
    for n, before, after in zip(size, stride, expected, strict=True):
        if before != after:
            assert n == 1 and before == 0


def test_cpu_argument_forwarding_and_native_errors():
    a = torch.randn(2, 1, 3)
    b = torch.randn(2, 3, 4)
    sentinel = object()
    original = Mock(return_value=sentinel)
    wrapped = patch.replace_bmm(original)
    assert wrapped(input=a, mat2=b, out_dtype=None) is sentinel
    original.assert_called_once_with(input=a, mat2=b, out_dtype=None)
    wrapped = patch.replace_bmm(torch.bmm)
    out = torch.empty(2, 1, 4)
    assert wrapped(a, b, out=out) is out
    torch.testing.assert_close(out, torch.bmm(a, b))
    for fn in (torch.bmm, wrapped):
        with pytest.raises(TypeError):
            fn(a, b, input=a)
        with pytest.raises(TypeError):
            fn(a, b, unknown=True)
        with pytest.raises(TypeError):
            fn(a)


@pytest.fixture
def registration(stub_module, monkeypatch):
    namespace = SimpleNamespace()
    module = stub_module(
        "torch._inductor.select_algorithm",
        extern_kernels=namespace,
        __file__="<string>",
    )
    exec(
        """
class ExternKernelChoice:
    def __init__(self,kernel,cpp_kernel=None,*,name=None,has_out_variant=True,op_overload=None,use_fallback_kernel=False,kernel_creator=None):
        name=name or kernel.__name__
        if hasattr(extern_kernels,name):
            assert getattr(extern_kernels,name) is kernel
        self.name=name
        self.cpp_kernel_name=cpp_kernel
        setattr(extern_kernels,name,kernel)
""",
        vars(module),
    )
    monkeypatch.setattr(torch, "musa", SimpleNamespace(), raising=False)
    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setattr(patch.compat, "module_source_contains", lambda *a: True)
    assert patch._owned is None
    yield module, namespace
    patch.uninstall_bmm_extern()
    patch.uninstall_baddbmm_extern()


def test_registration_does_not_patch_public_bmm_and_undo(registration):
    module, namespace = registration
    original = torch.bmm
    before = module.ExternKernelChoice.__init__
    assert patch.install_bmm_extern() is True
    assert patch.install_bmm_extern() is False
    module.ExternKernelChoice(original, "at::bmm_out")
    module.ExternKernelChoice(original, "at::_bmm_out_dtype_cuda", name="bmm_dtype")
    assert namespace.bmm is not original and namespace.bmm.__wrapped__ is original
    assert namespace.bmm_dtype.__wrapped__ is original
    assert torch.bmm is original
    patch.uninstall_bmm_extern()
    assert namespace.bmm is namespace.bmm_dtype is original
    assert module.ExternKernelChoice.__init__ is before


def test_foreign_entries_and_constructor_are_preserved(registration):
    module, namespace = registration
    patch.install_bmm_extern()
    module.ExternKernelChoice(torch.bmm, "at::bmm_out")
    foreign = Mock()
    namespace.bmm = foreign
    module.ExternKernelChoice.__init__ = foreign
    patch.uninstall_bmm_extern()
    assert namespace.bmm is foreign
    assert module.ExternKernelChoice.__init__ is foreign


@pytest.mark.parametrize("source", [False, None])
def test_unknown_source_declines(registration, monkeypatch, source):
    module, _ = registration
    before = module.ExternKernelChoice.__init__
    monkeypatch.setattr(patch.compat, "module_source_contains", lambda *a: source)
    assert patch.install_bmm_extern() is False
    assert module.ExternKernelChoice.__init__ is before


@pytest.mark.parametrize("patch_index", [0, 1])
@pytest.mark.parametrize(
    "package,version,allowed_by_index",
    [
        # bmm keeps the 2.10 boundary (defect reproduces as fixed on
        # 2.13.0.post1); baddbmm extends to <2.14 (defect persists; engine
        # exec-boundary routing and wrapper parity verified on 2.13.0.post1).
        ("torch-musa", "2.8.0", (False, False)),
        ("torch-musa", "2.9.0.post1", (True, True)),
        ("torch-musa", "2.9.1", (True, True)),
        ("torch-musa", "2.10.0", (False, True)),
        ("torch-musa", "2.13.0.post1", (False, True)),
        ("torch-musa", "2.14", (False, False)),
    ],
)
def test_gate(
    engine, tmp_path, monkeypatch, package, version, allowed_by_index, patch_index
):
    import importlib
    import sys

    allowed = allowed_by_index[patch_index]
    versions = {"torch": "2.9.0.post1", "torch-musa": "2.9.0.post1"}
    versions[package] = version
    monkeypatch.setattr(patch.compat, "distribution_version", versions.get)
    (tmp_path / "bmm_gate.py").write_text("executed=True\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    run = Mock(return_value=True)
    engine.register(
        [replace(patch.PATCHES[patch_index], trigger="bmm_gate", run=run, undo=Mock())]
    )
    engine.install()
    try:
        importlib.import_module("bmm_gate")
    finally:
        sys.modules.pop("bmm_gate", None)
    record = engine.report()["patches"][0]
    if allowed:
        assert record["status"] == "applied"
        run.assert_called_once_with()
    else:
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        run.assert_not_called()


def test_preexisting_foreign_constructor_declines(registration):
    module, namespace = registration
    foreign = Mock()
    module.ExternKernelChoice.__init__ = foreign
    assert patch.install_bmm_extern() is False
    assert module.ExternKernelChoice.__init__ is foreign
    assert not vars(namespace)


def test_cuda_backend_declines(registration, monkeypatch):
    module, namespace = registration
    original = module.ExternKernelChoice.__init__
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    assert patch.install_bmm_extern() is False
    assert module.ExternKernelChoice.__init__ is original


@pytest.mark.parametrize("first", ["bmm", "baddbmm"])
@pytest.mark.parametrize("remove_first", ["bmm", "baddbmm"])
def test_independent_routes_and_shared_undo(registration, first, remove_first):
    module, namespace = registration
    before = module.ExternKernelChoice.__init__
    installs = {
        "bmm": patch.install_bmm_extern,
        "baddbmm": patch.install_baddbmm_extern,
    }
    uninstalls = {
        "bmm": patch.uninstall_bmm_extern,
        "baddbmm": patch.uninstall_baddbmm_extern,
    }
    assert installs[first]()
    wrapper = module.ExternKernelChoice.__init__
    second = "baddbmm" if first == "bmm" else "bmm"
    assert installs[second]() and module.ExternKernelChoice.__init__ is wrapper
    module.ExternKernelChoice(torch.bmm, "at::bmm_out")
    module.ExternKernelChoice(torch.baddbmm, "at::baddbmm_out")
    # Re-registering the same native entry reuses its owned callable.
    owned = namespace.baddbmm
    module.ExternKernelChoice(torch.baddbmm, "at::baddbmm_out")
    assert namespace.baddbmm is owned
    uninstalls[remove_first]()
    remaining = "baddbmm" if remove_first == "bmm" else "bmm"
    assert getattr(namespace, remove_first) is getattr(torch, remove_first)
    assert getattr(namespace, remaining) is not getattr(torch, remaining)
    assert module.ExternKernelChoice.__init__ is wrapper
    uninstalls[remaining]()
    assert module.ExternKernelChoice.__init__ is before
    assert namespace.bmm is torch.bmm and namespace.baddbmm is torch.baddbmm


def test_baddbmm_only_and_foreign_ownership(registration):
    module, namespace = registration
    assert patch.install_baddbmm_extern()
    module.ExternKernelChoice(torch.bmm, "at::bmm_out")
    module.ExternKernelChoice(torch.baddbmm, "at::baddbmm_out")
    assert namespace.bmm is torch.bmm
    foreign = object()
    namespace.baddbmm = foreign
    module.ExternKernelChoice.__init__ = foreign
    patch.uninstall_baddbmm_extern()
    assert (
        namespace.baddbmm is foreign and module.ExternKernelChoice.__init__ is foreign
    )


def test_baddbmm_cpu_contract():
    bias, left, right = torch.randn(2, 1, 4), torch.randn(2, 1, 3), torch.randn(2, 3, 4)
    out = torch.empty_like(bias)
    original = Mock(wraps=torch.baddbmm)
    wrapped = patch.replace_baddbmm(original)
    assert (
        wrapped(input=bias, batch1=left, batch2=right, alpha=0.25, beta=-0.5, out=out)
        is out
    )
    original.assert_called_once_with(
        input=bias, batch1=left, batch2=right, alpha=0.25, beta=-0.5, out=out
    )
    torch.testing.assert_close(
        out, torch.baddbmm(bias, left, right, alpha=0.25, beta=-0.5)
    )
    for fn in (torch.baddbmm, wrapped):
        with pytest.raises(TypeError):
            fn(bias, left, right, input=bias)
        with pytest.raises(TypeError):
            fn(bias, left, right, unknown=True)
        with pytest.raises(TypeError):
            fn(bias, left)


def test_native_namespace_restoration_is_not_overwritten_on_registration(registration):
    module, namespace = registration
    assert patch.install_bmm_extern()
    assert patch.install_baddbmm_extern()
    module.ExternKernelChoice(torch.bmm, "at::bmm_out")
    module.ExternKernelChoice(torch.baddbmm, "at::baddbmm_out")
    namespace.baddbmm = torch.baddbmm
    module.ExternKernelChoice(torch.baddbmm, "at::baddbmm_out")
    assert namespace.baddbmm is torch.baddbmm
    assert namespace.bmm is not torch.bmm
