"""Contract tests for the interpreter backports in ``patches/python_compat``."""

from __future__ import annotations

import sys
import typing

import pytest

from training_musa_adaptor._engine import compat as _compat
from training_musa_adaptor.patches import python_compat as _python_compat


@pytest.fixture
def without_override(monkeypatch):
    """Present an interpreter that has no ``typing.override`` (CPython < 3.12)."""
    monkeypatch.delattr(typing, "override", raising=False)
    monkeypatch.setattr(_python_compat, "_owned", {})
    yield
    _python_compat._owned.clear()


def test_installs_override_when_absent(without_override):
    assert _python_compat._install_typing_override() is None
    assert callable(typing.override)


def test_installed_override_returns_the_method_and_marks_it(without_override):
    _python_compat._install_typing_override()

    class Base:
        def step(self):
            return "base"

    class Child(Base):
        @typing.override
        def step(self):
            return "child"

    assert Child().step() == "child"
    assert getattr(Child.step, "__override__", False) is True


def test_falls_back_when_typing_extensions_is_missing(without_override, monkeypatch):
    monkeypatch.setitem(sys.modules, "typing_extensions", None)

    assert _python_compat._install_typing_override() is None
    assert typing.override is _python_compat._fallback_override


def test_fallback_tolerates_objects_that_reject_attributes():
    class Slotted:
        __slots__ = ()

    method = Slotted.__init__
    assert _python_compat._fallback_override(method) is method


def test_declines_when_the_interpreter_already_provides_override(monkeypatch):
    sentinel = object()
    monkeypatch.setattr(typing, "override", sentinel, raising=False)
    monkeypatch.setattr(_python_compat, "_owned", {})

    assert _python_compat._install_typing_override() is False
    assert typing.override is sentinel
    assert _python_compat._owned == {}


def test_undo_removes_only_what_the_patch_owns(without_override):
    _python_compat._install_typing_override()
    _python_compat._uninstall_typing_override()

    assert not hasattr(typing, "override")
    assert _python_compat._owned == {}


def test_undo_is_idempotent(without_override):
    _python_compat._install_typing_override()
    _python_compat._uninstall_typing_override()
    _python_compat._uninstall_typing_override()

    assert not hasattr(typing, "override")


def test_undo_keeps_a_later_owners_binding(without_override):
    _python_compat._install_typing_override()
    other = object()
    typing.override = other

    _python_compat._uninstall_typing_override()

    assert typing.override is other
    del typing.override


def test_undo_without_install_leaves_the_interpreter_alone(monkeypatch):
    sentinel = object()
    monkeypatch.setattr(typing, "override", sentinel, raising=False)
    monkeypatch.setattr(_python_compat, "_owned", {})

    _python_compat._uninstall_typing_override()

    assert typing.override is sentinel


class _Rejecting:
    """CPython 3.10's Concatenate: a trailing Ellipsis is a TypeError."""

    def __init__(self):
        self.calls = []

    def __getitem__(self, parameters):
        if isinstance(parameters, tuple) and parameters and parameters[-1] is Ellipsis:
            raise TypeError(
                "Concatenate[arg, ...]: each arg must be a type. Got Ellipsis."
            )
        self.calls.append(parameters)
        return ("concatenated", parameters)

    marker = "stdlib"


@pytest.fixture
def rejecting_concatenate(monkeypatch):
    original = _Rejecting()
    monkeypatch.setattr(typing, "Concatenate", original, raising=False)
    monkeypatch.setattr(_python_compat, "_owned", {})
    yield original
    _python_compat._owned.clear()


def test_concatenate_accepts_the_trailing_ellipsis(rejecting_concatenate):
    """The failure this patch exists for: annotations evaluated at import time."""
    assert _python_compat._install_typing_concatenate() is None

    result = typing.Concatenate[int, ...]

    assert result[0] == "concatenated"
    substituted = rejecting_concatenate.calls[-1]
    assert substituted[0] is int
    assert isinstance(substituted[-1], typing.ParamSpec), "Ellipsis becomes a ParamSpec"


def test_concatenate_delegates_every_other_subscription(rejecting_concatenate):
    _python_compat._install_typing_concatenate()
    params = typing.ParamSpec("P")

    typing.Concatenate[str, params]

    assert rejecting_concatenate.calls[-1] == (str, params), "forwarded untouched"
    assert typing.Concatenate.marker == "stdlib", "attribute access falls through"
    assert repr(typing.Concatenate) == repr(rejecting_concatenate)


def test_concatenate_declines_when_ellipsis_already_works(monkeypatch):
    """CPython >= 3.11 needs nothing; the patch must not wrap it."""

    class Accepting:
        def __getitem__(self, parameters):
            return parameters

    accepting = Accepting()
    monkeypatch.setattr(typing, "Concatenate", accepting, raising=False)
    monkeypatch.setattr(_python_compat, "_owned", {})

    assert _python_compat._install_typing_concatenate() is False
    assert typing.Concatenate is accepting
    assert _python_compat._owned == {}


def test_concatenate_declines_without_the_special_form(monkeypatch):
    monkeypatch.delattr(typing, "Concatenate", raising=False)
    monkeypatch.setattr(_python_compat, "_owned", {})

    assert _python_compat._install_typing_concatenate() is False
    assert not hasattr(typing, "Concatenate")


def test_concatenate_undo_restores_only_what_it_owns(rejecting_concatenate):
    _python_compat._install_typing_concatenate()
    _python_compat._uninstall_typing_concatenate()
    assert typing.Concatenate is rejecting_concatenate

    _python_compat._uninstall_typing_concatenate()  # idempotent
    assert typing.Concatenate is rejecting_concatenate

    _python_compat._install_typing_concatenate()
    later = object()
    typing.Concatenate = later
    _python_compat._uninstall_typing_concatenate()
    assert typing.Concatenate is later, "a later owner's binding is left alone"


def test_hooks_run_before_emerging_optimizers_executes(
    engine, fake_package, without_override, rejecting_concatenate, monkeypatch
):
    """The failure these patches exist for: module-scope ``override`` and
    ``Concatenate[X, ...]`` in emerging_optimizers on CPython 3.10."""
    # This synthetic module models 0.2's Concatenate use, independently of
    # the host's installed emerging-optimizers (0.1 has no such annotation).
    distribution_version = _compat.distribution_version
    monkeypatch.setattr(
        _compat,
        "distribution_version",
        lambda name: (
            "0.2.0" if name == "emerging-optimizers" else distribution_version(name)
        ),
    )
    monkeypatch.delitem(sys.modules, "emerging_optimizers", raising=False)
    name = fake_package(
        "emerging_optimizers",
        "import typing\n"
        "from typing import override\n\n"
        "annotation = typing.Concatenate[int, ...]\n"
        "value = 1\n",
    )
    engine.register(_python_compat.PATCHES)
    engine.install()

    module = __import__(name)

    assert module.value == 1
    statuses = {r["id"]: r["status"] for r in engine.report()["patches"]}
    assert statuses["python.typing.override.backport"] == "applied"
    assert statuses["python.typing.concatenate.ellipsis"] == "applied"
    # The megatron.training hook never saw its boundary in this process.
    assert statuses["python.typing.override.backport.megatron-training"] == "pending"


def test_second_override_hook_declines_after_the_first(without_override):
    """Both override hooks share one installer: the first owns, the second
    declines, and undo removes the binding once."""
    run = {p.id: p for p in _python_compat.PATCHES}
    first = run["python.typing.override.backport"]
    second = run["python.typing.override.backport.megatron-training"]
    assert first.run is second.run and first.undo is second.undo

    assert first.run() is None
    assert second.run() is False
    first.undo()
    assert not hasattr(typing, "override")


def test_hooks_sit_on_real_consumer_boundaries_with_checked_gates():
    ids = {p.id: p for p in _python_compat.PATCHES}
    assert ids["python.typing.override.backport"].trigger == "emerging_optimizers"
    assert ids["python.typing.override.backport"].version_gates == (
        "emerging-optimizers >=0.1,<0.3",
    )
    assert (
        ids["python.typing.override.backport.megatron-training"].trigger
        == "megatron.training"
    )
    assert ids["python.typing.override.backport.megatron-training"].version_gates == (
        "megatron-core >=0.18,<0.20",
    )
    assert ids["python.typing.concatenate.ellipsis"].trigger == "emerging_optimizers"
    assert ids["python.typing.concatenate.ellipsis"].version_gates == (
        "emerging-optimizers >=0.2,<0.3",
    )
    # megatron is a namespace root, never a hook boundary.
    assert all(p.trigger != "megatron" for p in _python_compat.PATCHES)
