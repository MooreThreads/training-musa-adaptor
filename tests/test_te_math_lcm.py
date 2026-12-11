"""``transformer_engine.math-lcm.restore-variadic``.

The MUSA TE 2.13 root ``py_patch()`` replaces the interpreter-wide ``math.lcm``
with a 2-argument function on every Python (its guard compares 3 >= 3.9). The
hook puts the builtin back, only when ``math.lcm`` is exactly TE's function.
"""

from __future__ import annotations

import importlib.util
import math
import subprocess
import sys
import types
from dataclasses import replace

import pytest

from tests.conftest import integration_env
from training_musa_adaptor._engine import compat as _compat
from training_musa_adaptor.patches.transformer_engine import runtime as patch

_ID = "transformer_engine.math-lcm.restore-variadic"
_PATCH = next(p for p in patch.PATCHES if p.id == _ID)


def _fresh_builtin_lcm():
    # An earlier test in the same process may have imported the vendor TE
    # without the adaptor, leaving TE's function bound to math.lcm.
    spec = importlib.util.find_spec("math")
    fresh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fresh)
    return fresh.lcm


_BUILTIN = _fresh_builtin_lcm()


def _te_lcm():
    """A stand-in with the identity of TE's nested ``py_patch`` function."""

    def lcm(a, b):
        return abs(a * b) // math.gcd(a, b)

    lcm.__module__ = "transformer_engine"
    lcm.__qualname__ = "py_patch.<locals>.lcm"
    return lcm


@pytest.fixture
def te_clobbered(monkeypatch):
    fake = _te_lcm()
    monkeypatch.setattr(math, "lcm", fake)
    yield fake
    patch._lcm_restore_owned.clear()


def _run_hook(engine, fake_package, monkeypatch, version):
    monkeypatch.setattr(
        _compat, "distribution_version", {"transformer-engine": version}.get
    )
    name = fake_package("tma_fake_te_pytorch", "import math\nLCM = math.lcm\n")
    engine.register([replace(_PATCH, trigger=name)])
    engine.install()
    module = __import__(name)
    return engine.report()["patches"][0], module


@pytest.mark.parametrize(
    ("version", "allowed"),
    [
        ("2.12.0", False),
        ("2.13.0", True),
        ("2.13.0+4d33acc2", True),
        ("2.13.0+213a232e", True),
        # The gate extends to <2.21, so a same-base
        # prerelease of the old 2.14 boundary flips in while the new 2.21
        # boundary keeps its own prereleases out (PEP 440, prereleases=True).
        ("2.14.0rc0", True),
        ("2.14.0", True),
        ("2.20.2", True),
        ("2.20.2+14b44a12", True),
        ("2.21.0", False),
        ("2.21.0rc0", False),
    ],
)
def test_gate_and_restore(
    engine, fake_package, monkeypatch, te_clobbered, version, allowed
):
    record, module = _run_hook(engine, fake_package, monkeypatch, version)
    if not allowed:
        assert record["status"] == "skipped"
        assert record["detail"].startswith("version gate:")
        assert math.lcm is te_clobbered
        return
    assert record["status"] == "applied"
    # the trigger body already sees the builtin again
    assert module.LCM is math.lcm and isinstance(math.lcm, types.BuiltinFunctionType)
    assert math.lcm(4, 6, 10) == 60 and math.lcm() == 1 and math.lcm(7) == 7
    assert math.lcm(*[2, 3], *[4]) == _BUILTIN(2, 3, 4)
    engine.uninstall()
    assert math.lcm is te_clobbered


def test_untouched_lcm_is_left_alone(engine, fake_package, monkeypatch):
    monkeypatch.setattr(math, "lcm", _BUILTIN)
    record, _ = _run_hook(engine, fake_package, monkeypatch, "2.13.0+4d33acc2")
    assert record["status"] == "skipped" and record["detail"] == "hook declined to run"
    assert math.lcm is _BUILTIN


@pytest.mark.parametrize("variant", ["other_module", "other_name", "variadic"])
def test_third_party_replacement_is_left_alone(
    engine, fake_package, monkeypatch, variant
):
    fake = _te_lcm()
    if variant == "other_module":
        fake.__module__ = "someone_else"
    elif variant == "other_name":
        fake.__qualname__ = "lcm"
    else:

        def fake(*args):  # noqa: F811 - same identity, variadic signature
            return _BUILTIN(*args)

        fake.__module__ = "transformer_engine"
        fake.__qualname__ = "py_patch.<locals>.lcm"
    monkeypatch.setattr(math, "lcm", fake)
    record, _ = _run_hook(engine, fake_package, monkeypatch, "2.13.0+4d33acc2")
    assert record["status"] == "skipped" and math.lcm is fake


def test_undo_keeps_a_later_replacement(te_clobbered, monkeypatch):
    assert patch._restore_variadic_lcm() is True
    later = lambda *a: 0  # noqa: E731
    monkeypatch.setattr(math, "lcm", later)
    patch._undo_variadic_lcm()
    assert math.lcm is later


# ---------------------------------------------------------------------------
# the real vendor Transformer Engine import
# ---------------------------------------------------------------------------
_REAL = """
import math, sys
import training_musa_adaptor as tma
tma.install()
import transformer_engine
row = {r["id"]: r for r in tma.report()["patches"]}[sys.argv[1]]
try:
    value = math.lcm(4, 6, 10)
except TypeError as exc:
    value = f"TypeError: {exc}"
print("RESULT", row["status"], "|", value, "|", getattr(math.lcm, "__qualname__", "?"))
"""


@pytest.mark.parametrize("disabled", [False, True])
def test_real_transformer_engine_import(disabled):
    env = integration_env()
    probe = subprocess.run(
        [sys.executable, "-c", "import transformer_engine.pytorch"],
        env=dict(env, TRAINING_MUSA_ADAPTOR_AUTOLOAD="0"),
        capture_output=True,
        text=True,
    )
    if probe.returncode != 0:
        pytest.skip("Transformer Engine is not importable")
    if disabled:
        env["TRAINING_MUSA_ADAPTOR_DISABLE"] = _ID
    run = subprocess.run(
        [sys.executable, "-c", _REAL, _ID],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert run.returncode == 0, run.stderr[-4000:]
    line = next(x for x in run.stdout.splitlines() if x.startswith("RESULT"))
    status, value, qualname = (part.strip() for part in line[7:].split("|"))
    if disabled:
        # documents the vendor defect this patch exists for
        assert status == "skipped"
        assert value.startswith("TypeError") and qualname == "py_patch.<locals>.lcm"
    else:
        assert (status, value, qualname) == ("applied", "60", "lcm")
