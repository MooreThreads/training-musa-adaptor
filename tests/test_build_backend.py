"""The in-tree PEP 517 backend (``build_backend.py``) tests.

Unit level drives ``_inject_pth`` on hand-built wheel zips: the appended
``training_musa_adaptor.pth``, its ``RECORD`` row (sha256 and size),
idempotency, the no-op when the line is already present, and the
missing-``RECORD`` refusal.  Pass-through hooks are checked by identity
against :mod:`setuptools.build_meta`, the module the backend delegates to
through its PEP 562 ``__getattr__``.

Build level runs the real hooks (``build_editable`` / ``build_wheel`` /
``build_sdist``) in ``python -B`` subprocesses from a scratch copy of the
worktree: setuptools' build machinery is stateful and never runs in this
process, and the copy keeps egg-info/build side effects out of the
repository.  The produced artifacts are asserted the way pip consumes
them -- editable parity is exactly "the editable wheel ships what the
regular wheel ships".
"""

from __future__ import annotations

import base64
import hashlib
import importlib
import inspect
import os
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest
from setuptools import build_meta

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
build_backend = importlib.import_module("build_backend")

_PTH_NAME = "training_musa_adaptor.pth"
_PTH_DATA = (_REPO / "src" / _PTH_NAME).read_bytes()

#: What the scratch copy excludes: caches and build outputs never belong
#: in the source setuptools walks.
_COPY_IGNORE = shutil.ignore_patterns(
    ".git",
    "__pycache__",
    "*.py[cod]",
    "*.egg-info",
    "build",
    "dist",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
)

#: PEP 517 hooks the backend must not touch.  ``build_editable`` is the
#: single override, so it is deliberately absent from this list.
_PASSTHROUGH_HOOKS = (
    "build_wheel",
    "build_sdist",
    "get_requires_for_build_wheel",
    "get_requires_for_build_editable",
    "prepare_metadata_for_build_wheel",
    "prepare_metadata_for_build_editable",
)


def _expected_record_row() -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(_PTH_DATA).digest())
    return f"{_PTH_NAME},sha256={digest.rstrip(b'=').decode('ascii')},{len(_PTH_DATA)}"


def _write_wheel(path: Path, entries: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in entries.items():
            zf.writestr(name, data)


def _synthetic_wheel(*, with_pth: bool, record: bytes | None) -> dict[str, bytes]:
    """A minimal PEP 660-style editable wheel as an entries mapping."""
    entries = {
        "__editable__.demo-1.0.0.pth": b"/nowhere/src\n",
        "demo-1.0.0.dist-info/METADATA": b"Metadata-Version: 2.1\nName: demo\n",
        "demo-1.0.0.dist-info/WHEEL": b"Wheel-Version: 1.0\n",
    }
    if record is not None:
        entries["demo-1.0.0.dist-info/RECORD"] = record
    if with_pth:
        entries[_PTH_NAME] = _PTH_DATA
    return entries


# ---------------------------------------------------------------------------
# _inject_pth on synthetic wheels.
# ---------------------------------------------------------------------------


def test_inject_appends_pth_and_record_row(tmp_path):
    wheel = tmp_path / "demo-1.0.0-py3-none-any.whl"
    entries = _synthetic_wheel(with_pth=False, record=b"demo-1.0.0.dist-info/WHEEL,,\n")
    _write_wheel(wheel, entries)
    build_backend._inject_pth(wheel)
    with zipfile.ZipFile(wheel) as zf:
        names = zf.namelist()
        assert _PTH_NAME in names
        assert zf.read(_PTH_NAME) == _PTH_DATA
        # Every original entry except RECORD survives byte-for-byte; the
        # RECORD row itself is asserted explicitly below.
        for name, data in entries.items():
            if name.endswith(".dist-info/RECORD"):
                continue
            assert zf.read(name) == data
        record = zf.read("demo-1.0.0.dist-info/RECORD").decode()
    assert _expected_record_row() in record.splitlines()
    assert "demo-1.0.0.dist-info/WHEEL,," in record.splitlines()


def test_inject_appends_its_row_on_its_own_line(tmp_path):
    # A RECORD missing its trailing newline must not corrupt the row.
    wheel = tmp_path / "demo-1.0.0-py3-none-any.whl"
    _write_wheel(
        wheel,
        _synthetic_wheel(with_pth=False, record=b"demo-1.0.0.dist-info/WHEEL,,"),
    )
    build_backend._inject_pth(wheel)
    with zipfile.ZipFile(wheel) as zf:
        record = zf.read("demo-1.0.0.dist-info/RECORD").decode()
    assert record.splitlines() == [
        "demo-1.0.0.dist-info/WHEEL,,",
        _expected_record_row(),
    ]


def test_inject_is_idempotent(tmp_path):
    wheel = tmp_path / "demo-1.0.0-py3-none-any.whl"
    _write_wheel(wheel, _synthetic_wheel(with_pth=False, record=b"demo,,\n"))
    build_backend._inject_pth(wheel)
    injected = wheel.read_bytes()
    build_backend._inject_pth(wheel)
    assert wheel.read_bytes() == injected


def test_inject_is_a_noop_when_the_pth_is_already_present(tmp_path):
    wheel = tmp_path / "demo-1.0.0-py3-none-any.whl"
    _write_wheel(wheel, _synthetic_wheel(with_pth=True, record=b"demo,,\n"))
    before = wheel.read_bytes()
    build_backend._inject_pth(wheel)
    assert wheel.read_bytes() == before


def test_inject_without_record_fails_loudly(tmp_path):
    wheel = tmp_path / "demo-1.0.0-py3-none-any.whl"
    _write_wheel(wheel, _synthetic_wheel(with_pth=False, record=None))
    # Without a RECORD row the .pth could never be uninstalled; the build
    # must fail rather than ship an incomplete wheel.
    with pytest.raises(RuntimeError, match="RECORD"):
        build_backend._inject_pth(wheel)


def test_inject_with_missing_pth_source_fails_loudly(tmp_path, monkeypatch):
    wheel = tmp_path / "demo-1.0.0-py3-none-any.whl"
    _write_wheel(wheel, _synthetic_wheel(with_pth=False, record=b"demo,,\n"))
    monkeypatch.setattr(build_backend, "_PTH_SOURCE", tmp_path / "missing.pth")
    with pytest.raises(FileNotFoundError):
        build_backend._inject_pth(wheel)


# ---------------------------------------------------------------------------
# Every hook that is not build_editable stays setuptools.build_meta itself.
# ---------------------------------------------------------------------------


def test_passthrough_hooks_resolve_to_build_meta_by_identity():
    for hook in _PASSTHROUGH_HOOKS:
        assert getattr(build_backend, hook) is getattr(build_meta, hook)


def test_unknown_hook_name_still_raises_attributeerror():
    # A PEP 517 frontend that asks for a hook neither module has must keep
    # seeing a plain AttributeError; the __getattr__ adds no magic of its own.
    with pytest.raises(AttributeError, match="no_such_hook_anywhere"):
        getattr(build_backend, "no_such_hook_anywhere")  # noqa: B009


def test_build_editable_is_the_single_override():
    assert build_backend.build_editable is not build_meta.build_editable
    assert callable(build_backend.build_editable)


def test_build_editable_signature_matches_pep517_callers():
    # Frontends call the hook positionally or by these keyword names.
    parameters = inspect.signature(build_backend.build_editable).parameters
    expected = ["wheel_directory", "config_settings", "metadata_directory"]
    assert list(parameters) == expected
    assert parameters["config_settings"].default is None
    assert parameters["metadata_directory"].default is None


# ---------------------------------------------------------------------------
# The real hooks, run from a scratch copy like a PEP 517 frontend would.
# ---------------------------------------------------------------------------


def _build_env() -> dict[str, str]:
    """A subprocess environment without an ambient ``PYTHONPATH``.

    The hook subprocess must import the scratch copy's own backend module
    and setuptools, not whatever source tree this test process carries.
    """
    return {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}


def _run_hook(repo: Path, out_dir: Path, hook: str) -> str:
    script = f"import sys, build_backend; print(build_backend.{hook}(sys.argv[1]))"
    result = subprocess.run(
        [sys.executable, "-B", "-c", script, str(out_dir)],
        cwd=repo,
        env=_build_env(),
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    # setuptools logs its build steps to stdout; the last line is ours.
    return result.stdout.strip().splitlines()[-1]


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """All three artifacts, built once from one scratch worktree copy."""
    repo = tmp_path_factory.mktemp("backend-repo-copy")
    # mktemp pre-creates the directory; copytree fills it in place.
    shutil.copytree(_REPO, repo, ignore=_COPY_IGNORE, dirs_exist_ok=True)
    out = tmp_path_factory.mktemp("backend-out")
    return {
        "editable": out / _run_hook(repo, out, "build_editable"),
        "wheel": out / _run_hook(repo, out, "build_wheel"),
        "sdist": out / _run_hook(repo, out, "build_sdist"),
    }


def _read_record(zf: zipfile.ZipFile, names: list[str]) -> str:
    record_names = [name for name in names if name.endswith(".dist-info/RECORD")]
    assert len(record_names) == 1, names
    return zf.read(record_names[0]).decode()


def _read_entry_points(zf: zipfile.ZipFile, names: list[str]) -> str:
    ep_names = [name for name in names if name.endswith(".dist-info/entry_points.txt")]
    assert len(ep_names) == 1, names
    return zf.read(ep_names[0]).decode()


def test_editable_wheel_carries_the_bootstrap_pth(built):
    # The parity contract: what build_wheel ships via setup.py's build_py,
    # build_editable ships too -- same file, same bytes, at the zip root.
    with zipfile.ZipFile(built["editable"]) as zf:
        names = zf.namelist()
        assert _PTH_NAME in names
        assert zf.read(_PTH_NAME) == _PTH_DATA
        # The editable path line stays: live-source semantics are untouched.
        assert any(name.startswith("__editable__") for name in names)
        record = _read_record(zf, names)
        entry_points = _read_entry_points(zf, names)
    assert _expected_record_row() in record.splitlines()
    # The autoload entry point rides in dist-info and survives the fix-up.
    assert "[torch.backends]" in entry_points


def test_regular_wheel_still_carries_the_setup_py_pth(built):
    with zipfile.ZipFile(built["wheel"]) as zf:
        names = zf.namelist()
        assert _PTH_NAME in names
        assert zf.read(_PTH_NAME) == _PTH_DATA
        # No editable machinery may leak into the regular wheel.
        assert not any(name.startswith("__editable__") for name in names)
        record = _read_record(zf, names)
    rows = {line.split(",", 1)[0] for line in record.splitlines() if line}
    assert _PTH_NAME in rows


def test_sdist_carries_the_build_inputs(built):
    # A pip install from the sdist needs the backend itself, the .pth
    # source and the packaging metadata inside the extracted tree.
    with tarfile.open(built["sdist"]) as tf:
        names = tf.getnames()
    assert any(name.endswith("/build_backend.py") for name in names)
    assert any(name.endswith("/pyproject.toml") for name in names)
    assert any(name.endswith("/src/training_musa_adaptor.pth") for name in names)
    assert any(
        name.endswith("/src/training_musa_adaptor/_site_bootstrap.py") for name in names
    )
