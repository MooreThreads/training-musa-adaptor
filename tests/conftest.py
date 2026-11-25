# 环境隔离: 覆盖 TRAINING_MUSA_ADAPTOR_* 前缀; 外部 provider 开关
# PRETRAIN_MUSA_PATCH_AT_STARTUP 由被测代码直接 setdefault 写入, delenv 对
# 本来缺席的变量不做登记, 必须显式恢复, 否则泄漏给同进程后续测试;
# 合成 sys.modules 条目集中登记、autouse 清理; 每个测试后就地清理进程级
# activation.ENGINE(不替换对象).
"""Shared pytest fixtures."""

from __future__ import annotations

import os
import sys
import textwrap
import types

import pytest

# Unit collection must not install the process-wide watcher.  Hardware tests
# activate explicitly in isolated subprocesses.
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"

from training_musa_adaptor._engine import Engine  # noqa: E402

#: The external Megatron provider's startup switch, armed by the code under
#: test via ``os.environ.setdefault``.  Isolated like the adaptor's own
#: prefix: ``monkeypatch.delenv`` on a name that is absent registers
#: nothing, so a value written mid-test would leak past teardown.
_PROVIDER_SWITCH = "PRETRAIN_MUSA_PATCH_AT_STARTUP"


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch):
    """Drop every adaptor switch before each test.

    monkeypatch restores the pre-test environment afterwards, which also
    removes any switch the test itself set.  The provider switch is
    restored manually: the code under test writes it directly, and no
    monkeypatch record exists for a name that was absent pre-test.
    """
    for name in list(os.environ):
        # RUN_INTEGRATION is a test-suite switch, not adaptor configuration.
        if name.startswith("TRAINING_MUSA_ADAPTOR_"):
            monkeypatch.delenv(name, raising=False)
    saved = os.environ.pop(_PROVIDER_SWITCH, None)
    try:
        yield
    finally:
        os.environ.pop(_PROVIDER_SWITCH, None)
        if saved is not None:
            os.environ[_PROVIDER_SWITCH] = saved


#: Names of synthetic modules created via fake_package/stub_module (or
#: registered directly through the ``tracked_modules`` fixture).  The autouse
#: teardown pops them from sys.modules even when a test fails halfway.
_SYNTHETIC_MODULES: set[str] = set()


@pytest.fixture
def tracked_modules():
    """Register extra module names for sys.modules removal after the test."""
    return _SYNTHETIC_MODULES


def _clean_process_engine() -> None:
    """Undo anything a test did to the process-wide activation.ENGINE.

    The engine is cleaned *in place* instead of being replaced:
    ``training_musa_adaptor.__init__`` re-exports activation's functions,
    which close over the activation module-global ENGINE, and a test may
    hold its own reference to it -- rebinding a fresh Engine would leave
    those references pointing at the dirty object.  Clearing every piece of
    mutable state (records, schedules, bindings, undo stack, config freeze,
    registration flag) keeps one ENGINE object with nothing observable left
    over, so state cannot leak into the next test.
    """
    from training_musa_adaptor import activation

    engine = activation.ENGINE
    try:
        engine.uninstall()
    except Exception:
        pass  # teardown must never mask the test's own failure
    engine._records.clear()
    engine._patch_suites.clear()
    engine._attrs.clear()
    engine._hooks.clear()
    engine._bindings.clear()
    engine._undo_order.clear()
    engine._running_hooks.clear()
    engine._failed_mutations.clear()
    engine._restart_required.clear()
    engine._saved_error = None
    engine._installed = False
    engine._config_ready = False
    engine.config.reset_for_tests()
    activation._registered = False
    activation.bootstrap_errors.clear()


@pytest.fixture(autouse=True)
def _cleanup_global_state():
    """Autouse teardown: synthetic modules, stray watchers, process ENGINE."""
    yield
    for name in list(_SYNTHETIC_MODULES):
        sys.modules.pop(name, None)
    _SYNTHETIC_MODULES.clear()
    # A test's watcher must never survive it (the engine fixture uninstalls
    # its own; this catches engines abandoned mid-failure).
    for finder in list(sys.meta_path):
        if getattr(finder, "__training_musa_adaptor_import_watcher__", False):
            sys.meta_path.remove(finder)
    _clean_process_engine()


@pytest.fixture
def engine(_isolate_env) -> Engine:
    """A private registry, so tests never touch the process-wide one."""
    fresh = Engine()
    yield fresh
    fresh.uninstall()


@pytest.fixture
def fake_package(tmp_path, monkeypatch):
    """Create an importable throw-away package on ``sys.path``.

    Returns a factory ``make(name, source)`` that writes ``<tmp>/<name>.py``
    and returns the dotted module name.  Modules created this way are
    removed from ``sys.modules`` again by the autouse teardown.
    """
    root = tmp_path / "fakepkgs"
    root.mkdir()
    monkeypatch.syspath_prepend(str(root))

    def make(name: str, source: str) -> str:
        path = root / f"{name}.py"
        path.write_text(textwrap.dedent(source))
        _SYNTHETIC_MODULES.add(name)
        return name

    return make


@pytest.fixture
def stub_module(monkeypatch):
    """Install a synthetic module in ``sys.modules``.

    ``monkeypatch.setitem`` restores the previous entry (real module or
    absence) at teardown -- never pop these manually: popping a real module
    (e.g. torch) and re-importing it re-executes an already-loaded C
    extension, which aborts the interpreter.
    """

    def make(name: str, **attributes) -> types.ModuleType:
        module = types.ModuleType(name)
        for key, value in attributes.items():
            setattr(module, key, value)
        monkeypatch.setitem(sys.modules, name, module)
        return module

    return make


def write_patch_config(
    directory, *, only=(), disable=(), attention=None, name="patches.toml"
) -> str:
    """Write a minimal ``[patches]``/``[attention]`` TOML file and return
    its path.

    Subprocess and worker tests use it with ``TRAINING_MUSA_ADAPTOR_CONFIG``
    to select a patch subset or steer attention options (``only``/``disable``
    and ``[attention]`` are file-only; the retired ONLY/DISABLE/ATTN_*
    environment switches are hard errors now).  ``attention`` maps option
    fields to a string or list value.
    """
    from pathlib import Path

    def _toml(value):
        if isinstance(value, str):
            return f'"{value}"'
        return "[{}]".format(", ".join(f'"{item}"' for item in value))

    lines = ["[patches]"]
    if only:
        lines.append("only = [{}]".format(", ".join(f'"{item}"' for item in only)))
    if disable:
        lines.append(
            "disable = [{}]".format(", ".join(f'"{item}"' for item in disable))
        )
    if attention:
        lines.append("[attention]")
        for key, value in attention.items():
            lines.append(f"{key} = {_toml(value)}")
    path = Path(directory) / name
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def integration_env(extra: dict | None = None) -> dict:
    """Environment for subprocess integration tests: adaptor on, importable."""
    from pathlib import Path

    env = {
        k: v for k, v in os.environ.items() if not k.startswith("TRAINING_MUSA_ADAPTOR")
    }
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "1"
    env["TRAINING_MUSA_ADAPTOR_AUTOLOAD"] = "1"  # the automatic channel is opt-in
    paths = [str(Path(__file__).resolve().parents[1] / "src")]
    if env.get("MEGATRON_LM_PATH"):
        paths.append(env["MEGATRON_LM_PATH"])
    if os.environ.get("PYTHONPATH"):
        paths.append(os.environ["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    if extra:
        env.update(extra)
    return env
