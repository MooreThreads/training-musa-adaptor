"""Interpreter-startup environment bootstrap (the ``.pth`` line) tests.

Unit level drives :func:`apply_env_bootstrap` with an injected environ
mapping and explicit gate flags, so every rule and gate combination is
checked without touching this process.  The translated knob pairs are
parametrized over the table itself (the device-mask rules keep their
dedicated cases for the empty-value semantics).  The :func:`bootstrap`
wrapper is covered through monkeypatched config answers; the touched
variables are snapshotted around the call because ``monkeypatch.delenv``
registers nothing for a name that is absent pre-test (the conftest
provider-switch lesson).

Subprocess level is hermetic: ``python -S -B`` skips site initialization
(this venv's own ``.pth`` lines cannot interfere) and a temporary
directory plays the site root holding the shipped
``training_musa_adaptor.pth`` line.  ``sys.path`` gets the repository's
``src`` so the ``.pth`` import resolves against the code under test.
"""

from __future__ import annotations

import contextlib
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from training_musa_adaptor import _site_bootstrap as site_bootstrap
from training_musa_adaptor._engine.config import ConfigError

_REPO_SRC = Path(__file__).resolve().parents[1] / "src"
_PTH_SOURCE = _REPO_SRC / "training_musa_adaptor.pth"

#: Every name the bootstrap may write; restored around the wrapper tests.
_TOUCHED = (
    "CUDA_VISIBLE_DEVICES",
    "MUSA_VISIBLE_DEVICES",
    "MUSA_HOME",
    "TORCHADA_FORCE_CUDA_AVAILABLE",
    "CUDA_LAUNCH_BLOCKING",
    "MUSA_LAUNCH_BLOCKING",
    "PYTORCH_CUDA_ALLOC_CONF",
    "PYTORCH_MUSA_ALLOC_CONF",
    "NCCL_ALGO",
    "NCCL_PROTO",
    "NCCL_BUFFSIZE",
    "NCCL_CHECK_POINTERS",
    "MCCL_ALGO",
    "MCCL_PROTO",
    "MCCL_BUFFSIZE",
    "MCCL_CHECK_POINTERS",
)

#: Names the -S probe prints after the ``.pth`` ran.
_PROBE_KEYS = (
    "MUSA_VISIBLE_DEVICES",
    "MUSA_LAUNCH_BLOCKING",
    "PYTORCH_MUSA_ALLOC_CONF",
    "MCCL_ALGO",
    "MCCL_PROTO",
    "MCCL_BUFFSIZE",
    "MCCL_CHECK_POINTERS",
    "TORCHADA_FORCE_CUDA_AVAILABLE",
    "MUSA_HOME",
)

_PROBE = """
import os
import sys
sys.path.insert(0, {repo_src!r})
import site
site.addsitedir({site_root!r})
for key in {keys!r}:
    print(key, os.environ.get(key))
"""


# ---------------------------------------------------------------------------
# apply_env_bootstrap: every rule is a setdefault.
# ---------------------------------------------------------------------------


def test_visible_devices_translated_when_target_unset():
    env = {"CUDA_VISIBLE_DEVICES": "2"}
    site_bootstrap.apply_env_bootstrap(env, autoload_enabled=True)
    assert env["MUSA_VISIBLE_DEVICES"] == "2"
    assert env["TORCHADA_FORCE_CUDA_AVAILABLE"] == "1"


def test_empty_cuda_mask_is_a_real_value():
    env = {"CUDA_VISIBLE_DEVICES": ""}
    site_bootstrap.apply_env_bootstrap(env, autoload_enabled=True)
    assert env["MUSA_VISIBLE_DEVICES"] == ""


def test_cuda_unset_leaves_musa_mask_unset():
    env = {}
    site_bootstrap.apply_env_bootstrap(env, autoload_enabled=True)
    assert "MUSA_VISIBLE_DEVICES" not in env


def test_explicit_musa_mask_wins_over_translation():
    env = {"CUDA_VISIBLE_DEVICES": "2", "MUSA_VISIBLE_DEVICES": "0,1"}
    site_bootstrap.apply_env_bootstrap(env, autoload_enabled=True)
    assert env["MUSA_VISIBLE_DEVICES"] == "0,1"


@pytest.mark.parametrize(
    ("source", "target"),
    [
        pytest.param(source, target, id=f"{source.lower()}-to-{target.lower()}")
        for source, target in site_bootstrap._ENV_TRANSLATIONS
    ],
)
def test_translated_pair_is_a_verbatim_setdefault(source, target):
    # The value is copied as-is: the MUSA-side consumer (torch_musa twin
    # code or the MCCL fork) parses its own value syntax.
    env = {source: "copied-verbatim"}
    site_bootstrap.apply_env_bootstrap(env, autoload_enabled=True)
    assert env[target] == "copied-verbatim"

    env = {source: "from-cuda", target: "already-set"}
    site_bootstrap.apply_env_bootstrap(env, autoload_enabled=True)
    assert env[target] == "already-set"
    assert env[source] == "from-cuda"


def test_musa_home_completed_when_prefix_exists():
    env = {}
    site_bootstrap.apply_env_bootstrap(
        env, autoload_enabled=True, musa_home_exists=True
    )
    assert env["MUSA_HOME"] == site_bootstrap._DEFAULT_MUSA_HOME


def test_musa_home_not_guessed_without_prefix():
    env = {}
    site_bootstrap.apply_env_bootstrap(
        env, autoload_enabled=True, musa_home_exists=False
    )
    assert "MUSA_HOME" not in env


def test_explicit_musa_home_wins():
    env = {"MUSA_HOME": "/opt/musa"}
    site_bootstrap.apply_env_bootstrap(
        env, autoload_enabled=True, musa_home_exists=True
    )
    assert env["MUSA_HOME"] == "/opt/musa"


@pytest.mark.parametrize(
    ("preset", "expected"),
    [
        pytest.param(None, "1", id="unset-gets-default"),
        pytest.param("0", "0", id="explicit-opt-out-wins"),
        pytest.param("junk", "junk", id="arbitrary-explicit-value-wins"),
    ],
)
def test_torchada_switch_setdefault(preset, expected):
    env = {} if preset is None else {"TORCHADA_FORCE_CUDA_AVAILABLE": preset}
    site_bootstrap.apply_env_bootstrap(env, autoload_enabled=True)
    assert env["TORCHADA_FORCE_CUDA_AVAILABLE"] == expected


def test_autoload_off_leaves_environment_stock():
    env = {
        "CUDA_VISIBLE_DEVICES": "2",
        "NCCL_ALGO": "Ring",
        "CUDA_LAUNCH_BLOCKING": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    site_bootstrap.apply_env_bootstrap(env, autoload_enabled=False)
    assert env == {
        "CUDA_VISIBLE_DEVICES": "2",
        "NCCL_ALGO": "Ring",
        "CUDA_LAUNCH_BLOCKING": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }


def test_apply_is_idempotent():
    env = {"CUDA_VISIBLE_DEVICES": "2", "NCCL_ALGO": "Ring"}
    site_bootstrap.apply_env_bootstrap(
        env, autoload_enabled=True, musa_home_exists=True
    )
    snapshot = dict(env)
    site_bootstrap.apply_env_bootstrap(
        env, autoload_enabled=True, musa_home_exists=True
    )
    assert env == snapshot


# ---------------------------------------------------------------------------
# bootstrap(): the config gate and the ConfigError stock fallback.
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _touched_env():
    """Snapshot and restore the bootstrap's writable names.

    ``monkeypatch`` cannot restore a name that was absent before the test
    (nothing is registered to undo), so the wrapper tests manage the
    round-trip themselves -- the conftest applies the same pattern for the
    external provider switch.
    """
    saved = {name: os.environ.get(name) for name in _TOUCHED}
    try:
        for name in _TOUCHED:
            os.environ.pop(name, None)
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _expected_musa_home():
    return (
        site_bootstrap._DEFAULT_MUSA_HOME
        if os.path.isdir(site_bootstrap._DEFAULT_MUSA_HOME)
        else None
    )


def test_bootstrap_enabled_sets_defaults(monkeypatch):
    from training_musa_adaptor.activation import ENGINE

    # ConfigManager.autoload_enabled() answers a bool (True unless "off").
    monkeypatch.setattr(ENGINE.config, "autoload_enabled", lambda: True)
    with _touched_env():
        os.environ["NCCL_ALGO"] = "Ring"
        site_bootstrap.bootstrap()
        assert os.environ["TORCHADA_FORCE_CUDA_AVAILABLE"] == "1"
        # CUDA_VISIBLE_DEVICES is absent here, so no mask is translated.
        assert "MUSA_VISIBLE_DEVICES" not in os.environ
        assert os.environ.get("MUSA_HOME") == _expected_musa_home()
        # The wrapper runs the whole table, not only the switch default.
        assert os.environ["MCCL_ALGO"] == "Ring"


def test_bootstrap_autoload_off_keeps_stock(monkeypatch):
    from training_musa_adaptor.activation import ENGINE

    monkeypatch.setattr(ENGINE.config, "autoload_enabled", lambda: False)
    with _touched_env():
        site_bootstrap.bootstrap()
        assert os.environ.get("TORCHADA_FORCE_CUDA_AVAILABLE") is None
        assert os.environ.get("MUSA_HOME") is None
        assert os.environ.get("MUSA_VISIBLE_DEVICES") is None
        assert os.environ.get("MCCL_ALGO") is None


def test_bootstrap_config_error_keeps_stock(monkeypatch):
    from training_musa_adaptor.activation import ENGINE

    def raise_config_error():
        raise ConfigError("invalid TRAINING_MUSA_ADAPTOR_AUTOLOAD value")

    monkeypatch.setattr(ENGINE.config, "autoload_enabled", raise_config_error)
    with _touched_env():
        site_bootstrap.bootstrap()
        # The stock fallback: the automatic channel reports the real error
        # at the import-torch boundary instead of failing startup.
        assert os.environ.get("TORCHADA_FORCE_CUDA_AVAILABLE") is None
        assert os.environ.get("MUSA_HOME") is None
        assert os.environ.get("MUSA_VISIBLE_DEVICES") is None
        assert os.environ.get("MCCL_ALGO") is None


# ---------------------------------------------------------------------------
# The shipped .pth line, executed by site.addsitedir in a -S subprocess.
# ---------------------------------------------------------------------------


def _probe_env(extra):
    """Subprocess environment without ambient accelerator knobs.

    The autoload switch is pinned explicitly: the environment outranks any
    user TOML, so gate expectations stay deterministic on every host.
    """
    drop_prefixes = (
        "TRAINING_MUSA_ADAPTOR",
        "MUSA_",
        "TORCHADA_",
        "CUDA_",
        "MCCL_",
        "NCCL_",
    )
    drop_names = {"PYTHONPATH", "TORCH_DEVICE_BACKEND_AUTOLOAD"}
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(drop_prefixes) and k not in drop_names
    }
    env["TRAINING_MUSA_ADAPTOR_AUTOLOAD"] = "1"
    env.update(extra)
    return env


def _run_pth_probe(tmp_path, extra_env):
    site_root = tmp_path / "siteroot"
    site_root.mkdir()
    (site_root / "training_musa_adaptor.pth").write_text(_PTH_SOURCE.read_text())
    script = textwrap.dedent(_PROBE).format(
        repo_src=str(_REPO_SRC),
        site_root=str(site_root),
        keys=list(_PROBE_KEYS),
    )
    result = subprocess.run(
        [sys.executable, "-S", "-B", "-c", script],
        env=_probe_env(extra_env),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    fields = {}
    for line in result.stdout.splitlines():
        key, separator, value = line.partition(" ")
        if separator and key in _PROBE_KEYS:
            fields[key] = value
    assert set(fields) == set(_PROBE_KEYS), result.stdout
    return fields


@pytest.mark.parametrize(
    ("extra_env", "expected"),
    [
        pytest.param(
            {"CUDA_VISIBLE_DEVICES": "2"},
            {"MUSA_VISIBLE_DEVICES": "2"},
            id="translate-and-default",
        ),
        pytest.param(
            {"CUDA_VISIBLE_DEVICES": ""},
            {"MUSA_VISIBLE_DEVICES": ""},
            id="empty-mask-is-a-value",
        ),
        pytest.param(
            {
                "CUDA_VISIBLE_DEVICES": "2",
                "MUSA_VISIBLE_DEVICES": "0,1",
                "TORCHADA_FORCE_CUDA_AVAILABLE": "0",
            },
            {"MUSA_VISIBLE_DEVICES": "0,1", "TORCHADA_FORCE_CUDA_AVAILABLE": "0"},
            id="explicit-values-win",
        ),
        pytest.param(
            {
                "CUDA_VISIBLE_DEVICES": "2",
                "TRAINING_MUSA_ADAPTOR_AUTOLOAD": "0",
            },
            {},
            id="autoload-off-keeps-stock",
        ),
        pytest.param(
            {
                "CUDA_LAUNCH_BLOCKING": "1",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            },
            {
                "MUSA_LAUNCH_BLOCKING": "1",
                "PYTORCH_MUSA_ALLOC_CONF": "expandable_segments:True",
            },
            id="torch-knobs-translated",
        ),
        pytest.param(
            {
                "NCCL_ALGO": "Ring;NVLS",
                "NCCL_PROTO": "LL128,Simple",
                "NCCL_BUFFSIZE": "4194304",
                "NCCL_CHECK_POINTERS": "1",
            },
            {
                "MCCL_ALGO": "Ring;NVLS",
                "MCCL_PROTO": "LL128,Simple",
                "MCCL_BUFFSIZE": "4194304",
                "MCCL_CHECK_POINTERS": "1",
            },
            id="nccl-knobs-translated",
        ),
        pytest.param(
            {"NCCL_ALGO": "Ring", "MCCL_ALGO": "Tree"},
            {"MCCL_ALGO": "Tree"},
            id="mccl-target-wins",
        ),
    ],
)
def test_pth_line_bootstrap(tmp_path, extra_env, expected):
    fields = _run_pth_probe(tmp_path, extra_env)
    gate_on = extra_env.get("TRAINING_MUSA_ADAPTOR_AUTOLOAD", "1") != "0"
    base = {key: None for key in _PROBE_KEYS}
    if gate_on:
        base["MUSA_HOME"] = _expected_musa_home()
        base["TORCHADA_FORCE_CUDA_AVAILABLE"] = "1"
    expected = {**base, **expected}
    assert fields == {key: str(value) for key, value in expected.items()}


def test_bootstrap_does_not_precache_engine_activation(monkeypatch):
    """Startup .pth probe must not lock ENGINE.config._activation before import torch."""
    from training_musa_adaptor.activation import ENGINE

    monkeypatch.delenv("TRAINING_MUSA_ADAPTOR_AUTOLOAD", raising=False)
    monkeypatch.delenv("TRAINING_MUSA_ADAPTOR_CONFIG", raising=False)
    ENGINE.config._activation = None
    with _touched_env():
        site_bootstrap.bootstrap()
        assert ENGINE.config._activation is None
