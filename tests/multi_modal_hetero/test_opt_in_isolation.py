"""Verify default-ON registration and TMA integration of the multi_modal_hetero suite."""

from __future__ import annotations

import functools
import os
import subprocess
import sys

import pytest


def _run_py(
    code: str, env_overrides: dict[str, str | None] | None = None
) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    for k, v in (env_overrides or {}).items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = v
    return subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


@functools.lru_cache(maxsize=1)
def _has_megatron_bridge() -> bool:
    probe = _run_py(
        "try:\n"
        "    import megatron.bridge  # noqa: F401\n"
        "except Exception:\n"
        "    raise SystemExit(1)\n"
        "raise SystemExit(0)\n",
        {"TORCH_DEVICE_BACKEND_AUTOLOAD": "0"},
    )
    return probe.returncode == 0


def _require_megatron_bridge() -> None:
    if not _has_megatron_bridge():
        pytest.skip("Megatron-Bridge is not importable")


def test_default_suite_registration_and_disable_without_megatron():
    """Suite registration, no-torch install, and TMA disable work without Megatron installed."""
    res_on = _run_py(
        "import sys, training_musa_adaptor as tma\n"
        "tma.install()\n"
        "assert 'torch' not in sys.modules, 'tma.install() must not import torch during registration'\n"
        "from training_musa_adaptor.integrations.multi_modal_hetero import is_enabled\n"
        "from training_musa_adaptor.patches.multi_modal_hetero import PATCHES\n"
        "assert len(PATCHES) == 28\n"
        "assert is_enabled()\n"
        "rep = {r['id']: r for r in tma.report()['patches']}\n"
        "missing = [p.id for p in PATCHES if p.id not in rep]\n"
        "assert not missing, missing\n",
        {"TORCH_DEVICE_BACKEND_AUTOLOAD": None},
    )
    assert res_on.returncode == 0, res_on.stderr + res_on.stdout

    res_off = _run_py(
        "import training_musa_adaptor as tma\n"
        "tma.install()\n"
        "from training_musa_adaptor.integrations.multi_modal_hetero import is_enabled\n"
        "from training_musa_adaptor.patches.multi_modal_hetero import PATCHES\n"
        "rep = {r['id']: r for r in tma.report()['patches']}\n"
        "bad = [p.id for p in PATCHES if rep.get(p.id, {}).get('status') != 'skipped']\n"
        "assert not bad, bad\n"
        "assert not is_enabled()\n",
        {
            "TRAINING_MUSA_ADAPTOR_DISABLE": "multi_modal_hetero",
            "TORCH_DEVICE_BACKEND_AUTOLOAD": None,
        },
    )
    assert res_off.returncode == 0, res_off.stderr + res_off.stdout


def test_enabled_by_default_applies_all_28_patches():
    _require_megatron_bridge()
    res = _run_py(
        "import importlib, torch, megatron.bridge, training_musa_adaptor as tma\n"
        "from training_musa_adaptor.integrations.multi_modal_hetero import is_enabled\n"
        "from training_musa_adaptor.patches.multi_modal_hetero import PATCHES\n"
        "assert is_enabled()\n"
        "for m in sorted({p.module_name for p in PATCHES}): importlib.import_module(m)\n"
        "rep = {r['id']: r for r in tma.report()['patches']}\n"
        "bad = [p.id for p in PATCHES if rep.get(p.id, {}).get('status') != 'applied']\n"
        "assert not bad, bad\n"
        "assert rep['megatron.bridge.qwen3-vl.vision.forward.shape-cache.bridge062']['status'] == 'applied'\n",
        {"TORCH_DEVICE_BACKEND_AUTOLOAD": None},
    )
    assert res.returncode == 0, res.stderr + res.stdout


def test_tma_suite_disable_matches_standard_patches():
    _require_megatron_bridge()
    res = _run_py(
        "import torch, megatron.bridge, training_musa_adaptor as tma\n"
        "from training_musa_adaptor.integrations.multi_modal_hetero import is_enabled\n"
        "from training_musa_adaptor.patches.multi_modal_hetero import PATCHES\n"
        "rep = {r['id']: r for r in tma.report()['patches']}\n"
        "bad = [p.id for p in PATCHES if rep.get(p.id, {}).get('status') != 'skipped']\n"
        "assert not bad, bad\n"
        "assert not is_enabled()\n",
        {
            "TRAINING_MUSA_ADAPTOR_DISABLE": "multi_modal_hetero",
            "TORCH_DEVICE_BACKEND_AUTOLOAD": None,
        },
    )
    assert res.returncode == 0, res.stderr + res.stdout


def test_install_before_torch_import_no_recursion():
    """Calling tma.install() BEFORE import torch must not import torch or recurse."""
    _require_megatron_bridge()
    res = _run_py(
        "import sys, training_musa_adaptor as tma\n"
        "tma.install()\n"
        "assert 'torch' not in sys.modules, 'tma.install() must not import torch during registration'\n"
        "import importlib, megatron.bridge\n"
        "from training_musa_adaptor.integrations.multi_modal_hetero import is_enabled\n"
        "from training_musa_adaptor.patches.multi_modal_hetero import PATCHES\n"
        "for m in sorted({p.module_name for p in PATCHES}): importlib.import_module(m)\n"
        "rep = {r['id']: r for r in tma.report()['patches']}\n"
        "bad = [p.id for p in PATCHES if rep.get(p.id, {}).get('status') != 'applied']\n"
        "assert not bad, bad\n",
        {"TORCH_DEVICE_BACKEND_AUTOLOAD": None},
    )
    assert res.returncode == 0, res.stderr + res.stdout
