"""Pinned constructor scope and real constant-buffer validation."""

from dataclasses import replace
from unittest.mock import Mock

import pytest

from tests.conftest import integration_env
from training_musa_adaptor._engine import compat as _compat
from training_musa_adaptor.patches.transformers import position_embeddings as patch

#: The two patches stop at different lines: the fp32 outer-product repair is
#: obsolete once 5.19.0 computes the frequencies without a matmul, while the
#: linear-constant repair still targets the 5.19.0 constructor.
COMMON_VERSIONS = [
    ("transformers", "5.16.0", False),
    ("transformers", "5.16.1rc1", False),
    ("transformers", "5.16.1", True),
    ("transformers", "5.16.1+vendor", True),
    ("transformers", "5.18.0", True),
    ("torch-musa", "2.7.0", False),
    ("torch-musa", "2.7.1.post1", True),
    ("torch-musa", "2.7.2", False),
]
PATCH_VERSIONS = {
    "transformers.diffusion-gemma.rope.linear-constants": [
        ("transformers", "5.19.0", True),
        ("transformers", "5.20.0", False),
    ],
    "transformers.diffusion-gemma.rope.fp32-outer-product": [
        ("transformers", "5.19.0", False),
    ],
}


def _version_rows():
    rows = []
    for patch_id, extra in PATCH_VERSIONS.items():
        for package, version, allowed in COMMON_VERSIONS + extra:
            rows.append(
                pytest.param(
                    package,
                    version,
                    allowed,
                    patch_id,
                    id=f"{patch_id.rsplit('.', 2)[-2]}-{package}-{version}",
                )
            )
    return rows


@pytest.mark.parametrize("package,version,allowed,patch_id", _version_rows())
def test_gate(engine, stub_module, monkeypatch, package, version, allowed, patch_id):
    versions = {"transformers": "5.16.1", "torch-musa": "2.7.1"}
    versions[package] = version
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    target = stub_module("diffusion_rope_gate", value=object())
    old, new = target.value, object()
    factory = Mock(return_value=new)
    spec = next(p for p in patch.PATCHES if p.id == patch_id)
    engine.register(
        [replace(spec, target="diffusion_rope_gate:value", replace=factory)]
    )
    engine.install()
    record = engine.report()["patches"][0]
    if allowed:
        assert record["status"] == "applied" and target.value is new
        factory.assert_called_once_with(old)
    else:
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        assert target.value is old
        factory.assert_not_called()


@pytest.mark.musa
def test_real_mixed_rope_constants():
    import importlib.util
    import subprocess
    import sys
    from pathlib import Path

    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    script = Path(__file__).with_name("diffusion_rope_smoke.py")
    env = integration_env()
    result = subprocess.run(
        [sys.executable, str(script)],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    if result.returncode == 77:
        pytest.skip("no visible MUSA device")
    assert result.returncode == 0, result.stdout + result.stderr
    assert '"status": "passed"' in result.stdout


def test_outer_product_cpu_and_errors_remain_original():
    import torch
    from torch.overrides import _get_current_function_mode_stack

    def original(self, x, position_ids, layer_type):
        return x @ position_ids

    a, b = torch.randn(2, 3, 1), torch.randn(2, 1, 4)
    wrapped = patch.replace_diffusion_rope_outer_product(original)
    torch.testing.assert_close(
        wrapped(None, a, b, "full_attention"),
        original(None, a, b, "full_attention"),
        rtol=0,
        atol=0,
    )
    state = _get_current_function_mode_stack()
    error = RuntimeError("upstream failure")

    def broken(self, x, position_ids, layer_type):
        raise error

    with pytest.raises(RuntimeError) as caught:
        patch.replace_diffusion_rope_outer_product(broken)(None, a, b, "full_attention")
    assert caught.value is error
    assert _get_current_function_mode_stack() == state
