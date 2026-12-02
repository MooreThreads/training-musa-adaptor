"""Native expert registry selection, ownership and reversible binding."""

from dataclasses import replace
from unittest.mock import Mock

import pytest

from training_musa_adaptor.patches.transformers import fp8_block as patch


@pytest.fixture
def registry(stub_module):
    module = stub_module("transformers.integrations.finegrained_fp8")
    exec(
        """
_FINEGRAINED_FP8 = None
marker = object()
def load_finegrained_fp8_kernel():
    raise AssertionError("loader must not be probed")
def fp8_batched_mm_experts_forward(self, hidden_states, top_k_index, top_k_weights):
    return marker
def fp8_grouped_mm_experts_forward(self, hidden_states, top_k_index, top_k_weights):
    return marker
class FP8Experts:
    activation_scheme = "static"
    has_gate = True
    num_experts = 1
    def _apply_gate(self, x):
        return x
class Base:
    def __getitem__(self, key):
        if key in self._local_mapping:
            return self._local_mapping[key]
        return self._global_mapping[key]
class FP8ExpertsInterface(Base):
    _global_mapping = {"batched_mm": fp8_batched_mm_experts_forward,
                       "grouped_mm": fp8_grouped_mm_experts_forward}
    def __init__(self):
        self._local_mapping = {}
""",
        module.__dict__,
    )
    return module


def test_native_selection_and_local_global_overrides(registry):
    cls = registry.FP8ExpertsInterface
    original = cls.__getitem__
    lookup = patch.replace_expert_lookup(original)
    table = cls()
    native = registry.fp8_batched_mm_experts_forward
    replacement = lookup(table, "batched_mm")
    assert replacement is lookup(table, "batched_mm")
    assert replacement.__wrapped__ is native
    assert replacement(registry.FP8Experts(), None, None, None) is registry.marker
    assert cls._global_mapping["batched_mm"] is native
    custom = Mock()
    for override in (custom, native):
        table._local_mapping["batched_mm"] = override
        assert lookup(table, "batched_mm") is override
    table._local_mapping.clear()
    cls._global_mapping["batched_mm"] = custom
    assert lookup(table, "batched_mm") is custom
    with pytest.raises(KeyError):
        lookup(table, "unknown")


def test_inherited_binding_undo_preserves_later_registration(
    registry, engine, stub_module, monkeypatch
):
    from training_musa_adaptor._engine import compat

    versions = {
        "transformers": "5.16.1",
        "torch": "2.7.1",
        "torch-musa": "2.7.1",
        "kernels": "0.16.2",
    }
    monkeypatch.setattr(compat, "distribution_version", lambda name: versions[name])
    cls = registry.FP8ExpertsInterface
    stub_module("expert_lookup_target", Interface=cls)
    original = cls.__getitem__
    engine.register(
        [
            replace(
                patch.PATCHES[-1], target="expert_lookup_target:Interface.__getitem__"
            )
        ]
    )
    engine.install()
    assert engine.report()["patches"][0]["status"] == "applied"
    custom = Mock()
    cls._global_mapping["grouped_mm"] = custom
    assert cls()["grouped_mm"] is custom
    engine.uninstall()
    assert "__getitem__" not in cls.__dict__
    assert cls.__getitem__ is original
    assert cls()["grouped_mm"] is custom


@pytest.mark.parametrize(
    "package,version,applied",
    [
        ("transformers", "5.15.1", False),
        ("transformers", "5.20.0", False),
        ("kernels", "0.15.9", False),
        ("kernels", "0.20.0", False),
        # In-window kernels lines apply; the gate is ">=0.16,<0.20".
        ("kernels", "0.17.0", True),
        ("kernels", "0.19.1", True),
    ],
)
def test_gate_boundaries(engine, stub_module, monkeypatch, package, version, applied):
    from training_musa_adaptor._engine import compat

    versions = {
        "transformers": "5.16.1",
        "torch": "2.7.1",
        "torch-musa": "2.7.1",
        "kernels": "0.16.2",
    }
    versions[package] = version
    monkeypatch.setattr(compat, "distribution_version", lambda name: versions[name])
    target = stub_module("expert_gate_target", selected=object())
    before = target.selected
    replacement = object()
    factory = Mock(return_value=replacement)
    engine.register(
        [
            replace(
                patch.PATCHES[-1], target="expert_gate_target:selected", replace=factory
            )
        ]
    )
    engine.install()
    record = engine.report()["patches"][0]
    if applied:
        assert record["status"] == "applied"
        assert target.selected is replacement
        factory.assert_called_once_with(before)
    else:
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        assert target.selected is before
        factory.assert_not_called()


@pytest.mark.skip(
    reason="FP8 hardware validation is temporarily unsupported; see docs/testing.md#fp8-硬件测试"
)
@pytest.mark.musa
@pytest.mark.parametrize("activation", ["relu", "silu"])
def test_real_expert_contracts(activation, tmp_path):
    import importlib.util
    import subprocess
    import sys
    from pathlib import Path

    from tests.conftest import integration_env, write_patch_config

    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    only = ["transformers.fp8.experts-block-musa"]
    if activation == "silu":
        only += [
            "torch.ops.silu.bf16-fp32-intermediates",
            "torch.ops.silu.fp16-fp32-intermediates",
        ]
    result = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("fp8_expert_block_smoke.py")),
            "--activation",
            activation,
        ],
        env=integration_env(
            {"TRAINING_MUSA_ADAPTOR_CONFIG": write_patch_config(tmp_path, only=only)}
        ),
        capture_output=True,
        text=True,
        timeout=240,
    )
    if result.returncode == 77:
        pytest.skip("no MUSA device")
    assert result.returncode == 0, result.stdout + result.stderr
    assert '"graph_exact": true' in result.stdout


@pytest.mark.parametrize(
    "attribute", ["load_finegrained_fp8_kernel", "fp8_batched_mm_experts_forward"]
)
def test_preexisting_provider_override_refuses_factory(registry, attribute):
    setattr(registry, attribute, Mock())
    assert patch.replace_expert_lookup(registry.FP8ExpertsInterface.__getitem__) is None
