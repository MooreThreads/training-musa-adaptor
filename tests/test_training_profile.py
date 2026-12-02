"""Argument and startup compatibility policies (no GPU required)."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from training_musa_adaptor.patches.megatron import training as _training


@pytest.fixture(autouse=True)
def _musa_factory_environment(monkeypatch):
    # CPU contract tests exercise the replacement independently of host hardware.
    monkeypatch.setattr(_training, "musa_available", lambda: True)


@pytest.fixture()
def overlap_policy():
    return _training._ignore_overlap_flags_validate_args


def test_overlap_validator_exception_propagates(overlap_policy):
    defaults = {}

    def original(args, defaults=defaults):
        raise ValueError("upstream validation failed")

    with pytest.raises(ValueError, match="upstream validation failed"):
        overlap_policy(original)(SimpleNamespace())


@pytest.mark.parametrize(
    "ckpt_format", ["torch_dist", "torch", "torch_dcp", "fsdp_dtensor"]
)
def test_live_argument_patch_chain_never_rewrites_checkpoint_format(
    overlap_policy, ckpt_format
):
    args = SimpleNamespace(ckpt_format=ckpt_format, async_save=True, profile=True)
    defaults = {}
    wrapped = lambda args, defaults=defaults: args
    for patch in _training.PATCHES:
        if patch.target == "megatron.training.arguments:validate_args":
            replacement = patch.replace(wrapped)
            if replacement is not None:
                wrapped = replacement
    assert wrapped(args) is args
    assert args.ckpt_format == ckpt_format
    assert args.async_save is True
    assert args.use_pytorch_profiler is True
    assert not any(
        p.id == "megatron.training.ckpt-format.no-torch-dist" for p in _training.PATCHES
    )


def test_legacy_loader_noop_does_not_call_original():
    original = Mock()
    args = SimpleNamespace(rank=0)
    wrapped = _training._noop_fused_kernels_load(original)
    assert wrapped(args) is None
    assert wrapped.__wrapped__ is original
    original.assert_not_called()


def test_jit_warmup_policy_default_noops(monkeypatch):
    original = Mock()
    assert _training._noop_set_jit_fusion_options(original)() is None
    original.assert_not_called()


def test_jit_warmup_policy_core19_accepts_tp_size(monkeypatch):
    """core_v0.19.0's training.py calls set_jit_fusion_options(tp_size=...)."""
    monkeypatch.setattr(_training, "musa_available", lambda: True)
    original = Mock()
    wrapped = _training._noop_set_jit_fusion_options_core19(original)
    assert wrapped(tp_size=2) is None
    assert wrapped() is None
    assert wrapped.__wrapped__ is original
    original.assert_not_called()


def test_jit_warmup_gates_split_at_core_0_19():
    from packaging.specifiers import SpecifierSet
    from packaging.version import Version

    for target in ("training", "initialize"):
        base = f"megatron.training.{'initialize.' if target == 'initialize' else ''}set-jit-fusion-options.noop"
        gates = {
            p.id: p.version_gates
            for p in _training.PATCHES
            if p.id in (base, base + ".core19")
        }
        assert len(gates) == 2, gates
        for version, owner in (
            ("0.16.1", base),
            ("0.17.0", base),
            ("0.18.0", base),
            ("0.19.1", base + ".core19"),
            ("0.20.1", base + ".core19"),
        ):
            hits = [
                pid
                for pid, specs in gates.items()
                if all(
                    SpecifierSet(spec.split(" ", 1)[1], prereleases=True).contains(
                        Version(version)
                    )
                    for spec in specs
                )
            ]
            assert hits == [owner], (version, hits)


def test_legacy_loader_requires_the_upstream_args_parameter():
    def original(args):
        raise AssertionError("legacy loader must remain disabled")

    wrapped = _training._noop_fused_kernels_load(original)
    with pytest.raises(TypeError):
        wrapped()
    assert wrapped(args=None) is None
