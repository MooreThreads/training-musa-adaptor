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


def test_jit_warmup_policy_core19_accepts_tp_size(monkeypatch):
    """core_v0.19.0+'s training.py calls set_jit_fusion_options(tp_size=...)."""
    monkeypatch.setattr(_training, "musa_available", lambda: True)
    original = Mock()
    wrapped = _training._noop_set_jit_fusion_options_core19(original)
    assert wrapped(tp_size=2) is None
    assert wrapped() is None
    assert wrapped.__wrapped__ is original
    original.assert_not_called()


def test_jit_warmup_gates_cover_core_0_19_and_0_20():
    from packaging.specifiers import SpecifierSet
    from packaging.version import Version

    for target in ("training", "initialize"):
        patch_id = f"megatron.training.{'initialize.' if target == 'initialize' else ''}set-jit-fusion-options.noop.core19"
        spec = next(p for p in _training.PATCHES if p.id == patch_id)
        for version, expected in (
            ("0.18.0", False),
            ("0.19.1", True),
            ("0.20.1", True),
            ("0.21.0", False),
        ):
            matched = all(
                SpecifierSet(clause.split(" ", 1)[1], prereleases=True).contains(
                    Version(version)
                )
                for clause in spec.version_gates
            )
            assert matched is expected, (patch_id, version, matched)
