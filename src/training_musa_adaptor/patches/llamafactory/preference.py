"""LLaMA-Factory 0.9.5 preference/RL entry points for the supported TRL boards.

This module owns only declarative LF routing. The version-specific training
implementations stay in integrations.llamafactory and are imported lazily by wrappers.
The replacement functions keep LF's public workflow signatures.
"""

from __future__ import annotations

import sys
from functools import wraps
from typing import Any

from ..._engine import AttrPatch, HookPatch, compat
from ...backends import musa_available

_LF = "llamafactory>=0.9.5,<0.9.6"
_TRL_024 = "trl>=0.24,<0.25"
_TRL_029 = "trl>=0.29.1,<0.30"
_TRANSFORMERS_024 = "transformers>=5.6,<5.17"
_TRANSFORMERS_029 = "transformers>=5.16.1,<5.20"
_TORCH_MUSA = "torch-musa>=2.13,<2.14"
_NATIVE_029_NAMES = ("AutoModelForCausalLMWithValueHead", "PPOConfig", "PPOTrainer")
_NATIVE_029_EXPORTS: dict[str, Any] = {}


def _supports_native(*, allow_024: bool = False) -> bool:
    from ...integrations.llamafactory.trl_api import public_version, reviewed_pair

    version = compat.distribution_version
    trl = version("trl")
    return (
        bool(version("llamafactory") and version("torch-musa"))
        and (allow_024 or public_version(trl) == "0.29.1")
        and reviewed_pair(version("transformers"), trl)
    )


def expose_native_ppo_exports() -> bool:
    """Publish only missing 0.29 exports; rollback all owned writes on failure."""
    if not _supports_native() or not musa_available():
        return False
    import trl
    from trl.experimental import ppo

    additions = {
        name: getattr(ppo, name) for name in _NATIVE_029_NAMES if not hasattr(trl, name)
    }
    applied: list[str] = []
    try:
        for name, value in additions.items():
            setattr(trl, name, value)
            _NATIVE_029_EXPORTS[name] = value
            applied.append(name)
    except BaseException:
        for name in applied:
            if vars(trl).get(name) is _NATIVE_029_EXPORTS.get(name):
                delattr(trl, name)
            _NATIVE_029_EXPORTS.pop(name, None)
        raise
    return True


def remove_native_ppo_exports() -> None:
    """Undo only aliases still owned by this hook."""
    if not _NATIVE_029_EXPORTS:
        return
    trl = sys.modules.get("trl")
    for name, value in tuple(_NATIVE_029_EXPORTS.items()):
        if trl is not None and vars(trl).get(name) is value:
            delattr(trl, name)
        _NATIVE_029_EXPORTS.pop(name, None)


def replace_dpo_029(original: Any) -> Any:
    if not _supports_native():
        return None
    return _replace_dpo_029(original)


def replace_ppo_native(original: Any) -> Any:
    if not _supports_native(allow_024=True):
        return None
    return _replace_ppo_native(original)


def _replace_dpo_029(original: Any) -> Any:
    """Use the native TRL 0.29 DPO adapter, preserving LF's workflow signature."""

    @wraps(original)
    def run_dpo(
        model_args: Any,
        data_args: Any,
        training_args: Any,
        finetuning_args: Any,
        callbacks: list[Any] | None = None,
    ) -> None:
        if (
            getattr(training_args, "use_cpu", False)
            or getattr(training_args, "no_cuda", False)
            or not musa_available()
        ):
            return original(
                model_args, data_args, training_args, finetuning_args, callbacks
            )

        from ...integrations.llamafactory.dpo import run_dpo as native_run_dpo

        return native_run_dpo(
            model_args, data_args, training_args, finetuning_args, callbacks
        )

    return run_dpo


def _replace_ppo_native(original: Any) -> Any:
    """Use the version-selected native PPO adapter, preserving LF's signature."""

    @wraps(original)
    def run_ppo(
        model_args: Any,
        data_args: Any,
        training_args: Any,
        finetuning_args: Any,
        generating_args: Any,
        callbacks: list[Any] | None = None,
    ) -> None:
        if (
            getattr(training_args, "use_cpu", False)
            or getattr(training_args, "no_cuda", False)
            or not musa_available()
        ):
            return original(
                model_args,
                data_args,
                training_args,
                finetuning_args,
                generating_args,
                callbacks,
            )

        from ...integrations.llamafactory.ppo import run_ppo as native_run_ppo

        return native_run_ppo(
            model_args,
            data_args,
            training_args,
            finetuning_args,
            generating_args,
            callbacks,
        )

    return run_ppo


def replace_test_utils_lookup(original: Any) -> Any:
    """test_utils can import torch itself, too late for its own before-hook."""
    if not _supports_native():
        return None

    @wraps(original)
    def __getattr__(self, name: str) -> Any:
        if name == "AutoModelForCausalLMWithValueHead" and self is sys.modules.get(
            "trl"
        ):
            helper = sys.modules.get("llamafactory.train.test_utils")
            if (
                getattr(getattr(helper, "__spec__", None), "_initializing", False)
                and name not in vars(self).get("_class_to_module", {})
                and name not in vars(self).get("_objects", {})
                and musa_available()
            ):
                from trl.experimental.ppo import AutoModelForCausalLMWithValueHead

                return AutoModelForCausalLMWithValueHead
        return original(self, name)

    return __getattr__


PATCHES = (
    HookPatch(
        id="llamafactory.trl029.native-imports",
        trigger="llamafactory.model.loader",
        run=expose_native_ppo_exports,
        undo=remove_native_ppo_exports,
        version_gates=(_LF, _TRL_029, _TRANSFORMERS_029, _TORCH_MUSA),
        rationale="LF v0 eagerly imports three names that TRL 0.29 moved to experimental.ppo.",
        strategy="Expose missing upstream objects only on the actual MUSA board, rollback partial writes and preserve third-party owners on uninstall.",
        upstream="LF 7af9095 model/loader.py and train/ppo/trainer.py; TRL v0.29.1 experimental/ppo/__init__.py.",
        remove_when="Disable and rerun LF import, SFT and PPO with a release that no longer imports these top-level names.",
    ),
    AttrPatch(
        id="llamafactory.trl029.native-dpo",
        target="llamafactory.train.dpo.workflow:run_dpo",
        replace=replace_dpo_029,
        rebind_prefixes=("llamafactory.train",),
        version_gates=(_LF, _TRL_029, _TRANSFORMERS_029, _TORCH_MUSA),
        rationale=(
            "LF 0.9.5's custom DPO trainer calls the pre-0.29 loss contract; TRL 0.29.1 "
            "owns the native DPO loss and requires LF's pre-tokenized completion mask."
        ),
        strategy=(
            "Route only TRL 0.29.1 to the lazy native adapter. TRL 0.24.0 keeps LF's "
            "original DPO workflow; no source or global Trainer mutation is performed."
        ),
        upstream=(
            "LLaMA-Factory v0.9.5 train/dpo/workflow.py and train/dpo/trainer.py; "
            "TRL 0.29.1 trl/trainer/dpo_trainer.py."
        ),
        remove_when="Remove when LF natively supports the TRL 0.29.1 DPO data/loss contract.",
    ),
    AttrPatch(
        id="llamafactory.trl024.native-ppo",
        target="llamafactory.train.ppo.workflow:run_ppo",
        replace=replace_ppo_native,
        rebind_prefixes=("llamafactory.train",),
        version_gates=(_LF, _TRL_024, _TRANSFORMERS_024, _TORCH_MUSA),
        rationale=(
            "LF's PPO subclass targets the removed legacy step API; TRL 0.24.0 already "
            "provides the native on-policy train loop used by the adapter."
        ),
        strategy=(
            "Route only PPO to the version-selected native adapter. Leave LF DPO, model "
            "loading, and all non-PPO stages untouched."
        ),
        upstream="LLaMA-Factory v0.9.5 train/ppo/trainer.py; TRL 0.24.0 trl/trainer/ppo_trainer.py.",
        remove_when="Remove when LF consumes TRL 0.24.0's native PPO contract directly.",
    ),
    AttrPatch(
        id="llamafactory.trl029.native-ppo",
        target="llamafactory.train.ppo.workflow:run_ppo",
        replace=replace_ppo_native,
        rebind_prefixes=("llamafactory.train",),
        version_gates=(_LF, _TRL_029, _TRANSFORMERS_029, _TORCH_MUSA),
        rationale=(
            "TRL 0.29.1 moved PPO into trl.experimental.ppo and changed the value/reward "
            "model contract; LF still imports its legacy trainer."
        ),
        strategy=(
            "Route only PPO to the lazy adapter, which selects official TRL 0.24.0 or "
            "0.29.1 APIs from installed metadata and keeps policy/critic/reward separate."
        ),
        upstream=(
            "LLaMA-Factory v0.9.5 train/ppo/workflow.py; "
            "TRL 0.29.1 trl/experimental/ppo/ppo_trainer.py."
        ),
        remove_when="Remove when LF uses the native TRL 0.29.1 policy/value/reward contract.",
    ),
    AttrPatch(
        id="llamafactory.trl029.test-utils-value-head",
        target="trl._lazy_module:_LazyModule.__getattr__",
        replace=replace_test_utils_lookup,
        version_gates=(_LF, _TRL_029, _TRANSFORMERS_029, _TORCH_MUSA),
        rationale="LF test_utils imports the removed value head before model.loader and may itself trigger torch activation.",
        strategy="Resolve only the missing top-level TRL name while LF test_utils is importing, without caching an alias or changing unrelated lazy lookups.",
        upstream="LF 7af9095 train/test_utils.py:17-24; TRL 617406a4e695 _lazy_module.py:55.",
        remove_when="Remove when test_utils uses the native import or TRL restores the export.",
    ),
)
