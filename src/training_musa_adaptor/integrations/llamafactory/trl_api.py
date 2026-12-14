"""Reviewed Transformers and TRL combinations for LF 0.9.5."""

from __future__ import annotations

from importlib.metadata import version
from typing import Any, NamedTuple

# The LF dependency bridge must not admit an unreviewed trainer combination.
# Public releases include vendor +local builds, not rc/dev/post variants.
TRL_029_TRANSFORMERS = frozenset({"5.16.1", "5.17.0", "5.18.0", "5.19.0"})
TRL_024_TRANSFORMERS = frozenset({"5.6.0", "5.16.1"})


def public_version(raw: str | None) -> str | None:
    """Match reviewed public releases, retaining pre/dev/post but not local tags."""
    from packaging.version import Version

    return Version(raw).public if raw is not None else None


def reviewed_pair(tf: str | None, trl: str | None) -> bool:
    """Use the same audited pairs for LF trainer bridges and verification tools."""
    release = public_version(trl)
    hf = public_version(tf)
    return (release == "0.29.1" and hf in TRL_029_TRANSFORMERS) or (
        release == "0.24.0" and hf in TRL_024_TRANSFORMERS
    )


def check_training_stack() -> None:
    tf, trl, lf = (version(n) for n in ("transformers", "trl", "llamafactory"))
    if public_version(lf) != "0.9.5" or not reviewed_pair(tf, trl):
        raise ValueError(
            f"Unsupported LF {lf} / Transformers {tf} / TRL {trl} combination; "
            "see the LF validation matrix"
        )


def check_vocab_capacity(model_args: Any, tokenizer: Any, *, stage: str) -> None:
    """Use the checkpoint capacity, not an already resized policy's shape."""
    from llamafactory.model import load_config

    required = len(tokenizer)
    size = getattr(load_config(model_args), "vocab_size", None)
    if type(size) is not int or size <= 0 or required > size:
        raise ValueError(
            f"native {stage} cannot verify a shared vocabulary: tokenizer length={required}, "
            f"base vocab_size={size!r}. Expand and save the base and matching tokenizer "
            "before training; do not initialize new embedding rows separately."
        )


def check_implicit_adapter(policy: Any) -> None:
    """A fresh backbone must match PEFT's disable_adapter() reference."""
    active = getattr(policy, "active_adapter", None)
    configs = getattr(policy, "peft_config", None)
    config = (
        configs.get(active)
        if isinstance(active, str) and isinstance(configs, dict)
        else None
    )
    if getattr(config, "bias", None) != "none":
        raise NotImplementedError(
            "existing LoRA with non-neutral or unknown bias requires an explicit ref_model"
        )
    # PEFT keeps the replicated layer layout even with adapters disabled.
    # Repeating a layer can change the forward without changing the depth.
    if getattr(config, "layer_replication", None):
        raise NotImplementedError(
            "existing LoRA with layer_replication requires an explicit ref_model"
        )
    # PEFT can subtract the initial low-rank component from the base (PiSSA,
    # OLoRA, etc.). Disabling such an adapter exposes the residual, not a
    # fresh checkpoint. Converted adapters carry the ordinary boolean flag.
    init = getattr(config, "init_lora_weights", None)
    if type(init) is not bool and not (
        isinstance(init, str) and init.lower() == "gaussian"
    ):
        raise NotImplementedError(
            f"existing LoRA with init_lora_weights={init!r} requires an explicit ref_model or conversion to ordinary LoRA"
        )


class NativePPO(NamedTuple):
    version: str
    config: type[Any]
    trainer: type[Any]
    value_head: type[Any]
    get_reward: Any


def native_ppo_api() -> NativePPO:
    installed = version("trl")
    release = public_version(installed)
    if release == "0.24.0":
        from trl.models.modeling_value_head import AutoModelForCausalLMWithValueHead
        from trl.trainer.ppo_config import PPOConfig
        from trl.trainer.ppo_trainer import PPOTrainer
        from trl.trainer.utils import get_reward
    elif release == "0.29.1":
        from trl.experimental.ppo import (
            AutoModelForCausalLMWithValueHead,
            PPOConfig,
            PPOTrainer,
        )
        from trl.experimental.utils import get_reward
    else:
        raise ValueError(
            f"Unsupported TRL {installed}: LF native PPO supports exactly 0.24.0 and 0.29.1"
        )
    return NativePPO(
        installed, PPOConfig, PPOTrainer, AutoModelForCausalLMWithValueHead, get_reward
    )
