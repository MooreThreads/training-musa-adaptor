"""Single-node BF16 MoE recipe admission checks for examples/automodel/run_moe.sh."""

from __future__ import annotations

from typing import Any

from training_musa_adaptor.backends.automodel_moe import (
    MoESelection,
    check_mp_policy,
    check_quantization,
    format_dtype,
    get_field,
    require_choice,
    resolve_backend_selection,
)

__all__ = ["validate_moe_recipe"]


def validate_moe_recipe(
    recipe: Any, *, world_size: int, local_world_size: int
) -> MoESelection:
    """Validate resolved single-node example recipe values, without mutation."""
    model = get_field(recipe, "model")
    backend = get_field(model, "backend")
    selection = resolve_backend_selection(backend)
    distributed = get_field(recipe, "distributed")
    if not (
        type(world_size) is int and world_size >= 1 and local_world_size == world_size
    ):
        raise ValueError(
            f"local_world_size={local_world_size} must equal world_size={world_size} on one node"
        )
    require_choice(
        "distributed.strategy", get_field(distributed, "strategy", "fsdp2"), ("fsdp2",)
    )
    for key in ("tp_size", "pp_size", "cp_size"):
        value = get_field(distributed, key)
        require_choice(f"distributed.{key}", 1 if value is None else value, (1,))
    ep = get_field(distributed, "ep_size")
    ep = 1 if ep is None else ep
    if (
        type(ep) is not int
        or ep < 1
        or world_size % ep
        or (selection.effective_dispatcher == "deepep" and ep <= 1)
    ):
        raise ValueError(
            f"distributed.ep_size={ep!r} must divide world_size={world_size}; deepep requires ep_size > 1"
        )
    ac = get_field(distributed, "activation_checkpointing")
    if isinstance(ac, str):
        ac = ac.lower()
    require_choice(
        "distributed.activation_checkpointing",
        ac,
        (
            None,
            False,
            True,
            "false",
            "off",
            "none",
            "disabled",
            "no",
            "true",
            "on",
            "full",
            "selective",
            "enabled",
            "yes",
        ),
    )
    scope = get_field(distributed, "activation_checkpointing_scope", "all")
    if isinstance(scope, str):
        scope = scope.strip().lower()
    require_choice(
        "distributed.activation_checkpointing_scope",
        scope,
        (None, "all", ["all"], ("all",)),
    )
    for section in (
        distributed,
        get_field(distributed, "moe"),
        model,
        get_field(model, "config"),
        backend,
    ):
        if get_field(section, "checkpoint_moe_only", False):
            raise ValueError(
                "checkpoint_moe_only must be false; use full block AC or disable AC"
            )
    # Absent/None uses NeMo's BF16/FP32 strategy default. An explicit policy
    # uses torch MixedPrecisionPolicy defaults (None means inherit the input).
    check_mp_policy("distributed.mp_policy", get_field(distributed, "mp_policy"))
    check_mp_policy(
        "distributed.moe.mp_policy",
        get_field(get_field(distributed, "moe"), "mp_policy"),
    )
    require_choice(
        "distributed.autocast_dtype",
        format_dtype(get_field(distributed, "autocast_dtype")),
        ("None", "bfloat16", "bf16"),
    )
    check_quantization(recipe, model, backend)
    return selection
