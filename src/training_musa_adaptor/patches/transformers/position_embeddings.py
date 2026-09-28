"""Generate configuration-only sinusoidal constants with upstream CPU fp64.

The shared module-level contract first exists in Transformers 5.9 (5.8.1
still has model-specific methods). Every stable release through 5.17 was
checked, including the 5.16 MPS compute_dtype change. 5.18 is an unverified
upper bound. Vendor support is pinned to the measured torch_musa 2.7.1 build;
this does not claim general float64 arithmetic support on MUSA.
See docs/TRANSFORMERS_ADAPTATION_ROUND_2026-09-28.md for source evidence.
"""

from __future__ import annotations

import functools
import inspect
from typing import Any

from ..._engine import AttrPatch


def replace_position_embedding(original: Any) -> Any:
    import torch

    signature = inspect.signature(original)

    @functools.wraps(original)
    def build(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        device = bound.arguments.get("device")
        # An empty allocation follows the actual default-device context, unlike
        # the vendor TE override of get_default_device(). It consumes no RNG
        # and transfers no data; cached model callers pay it only on a miss.
        target = torch.empty(0).device if device is None else torch.device(device)
        if target.type != "musa":
            return original(*args, **kwargs)
        bound.apply_defaults()
        if (
            any(
                type(bound.arguments[name]) is not int
                for name in ("height", "width", "embed_dim")
            )
            or type(bound.arguments["temperature"]) not in (int, float)
            or type(bound.arguments["cls_token"]) is not bool
        ):
            # Tensor/symbolic configuration may carry graph or gradient state.
            return original(*args, **kwargs)
        musa = getattr(torch, "musa", None)
        if musa is not None and musa.is_current_stream_capturing():
            raise RuntimeError(
                "CPU fp64 position constants must be prepared before MUSA graph capture"
            )
        bound.arguments["device"] = torch.device("cpu")
        with torch.device("cpu"):
            result = original(*bound.args, **bound.kwargs)
        return result.to(device=target)

    return build


PATCHES = tuple(
    AttrPatch(
        id=f"transformers.{model}.position-embedding.cpu-fp64",
        target=f"transformers.models.{model}.modeling_{model}:build_2d_sinusoidal_position_embedding",
        replace=replace_position_embedding,
        version_gates=("transformers >=5.9,<5.18", "torch_musa ==2.7.1"),
        rationale="MUSA 2.7.1 rejects float64 arithmetic in configuration-only sinusoidal position constants.",
        strategy="For plain scalar configuration and a MUSA destination, call the original algorithm on CPU with its fp64 intermediates and final dtype, then transfer the result. Reuse upstream bounded caches; other devices and tensor configuration delegate unchanged. Capture must preload constants.",
        upstream=f"huggingface/transformers models/{model}/modeling_{model}.py; uniform contract introduced by c9de1097ee, audited v5.8.1 through v5.17.0",
        remove_when="Remove after the same rectangular-grid, CLS, dtype and device cases pass on MUSA with this patch disabled.",
    )
    for model in (
        "deimv2",
        "d_fine",
        "pp_doclayout_v2",
        "pp_doclayout_v3",
        "rt_detr",
        "rt_detr_v2",
        "vit_mae",
    )
)


def replace_relation_initialization(original: Any) -> Any:
    """Keep the existing MUSA destination when HF regenerates a RoPE buffer."""
    position_type = inspect.unwrap(original).__globals__[
        "PPDocLayoutV2PositionRelationEmbedding"
    ]

    @functools.wraps(original)
    def initialize(self, module, *args, **kwargs):
        target = module.inv_freq.device if isinstance(module, position_type) else None
        result = original(self, module, *args, **kwargs)
        if (
            target is not None
            and target.type == "musa"
            and module.inv_freq.device != target
        ):
            module.register_buffer(
                "inv_freq", module.inv_freq.to(device=target), persistent=False
            )
        return result

    return initialize


PATCHES += (
    AttrPatch(
        id="transformers.pp_doclayout_v2.relation-buffer.device",
        target="transformers.models.pp_doclayout_v2.modeling_pp_doclayout_v2:PPDocLayoutV2PreTrainedModel._init_weights",
        replace=replace_relation_initialization,
        version_gates=("transformers ==5.16.1", "torch_musa ==2.7.1"),
        rationale="Meta-to-MUSA initialization regenerates the registered inv_freq buffer on CPU, causing the next position-relation multiplication to mix devices.",
        strategy="Capture this relation module's existing buffer device, call upstream initialization unchanged, and move only the regenerated constant back to the original MUSA destination. Keep its dtype and nonpersistent buffer registration.",
        upstream="transformers/models/pp_doclayout_v2/modeling_pp_doclayout_v2.py:PPDocLayoutV2PreTrainedModel._init_weights; original failing all_tensors_are_parameter_or_buffer node; round source audit",
        remove_when="Remove when upstream regenerates inv_freq on the existing destination; verify meta-to-empty initialization and model forward without this patch.",
    ),
)
