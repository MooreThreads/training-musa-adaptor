"""Qwen3.5 Transformers GDN bindings for the MUSA TileLang dispatcher.

The Megatron and mcore-bridge Qwen3.5 paths have separate bindings. The
Transformers path imports the same FLA reference function into each model
module, so it needs its own AttrPatch targets. The shared dispatcher keeps
unsupported calls on the captured reference implementation.
"""

from __future__ import annotations

from typing import Any

from ..._engine import AttrPatch
from ...ops.gated_delta_rule import make_tilelang_dispatcher

__all__ = ["PATCHES"]


def _replace(original: Any) -> Any:
    return make_tilelang_dispatcher(original)


PATCHES = tuple(
    AttrPatch(
        id=f"transformers.{model}.gated-delta-rule.tilelang",
        target=f"transformers.models.{model}.modeling_{model}:torch_chunk_gated_delta_rule",
        replace=_replace,
        rationale=(
            "Qwen3.5's Transformers implementation binds the chunked gated "
            "delta rule in each model module. On MUSA the FLA fallback is the "
            "correctness path but has no native MUSA kernel; route the same "
            "audited bf16 shape envelope through torch-kernels TileLang when "
            "that optional backend is installed."
        ),
        strategy=(
            "Wrap only the module-local chunk binding. Accept the Transformers "
            "chunk_size keyword as an API-only specialization hint, then use "
            "the shared dispatcher for MUSA bf16 calls; CPU, unsupported "
            "shapes, unknown FLA keywords and missing torch-kernels delegate "
            "to the captured function."
        ),
        version_gates=("transformers >=5.19,<5.20", "torch_musa >=2.7.1,<2.7.2"),
        upstream=(
            f"transformers/models/{model}/modeling_{model}.py:"
            "torch_chunk_gated_delta_rule and Qwen3_5GatedDeltaNet.forward, "
            "Transformers 5.19.0"
        ),
        remove_when=(
            "Remove when the Transformers Qwen3.5 path selects a validated "
            "MUSA GDN kernel itself; compare dense and packed forward/backward "
            "with this patch disabled."
        ),
    )
    for model in ("qwen3_5", "qwen3_5_moe")
)
