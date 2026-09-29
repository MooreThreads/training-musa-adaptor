"""Repair stale tied output biases during ZeRO vocabulary resize.

Some HF heads keep a decoder bias tied through a separate parent parameter.
After an earlier ZeRO resize, the decoder weight can expose the new logical
row count while the shared bias still has the previous count. HF's normal
copy helper then slices the new bias to the old weight row count and raises.
"""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch, HookPatch


def _is_musa_zero_model(self, old_lm_head, new_lm_head, num_tokens_to_copy):
    import torch

    musa = getattr(torch, "musa", None)
    if musa is None or not musa.is_available():
        return False
    if not all(
        hasattr(head, "weight") and hasattr(head, "bias")
        for head in (old_lm_head, new_lm_head)
    ):
        return False
    old_bias, new_bias = old_lm_head.bias, new_lm_head.bias
    if old_bias is None or new_bias is None:
        return False
    return old_bias.data.shape[0] != num_tokens_to_copy


def replace_copy_lm_head(original: Any) -> Any:
    @functools.wraps(original)
    def copy(
        self,
        new_lm_head,
        old_lm_head,
        num_tokens_to_copy,
        transposed,
        has_new_lm_head_bias,
    ):
        if not _is_musa_zero_model(self, old_lm_head, new_lm_head, num_tokens_to_copy):
            return original(
                self,
                new_lm_head,
                old_lm_head,
                num_tokens_to_copy,
                transposed,
                has_new_lm_head_bias,
            )
        # The decoder weight is the authoritative resized output shape. The
        # shorter bias is a separately tied parent parameter from the previous
        # resize; its existing rows are valid, while the new rows already hold
        # the newly-created head initialization and are reconciled by
        # tie_weights/_adjust_bias after this helper returns.
        old_rows = old_lm_head.bias.data.shape[0]
        new_rows = new_lm_head.bias.data.shape[0]
        if new_rows < old_rows:
            if new_rows != num_tokens_to_copy:
                raise RuntimeError(
                    "MUSA ZeRO resize shrink bias metadata is inconsistent"
                )
            copy_rows = new_rows
        elif old_rows < num_tokens_to_copy:
            if new_rows < num_tokens_to_copy:
                raise RuntimeError(
                    "MUSA ZeRO resize expansion bias metadata is inconsistent"
                )
            copy_rows = old_rows
        else:
            copy_rows = num_tokens_to_copy
        if copy_rows <= 0:
            raise RuntimeError("MUSA ZeRO resize found an empty tied-bias shape")
        if not transposed:
            new_lm_head.weight.data[:num_tokens_to_copy, :] = old_lm_head.weight.data[
                :num_tokens_to_copy, :
            ]
        else:
            new_lm_head.weight.data[:, :num_tokens_to_copy] = old_lm_head.weight.data[
                :, :num_tokens_to_copy
            ]
        new_lm_head.bias.data[:copy_rows] = old_lm_head.bias.data[:copy_rows]

    return copy


PATCHES: tuple[AttrPatch | HookPatch, ...] = (
    AttrPatch(
        id="transformers.zero3.resize.tied-bias-shape",
        target="transformers.modeling_utils:PreTrainedModel._copy_lm_head_original_to_resized",
        replace=replace_copy_lm_head,
        version_gates=(
            "transformers ==5.16.1",
            "torch_musa ==2.7.1",
            "deepspeed ==0.19.7",
        ),
        rationale="Repeated ZeRO vocabulary resize can leave a decoder weight at the new logical row count while a separately tied parent bias still has the previous count; HF's exact row copy then slices beyond the bias.",
        strategy="Only for plain MUSA ZeRO Linear heads with this audited mismatch, copy every source row on expansion and requested destination rows on shrink; leave newly-created rows to HF's subsequent tie/adjust-bias lifecycle. Copy weights with the original exact count; reject unsupported shape orderings and delegate all normal paths.",
        upstream="PreTrainedModel resize_token_embeddings/_get_resized_lm_head/_copy_lm_head_original_to_resized/_adjust_bias identical v5.15.1-v5.17.0; Longformer/Albert tied mappings and DS 0.19.7 gathered call path recorded in 2026-09-29 resize audit.",
        remove_when="Remove when native HF+DeepSpeed resize keeps decoder bias and weight metadata synchronized through expand/pad/shrink/tied/untied cycles; verify original Longformer, Albert, Data2Vec and DiffusionGemma nodes with patch disabled.",
    ),
)

_owned: tuple[Any, Any, Any] | None = None


def install_before_partitioner() -> bool:
    import sys

    global _owned
    module = sys.modules.get("transformers.modeling_utils")
    if module is None or getattr(
        getattr(module, "__spec__", None), "_initializing", False
    ):
        return False
    owner = getattr(module, "PreTrainedModel", None)
    if owner is None or _owned is not None:
        return False
    original = vars(owner).get("_copy_lm_head_original_to_resized")
    if original is None:
        return False
    replacement = replace_copy_lm_head(original)
    if replacement is None:
        return False
    owner._copy_lm_head_original_to_resized = replacement
    _owned = owner, original, replacement
    return True


def undo_before_partitioner() -> None:
    global _owned
    if _owned is not None:
        owner, original, replacement = _owned
        if vars(owner).get("_copy_lm_head_original_to_resized") is replacement:
            owner._copy_lm_head_original_to_resized = original
        _owned = None


PATCHES += (
    HookPatch(
        id="transformers.zero3.resize.partitioner-boundary",
        trigger="deepspeed.runtime.zero.partition_parameters",
        run=install_before_partitioner,
        undo=undo_before_partitioner,
        version_gates=(
            "transformers ==5.16.1",
            "torch_musa ==2.7.1",
            "deepspeed ==0.19.7",
        ),
        rationale="Framework-first imports can complete modeling_utils before the resize AttrPatch is observed; the target must be prepared before the first ZeRO resize.",
        strategy="At the real partitioner boundary inspect only a complete HF module, install the owned resize method once and restore only that binding. No eager import or module scan.",
        upstream="Same modeling_utils/partitioner import ordering observed in zero3 initialization; target and callers audited v5.15.1-v5.17.0.",
        remove_when="Remove when all supported framework-first paths apply the normal resize AttrPatch before DeepSpeed partitioning; verify third-party post-write ownership.",
    ),
)
