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

# HF targets/callers match v5.16.1; public Torch operations and unchanged
# DeepSpeed partitioner re-audited on the 2.9.0.post1 image. <2.9.1 remains
# a conservative review boundary; see IMAGE_VERSION_GATE_AUDIT_2026-10-19.md.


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
            "transformers >=5.16.1,<5.20",
            "torch_musa >=2.7.1,<2.9.1,!=2.8.*",
            "deepspeed >=0.19.3,<0.20",
        ),
        rationale="Repeated ZeRO vocabulary resize can leave a decoder weight at the new logical row count while a separately tied parent bias still has the previous count; HF's exact row copy then slices beyond the bias.",
        strategy="Only for plain MUSA ZeRO Linear heads with this audited mismatch, copy every source row on expansion and requested destination rows on shrink; leave newly-created rows to HF's subsequent tie/adjust-bias lifecycle. Copy weights with the original exact count; reject unsupported shape orderings and delegate all normal paths.",
        upstream="PreTrainedModel resize_token_embeddings/_get_resized_lm_head/_copy_lm_head_original_to_resized/_adjust_bias identical v5.15.1-v5.17.0; Longformer/Albert tied mappings and DS 0.19.3-0.19.7 gathered call path recorded in 2026-09-29 resize audit.",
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
            "transformers >=5.16.1,<5.20",
            "torch_musa >=2.7.1,<2.9.1,!=2.8.*",
            "deepspeed >=0.19.3,<0.20",
        ),
        rationale="Framework-first imports can complete modeling_utils before the resize AttrPatch is observed; the target must be prepared before the first ZeRO resize.",
        strategy="At the real partitioner boundary inspect only a complete HF module, install the owned resize method once and restore only that binding. No eager import or module scan.",
        upstream="Same modeling_utils/partitioner import ordering observed in zero3 initialization; target and callers audited v5.15.1-v5.17.0.",
        remove_when="Remove when all supported framework-first paths apply the normal resize AttrPatch before DeepSpeed partitioning; verify third-party post-write ownership.",
    ),
)


def replace_diffusion_tied_embeddings(original: Any) -> Any:
    """Preserve existing aliases when ZeRO resize replaces an input Parameter."""
    import torch
    from transformers.integrations import is_deepspeed_zero3_enabled
    from transformers.models.diffusion_gemma.modeling_diffusion_gemma import (
        DiffusionGemmaForBlockDiffusion,
        DiffusionGemmaModel,
        DiffusionGemmaTextScaledWordEmbedding,
    )

    @functools.wraps(original)
    def resize(
        self,
        old_embeddings,
        new_num_tokens=None,
        pad_to_multiple_of=None,
        mean_resizing=True,
    ):
        core = self.model if isinstance(self, DiffusionGemmaForBlockDiffusion) else self
        old_weight = getattr(old_embeddings, "weight", None)
        if (
            not isinstance(core, DiffusionGemmaModel)
            or type(old_weight) is not torch.nn.Parameter
            or old_weight.device.type != "musa"
            or not is_deepspeed_zero3_enabled()
            or getattr(self, "hf_quantizer", None) is not None
            or old_embeddings is not core.get_input_embeddings()
            or type(core.decoder.embed_tokens)
            is not DiffusionGemmaTextScaledWordEmbedding
        ):
            return original(
                self, old_embeddings, new_num_tokens, pad_to_multiple_of, mean_resizing
            )
        decoder = core.decoder.embed_tokens
        if decoder.weight is not old_weight:
            return original(
                self, old_embeddings, new_num_tokens, pad_to_multiple_of, mean_resizing
            )
        requires_grad = old_weight.requires_grad
        # With no explicit count, upstream pads from weight.shape before its
        # gather. A partitioned weight has local shape [0], not its vocabulary.
        count = new_num_tokens
        if (
            count is None
            and pad_to_multiple_of is not None
            and hasattr(old_weight, "ds_shape")
        ):
            count = old_weight.ds_shape[0]
        resized = original(
            self, old_embeddings, count, pad_to_multiple_of, mean_resizing
        )
        if resized.weight is not old_weight:
            # Upstream reads requires_grad from the reused embedding after its
            # Parameter replacement; preserve the pre-resize trainability.
            resized.weight.requires_grad_(requires_grad)
            if core.decoder.embed_tokens is decoder and decoder.weight is old_weight:
                decoder.weight = resized.weight
                decoder.num_embeddings = resized.num_embeddings
                if (
                    decoder.padding_idx is not None
                    and decoder.padding_idx >= resized.num_embeddings
                ):
                    decoder.padding_idx = None
        return resized

    return resize


PATCHES += (
    AttrPatch(
        id="transformers.diffusion-gemma.zero3.resize-tied-embeddings",
        target="transformers.models.diffusion_gemma.modeling_diffusion_gemma:DiffusionGemmaPreTrainedModel._get_resized_embeddings",
        replace=replace_diffusion_tied_embeddings,
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "deepspeed >=0.19.3,<0.20",
            "torch_musa >=2.7.1,<2.9.1,!=2.8.*",
        ),
        rationale="ZeRO resize replaces the encoder input Parameter, but DiffusionGemma's decoder is the canonical tie source. Subsequent tie_weights restores its old vocabulary, leaving config at 109 while all tied weights still have 99 rows.",
        strategy="For native MUSA ZeRO input embeddings only, remember the existing canonical decoder Parameter alias before upstream resize, then propagate its returned Parameter and embedding metadata to that alias if still owned by the old Parameter; leave output-head resize and final LM tying to upstream. Preserve module types, padding semantics, pre-resize trainability, explicit untied weights and original input initialization/RNG. Use ds_shape for implicit initial padding rather than local shard length.",
        upstream="HF resize_token_embeddings/_resize_token_embeddings/_get_resized_embeddings and DiffusionGemma model/decoder/LM-head tie definitions audited unchanged across5.15.1/5.16.0/5.16.1/5.17.0. Runtime pins the tested HF5.16.1/DS0.19.7/MUSA2.7.1 stack.",
        remove_when="Remove when native ZeRO resize retains DiffusionGemma encoder/decoder/LM aliases with the requested vocabulary; verify no-op, grow/shrink/pad, existing row values, module types, untied guards and two-rank behavior without the patch.",
    ),
)
