"""Preserve unpadded Wan THD offsets for TE's identity-based padding check."""

from __future__ import annotations

import functools

from ..._engine import AttrPatch
from ..._engine.compat import module_source_contains
from ...backends import musa_available


def _wan_packed_offsets(original):
    if not musa_available() or not module_source_contains(
        "transformer_engine.pytorch.attention.dot_product_attention.dot_product_attention",
        "cu_seqlens_q_padded is cu_seqlens_q",
        "cu_seqlens_kv_padded is cu_seqlens_kv",
    ):
        return None

    import torch

    @functools.wraps(original)
    def wan_data_step(qkv_format, dataloader_iter):
        if qkv_format != "thd":
            return original(qkv_format, dataloader_iter)

        # The upstream step consumes one batch and copies it to the accelerator.
        # Keep the original host lengths to avoid a device sync on every layer.
        host = next(dataloader_iter)
        batch = original(qkv_format, iter((host,)))
        packed = batch.get("packed_seq_params")
        if packed is None or batch["video_latents"].device.type != "musa":
            return batch

        def unpadded(key):
            raw, physical = host[key], host[key + "_padded"]
            return raw.device.type == physical.device.type == "cpu" and torch.equal(
                raw, physical
            )

        video = packed["self_attention"]
        cross = packed["cross_attention"]
        if unpadded("seq_len_q"):
            video.cu_seqlens_q_padded = video.cu_seqlens_q
            video.cu_seqlens_kv_padded = video.cu_seqlens_kv
            cross.cu_seqlens_q_padded = cross.cu_seqlens_q
        if unpadded("seq_len_kv"):
            cross.cu_seqlens_kv_padded = cross.cu_seqlens_kv
        return batch

    return wan_data_step


PATCHES = (
    AttrPatch(
        id="megatron.bridge.wan.packed-offsets.te220",
        target="megatron.bridge.diffusion.models.wan.wan_step:wan_data_step",
        version_gates=(
            "megatron-bridge >=0.4,<0.8",
            "transformer_engine >=2.20.2,<2.21",
        ),
        replace=_wan_packed_offsets,
        rationale="Wan allocates distinct cumulative offsets for equal lengths. TE 2.20.2 treats distinct THD offsets as physical padding and rejects FA2.",
        strategy="Alias equal video and text offset vectors independently after checking the original CPU lengths once per microbatch. Preserve genuine padding.",
        upstream="Wan wan_data_step and its caller are unchanged in v0.4.0 through v0.7.1. TE 2.13 compares values; the audited TE 2.20.2 selector checks identity.",
        remove_when="Bridge supplies canonical packed offsets or TE recognizes equal THD offsets on MUSA without a device synchronization.",
    ),
)
