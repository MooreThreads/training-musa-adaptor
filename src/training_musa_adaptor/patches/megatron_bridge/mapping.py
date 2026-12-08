"""MUSA FP8 storage contracts for Bridge parameter mapping."""

from __future__ import annotations

import functools
import inspect

from ..._engine import AttrPatch


def _split_fp8_qkv(original):
    params = tuple(inspect.signature(original).parameters)
    if params[:2] != ("provider", "qkv"):
        return None
    import torch

    @functools.wraps(original)
    def split(provider, qkv, feature_dim=None):
        if (
            type(qkv) in (torch.Tensor, torch.nn.Parameter)
            and qkv.dtype == torch.float8_e4m3fn
            and qkv.device.type in ("cpu", "musa")
            and qkv.layout == torch.strided
            and not qkv.requires_grad
            and not qkv.is_nested
            and not qkv.is_conj()
            and not qkv.is_neg()
            and not (hasattr(qkv, "has_names") and qkv.has_names())
        ):
            parts = original(provider, qkv.view(torch.uint8), feature_dim=feature_dim)
            return tuple(part.view(qkv.dtype) for part in parts)
        return original(provider, qkv, feature_dim=feature_dim)

    return split


PATCHES = (
    AttrPatch(
        id="megatron.bridge.mapping.mxfp8-qkv-bytes",
        target="megatron.bridge.models.conversion.param_mapping:split_qkv_weights",
        replace=_split_fp8_qkv,
        rebind_prefixes=("megatron.bridge",),
        version_gates=("megatron-bridge >=0.7,<0.8", "torch_musa >=2.9,<2.10"),
        rationale="Bridge MXFP8 QKV export needs row indexing on CPU and MUSA E4M3 storage, an unsupported operation in the vendor PyTorch 2.9 build.",
        strategy="Run Bridge's original split on an equal-width byte view of dense, grad-free storage. Restore the exact FP8 dtype on each projected tensor, preserving all encodings, device, head order, feature dimension, and optional output gate.",
        upstream="Megatron-Bridge 0.7.x models/conversion/param_mapping.py split_qkv_weights and QKVMapping.local_mxfp8_params.",
        remove_when="Native E4M3 row indexing on both hosts and S5000 passes the unmodified TP1/TP2 MXFP8 export and byte-order checks.",
    ),
)
