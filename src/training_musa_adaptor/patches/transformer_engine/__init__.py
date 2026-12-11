"""Transformer Engine patch suite in registration order."""

from . import (
    attention,
    delayed_scaling,
    gelu,
    graph,
    layernorm,
    legacy_utils,
    megatron,
    qkv_layout,
    rmsnorm,
    runtime,
    torchscript,
)
from .runtime import replace_musa_autocast_dtype as replace_musa_autocast_dtype

__all__ = ["PATCHES"]

MODULES = (
    megatron,
    torchscript,
    legacy_utils,
    rmsnorm,
    runtime,
    qkv_layout,
    graph,
    gelu,
    attention,
    layernorm,
    delayed_scaling,
)

PATCHES = tuple(patch for module in MODULES for patch in module.PATCHES)
