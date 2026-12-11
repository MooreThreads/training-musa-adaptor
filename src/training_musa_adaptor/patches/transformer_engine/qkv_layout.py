"""Prepare SBH3D QKV for flash attention."""

from __future__ import annotations

from typing import Any

from ..._engine import AttrPatch


def _prepare_qkv_for_flash_attention(original):
    """The vendor extension omits TE's optimized sbh3d packing kernels."""
    globals_map = getattr(getattr(original, "forward", None), "__globals__", None)
    if not isinstance(globals_map, dict):
        return None
    extension = globals_map.get("tex")
    if extension is None:
        # TE 2.20 routes _PrepareQKVForFA through custom_ops.fa_prepare_{fwd,bwd},
        # whose _init_fn globals bind transformer_engine_torch as ``tex``.
        op = globals_map.get("fa_prepare_fwd")
        op_globals = getattr(getattr(op, "_init_fn", None), "__globals__", None)
        if isinstance(op_globals, dict):
            extension = op_globals.get("tex")
    if extension is None:
        return None
    if all(
        callable(getattr(extension, name, None))
        for name in ("fa_prepare_fwd", "fa_prepare_bwd")
    ):
        return None

    base: Any = original

    class PrepareQKV(base):
        @classmethod
        def apply(cls, query_layer, key_layer, value_layer):
            inputs = (query_layer, key_layer, value_layer)
            if any(x.device.type != "musa" for x in inputs):
                return original.apply(*inputs)
            # The enclosing TE forward uses this same transformation for all
            # other sbhd shapes. Autograd scatters each transposed gradient to
            # its own input, including interleaved views with a shared base.
            return tuple(x.transpose(0, 1).contiguous() for x in inputs)

    return PrepareQKV


PATCHES = (
    AttrPatch(
        id="te.flash-attention.sbh3d-prepare",
        target="transformer_engine.pytorch.attention.dot_product_attention.backends:_PrepareQKVForFA",
        replace=_prepare_qkv_for_flash_attention,
        # Audited on MUSA TE 2.13.0+496599c8 and 2.20.2+14b44a12: both lack
        # tex.fa_prepare_fwd/bwd; the factory probes those symbols live.
        # <2.21 is a conservative unaudited-release boundary.
        version_gates=("transformer_engine >=2.13,<2.21",),
        rationale="Core multimodule pipeline tests reach the TE sbh3d fast path for head size 128 and at least 512 tokens. The installed extension omits its packing kernels.",
        strategy="For MUSA inputs and a missing extension kernel, perform TE's sbhd to contiguous bshd transpose on the three actual views with native autograd.",
        upstream="MUSA Transformer Engine 2.13.0+496599c8 and 2.20.2+14b44a12 FlashAttention.forward and _PrepareQKVForFA.",
        remove_when="The MUSA TE extension implements both native packing directions.",
    ),
)
