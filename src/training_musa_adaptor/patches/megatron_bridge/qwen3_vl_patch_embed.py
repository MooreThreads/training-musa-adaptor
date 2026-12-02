"""Qwen3-VL vision patch embedding as a GEMM instead of a Conv3d.

``Qwen3VLVisionPatchEmbed`` views its input as one kernel window per row,
[N, C, T, P, P], and applies an ``nn.Conv3d`` whose stride equals its kernel,
so every output is the dot product of one window with each filter: a per-patch
linear projection. MUSA's Conv3d kernels, the weight gradient above all, are
much slower than the equivalent GEMM (ms-swift c66e2fb0 measured ~110 ms per
micro-batch on video).

The projection stays a Conv3d module with the same parameters; only its class
is switched to a subclass whose forward runs ``F.linear`` on those parameters.
Calling the module keeps its hooks (Megatron DDP's parameter all-gather
pre-hooks are registered per module) and leaves parameter names, state dicts
and ``isinstance`` checks as they were. Inputs that are not single windows go
to ``nn.Conv3d.forward``. The subclass is built once, on first use, so this
module stays free of torch at import time.
"""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch


@functools.lru_cache(maxsize=1)
def window_linear_conv3d_class() -> type:
    """``nn.Conv3d`` with kernel == stride evaluated as a GEMM on single-window inputs."""
    import torch.nn.functional as F
    from torch import nn

    class WindowLinearConv3d(nn.Conv3d):
        """``nn.Conv3d`` with kernel == stride evaluated as a GEMM on single-window inputs."""

        def forward(self, input):  # noqa: A002 - nn.Conv3d signature
            if input.dim() != 5 or tuple(input.shape[2:]) != tuple(self.kernel_size):
                return super().forward(input)
            n = input.shape[0]
            in_features = self.weight[0].numel()
            out = F.linear(
                input.reshape(n, in_features),
                self.weight.reshape(self.out_channels, in_features),
                self.bias,
            )
            return out.view(n, self.out_channels, 1, 1, 1)

    # Importable by name (see __getattr__) so switched modules pickle and deep-copy.
    WindowLinearConv3d.__module__ = __name__
    WindowLinearConv3d.__qualname__ = "WindowLinearConv3d"
    return WindowLinearConv3d


def __getattr__(name: str) -> Any:
    """``WindowLinearConv3d`` is built on first access, keeping import torch-free."""
    if name == "WindowLinearConv3d":
        return window_linear_conv3d_class()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def is_window_projection(conv: Any) -> bool:
    """True for a plain Conv3d that maps one kernel window to one output position."""
    from torch import nn

    return (
        type(conv) is nn.Conv3d
        and tuple(conv.stride) == tuple(conv.kernel_size)
        and tuple(conv.dilation) == (1, 1, 1)
        and tuple(conv.padding) == (0, 0, 0)
        and conv.groups == 1
        and conv.padding_mode == "zeros"
    )


def wrap_patch_embed_init(original):
    """Build the upstream module, then evaluate its ``proj`` as a GEMM."""

    @functools.wraps(original)
    def __init__(self, config):
        original(self, config)
        proj = getattr(self, "proj", None)
        if proj is not None and is_window_projection(proj):
            proj.__class__ = window_linear_conv3d_class()

    return __init__


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

#: Target digest-verified identical across Megatron-Bridge 0.4.2-0.7.1;
#: <0.8 is a conservative re-check bound (no 0.8 tag exists upstream at
#: audit time).
_BRIDGE_STABLE_GATES = ("megatron-bridge >=0.4.2,<0.8",)
_UTILS = "megatron.bridge.models.qwen_vl.modelling_qwen3_vl.utils"


def _patch_embed_init(current):
    return wrap_patch_embed_init(current)


PATCHES = (
    AttrPatch(
        id="megatron.bridge.qwen3-vl.vision.patch-embed.linear",
        target=f"{_UTILS}:Qwen3VLVisionPatchEmbed.__init__",
        replace=_patch_embed_init,
        version_gates=_BRIDGE_STABLE_GATES,
        rationale=(
            "Qwen3VLVisionPatchEmbed views pixels as one kernel window per row and "
            "applies an nn.Conv3d with stride == kernel, i.e. a per-patch linear "
            "projection. MUSA's Conv3d, its weight gradient above all, is far slower "
            "than the equivalent GEMM (ms-swift c66e2fb0: ~110 ms per video "
            "micro-batch; see the patch-embed benchmark in the Bridge report). "
            "MUSA-motivated performance, not a correctness fix."
        ),
        strategy=(
            "Wrapper on __init__: after the upstream constructor, a proj that is a "
            "plain Conv3d with stride == kernel, no padding/dilation/groups has its "
            "class switched to a Conv3d subclass whose forward runs F.linear on the "
            "same weight (reshaped view) and bias for single-window inputs and "
            "nn.Conv3d.forward otherwise. The module is still called, so per-module "
            "hooks (DDP parameter all-gather) fire; parameters, state-dict keys and "
            "checkpoints are unchanged. Not bit-identical to the convolution (GEMM "
            "accumulation order); both are compared with an fp64 reference."
        ),
        upstream=(
            "Megatron-Bridge 0.4.2/0.6.2 models/qwen_vl/modelling_qwen3_vl/utils.py:"
            "Qwen3VLVisionPatchEmbed"
        ),
        remove_when=(
            "Remove when MUSA's Conv3d weight-gradient kernel matches the GEMM in the "
            "patch-embed benchmark, or upstream computes the projection as a GEMM."
        ),
    ),
)
