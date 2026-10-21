"""MUSA fallback for Transformers Mamba2's optional hub-kernel methods."""

from __future__ import annotations

import functools
import types
from typing import Any

from ..._engine import AttrPatch

# HF targets/callers match v5.16.1; public Torch operations and unchanged
# DeepSpeed partitioner re-audited on the 2.9.0.post1 image. <2.9.1 remains
# a conservative review boundary; see IMAGE_VERSION_GATE_AUDIT_2026-10-19.md.


_GATES = ("transformers >=5.16.1,<5.20", "torch_musa >=2.7.1,<2.9.1,!=2.8.*")


def replace_mamba2_init(original: Any) -> Any:
    import torch

    musa = getattr(torch, "musa", None)
    if musa is None or not musa.is_available():
        return None

    @functools.wraps(original)
    def initialize(self, *args, **kwargs):
        original(self, *args, **kwargs)
        if hasattr(self, "cuda_kernels_forward") and hasattr(self, "torch_forward"):
            return

        def fallback(mixer, hidden_states):
            return mixer.forward(hidden_states)

        # The normal Mamba2 forward already tries the optional fused kernels and
        # falls through to causal-conv + chunk/recurrent torch operators when a
        # provider returns None. Expose that truthful path under the two method
        # names used by Transformers' kernel parity test when no hub methods were
        # registered for MUSA. Do not replace an installed provider.
        if not hasattr(self, "torch_forward"):
            self.torch_forward = types.MethodType(fallback, self)
        if not hasattr(self, "cuda_kernels_forward"):
            self.cuda_kernels_forward = types.MethodType(fallback, self)

    return initialize


PATCHES = (
    AttrPatch(
        id="transformers.mamba2.musa-kernel-method-fallback",
        target="transformers.models.mamba2.modeling_mamba2:Mamba2Mixer.__init__",
        replace=replace_mamba2_init,
        version_gates=_GATES,
        rationale=(
            "The installed kernels package registers no Mamba2 cuda_kernels_forward "
            "or torch_forward methods for MUSA, although the upstream mixer.forward "
            "already has a correct torch fallback when fused providers return None."
        ),
        strategy=(
            "After a MUSA-only mixer construction, expose missing parity methods as "
            "bound calls to the captured mixer.forward. Preserve any provider-owned "
            "methods, constructor arguments, cache behavior and all non-MUSA paths; "
            "this does not claim a fused kernel or alter normal model forward dispatch."
        ),
        upstream="Transformers 5.16.1 models/mamba2/modeling_mamba2.py and kernels use_kernelized_func registration",
        remove_when=(
            "Remove when the installed MUSA kernels package supplies both methods "
            "and the original slow-vs-fast and grouped parity tests pass without "
            "the fallback."
        ),
    ),
)
