"""PyTorch normalization fallback for the affected apex/TE integration.

An importable apex package does not establish that its fused_layer_norm_cuda
extension can run on MUSA. The block-level TE norm also hit an allocateSpace
assertion in the bring-up stack. These are version-specific failures, not a
claim that every MUSA apex/TE build is unsupported. TE's fused norm-linear is
patched separately: replacing standalone norms cannot reach its internal norm.
Functional PyTorch ops keep
the module/parameter contract, but kernel choice, rounding and performance can
differ from fused implementations and must be checked on stack upgrades.
"""

from __future__ import annotations

import numbers
from typing import Any

from ..._engine import AttrPatch
from ...backends import musa_available as _musa_live

__all__ = ["PATCHES"]


def _build_norm_fallback_class(base: Any = None, cast_to_input: bool = False) -> Any:
    """The functional LayerNorm/RMSNorm class shared by the norm patches.

    ``base`` (when given) is Megatron's local FusedLayerNorm; subclassing it
    keeps ``isinstance`` checks and any consumer-authored class attributes.
    ``cast_to_input`` mirrors TE's norm contract: parameters stay in their
    created dtype while the output takes the input's dtype, so consumers that
    feed the norm result straight into a TE op never see a dtype mismatch.
    """
    import torch

    bases = (base,) if base is not None else (torch.nn.Module,)

    class FusedLayerNorm(*bases):
        """Match Megatron's norm constructor and optimizer parameter markers.

        Config is authoritative, as in upstream FusedLayerNorm/TENorm. In
        particular TransformerBlock passes config.normalization but omits the
        normalization keyword, so using that keyword's default corrupts RMSNorm
        models. Legacy constructor keywords remain accepted for compatibility.
        """

        _tma_fallback = True
        _cast_output_to_input = cast_to_input

        def __init__(
            self,
            config,
            hidden_size,
            eps: float = 1e-5,
            persist_layer_norm: bool = True,
            zero_centered_gamma: bool = False,
            normalization: str = "LayerNorm",
        ):
            super().__init__()
            self.config = config
            self.zero_centered_gamma = config.layernorm_zero_centered_gamma
            self.normalization = getattr(config, "normalization", normalization)
            if self.normalization not in {"LayerNorm", "RMSNorm"}:
                raise ValueError(f"Unsupported normalization: {self.normalization!r}")
            if isinstance(hidden_size, numbers.Integral):
                hidden_size = (hidden_size,)
            self.hidden_size = torch.Size(hidden_size)
            self.eps = eps
            # This fallback never selects apex's persistent FastLayerNorm kernel.
            self.persist_layer_norm = False

            params_dtype = getattr(config, "params_dtype", None)
            empty = (
                (lambda *shape: torch.empty(*shape, dtype=params_dtype))
                if params_dtype is not None
                else torch.empty
            )

            self.weight = torch.nn.Parameter(empty(self.hidden_size))
            if self.normalization == "LayerNorm":
                self.bias = torch.nn.Parameter(empty(self.hidden_size))
            else:
                self.register_parameter("bias", None)
            self.reset_parameters()

            self.sequence_parallel = config.sequence_parallel
            self.weight.sequence_parallel = self.sequence_parallel
            if self.bias is not None:
                self.bias.sequence_parallel = self.sequence_parallel

        def reset_parameters(self) -> None:
            torch.nn.init.constant_(self.weight, 0 if self.zero_centered_gamma else 1)
            if self.bias is not None:
                torch.nn.init.zeros_(self.bias)

        def forward(self, input):
            weight = self.weight + 1 if self.zero_centered_gamma else self.weight
            bias = self.bias
            if self._cast_output_to_input and weight.dtype != input.dtype:
                weight = weight.to(input.dtype)  # type: ignore[assignment]
                bias = bias.to(input.dtype) if bias is not None else None  # type: ignore[assignment]
            if self.normalization == "RMSNorm":
                return torch.nn.functional.rms_norm(
                    input, self.hidden_size, weight, self.eps
                )
            return torch.nn.functional.layer_norm(
                input, self.hidden_size, weight, bias, self.eps
            )

    return FusedLayerNorm


def _pure_torch_layer_norm(original: Any) -> Any:
    """Build a fallback without importing torch until the target is available."""
    if not _musa_live():
        return None

    return _build_norm_fallback_class()


def _using_torch_fallback() -> bool:
    from megatron.core.fusions.fused_layer_norm import FusedLayerNorm

    return bool(getattr(FusedLayerNorm, "_tma_fallback", False))


def _fallback_available_flag(original: Any) -> Any:
    # ONLY/DISABLE may select flags independently; never advertise a fallback
    # if its class replacement was not applied.
    return True if _using_torch_fallback() else None


def _persistent_available_flag(original: Any) -> Any:
    return False if _using_torch_fallback() else None


PATCHES = (
    AttrPatch(
        id="megatron.fusions.fused-layer-norm.pure-torch",
        rebind_prefixes=("megatron",),
        target="megatron.core.fusions.fused_layer_norm:FusedLayerNorm",
        # FusedLayerNorm (same config-first constructor contract) and the
        # availability flags exist from core_v0.4.0, unchanged through
        # core_v0.20.1, the newest release line in the checkout. <0.21 is a
        # conservative check boundary: no core_v0.21 tag exists at audit
        # time.
        version_gates=("megatron-core >=0.4,<0.21",),
        replace=_pure_torch_layer_norm,
        rationale=(
            "In the affected stack apex imports but its fused_layer_norm_cuda "
            "extension is unavailable, so Megatron's import probe selects a class "
            "that fails on forward instead of a usable backend fallback."
        ),
        strategy=(
            "Replace only the norm class with functional PyTorch LayerNorm/RMSNorm "
            "selected from config, preserving gamma convention, state-dict keys and "
            "sequence-parallel markers; do not promise fused-kernel numerical identity."
        ),
        upstream="NVIDIA/Megatron-LM megatron/core/fusions/fused_layer_norm.py",
        remove_when=(
            "Review on apex/MT-TransformerEngine, torch_musa and Megatron upgrades; "
            "remove when upstream selects a usable norm and forward/backward, "
            "low-precision, zero-centered-gamma and checkpoint parity tests pass "
            "on MUSA. Benchmark the replacement before switching."
        ),
    ),
    AttrPatch(
        id="megatron.fusions.fused-layer-norm.have-apex-flag",
        rebind_prefixes=("megatron",),
        requires=("megatron.fusions.fused-layer-norm.pure-torch",),
        target="megatron.core.fusions.fused_layer_norm:HAVE_FUSED_LAYER_NORM",
        # Same fused_layer_norm envelope as the pure-torch class replacement
        # (the flag exists from core_v0.4.0, verified through core_v0.20.1).
        version_gates=("megatron-core >=0.4,<0.21",),
        replace=_fallback_available_flag,
        rationale=(
            "Consumers such as bert_lm_head use HAVE_FUSED_LAYER_NORM to decide "
            "whether the local norm class is usable, even after class replacement."
        ),
        strategy=(
            "Advertise the installed fallback as usable; this flag does not "
            "certify that an apex fused kernel is available. Skip if selective "
            "patch filtering left the local class unreplaced."
        ),
        upstream="NVIDIA/Megatron-LM megatron/core/fusions/fused_layer_norm.py",
        remove_when=(
            "Remove together with the pure-torch norm patch; on Megatron upgrades "
            "review flag consumers, including the BERT head's norm construction."
        ),
    ),
    AttrPatch(
        id="megatron.fusions.persist-layer-norm.disable",
        rebind_prefixes=("megatron",),
        requires=("megatron.fusions.fused-layer-norm.pure-torch",),
        target="megatron.core.fusions.fused_layer_norm:HAVE_PERSIST_LAYER_NORM",
        # Same fused_layer_norm envelope as the pure-torch class replacement
        # (the flag exists from core_v0.4.0, verified through core_v0.20.1).
        version_gates=("megatron-core >=0.4,<0.21",),
        replace=_persistent_available_flag,
        rationale=(
            "The functional fallback does not execute apex's FastLayerNormFN; "
            "leaving its persistent-kernel flag enabled misdescribes the selected path."
        ),
        strategy=(
            "Set the persistent-kernel availability flag false only while the "
            "functional fallback is installed; otherwise leave upstream unchanged."
        ),
        upstream="NVIDIA/Megatron-LM megatron/core/fusions/fused_layer_norm.py",
        remove_when=(
            "Remove with the functional fallback after a usable native norm is "
            "validated; review any new consumers of this flag on Megatron upgrades."
        ),
    ),
)

_GATED_NORM_KERNELS = ("gated_norm_fwd", "gated_norm_bwd")
_FLAT_STRIDES = "X_FLAT_TOKENS and X_STRIDES[1] == HEADS * D and X_STRIDES[2] == D and X_STRIDES[3] == 1"


_X_OFFSETS = """    xrow = _row_offset(
        row, SEQUENCE, HEADS, X_STRIDES[0], X_STRIDES[1], X_STRIDES[2], X_FLAT_TOKENS
    )
    xoff = xrow[:, None] + d[None, :] * X_STRIDES[3]
"""


def _gated_norm_strided_kernel(original):
    """Use the kernel's general row addressing for contiguous and strided inputs."""
    import textwrap

    if not _musa_live():
        return None
    fn = getattr(original, "fn", None)
    name = getattr(fn, "__name__", None)
    if name not in _GATED_NORM_KERNELS:
        return None
    import triton

    replacement = triton.jit(fn)
    fast_and_general = (
        f"    if {_FLAT_STRIDES}:\n        xoff = off\n    else:\n"
        + textwrap.indent(_X_OFFSETS, "    ")
    )
    if replacement.src != original.src or original.src.count(fast_and_general) != 1:
        return None
    # The general stride formula also maps dense rows to row * D. Its constexpr
    # strides specialize per launch, without the unsupported compound branch.
    source = original.src.replace(fast_and_general, _X_OFFSETS)
    # In 3.2 a tuple annotated tl.constexpr is wrapped as a single constexpr.
    # Its Python tuple supports the same compile-time integer subscripts.
    replacement.src = source.replace("X_STRIDES[", "X_STRIDES.value[").replace(
        "GATE_STRIDES[", "GATE_STRIDES.value["
    )
    return replacement


PATCHES += tuple(
    AttrPatch(
        id="megatron.fusions." + name.replace("_", "-") + ".triton32",
        target="megatron.core.fusions.fused_gated_norm:" + name,
        replace=_gated_norm_strided_kernel,
        # Audited on triton 3.2.0+musa4.3.10 and triton-musa 3.2.0+musa5.3.0.
        version_gates=("megatron-core >=0.20,<0.21", "triton_musa >=3.2,<3.3"),
        rationale="The MUSA Triton frontend rejects the four-operand stride predicate in both GDN output RMSNorm kernels.",
        strategy="Use the original general row-address calculation for every layout and unwrap the compile-time tuple strides on a fresh JIT kernel. Preserve activation rounding and gradient reductions.",
        upstream="Megatron Core 0.20.0 and 0.20.1 fused_gated_norm." + name,
        remove_when="The installed MUSA Triton frontend compiles the original multi-operand predicate.",
    )
    for name in _GATED_NORM_KERNELS
)
