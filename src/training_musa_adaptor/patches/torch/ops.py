"""Operator-level repairs for MUSA torch builds, as ordinary AttrPatches.

These are computational contracts the MUSA torch build does not serve the way
CUDA does. They are deliberately separate patches (independently disableable,
reported, gated) instead of hidden inside the shared device hook:

- ``torch.ops.sdpa.fp32-bool-mask``: fp32 SDPA with a bool mask is broken on
  MUSA (all-NaN); half-precision left-padding is repaired by a separate ID; the wrapper re-encodes
  the mask and preserves fully-masked-row semantics.
- ``torch.ops.scatter.int32-index`` / ``.int32-index-inplace``: MUSA scatter
  rejects int32 indices that the CUDA build accepts.

Every wrapper is musa-scoped at call time (query/index device) and passes
everything else through untouched, so CPU/CUDA processes keep the original
implementations. torch is imported inside the factories.
"""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch, compat

# 2.7.1, 2.9.0.post1 and 2.13.0.post1 targets/callers audited; no torch_musa
# 2.8/2.10/2.12 line exists. Gates that extend to <2.14 are exactly the
# ones whose defect still reproduces on
# 2.13.0.post1 (muDNN v3500); <2.14 is an unaudited-release boundary, not a
# proven incompatibility. Defects verified fixed on 2.13.0.post1 keep their
# narrow 2.7-line gates as retirement candidates. Evidence per patch:
# docs/PATCH_LEDGER.md.


__all__ = ["PATCHES"]

_TORCH_MUSA_GATE = ("torch_musa >=2.7,<2.8",)


def _convert_bool_mask(torch: Any, query: Any, mask: Any) -> Any:
    """Encode a bool mask as an additive float mask MUSA's fp32 SDPA survives.

    Replace blocked positions with a finite bias. Fully masked rows use a
    zero bias before the kernel and are zeroed afterwards: no large negative
    normalization constant is needed for rows whose output is discarded.
    This avoids the known mask-induced NaNs; it does not guarantee finite
    arithmetic for arbitrary Q/K/V (for example, overflowing dot products).
    """
    fully_masked = ~mask.any(dim=-1, keepdim=True)
    float_mask = torch.zeros_like(mask, dtype=query.dtype).masked_fill(
        ~mask & ~fully_masked, torch.finfo(query.dtype).min
    )
    return float_mask, fully_masked


def _make_sdpa(original: Any, *, half: bool = False) -> Any:
    """Full-signature SDPA wrapper: fp32 bool masks only, musa only.

    The wrapper accepts every positional and keyword form of the adapted
    torch's signature (``dropout_p``/``is_causal`` positionally included) by
    declaring its parameters explicitly, including keyword-only scale/GQA.
    Only the normalized ``attn_mask`` operand is rewritten.
    """
    import torch

    @functools.wraps(original)
    def scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
        *,
        scale=None,
        enable_gqa=False,
    ):
        args = (query, key, value, attn_mask, dropout_p, is_causal)
        kwargs = {"scale": scale, "enable_gqa": enable_gqa}
        mask = attn_mask
        if (
            isinstance(mask, torch.Tensor)
            and mask.dtype == torch.bool
            and isinstance(query, torch.Tensor)
            and query.dtype
            in ((torch.float16, torch.bfloat16) if half else (torch.float32,))
            and (
                not half
                or (
                    type(query) in (torch.Tensor, torch.nn.Parameter)
                    and type(mask) is torch.Tensor
                )
            )
            and query.device.type == "musa"
        ):
            float_mask, fully_masked = _convert_bool_mask(torch, query, mask)
            args = (*args[:3], float_mask, *args[4:])
            out = original(*args, **kwargs)
            # Preserve bool-mask zero outputs and zero upstream gradients.
            return out.masked_fill(fully_masked, 0.0)
        return original(*args, **kwargs)

    return scaled_dot_product_attention


def replace_sdpa(original: Any) -> Any:
    return _make_sdpa(original)


def replace_half_sdpa(original: Any) -> Any:
    """Half-precision bool masks also produce NaNs for left-padded rows."""
    return _make_sdpa(original, half=True)


def replace_sdpa_value_padding(original: Any) -> Any:
    """Pad only V for mixed-width math SDPA when its head dim is shorter than Q/K."""
    import torch

    @functools.wraps(original)
    def sdpa(
        query,
        key,
        value,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
        *,
        scale=None,
        enable_gqa=False,
    ):
        args = (query, key, value, attn_mask, dropout_p, is_causal)
        kwargs = {"scale": scale, "enable_gqa": enable_gqa}
        q, k, v = query, key, value
        if not (
            all(type(t) in (torch.Tensor, torch.nn.Parameter) for t in (q, k, v))
            and q.device.type == "musa"
            and q.device == k.device == v.device
            and q.dtype == k.dtype == v.dtype
            and q.dtype in (torch.float32, torch.float16, torch.bfloat16)
            and q.ndim == k.ndim == v.ndim == 4
            and q.shape[-1] == k.shape[-1] > v.shape[-1] > 0
        ):
            return original(*args, **kwargs)
        width = v.shape[-1]
        padded = torch.nn.functional.pad(v, (0, q.shape[-1] - width))
        args = (*args[:2], padded, *args[3:])
        return original(*args, **kwargs)[..., :width].contiguous()

    return sdpa


def replace_flash_small_head(original: Any) -> Any:
    """Serve explicitly requested flash on verified small dense head widths."""
    import math

    import torch

    @functools.wraps(original)
    def sdpa(
        query,
        key,
        value,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
        *,
        scale=None,
        enable_gqa=False,
    ):
        args = (query, key, value, attn_mask, dropout_p, is_causal)
        kwargs = {"scale": scale, "enable_gqa": enable_gqa}
        names = ("query", "key", "value", "attn_mask", "dropout_p", "is_causal")
        values = {**dict(zip(names, args, strict=False)), **kwargs}
        q: Any = values.get("query")
        k: Any = values.get("key")
        v: Any = values.get("value")
        mask = values.get("attn_mask")
        causal = values.get("is_causal", False)
        scale = values.get("scale")
        if not (
            all(type(t) in (torch.Tensor, torch.nn.Parameter) for t in (q, k, v))
            and q.device.type == "musa"
            and q.device == k.device == v.device
            and q.dtype == k.dtype == v.dtype
            and q.dtype in (torch.float16, torch.bfloat16)
            and q.ndim == k.ndim == v.ndim == 4
            and q.shape[:2] == k.shape[:2] == v.shape[:2]
            and q.shape[-1] == k.shape[-1]
            and q.shape[-1] in (4, 8, 16, 32)
            and v.shape[-1] in (4, 8, 16, 32)
            and k.shape[-2] == v.shape[-2]
            and q.shape[-2] > 0
            and k.shape[-2] > 0
            and type(causal) is bool
            and (not causal or q.shape[-2] == k.shape[-2])
            and type(values.get("dropout_p", 0.0)) in (int, float)
            and values.get("dropout_p", 0.0) == 0.0
            and type(values.get("enable_gqa", False)) is bool
            and (
                scale is None or (type(scale) in (int, float) and math.isfinite(scale))
            )
            and (
                mask is None
                or (
                    type(mask) is torch.Tensor
                    and mask.dtype == torch.bool
                    and mask.device == q.device
                )
            )
            and torch.backends.cuda.flash_sdp_enabled()
            and not torch.backends.cuda.math_sdp_enabled()
        ):
            return original(*args, **kwargs)
        width = v.shape[-1]
        values["scale"] = scale if scale is not None else 1.0 / math.sqrt(q.shape[-1])
        for name, tensor in zip(names[:3], (q, k, v), strict=True):
            values[name] = torch.nn.functional.pad(tensor, (0, 64 - tensor.shape[-1]))
        return original(**values)[..., :width].contiguous()

    return sdpa


def replace_long_pad(original: Any) -> Any:
    """Value-preserving right replication of two-dimensional position IDs."""
    import torch

    @functools.wraps(original)
    def pad(input, pad, mode="constant", value=None):
        if (
            type(input) is torch.Tensor
            and input.device.type == "musa"
            and input.dtype == torch.int64
            and input.ndim == 2
            and input.shape[-1] > 0
            and mode == "replicate"
            and value is None
            and isinstance(pad, (tuple, list))
            and len(pad) == 2
            and all(type(n) is int for n in pad)
            and pad[0] == 0
            and pad[1] >= 0
        ):
            return torch.cat((input, input[:, -1:].expand(-1, pad[1])), dim=-1)
        return original(input, pad, mode=mode, value=value)

    return pad


# Tensor is defined in the completed torch._tensor module before root torch
# invokes backend autoload. Target its defining module so the engine can apply
# the existing IDs at config freeze while torch.__spec__._initializing is True.
# This also preserves independent ONLY/DISABLE and inherited-descriptor undo.
# Tensor.scatter/scatter_ have src-Tensor and value-scalar overloads with a
# deprecated optional reduce keyword. Preserve native overload resolution.
def _make_scatter(original: Any) -> Any:
    import torch

    @functools.wraps(original)
    def scatter(self, /, dim, index, *args, **kwargs):
        if (
            isinstance(index, torch.Tensor)
            and index.dtype == torch.int32
            and self.device.type == "musa"
        ):
            index = index.to(torch.int64)
        return original(self, dim, index, *args, **kwargs)

    return scatter


def replace_scatter(original: Any) -> Any:
    """Out-of-place Tensor.scatter: promote musa int32 indices to int64."""
    return _make_scatter(original)


def replace_scatter_(original: Any) -> Any:
    """In-place Tensor.scatter_: same int32 promotion, musa only."""
    return _make_scatter(original)


def replace_random_sampler_iter(original: Any) -> Any:
    """Serve torch's RandomSampler contract with a CPU generator on MUSA.

    ``torch.randperm``/``randint`` (the ops that turn a sampler into an index
    stream) require a CPU generator for their CPU index tensors, and MUSA
    generators are rejected for CPU indices. Accelerate builds
    sampler generators from ``torch.get_default_device()``, which the MT-TE
    musa module forces to ``musa:<current>`` -- so both the seedable sampler
    and the non-seedable distributed path end up with a MUSA generator and
    CPU-index Trainer dataloaders fail before their first batch. Normalize
    a MUSA generator to a CPU generator seeded from the *same* seed
    (``initial_seed()``). This starts a CPU RNG stream; it does not transfer
    an advanced MUSA RNG state or retarget external generator references.
    CPU generators, ``None`` (torch builds its own CPU generator) and every
    non-MUSA process delegate untouched. The exact zero-length randperm or
    randint factory is probed only when a MUSA generator is present, so real
    MUSA factories keep their valid MUSA generators; CPU factories are
    normalized. The probe consumes no RNG.
    """
    import torch

    # Torch-MUSA 2.7 retains the historical unconditional CPU normalization;
    # 2.9 and later have valid MUSA factories, so those lines use the exact
    # zero-length probe. On 2.13.0.post1 the probe route is required: a MUSA
    # generator pairs natively with MUSA-index factories, while the legacy
    # unconditional CPU normalization would break exactly that combination.
    # Unknown vendor metadata keeps the audited legacy behavior.
    modern_musa = compat.check_version_gate("torch_musa <2.9.0")[0]

    @functools.wraps(original)
    def __iter__(self):
        generator = getattr(self, "generator", None)
        index_device = None
        if (
            generator is not None
            and getattr(getattr(generator, "device", None), "type", None) == "musa"
        ):
            if modern_musa:
                if getattr(self, "replacement", False):
                    index_device = torch.randint(1, (0,), dtype=torch.int64).device.type
                else:
                    index_device = torch.randperm(0, dtype=torch.int64).device.type
        if (
            generator is not None
            and getattr(getattr(generator, "device", None), "type", None) == "musa"
            and (not modern_musa or index_device == "cpu")
        ):
            cpu_generator = torch.Generator(device="cpu")
            cpu_generator.manual_seed(generator.initial_seed())
            self.generator = cpu_generator
        yield from original(self)

    return __iter__


PATCHES: tuple[AttrPatch, ...] = (
    AttrPatch(
        id="torch.ops.sdpa.fp32-bool-mask",
        target="torch.nn.functional:scaled_dot_product_attention",
        replace=replace_sdpa,
        version_gates=_TORCH_MUSA_GATE,
        rationale=(
            "MUSA's fp32 scaled_dot_product_attention returns all-NaN when "
            "the bool attn_mask is internally -inf-filled (bf16/fp16 and "
            "float masks behave, and the same shapes are correct on "
            "CUDA/CPU); transformers runs its model tests in fp32 with 4-D "
            "bool masks, so every SDPA-based test NaNs out and padded "
            "generation diverges. The wrapper re-encodes the bool mask as an "
            "additive float mask with finfo.min and zeroes fully-masked rows "
            "to keep the bool convention's exact-zero semantics."
        ),
        strategy=(
            "Rewrite only the attn_mask slot (positional or keyword) of the "
            "original call so dropout_p/is_causal positional contracts are "
            "kept, delegate with the original argument vector, and zero "
            "fully-masked output rows afterwards. Fully-masked rows receive "
            "zero bias before the kernel to avoid extreme normalization "
            "constants. Numerical/gradient acceptance is shape-specific; "
            "bf16/fp16 and non-MUSA inputs delegate untouched."
        ),
        upstream=(
            "pytorch torch/nn/functional.py:scaled_dot_product_attention; "
            "MUSA tracker: fp32 fused/math SDPA bool-mask NaN"
        ),
        remove_when=(
            "Remove once MUSA's fp32 SDPA serves bool masks with CUDA "
            "semantics (verify the minimal fully-masked-row forward+backward "
            "case with this patch disabled)."
        ),
    ),
    AttrPatch(
        id="torch.ops.scatter.int32-index",
        target="torch._tensor:Tensor.scatter",
        replace=replace_scatter,
        version_gates=_TORCH_MUSA_GATE,
        rationale=(
            "MUSA's scatter rejects int32 indices (scatter(): Expected dtype "
            "int64 for index) that the CUDA build accepts; transformers' "
            "attention-mask utilities build scatter indices via "
            "torch.where(cond, int32_tensor, kv_length), which keeps int32, "
            "so affected model tests die before the forward. Promoting the "
            "index to int64 is value-preserving and mathematically "
            "identical."
        ),
        strategy=(
            "Wrap Tensor.scatter: promote a musa int32 index tensor to int64 "
            "and delegate with all other arguments unchanged; int64 indices, "
            "non-MUSA devices and every other dtype pass through."
        ),
        upstream=(
            "pytorch torch/override aten native scatter; MUSA tracker: "
            "int32 index support"
        ),
        remove_when=(
            "Remove once MUSA scatter accepts int32 indices; verify with the "
            "minimal int32-index case and this patch disabled."
        ),
    ),
    AttrPatch(
        id="torch.ops.scatter.int32-index-inplace",
        target="torch._tensor:Tensor.scatter_",
        replace=replace_scatter_,
        version_gates=_TORCH_MUSA_GATE,
        rationale=(
            "In-place counterpart of torch.ops.scatter.int32-index with the "
            "same value-preserving promotion."
        ),
        strategy=(
            "Wrap Tensor.scatter_: promote a musa int32 index tensor to int64 "
            "and delegate in place; all other signatures pass through."
        ),
        upstream=("pytorch aten native scatter_; MUSA tracker: int32 index support"),
        remove_when=("Remove together with torch.ops.scatter.int32-index."),
    ),
    AttrPatch(
        id="torch.random-sampler.musa-cpu-generator",
        target="torch.utils.data.sampler:RandomSampler.__iter__",
        replace=replace_random_sampler_iter,
        version_gates=("torch_musa >=2.7,<2.14",),
        rationale=(
            "accelerate builds sampler generators from "
            "torch.get_default_device(), which the MT-TE musa module forces "
            "to musa:<current>; randperm/randint then reject the MUSA "
            "generator for CPU index tensors and every shuffled Trainer "
            "dataloader crashes before its first batch -- both the seedable "
            "sampler path and the non-seedable distributed path "
            "(prepare_data_loader assigns the generator directly). "
            "Normalizing at the RandomSampler boundary serves the sampler "
            "contract with a CPU generator while preserving the caller's "
            "seed exactly. Forcing a CPU generator into native MUSA factories "
            "is rejected, so the exact sampler factory determines the route."
        ),
        strategy=(
            "Wrap RandomSampler.__iter__: when the sampler carries a "
            "generator whose device is musa, probe the exact zero-length "
            "randperm/randint factory and replace it with a CPU generator "
            "seeded from generator.initial_seed() only when that factory is "
            "CPU. Preserve valid MUSA-device generators and delegate. CPU generators, "
            "generator=None (torch builds its "
            "own CPU generator) and CUDA/CPU processes are untouched, so "
            "non-MUSA generators are never rewritten. Advanced MUSA RNG "
            "state and external references are not transferred."
        ),
        upstream=(
            "pytorch torch/utils/data/sampler.py:RandomSampler.__iter__; "
            "huggingface/accelerate data_loader.py generator construction "
            "from torch.get_default_device()"
        ),
        remove_when=(
            "Remove once accelerate stops deriving sampler generators from "
            "torch.get_default_device() (or the vendor stack stops "
            "overriding it); verify a shuffled Trainer run on MUSA with this "
            "patch disabled."
        ),
    ),
)

# These defects were reproduced on the concrete 2.7.1 vendor build. The
# short-value-pad (fp32 48/32 RunMath rejection) and long-right-replicate
# (PadImpl Long rejection) reproduce on 2.13.0.post1 (muDNN v3500), so
# their gates extend to <2.14; the
# sibling 2.7.1-line gates (half-bool-mask, flash-small-head-pad) reproduce
# as fixed on 2.13.0.post1 and stay narrow as retirement candidates.
PATCHES += (
    AttrPatch(
        id="torch.ops.sdpa.half-bool-mask",
        target="torch.nn.functional:scaled_dot_product_attention",
        replace=replace_half_sdpa,
        version_gates=("torch_musa >=2.7.1,<2.7.2",),
        rationale="Arcee left-padding produces NaN SDPA outputs even with finite fp16 Q/K/V; bf16 has the same fully-masked-row defect.",
        strategy="Encode half-precision MUSA bool masks with finite additive bias and zero fully masked output rows, preserving the full original signature. Other dtypes and devices delegate. Independent of the existing fp32 repair.",
        upstream="torch_musa 2.7.1 SDPA; Transformers Arcee eager_matches_sdpa left-padding; recorded CPU reference and gradient comparison in the round report",
        remove_when="Remove after half-precision partial and fully-masked rows match the independent reference in forward and backward with this patch disabled.",
    ),
    AttrPatch(
        id="torch.ops.sdpa.short-value-pad",
        target="torch.nn.functional:scaled_dot_product_attention",
        replace=replace_sdpa_value_padding,
        version_gates=("torch_musa >=2.7.1,<2.14",),
        rationale="MuDNN Math SDPA rejects mixed Q/K and V widths, including fp32 48/32 and half 8/4, although the SDPA contract permits them.",
        strategy="For plain Tensor/Parameter 4D floating MUSA inputs with equal Q/K width greater than V width, zero-pad V to Q width and slice the output back. Scale, mask, backend selection and dropout stay unchanged; never retry a failed kernel.",
        upstream="torch.nn.functional.scaled_dot_product_attention independent value embedding dimension; DeepseekV3 recorded input [13,4,7,48]/[13,4,7,32]",
        remove_when="Remove when native mixed-width SDPA passes model, gradient and checkpoint tests without padding on the supported vendor build.",
    ),
    AttrPatch(
        id="torch.ops.pad.long-right-replicate",
        target="torch.nn.functional:pad",
        replace=replace_long_pad,
        version_gates=("torch_musa >=2.7.1,<2.14",),
        rationale="GLM-Image pads Long position IDs with right replication but the vendor PadImpl rejects Long tensors.",
        strategy="For plain nonempty 2D MUSA int64 tensors with nonnegative right-only replicate padding, concatenate expanded last columns without casting values; all other shapes, modes and values delegate.",
        upstream="torch.nn.functional.pad; transformers.models.glm_image.modeling_glm_image:get_rope_index",
        remove_when="Remove when vendor right-replicate Long padding passes exact-value and invalid-input cases without this patch.",
    ),
)


PATCHES += (
    AttrPatch(
        id="torch.ops.sdpa.flash-small-head-pad",
        target="torch.nn.functional:scaled_dot_product_attention",
        replace=replace_flash_small_head,
        version_gates=("torch_musa >=2.7.1,<2.7.2",),
        rationale="Native small-head Flash backward differs from the CPU reference (fp16 width 4, query length 3 / key length 7); padded head width 64 passes the output and gradient checks.",
        strategy="Only when math is disabled and flash enabled, pad plain dense fp16/bf16 equal-batch/head Q/K/V widths 4/8/16/32 to 64, retain the original scale, and return contiguous output at the original V width. Scope is zero dropout, no or bool mask, and noncausal or square causal attention; other requests delegate. Temporary Q/K/V storage grows up to 16x for width 4.",
        upstream="torch.nn.functional.scaled_dot_product_attention; torch.nn.attention.sdpa_kernel; eight CPU-reference Flash forward/backward cases on torch_musa 2.7.1, round report",
        remove_when="Remove when native small-head Flash passes the same value/gradient tests without padding; do not substitute math for explicitly requested flash.",
    ),
)


def replace_sdpa_broadcast_mask(original: Any) -> Any:
    """Normalize four-dimensional SDPA mask broadcast and singleton strides."""
    import torch

    @functools.wraps(original)
    def sdpa(
        query,
        key,
        value,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
        *,
        scale=None,
        enable_gqa=False,
    ):
        args = (query, key, value, attn_mask, dropout_p, is_causal)
        kwargs = {"scale": scale, "enable_gqa": enable_gqa}
        names = ("query", "key", "value", "attn_mask", "dropout_p", "is_causal")
        values = {**dict(zip(names, args, strict=False)), **kwargs}
        q: Any = values.get("query")
        k: Any = values.get("key")
        v: Any = values.get("value")
        mask: Any = values.get("attn_mask")
        output_dtype = None
        if (
            all(type(t) is torch.Tensor for t in (q, k, v, mask))
            and q.device.type == "musa"
            and q.device == k.device == v.device == mask.device
            and q.ndim == k.ndim == v.ndim == mask.ndim == 4
            and q.shape[:2] == k.shape[:2] == v.shape[:2]
            and k.shape[-2] == v.shape[-2]
            and q.dtype == k.dtype == v.dtype
            and q.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and mask.dtype in (torch.bool, q.dtype)
        ):
            shape = (*q.shape[:3], k.shape[-2])
            canonical = (
                shape[1] * shape[2] * shape[3],
                shape[2] * shape[3],
                shape[3],
                1,
            )
            if (mask.shape != shape or mask.stride() != canonical) and all(
                old in (1, new) for old, new in zip(mask.shape, shape, strict=True)
            ):
                materialized = mask
                # Native half math also rounds intermediates too early for
                # broadcast-bias reference gradients. Preserve its documented
                # FP32 math contract whenever that backend is permitted.
                if (
                    q.dtype in (torch.float16, torch.bfloat16)
                    and torch.backends.cuda.math_sdp_enabled()
                    and values.get("dropout_p", 0.0) == 0.0
                ):
                    output_dtype = q.dtype
                    for index, tensor in enumerate((q, k, v)):
                        promoted = tensor.float()
                        args = (*args[:index], promoted, *args[index + 1 :])
                    if materialized.dtype != torch.bool:
                        materialized = materialized.float()
                materialized = materialized.expand(shape).clone(
                    memory_format=torch.contiguous_format
                )
                args = (*args[:3], materialized, *args[4:])
        result = original(*args, **kwargs)
        return result.to(output_dtype) if output_dtype is not None else result

    return sdpa


PATCHES += (
    AttrPatch(
        id="torch.ops.sdpa.materialize-broadcast-mask",
        target="torch.nn.functional:scaled_dot_product_attention",
        replace=replace_sdpa_broadcast_mask,
        version_gates=("torch_musa >=2.7.1,<2.10.0",),
        rationale="MuDNN accepts the declared broadcastable SDPA mask shape but fails executing BLIP-2/T5 decode with batch-1 position bias and batch-4 Q/K/V.",
        strategy="For plain matching-batch/head 4D MUSA Q/K/V, materialize broadcast or noncanonical masks with explicit contiguous-format clone. With zero dropout and Math permitted, half inputs/bias use FP32 before expansion so mask-gradient reduction stays FP32; restore output dtype. Preserve mask values and Flash-only requests; delegate other inputs without retry.",
        upstream="PyTorch v2.7.1 SDPA broadcasting contract; torch_musa kuae-release-v2.1.4/v2.1.5/v2.1.6-rc1 ParseMaskType and MuDNN mask materialization audited. Runtime limited to tested torch/torch_musa 2.7.1; see TRANSFORMERS_MUSA_SDPA_BROADCAST_2026-10-08.md.",
        remove_when="Remove when native broadcast masks pass independent Q/K/V/mask gradients and the original BLIP-2/T5-family generation nodes without materialization.",
    ),
)


def replace_torchada_cpp_multinomial_loader(original: Any) -> Any:
    """Keep torch_musa's generator-aware multinomial at extension load time."""
    import os
    import threading

    import torch

    key = "TORCHADA_DISABLE_OP_OVERRIDE_multinomial"
    namespace = original.__globals__
    musa = getattr(torch, "musa", None)
    if (
        musa is None
        or not musa.is_available()
        or "_cpp_ops_module" not in namespace
        or namespace["_cpp_ops_module"] is not None
    ):
        # Dispatcher registration has already happened; do not overwrite a
        # third-party kernel or claim that changing its load flag undoes it.
        return None
    lock = threading.RLock()

    @functools.wraps(original)
    def load(force_reload=False):
        with lock:
            # Explicit external configuration remains authoritative.
            if key in os.environ:
                return original(force_reload=force_reload)
            os.environ[key] = "1"
            try:
                return original(force_reload=force_reload)
            finally:
                # Restore only our temporary value, including on exceptions.
                if os.environ.get(key) == "1":
                    del os.environ[key]

    return load


PATCHES += (
    AttrPatch(
        id="torchada.multinomial.preserve-native-rng",
        target="torchada._cpp_ops:load_cpp_ops",
        replace=replace_torchada_cpp_multinomial_loader,
        version_gates=(
            "torch_musa >=2.7.1,<2.10.0",
            "torchada >=0.1.86,<0.2.0,!=0.1.104.*",
        ),
        rationale="torchada's C++ multinomial (0.1.86-0.1.103 and the installed 0.1.105) mixes clock64/counter into the seed and bypasses MUSA generator state, breaking seeded cached/uncached generation despite identical probabilities.",
        strategy="During the original first extension load only, use torchada's supported per-op disable flag to preserve native torch_musa multinomial. Restore the environment afterward, honor explicit settings, serialize wrapper calls, propagate load errors, and decline if the extension is already loaded. Other C++ overrides remain enabled.",
        upstream="PyPI SHA-verified torchada 0.1.84/0.1.85/0.1.86 loader, root caller, ops.h and musa_ops.mu: clock64 sampler appears in 0.1.85; only 0.1.86 with torch_musa 2.7.1 device-validated. See TRANSFORMERS_MUSA_SAMPLING_RNG_2026-10-08.md. PyPI 0.1.97-0.1.103 keep the same load_cpp_ops, import-time load, ops.h override flag (only VERSION differs) and multinomial kernel/impl; the loader disables the override itself only from torch_musa 2.11.0.post2. 0.1.103 is device-validated with torch_musa 2.9.0.post1. The installed 0.1.105 wheel was audited live: same module-global _cpp_ops_module, same import-time load_cpp_ops() call in __init__, same >=2.11.0.post2-only loader self-disable (torch_musa 2.9.0.post1 does not self-disable), same ops.h per-op override flag, and the same clock64/counter multinomial kernel and impl (csrc/musa_ops.mu:121-148 kernel, :217-270 impl, :354 registration). 0.1.104's source could not be obtained, so the whole unverified 0.1.104 line stays excluded via the !=0.1.104.* wildcard (plain !=0.1.104 equality never matches rc/dev/post suffixes; packaging's < operator only rejects a prerelease against a same-base bound). <0.2.0 is a declared maintenance boundary: torchada is refreshed frequently by its own team, versions 0.1.106-0.1.x are not source-audited, and the bound is neither contract evidence for those versions nor a proven incompatibility. It rejects the whole 0.2.0 pre-line (rc/dev) via packaging's same-base prerelease rule, probe-verified on the real checker. See TORCHADA_MULTINOMIAL_GATE_EXTENSION_2026-11-12.md.",
        remove_when="Remove when torchada sampling advances and restores the supplied/default MUSA generator without wall-clock entropy. Verify seeded output, generator state, save/resume and the original T5/MT5/UDOP cache nodes in fresh processes; unloading this Python wrapper does not replay external C++ registration.",
    ),
)


# Shared function/method adapter: only the function accepts out/input keywords;
# native method binding and invalid argument forms remain native errors.
def _make_double_multinomial(original: Any, *, allow_out: bool) -> Any:
    import torch

    @functools.wraps(original)
    def multinomial(*args, **kwargs):
        if not allow_out and not args:
            return original(*args, **kwargs)
        names = ("input", "num_samples", "replacement")
        allowed = {*names, "generator"} | ({"out"} if allow_out else set())
        if (
            len(args) > 3
            or set(kwargs) - allowed
            or set(names[: len(args)]) & set(kwargs)
        ):
            return original(*args, **kwargs)
        values = {**dict(zip(names, args, strict=False)), **kwargs}
        probability: Any = values.get("input")
        count = values.get("num_samples")
        generator = values.get("generator")
        out = values.get("out")
        if not (
            type(probability) in (torch.Tensor, torch.nn.Parameter)
            and probability.device.type == "musa"
            and probability.dtype == torch.float64
            and probability.ndim in (1, 2)
            and probability.numel() > 0
            and type(count) is int
            and count > 0
            and probability.shape[-1] <= 2**24
            and type(values.get("replacement", False)) is bool
            and (values.get("replacement", False) or count <= probability.shape[-1])
            and (
                generator is None
                or (
                    getattr(getattr(generator, "device", None), "type", None) == "musa"
                    and generator.device.index in (None, probability.device.index)
                )
            )
            and (
                out is None
                or (
                    type(out) is torch.Tensor
                    and out.device == probability.device
                    and out.dtype == torch.int64
                )
            )
        ):
            return original(*args, **kwargs)
        musa = getattr(torch, "musa", None)
        if musa is not None and musa.is_current_stream_capturing():
            raise RuntimeError(
                "MUSA double multinomial host selection requires eager execution"
            )
        # The native no-replacement algorithm is an exponential race. Double
        # topk and replacement CDF kernels are missing; retain device RNG and
        # exact double weights while doing only selection arithmetic on CPU.
        host = probability.detach().cpu()
        if not bool(torch.isfinite(host).all() & (host >= 0).all()):
            raise RuntimeError(
                "probability tensor contains either `inf`, `nan` or element < 0"
            )
        if bool((host.sum(-1) <= 0).any()):
            raise RuntimeError(
                "invalid multinomial distribution (sum of probabilities <= 0)"
            )
        if values.get("replacement", False):
            # Normalize on CPU double; scale first to avoid finite-weight sum
            # overflow. Device uniform draws retain the supplied RNG stream.
            scaled = host / host.max(-1, keepdim=True).values
            cdf = scaled.cumsum(-1)
            cdf = cdf / cdf[..., -1:]
            uniform = torch.rand(
                (*host.shape[:-1], count),
                device=probability.device,
                dtype=torch.float64,
                generator=generator,
            )
            selected = torch.searchsorted(cdf, uniform.cpu(), right=True)
        else:
            noise = torch.empty_like(probability, requires_grad=False).exponential_(
                1.0, generator=generator
            )
            selected = (host / noise.cpu()).topk(count, dim=-1).indices
        result = selected.to(probability.device)
        if out is not None:
            out.resize_(result.shape)
            out.copy_(result)
            return out
        return result

    return multinomial


def replace_double_multinomial(original: Any) -> Any:
    return _make_double_multinomial(original, allow_out=True)


def replace_double_tensor_multinomial(original: Any) -> Any:
    return _make_double_multinomial(original, allow_out=False)


PATCHES += (
    AttrPatch(
        id="torch.ops.multinomial.double-selection",
        # VariableFunctions are exported after _tensor. The completed meta
        # module owns a ready torch alias before backend autoload on
        # 2.7/2.9/2.13, also when explicit install preceded the very first
        # torch import.
        target="torch._meta_registrations:torch.multinomial",
        replace=replace_double_multinomial,
        version_gates=("torch_musa >=2.7.1,<2.14",),
        rationale="Native MUSA float64 multinomial lacks double topk (without replacement) and cumulative sum (with replacement).",
        strategy="Use MUSA generator-driven exponential races without replacement and inverse CDF with replacement, computing double selection/CDF on CPU and returning MUSA int64 indices. Preserve exact input precision and out identity, reject invalid distributions before RNG, and delegate other inputs. Host copies/synchronization are limited to the missing double path.",
        upstream="torch_musa Multinomial.cpp native exponential race; vendor kuae-release-v2.1.4/v2.1.5/v2.1.6-rc1 and tested torch_musa 2.7.1; see sampling RNG report.",
        remove_when="Remove when native double topk-backed multinomial passes exact generator-state/rank and checkpoint tests without host selection.",
    ),
    AttrPatch(
        id="torch.ops.multinomial.double-tensor-selection",
        target="torch._tensor:Tensor.multinomial",
        replace=replace_double_tensor_multinomial,
        version_gates=("torch_musa >=2.7.1,<2.14",),
        rationale="Tensor.multinomial shares the native missing double topk path.",
        strategy="Apply the same exact-double exponential-race repair to the method API, preserving its lack of an out argument and all other delegation behavior.",
        upstream="PyTorch Tensor.multinomial and torch_musa Multinomial.cpp; see sampling RNG report.",
        remove_when="Remove alongside the functional double-selection repair once native double sampling passes all API/generator checks.",
    ),
)


def replace_sdpa_last_dim_layout(original: Any) -> Any:
    """Normalize feature storage using permitted, reference-accurate math."""
    import torch

    @functools.wraps(original)
    def sdpa(
        query,
        key,
        value,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
        *,
        scale=None,
        enable_gqa=False,
    ):
        args = (query, key, value, attn_mask, dropout_p, is_causal)
        kwargs = {"scale": scale, "enable_gqa": enable_gqa}
        tensors = (query, key, value)
        if not (
            all(
                type(t) is torch.Tensor and t.device.type == "musa" and t.ndim == 4
                for t in tensors
            )
            and all(
                t.device == tensors[0].device and t.dtype == tensors[0].dtype
                for t in tensors
            )
            and tensors[0].dtype in (torch.float16, torch.bfloat16, torch.float32)
            and any(t.stride(-1) != 1 for t in tensors)
        ):
            return original(*args, **kwargs)
        # A normal layout does not depend on backend flags. Keep its hot path
        # free of Python-returning torch probes under Dynamo/fullgraph.
        if not torch.backends.cuda.math_sdp_enabled():
            return original(*args, **kwargs)
        mask = attn_mask
        promote = (
            tensors[0].dtype in (torch.float16, torch.bfloat16)
            and dropout_p == 0.0
            and (
                mask is None
                or (
                    type(mask) is torch.Tensor
                    and mask.device == tensors[0].device
                    and mask.dtype in (torch.bool, tensors[0].dtype, torch.float32)
                )
            )
        )
        for index, tensor in enumerate(tensors):
            if promote:
                copied = tensor.to(
                    dtype=torch.float32, memory_format=torch.contiguous_format
                )
            elif tensor.stride(-1) != 1:
                copied = tensor.clone(memory_format=torch.contiguous_format)
            else:
                continue
            args = (*args[:index], copied, *args[index + 1 :])
        if promote:
            if mask is not None and mask.dtype != torch.bool:
                args = (*args[:3], mask.float(), *args[4:])
            with torch.autocast(device_type="musa", enabled=False):
                return original(*args, **kwargs).to(tensors[0].dtype)
        return original(*args, **kwargs)

    return sdpa


def replace_sdpa_odd_half_head(original: Any) -> Any:
    """Use permitted FP32 math for half heads unsupported by MuDNN Flash."""
    import torch

    @functools.wraps(original)
    def sdpa(
        query,
        key,
        value,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
        *,
        scale=None,
        enable_gqa=False,
    ):
        args = (query, key, value, attn_mask, dropout_p, is_causal)
        kwargs = {"scale": scale, "enable_gqa": enable_gqa}
        names = ("query", "key", "value", "attn_mask", "dropout_p", "is_causal")
        values = {**dict(zip(names, args, strict=False)), **kwargs}
        q: Any = values.get("query")
        k: Any = values.get("key")
        v: Any = values.get("value")
        mask: Any = values.get("attn_mask")
        if not (
            all(type(t) is torch.Tensor for t in (q, k, v))
            and q.device.type == "musa"
            and q.device == k.device == v.device
            and q.dtype == k.dtype == v.dtype
            and q.dtype in (torch.float16, torch.bfloat16)
            and q.ndim == k.ndim == v.ndim == 4
            and q.shape[:2] == k.shape[:2] == v.shape[:2]
            and q.shape[-1] == k.shape[-1]
            and k.shape[-2] == v.shape[-2]
            and (q.shape[-1] % 2 or v.shape[-1] % 2)
            and values.get("dropout_p", 0.0) == 0.0
            and torch.backends.cuda.math_sdp_enabled()
            and (
                mask is None
                or (
                    type(mask) is torch.Tensor
                    and mask.device == q.device
                    and mask.dtype in (torch.bool, q.dtype, torch.float32)
                )
            )
        ):
            return original(*args, **kwargs)
        for index, tensor in enumerate((q, k, v)):
            args = (*args[:index], tensor.float(), *args[index + 1 :])
        if mask is not None and mask.dtype != torch.bool:
            args = (*args[:3], mask.float(), *args[4:])
        with torch.autocast(device_type="musa", enabled=False):
            return original(*args, **kwargs).to(q.dtype)

    return sdpa


PATCHES += (
    AttrPatch(
        id="torch.ops.sdpa.unit-stride-operands",
        target="torch.nn.functional:scaled_dot_product_attention",
        replace=replace_sdpa_last_dim_layout,
        version_gates=("torch_musa >=2.7.1,<2.14",),
        rationale="Inkling supplies transposed K/V with nonunit feature stride; MuDNN Flash fails Validate k stride.",
        strategy="When Math is allowed, normalize nonunit feature strides of plain four-dimensional MUSA operands. Zero-dropout half inputs and additive masks use FP32 math to avoid native BF16 all-blocked-row NaNs; restore output dtype and locally disable autocast. Preserve exact mask values and explicit Flash-only requests.",
        upstream="PyTorch v2.7.1 SDPA operand layout contract; torch_musa kuae-release-v2.1.4/v2.1.5/v2.1.6-rc1 SDP.cpp; captured Inkling K/V stride [1600,800,1,50].",
        remove_when="Remove when native SDPA supports transposed feature storage with independent output/gradient equivalence and original Inkling tests pass without copying.",
    ),
    AttrPatch(
        id="torch.ops.sdpa.odd-half-head-math",
        target="torch.nn.functional:scaled_dot_product_attention",
        replace=replace_sdpa_odd_half_head,
        version_gates=("torch_musa >=2.7.1,<2.10.0",),
        rationale="MuDNN Flash rejects odd head widths (SAM 9; SeamlessM4T/PP-FormulaNet 3). A pad-to-64 candidate failed the independent SAM gradient reference.",
        strategy="For plain four-dimensional half/bfloat16 Q/K/V with an odd QK or V width, zero dropout and Math permitted, execute native SDPA with FP32 operands/additive mask and local autocast disabled, then restore output dtype. Preserve exact mask values and scale. Never change explicit Flash-only selection or retry errors.",
        upstream="PyTorch v2.7.1 math SDPA FP32-intermediate contract; vendor SDP selectors audited across three local releases; real odd-width inputs and CPU double gradients recorded in the 2026-10-09 report.",
        remove_when="Remove when native half odd-head selection/execution passes independent gradients, autocast and all recorded model nodes without promotion.",
    ),
)


def replace_sdpa_empty_additive_rows(original: Any) -> Any:
    """Preserve safe-softmax zeros for finite operands and empty mask rows."""
    import math

    import torch

    @functools.wraps(original)
    def sdpa(
        query,
        key,
        value,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
        *,
        scale=None,
        enable_gqa=False,
    ):
        args = (query, key, value, attn_mask, dropout_p, is_causal)
        kwargs = {"scale": scale, "enable_gqa": enable_gqa}
        names = ("query", "key", "value", "attn_mask", "dropout_p", "is_causal")
        values = {**dict(zip(names, args, strict=False)), **kwargs}
        q: Any = values.get("query")
        k: Any = values.get("key")
        v: Any = values.get("value")
        mask: Any = values.get("attn_mask")
        if not (
            all(type(t) in (torch.Tensor, torch.nn.Parameter) for t in (q, k, v, mask))
            and q.device.type == "musa"
            and q.device == k.device == v.device == mask.device
            and q.dtype == k.dtype == v.dtype == mask.dtype
            and q.dtype in (torch.float32, torch.float16, torch.bfloat16)
            and q.ndim == k.ndim == v.ndim == mask.ndim == 4
            and q.shape[:2] == k.shape[:2] == v.shape[:2]
            and k.shape[-2] == v.shape[-2]
            and q.shape[-1] == k.shape[-1]
            and all(t.numel() > 0 for t in (q, k, v))
            and values.get("is_causal", False) is False
            and all(
                old in (1, new)
                for old, new in zip(
                    mask.shape, (*q.shape[:3], k.shape[-2]), strict=True
                )
            )
        ):
            return original(*args, **kwargs)
        scale = values.get("scale")
        if scale is not None and (
            type(scale) not in (int, float) or not math.isfinite(scale)
        ):
            return original(*args, **kwargs)
        factor = math.sqrt(max(1.0, abs(scale))) if scale is not None else 1.0
        if factor > torch.finfo(torch.float32).max:
            return original(*args, **kwargs)
        empty = torch.isneginf(mask).all(dim=-1, keepdim=True)
        # Invalid Q/K/V must not become apparently valid zeros. These are
        # device reductions, not host branches or data-dependent retries.
        finite = torch.isfinite(q).all(dim=-1, keepdim=True)
        finite = finite & torch.isfinite(k).all(dim=(-2, -1), keepdim=True)
        finite = finite & torch.isfinite(v).all(dim=(-2, -1), keepdim=True)
        # A finite input may still overflow QK. Do not hide that invalid
        # calculation behind a zero result. This conservative FP32 bound also
        # covers the original scale and the math kernel's prescaling.
        query_bound = q.abs().amax(dim=-1, keepdim=True).float() * factor
        key_bound = k.abs().amax(dim=(-2, -1), keepdim=True).float() * factor
        finite = finite & torch.isfinite(query_bound * key_bound * q.shape[-1])
        empty = empty & finite
        safe_mask = mask.expand(*q.shape[:3], k.shape[-2]).masked_fill(empty, 0.0)
        # Empty queries need no dot product. Zeroing them also prevents a
        # half-precision native intermediate from overflowing before the
        # masked zero gradient reaches the original query.
        safe_query = q.masked_fill(empty, 0.0)
        args = (safe_query, *args[1:])
        args = (*args[:3], safe_mask, *args[4:])
        return original(*args, **kwargs).masked_fill(empty, 0.0)

    return sdpa


# Innermost SDPA repair: outer layout/dtype/broadcast decisions still observe
# the caller's original mask metadata before this value-level transformation.
PATCHES = (
    AttrPatch(
        id="torch.ops.sdpa.empty-additive-rows",
        target="torch.nn.functional:scaled_dot_product_attention",
        replace=replace_sdpa_empty_additive_rows,
        version_gates=("torch_musa >=2.7.1,<2.10.0",),
        rationale="MuDNN math returns NaN for all-negative-infinity additive mask rows, contaminating Parakeet/Nemotron padding despite finite Q/K/V; CPU SDPA safe-softmax returns zero.",
        strategy="For plain four-dimensional matching-device/dtype MUSA attention, make only all--inf mask rows with finite operands safe for the original kernel, then zero their outputs and gradients. Preserve finite biases, nonfinite operands, scale, backend and dropout arguments; use device reductions without host synchronization or retries. Install inside metadata-based SDPA wrappers.",
        upstream="PyTorch v2.7.1 _safe_softmax in aten/native/transformers/attention.cpp; torch_musa three audited vendor releases' MuDNN math path; original Parakeet relative-bias input.",
        remove_when="Remove when native additive-empty-row output/gradient, invalid-input and original speech-model tests pass without the transformation.",
    ),
) + PATCHES


def replace_sdpa_fp32_decode(original: Any) -> Any:
    """Decompose the defective single-query FP32 additive-mask math path."""
    import math

    import torch

    @functools.wraps(original)
    def sdpa(
        query,
        key,
        value,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
        *,
        scale=None,
        enable_gqa=False,
    ):
        tensors = (query, key, value, attn_mask)
        if not (
            all(type(t) in (torch.Tensor, torch.nn.Parameter) for t in tensors)
            and query.device.type == "musa"
            and all(
                t.device == query.device
                and t.dtype == torch.float32
                and t.ndim == 4
                and t.layout == torch.strided
                for t in tensors
            )
            and query.shape[:2] == key.shape[:2] == value.shape[:2]
            and query.shape[-2] == 1
            and query.shape[-1] == key.shape[-1]
            and key.shape[-2] == value.shape[-2]
            and all(t.numel() > 0 for t in (query, key, value))
            and all(
                old in (1, new)
                for old, new in zip(
                    attn_mask.shape, (*query.shape[:3], key.shape[-2]), strict=True
                )
            )
            and type(dropout_p) in (int, float)
            and dropout_p == 0.0
            and is_causal is False
            and enable_gqa is False
            and (
                scale is None or (type(scale) in (int, float) and math.isfinite(scale))
            )
            and torch.backends.cuda.math_sdp_enabled()
            and not torch.is_autocast_enabled("musa")
        ):
            return original(
                query,
                key,
                value,
                attn_mask,
                dropout_p,
                is_causal,
                scale=scale,
                enable_gqa=enable_gqa,
            )
        # Match ATen math SDPA's split scaling to avoid a premature QK overflow.
        scaling = query.shape[-1] ** -0.5 if scale is None else scale
        factor = math.sqrt(abs(scaling))
        scores = (
            (query * math.copysign(factor, scaling)) @ (key * factor).transpose(-2, -1)
        ) + attn_mask
        # Safe softmax: all -inf rows produce zero values and gradients; NaNs
        # in nonempty rows remain visible. Do not consume dropout RNG.
        empty = torch.isneginf(scores).all(dim=-1, keepdim=True)
        probabilities = scores.masked_fill(empty, 0.0).softmax(dim=-1)
        probabilities = probabilities.masked_fill(empty, 0.0)
        return probabilities @ value

    return sdpa


PATCHES += (
    AttrPatch(
        id="torch.ops.sdpa.fp32-single-query-math",
        target="torch.nn.functional:scaled_dot_product_attention",
        replace=replace_sdpa_fp32_decode,
        version_gates=("torch_musa >=2.7.1,<2.10.0",),
        rationale="MuDNN FP32 additive-mask SDPA corrupts some single-token decode outputs (captured Pix2Struct Q=[12,4,1,3], K=[12,4,12,3], max error 1.01 versus CPU); contiguous operands and feature padding do not repair it.",
        strategy="For plain matching-head 4D FP32 MUSA operands, one query, a broadcastable 4D FP32 additive mask, zero dropout, no GQA/causal/autocast and Math permitted, use split-scale matmul, additive mask, safe softmax and matmul. Preserve mask gradients, TF32 policy, RNG and forced backend rejection; delegate all other calls without retry.",
        upstream="ATen v2.7.1/v2.7.1-rc5 attention.cpp math SDPA and torch_musa kuae-release-v2.1.4/v2.1.5/v2.1.6-rc1 MuDNNMathSDPAFwd audited; exact tested runtime only. See TRANSFORMERS_MUSA_SDPA_DECODE_2026-10-10.md.",
        remove_when="Remove when native single-query FP32 additive-mask SDPA matches CPU double forward/gradients and Pix2Struct cache/no-cache generation without this repair.",
    ),
)


def replace_sdpa_degenerate_mask_stride(original: Any) -> Any:
    """Re-lay degenerate additive masks MuDNN rejects, without copying data."""
    import torch

    @functools.wraps(original)
    def sdpa(
        query,
        key,
        value,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
        *,
        scale=None,
        enable_gqa=False,
    ):
        if (
            type(attn_mask) is torch.Tensor
            and attn_mask.device.type == "musa"
            and attn_mask.dtype in (torch.float32, torch.float16, torch.bfloat16)
            and attn_mask.ndim == 4
            and attn_mask.shape[-1] == 1
            and attn_mask.shape[-2] == 1
            and (attn_mask.stride()[-1] > 1 or attn_mask.stride()[-2] > 1)
            and attn_mask.is_contiguous()
        ):
            # A permute chain can leave size-1 trailing dims with over-long
            # strides. is_contiguous() ignores size-1 dim strides, so
            # contiguous() is a no-op and the layout reaches muDNN verbatim.
            # view() re-lays the same storage zero-copy: values, shape and
            # dtype are identical (probed torch.equal, outputs bitwise equal).
            attn_mask = attn_mask.view(-1).view(attn_mask.shape)
        return original(
            query,
            key,
            value,
            attn_mask,
            dropout_p,
            is_causal,
            scale=scale,
            enable_gqa=enable_gqa,
        )

    return sdpa


PATCHES += (
    AttrPatch(
        id="torch.ops.sdpa.degenerate-mask-stride",
        target="torch.nn.functional:scaled_dot_product_attention",
        replace=replace_sdpa_degenerate_mask_stride,
        version_gates=("torch_musa >=2.13,<2.14",),
        rationale=(
            "MuDNN v3500 math and Flash SDPA reject a 4-D additive float mask of "
            "shape (1,H,1,1) whose trailing size-1 dims carry over-long strides "
            "(4,1,4,4): RunMath MUDNN failed in "
            "mudnnScaledDotProductAttentionMathForwardGetWorkspaceSize, reason "
            "'Internal error 4d mask shape', and GetFlashFwdWorkspaceSizeV2 fails "
            "the same layout in half precision. T5 position_bias's "
            "permute([2,0,1]).unsqueeze(0) produces exactly that when the beam "
            "decode step has T=S=1. PyTorch SDPA is stride-agnostic, so ATen "
            "passes the layout to muDNN unchanged and .contiguous() cannot "
            "repair it."
        ),
        strategy=(
            "For plain MUSA 4-D fp32/fp16/bf16 additive masks whose trailing two "
            "dims are size 1 with over-long strides and view-compatible storage, "
            "re-express the mask with view(-1).view(shape): zero copy, values, "
            "shape and dtype identical, only the layout is normalized. Bool "
            "masks, other shapes, normal layouts and every other argument pass "
            "through unchanged. Installed outermost so inner SDPA wrappers "
            "observe the normalized layout."
        ),
        upstream=(
            "PyTorch v2.7.1/v2.9.0.post1/v2.13.0.post1 ATen SDPA signature and "
            "stride-agnostic additive-mask contract audited; transformers "
            "v5.17.0 modeling_t5.py compute_bias permute chain; torch_musa "
            "2.13.0.post1 muDNN v3500 reproduction with captured operands (mask "
            "(1,4,1,1) stride (4,1,4,4); 33 BLIP-2/T5 beam-suite failures)."
        ),
        remove_when=(
            "Remove when a later vendor build executes the degenerate "
            "over-long-stride mask layout natively; verify by replaying the T5 "
            "permute chain with this patch disabled."
        ),
    ),
)


def _ceil_crop_pool2d_pair(value: Any) -> tuple[int, int] | None:
    """Normalize a pooling size argument to an (h, w) pair of ints, else None."""
    if isinstance(value, int) and not isinstance(value, bool):
        return (value, value)
    if isinstance(value, (tuple, list)):
        if len(value) == 1 and isinstance(value[0], int):
            return (value[0], value[0])
        if len(value) == 2 and all(
            isinstance(v, int) and not isinstance(v, bool) for v in value
        ):
            return (value[0], value[1])
    return None


def _ceil_crop_pool2d_kernel(
    torch: Any,
    input: Any,
    kernel_size: Any,
    stride: Any,
    padding: Any,
    dilation: Any,
) -> tuple[int, int] | None:
    """Crop a ceil-mode pooling kernel MuDNN falsely rejects, or None.

    muDNN v3500 validates pooling output dims with the floor formula even
    when ceil_mode=True. A window that overruns the input by less than one
    stride (k - s < H < k) is legal under PyTorch ceil semantics -- output
    dim 1, window start 0 covering exactly [0, H) -- but its floor output is
    0, so Pooling::Run rejects it with INVALID_PARAMETER even though the
    kernel computes the correct result for that window. Cropping that dim's
    kernel to H keeps the effective window identical (ceil-mode pooling
    never counts the out-of-bounds overrun) while both formulas then yield
    1. Dims whose window fits (H >= k) or overruns by a full stride or more
    (H <= k - s, invalid in PyTorch too) are left alone.
    """
    if type(input) is not torch.Tensor or input.ndim != 4:
        return None
    if input.device.type != "musa":
        return None
    if input.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        return None
    k = _ceil_crop_pool2d_pair(kernel_size)
    s = _ceil_crop_pool2d_pair(kernel_size if stride is None else stride)
    p = _ceil_crop_pool2d_pair(padding)
    d = _ceil_crop_pool2d_pair(dilation)
    if k is None or s is None or p is None or d is None:
        return None
    if p != (0, 0) or d != (1, 1):
        return None
    cropped = []
    for size, dim_k, dim_s in zip(input.shape[-2:], k, s, strict=True):
        cropped.append(int(size) if dim_k - dim_s < size < dim_k else dim_k)
    if tuple(cropped) == k:
        return None
    return (cropped[0], cropped[1])


def replace_avg_pool2d_ceil_window_crop(original: Any) -> Any:
    """Crop MuDNN's falsely rejected ceil windows to the input extent."""
    import torch

    @functools.wraps(original)
    def avg_pool2d(
        input,
        kernel_size,
        stride=None,
        padding=0,
        ceil_mode=False,
        count_include_pad=True,
        divisor_override=None,
    ):
        if ceil_mode:
            new_kernel = _ceil_crop_pool2d_kernel(
                torch, input, kernel_size, stride, padding, 1
            )
            if new_kernel is not None:
                kernel_size = new_kernel
        return original(
            input,
            kernel_size,
            stride,
            padding,
            ceil_mode,
            count_include_pad,
            divisor_override,
        )

    return avg_pool2d


def replace_max_pool2d_ceil_window_crop(original: Any) -> Any:
    """Crop MuDNN's falsely rejected ceil windows to the input extent."""
    import torch

    @functools.wraps(original)
    def max_pool2d(
        input,
        kernel_size,
        stride=None,
        padding=0,
        dilation=1,
        ceil_mode=False,
        return_indices=False,
    ):
        if ceil_mode and not return_indices:
            new_kernel = _ceil_crop_pool2d_kernel(
                torch, input, kernel_size, stride, padding, dilation
            )
            if new_kernel is not None:
                kernel_size = new_kernel
        return original(
            input,
            kernel_size,
            stride,
            padding,
            dilation,
            ceil_mode,
            return_indices,
        )

    return max_pool2d


PATCHES += (
    AttrPatch(
        id="torch.ops.avg-pool2d-ceil-window-crop",
        target="torch.nn.functional:avg_pool2d",
        replace=replace_avg_pool2d_ceil_window_crop,
        version_gates=("torch_musa >=2.13,<2.14",),
        rationale=(
            "MuDNN v3500 Pooling::Run validates output dims with the floor "
            "formula even for ceil_mode=True, so a window overrunning the "
            "input by less than one stride (k - s < H < k) -- legal under "
            "PyTorch ceil semantics, output dim 1 with window start 0 "
            "covering [0, H) -- computes a floor output of 0 and is rejected "
            "with INVALID_PARAMETER 'Pooling output shape must be positive' "
            "although the kernel result is correct. transformers v5.17.0 "
            "align/efficientnet poolers (nn.AvgPool2d(hidden_dim=64, "
            "ceil_mode=True) over (B, 64, 8, 8) from image_size=32 configs) "
            "hit exactly that: 43 model-test failures (EfficientNetModelTest "
            "15, AlignVisionModelTest 14, AlignModelTest 14), including "
            "gradient-bearing save/load and training cases."
        ),
        strategy=(
            "For plain MUSA 4-D float32/float16/bfloat16 tensors with "
            "ceil_mode, padding 0 and a per-dim false-rejection window "
            "(k - s < H < k), crop that dim's kernel to H: the effective "
            "window [0, H) is unchanged (ceil-mode pooling never counts the "
            "out-of-bounds overrun; probed bitwise-equal on CPU across "
            "avg/max, dtypes and rectangle kernels) and both output formulas "
            "then yield 1. stride, count_include_pad and divisor_override "
            "pass through unchanged (padding 0 makes count_include_pad "
            "inert; divisor_override fixes the same denominator on both "
            "sides). Windows that fit (H >= k), overruns of a full stride "
            "or more (H <= k - s, invalid in PyTorch too), padded calls, "
            "other dtypes, non-4-D inputs and every non-MUSA device pass "
            "through untouched."
        ),
        upstream=(
            "PyTorch v2.13.0.post1 F.avg_pool2d (direct torch._C._nn."
            "avg_pool2d binding) signature audited against v2.7.1 and "
            "v2.9.0.post1 sources; transformers v5.17.0 modeling_align.py "
            "and modeling_efficientnet.py poolers; torch_musa 2.13.0.post1 "
            "muDNN v3500 reproduction: H=8 k=64 s=64 false rejection, "
            "H=65/100/128/129 k=7 ceil-correct control, CPU bitwise-equal "
            "crop equivalence, and musa end-to-end equal outputs (fp16/bf16 "
            "bitwise; fp32 within device summation order, 6e-11..4e-09 for "
            "large kernels)."
        ),
        remove_when=(
            "Remove when a later vendor build validates ceil-mode pooling "
            "with the ceil formula; verify by replaying AvgPool2d(64, "
            "ceil_mode=True) over an 8x8 MUSA input with the patch disabled."
        ),
    ),
    AttrPatch(
        id="torch.ops.max-pool2d-ceil-window-crop",
        target="torch.nn.functional:max_pool2d",
        replace=replace_max_pool2d_ceil_window_crop,
        version_gates=("torch_musa >=2.13,<2.14",),
        rationale=(
            "Same muDNN v3500 floor-formula validation as the avg-pool2d "
            "variant: ceil-mode max windows overrunning the input by less "
            "than one stride are falsely rejected with INVALID_PARAMETER "
            "'Pooling output shape must be positive'. transformers v5.17.0 "
            "align poolers select nn.MaxPool2d(hidden_dim=64, "
            "ceil_mode=True) for pooler_activation='max', producing the same "
            "(B, 64, 8, 8) false rejection in the align model tests."
        ),
        strategy=(
            "Same per-dim kernel crop as the avg-pool2d variant, restricted "
            "further: dilation must be 1 (dilated overruns have different "
            "window arithmetic) and return_indices calls pass through "
            "uncropped -- the no-indices path is the only probed one. All "
            "other arguments and every non-triggering call pass through "
            "unchanged."
        ),
        upstream=(
            "PyTorch v2.13.0.post1 F.max_pool2d (boolean_dispatch wrapper, "
            "arg_index 6, positional return_indices) signature audited "
            "against v2.7.1 and v2.9.0.post1 sources; torch_musa 2.13.0.post1 "
            "muDNN v3500 reproduction with max pooling over the same "
            "false-rejection window family; CPU bitwise-equal crop "
            "equivalence and musa end-to-end bitwise-equal max outputs."
        ),
        remove_when=(
            "Remove when a later vendor build validates ceil-mode max "
            "pooling with the ceil formula; verify by replaying MaxPool2d(64, "
            "ceil_mode=True) over an 8x8 MUSA input with the patch disabled."
        ),
    ),
)


def replace_index_put_capture(original: Any) -> Any:
    """Serve MUSA stream capture with the capture-compatible index kernel.

    torch_musa's IndexPut (2.13.0.post1-line build ea6d1ac) selects
    ``at::native::index_put_with_sort_stub`` whenever deterministic
    algorithms are enabled; that muDNN Fill/Concat/Unary route fails
    inside MUSA stream capture with muDNN error 901, and the failure
    state sticks for the whole process so every later capture dies with
    "previous error during capture". The plain ``index_put_stub`` route
    is capture-compatible and replays to the eager deterministic
    reference values. Kernel-route selection happens on the host at
    capture time, so disabling the flag only around the original call
    inside the capture context records the capture-compatible route into
    the graph while eager deterministic calls (and the global flag
    afterwards) stay untouched. Python packet-level calls of
    ``torch.ops.aten.index_put_`` (the inductor Runner form) are
    intercepted; C++ sugared assignment ``tensor[indices] = values``,
    pre-bound packet references and ``.default``/named OpOverload forms
    keep native dispatch.

    The replacement is an OpOverloadPacket subclass instance, not a
    plain function: importing torch_musa runs torch.distributed.tensor
    auto_register_op_variants, which consumes the in-place packet
    protocol (overloads(), overload attribute lookups), and downstream
    code isinstance-checks packets (torch_musa._inductor fallback
    registration, dtensor pointwise discovery). A function replacement
    breaks those lookups, the first torch_musa import fails and is
    cleaned out of sys.modules while the registered torch.musa attribute
    stays behind, so the retry raises "runtime module of 'musa' has
    already been registered" inside frameworks that import torchada
    (ms-swift).
    """
    import torch
    from torch._ops import _P, _T, OpOverloadPacket

    class _CaptureSafeIndexPutPacket(OpOverloadPacket):
        """Packet-protocol-preserving proxy; only ``__call__`` is overridden.

        ``__init__`` forwards the original packet's qualified name, op
        handle and overload names to ``super().__init__``, so
        ``overloads()``, OpOverload resolution, ``hash``, ``__deepcopy__``
        identity and ``isinstance`` behaviour all run native upstream
        code paths.
        """

        def __init__(self) -> None:
            super().__init__(
                original._qualified_op_name,
                original.__name__,
                original.op,
                list(original._overload_names),
            )

        # Positional-only self plus *args/**kwargs mirrors the upstream
        # packet __call__ (torch/_ops.py) verbatim, including the PEP 612
        # ParamSpec/TypeVar annotations defined in torch._ops: the class
        # inherits OpOverloadPacket's Generic[_P, _T] parameterization,
        # and positional-only self avoids colliding with aten arguments
        # actually named "self". Delegation goes to the captured original
        # packet instance, so the torchbind dispatch branch inside
        # upstream __call__ stays upstream code.
        def __call__(self, /, *args: _P.args, **kwargs: _P.kwargs) -> _T:
            if not torch.are_deterministic_algorithms_enabled():
                return original(*args, **kwargs)
            musa = getattr(torch, "musa", None)
            capturing = (
                getattr(musa, "is_current_stream_capturing", None)
                if musa is not None
                else None
            )
            if capturing is None or not capturing():
                return original(*args, **kwargs)
            prev = torch.are_deterministic_algorithms_enabled()
            try:
                torch.use_deterministic_algorithms(False)
                return original(*args, **kwargs)
            finally:
                torch.use_deterministic_algorithms(prev)

        # ops.py 的 PEP 563 future import 把上面的注解字符串化，而
        # torch/_ops.py 没有该 import：父类 __call__ 的注解是求值后的
        # 对象。物化成真实对象，使 inspect.signature 与父类逐字一致，
        # 也让 typing.get_type_hints 不必 eval 工厂闭包里的 _P/_T 名字。
        __call__.__annotations__ = {
            "args": _P.args,
            "kwargs": _P.kwargs,
            "return": _T,
        }

    return _CaptureSafeIndexPutPacket()


PATCHES += (
    AttrPatch(
        id="torch.ops.index-put.capture-deterministic",
        target="torch:ops.aten.index_put_",
        replace=replace_index_put_capture,
        version_gates=("torch_musa >=2.13,<2.14",),
        rationale=(
            "torch_musa 2.13.0.post1-line build ea6d1ac dispatches IndexPut "
            "to at::native::index_put_with_sort_stub whenever "
            "torch.use_deterministic_algorithms(True) is active "
            "(torch_musa/csrc/aten/ops/TensorShape.cpp:277); that muDNN "
            "Fill/Concat/Unary route raises muDNN error 901 inside MUSA "
            "stream capture and the error state sticks for the process, "
            "poisoning every later capture. transformers 5.17.0 "
            "NemotronHModelTest.setUp enables deterministic algorithms and "
            "its generate-compilation test drives an inductor Runner that "
            "calls aten.index_put_ inside musagraphify capture: that test "
            "fails first and 3315 later tests in the same shard then die "
            "with 'previous error during capture'. The non-deterministic "
            "index_put_stub route is capture-compatible, and replay values "
            "match the eager deterministic reference."
        ),
        strategy=(
            "AttrPatch the ops.aten.index_put_ leaf through the torch "
            "root module: require_attr walks the dotted attr path, "
            "triggering _OpNamespace lazy resolution that caches the "
            "packet in the aten namespace instance __dict__, and the "
            "engine setattr()s the wrapper on that instance. The owner is "
            "the torch root module rather than torch._ops because "
            "resolving an ops packet runs torch/_ops.py _get_packet, "
            "which reaches torch.jit; the torch._ops after-exec boundary "
            "fires while the torch root module is still _initializing "
            "and torch.jit is absent, so require_attr raises there "
            "(fast-tests activation caught this timing failure before "
            "device acceptance). The torch root module boundary (import "
            "trigger) and late application (already-imported trigger) "
            "both run with torch fully initialized. The replacement is an "
            "OpOverloadPacket subclass instance, not a plain function: "
            "plain functions break the packet protocol that the "
            "torch_musa import chain consumes — torch.distributed.tensor "
            "auto_register_op_variants calls overloads() on the in-place "
            "packet and resolves overload attributes, and torch_musa "
            "._inductor fallback registration plus dtensor pointwise "
            "discovery isinstance-check packets — which failed the first "
            "torch_musa import mid-exec; Python import cleanup removed "
            "sys.modules['torch_musa'] while the already-set torch.musa "
            'attribute stayed, so the torchada retry raised "runtime '
            "module of 'musa' has already been registered\" (probed in "
            "/tmp/tma-upstream-1202: ip_act_first_fail.py, logs "
            "act_first_B.log / act_first_C.log). The subclass forwards "
            "the original packet's qualified name, op handle and "
            "overload names to super().__init__, so overloads(), "
            "OpOverload resolution, hash, __deepcopy__ identity and "
            "isinstance behaviour run native upstream code; only "
            "__call__ is overridden, keeping the upstream packet "
            "__call__ pass-through signature (positional-only self, "
            "*args, **kwargs) and delegating to the captured original "
            "packet so the torchbind dispatch branch stays upstream "
            "behaviour. Deterministic algorithms off, torch.musa absent or "
            "without the capture probe, or no active capture: delegate to "
            "the captured packet untouched. Only inside an active MUSA "
            "stream capture with determinism on, save the flag, disable it "
            "around the original call and restore it in a finally block: "
            "host-side route selection happens at capture time, so the "
            "graph records the capture-compatible kernel while eager "
            "deterministic calls keep the deterministic route and the "
            "global flag is restored even on original-call exceptions, "
            "which propagate unchanged. Duplicate-index write order inside "
            "captures follows the non-deterministic kernel (measured "
            "identical for the recorded Runner shapes)."
        ),
        upstream=(
            "torch torch/_ops.py _OpNamespace lazy resolution cached in the "
            "namespace instance __dict__ (resolve path _get_packet calls "
            "torch.jit._builtins._register_builtin, unavailable while the "
            "torch root module is still _initializing: the torch._ops "
            "module exec boundary fires there, the torch root module "
            "boundary does not — probed live and via tests/test_activation.py); torch_musa "
            "2.13.0.post1+ea6d1ac csrc/aten/ops/TensorShape.cpp:277,285 "
            "deterministic dispatch (local vendor build; upstream tags "
            "2.9.1.post1, 2.11.0.post1, 2.11.0.post2 and 2.13.0.post1 were "
            "fetched and audited without the deterministic branch, so the "
            "defect is specific to post-tag 2.13-line builds; 2.7.1 and "
            "2.9.0 tag sources were unreachable); torch_musa "
            "musa_graph/graphs.py:12 is_current_stream_capturing present in "
            "every audited tag; transformers v5.17.0 "
            "tests/models/nemotron_h/test_modeling_nemotron_h.py setUp; "
            "experiment chain /tmp/tma-upstream-1202 (v1-v10 plus warp7-19b "
            "poison-window bisection, ip_harness_probe.py mount probe); "
            "packet-protocol chain — torch torch/_ops.py:1166-1290 "
            "OpOverloadPacket (four-argument __init__, pass-through "
            "__call__, __getattr__ resolving overloads through the "
            "torch._C schema layer independently of _overload_names, "
            "overloads() enumerating _overload_names), torch "
            "torch/distributed/tensor/_ops/autogen.py:120,243 consume "
            "packet.overloads() during auto_register_op_variants, torch "
            "torch/distributed/tensor/_ops/_pointwise_ops.py:564 and "
            "torch_musa _inductor/_aten_fallback.py:47 isinstance-check "
            "packets, torchada cuda/__init__.py:160 bare except hides the "
            "first mid-import failure while _platform.py:80-85 only "
            "catches ImportError so the double-registration retry "
            "surfaces (ip_act_first_fail.py, logs act_first_B.log / "
            "act_first_C.log)."
        ),
        remove_when=(
            "Remove once a vendor build executes the deterministic "
            "index_put_with_sort route inside MUSA stream capture; verify "
            "by capturing aten.index_put_ with determinism enabled and "
            "this patch disabled."
        ),
    ),
)


def _triangular_substitution(
    torch: Any, A: Any, B: Any, *, upper: bool, unitriangular: bool
) -> Any:
    """Row-wise forward/back substitution for left triangular solves.

    Sequential in the solved dimension, batched over leading dims, and
    built from plain differentiable torch ops so backward flows. ``acc``
    keeps the solved rows in natural order (prepend for upper, append for
    lower) so each row's off-diagonal dot lines up with the matching
    columns of A.
    """
    n = A.shape[-1]
    acc = None
    for i in (range(n - 1, -1, -1) if upper else range(n)):
        row = B[..., i : i + 1, :]
        if acc is not None:
            columns = A[..., i, i + 1 :] if upper else A[..., i, :i]
            row = row - columns.unsqueeze(-2) @ acc
        if not unitriangular:
            row = row / A[..., i : i + 1, i : i + 1]
        acc = (
            row
            if acc is None
            else (
                torch.cat((row, acc), dim=-2)
                if upper
                else torch.cat((acc, row), dim=-2)
            )
        )
    return B.clone() if acc is None else acc


def replace_solve_triangular(original: Any) -> Any:
    """Serve left CPU triangular solves on LAPACK-less torch builds.

    The audited 2.13 mirror torch build compiles without LAPACK: CPU GEMM
    works, but every torch.linalg.solve_triangular raises "requires
    compiling PyTorch with BLAS", so transformers' GDN chunk torch bodies,
    which solve a per-chunk triangular system on CPU, crash mid-forward.
    The factory probes the captured original with a 2x2 lower solve: a
    working native build actively declines (None), and an unrelated
    RuntimeError propagates. The wrapper keeps torch's signature and
    serves only out-less left solves on plain dense CPU float A/B pairs
    with a square A, matching batch dimensions and a matrix-shaped B (no
    broadcast), via row-wise substitution over the already-solved rows
    (batched matmul, diagonal division, out-of-place accumulation), so
    backward flows; unitriangular skips the diagonal division and a
    singular diagonal yields inf/nan. 1-D B (native rejects it before the
    BLAS check), out=, right-side, subclass, non-float, broadcast or
    non-CPU calls pass through to the captured original and reproduce its
    behavior.
    """
    import torch

    try:
        original(torch.tril(torch.ones(2, 2)), torch.eye(2), upper=False)
        # Native CPU triangular solve works: nothing to repair.
        return None
    except RuntimeError as error:
        if "BLAS" not in str(error):
            raise

    @functools.wraps(original)
    def solve_triangular(A, B, *, upper, left=True, unitriangular=False, out=None):
        if (
            out is None
            and left
            and type(A) is torch.Tensor
            and type(B) is torch.Tensor
            and A.device.type == "cpu"
            and B.device.type == "cpu"
            and A.dtype in (torch.float32, torch.float64, torch.float16, torch.bfloat16)
            and A.dtype == B.dtype
            and A.ndim >= 2
            and A.shape[-1] == A.shape[-2]
            and B.ndim == A.ndim
            and B.shape[-2] == A.shape[-1]
            and B.shape[:-2] == A.shape[:-2]
        ):
            return _triangular_substitution(
                torch, A, B, upper=upper, unitriangular=unitriangular
            )
        return original(
            A, B, upper=upper, left=left, unitriangular=unitriangular, out=out
        )

    return solve_triangular


PATCHES += (
    AttrPatch(
        id="torch.linalg.solve-triangular.cpu-fallback",
        target="torch.linalg:solve_triangular",
        replace=replace_solve_triangular,
        version_gates=("torch_musa >=2.13,<2.14",),
        rationale=(
            "The audited 2.13 mirror torch build (2.13.0.post1, "
            "USE_EIGEN_FOR_BLAS=ON without USE_LAPACK/USE_MKL) serves CPU "
            "GEMM but every torch.linalg.solve_triangular raises "
            "'requires compiling PyTorch with BLAS'. transformers 5.17.0's "
            "GDN chunk torch bodies call it once per chunk on CPU, so "
            "CPU-device model tests (qwen3_next training-overfit and the "
            "GDN family) crash mid-forward before any assertion runs."
        ),
        strategy=(
            "The factory probes the captured original with a 2x2 lower "
            "solve: a working native build returns None (active decline) "
            "and unrelated errors propagate. Otherwise wrap with torch's "
            "exact signature and serve only out-less left solves on plain "
            "dense CPU float32/64/16/bfloat16 A/B pairs with a square A, "
            "matrix-shaped B and exactly matching (non-broadcast) batch "
            "dimensions: row-by-row substitution built from sliced rows, "
            "one batched matmul against the already-solved rows, diagonal "
            "division (skipped when unitriangular) and out-of-place "
            "torch.cat accumulation, so autograd flows and in-place "
            "version counters are untouched. 1-D B, out=, right-side "
            "solves, subclasses, other dtypes, broadcasts, non-CPU "
            "devices and every other shape pass through to the captured "
            "original and reproduce native behavior, including native's "
            "rejection of 1-D B before the BLAS check."
        ),
        upstream=(
            "pytorch 2.13.0.post1 editable mirror "
            "(/opt/build/py312/pytorch, build fingerprint "
            "USE_EIGEN_FOR_BLAS=ON, no USE_LAPACK, USE_MKL=OFF), "
            "reproduced in a bare python process without the adaptor: CPU "
            "matmul works while the 2x2 probe raises the BLAS "
            "RuntimeError; torch/linalg/__init__.py binds the C builtin "
            "_linalg.linalg_solve_triangular with signature (A, B, *, "
            "upper, left=True, unitriangular=False, out=None) and rejects "
            "1-D B before the BLAS check ('The input tensor B must have "
            "at least 2 dimensions.', probed live). transformers 5.17.0 "
            "GDN family chunk torch bodies "
            "(modeling_qwen3_next.py:472 solve_triangular(ut_system, "
            "v_beta, upper=False, unitriangular=True) plus the qwen3_5, "
            "qwen3_5_moe, qwen4_exp, olmo_hybrid and modular twins) are "
            "left solves with matching batch dims. The earlier "
            "2.7.1/2.9.0.post1 rounds' CPU GDN chunk acceptance exercised "
            "native solve_triangular successfully, so the gate starts at "
            "the 2.13 mirror line; <2.14 is an unaudited conservative "
            "boundary, not a proven incompatibility."
        ),
        remove_when=(
            "Remove once the mirror torch build regains LAPACK-backed CPU "
            "triangular solves; verify by probing torch.linalg."
            "solve_triangular natively and rerunning the CPU GDN chunk "
            "and training-overfit nodes with this patch disabled."
        ),
    ),
)


def replace_linalg_qr(original: Any) -> Any:
    """Serve CPU linalg.qr on LAPACK-less torch builds via host numpy.

    The audited 2.13 mirror torch build compiles without LAPACK
    (torch._C.has_lapack is False), so every CPU torch.linalg.qr raises
    "Calling torch.geqrf on a CPU tensor requires compiling PyTorch
    with LAPACK" (BatchLinearAlgebraKernel.cpp:406 TORCH_CHECK) and
    torch.nn.init.orthogonal_ — whose only LAPACK step is linalg.qr on
    the flattened matrix — dies before the factors are consumed,
    killing CPU model init for every orthogonal initializer (rwkv in
    transformers 5.17.0). The factory declines on builds that report
    LAPACK (build-level metadata, no kernel executed) and when numpy
    is missing. The wrapper keeps the C builtin's schema signature
    qr(A, mode='reduced') and serves only plain dense CPU float32/64
    tensors with non-empty ndim >= 2 shapes and mode 'reduced' or
    'complete': numpy.linalg.qr fulfils the same factorisation
    contract (batched and complete shapes probed to match torch's
    documented semantics) and the result is returned as the native
    torch.return_types.linalg_qr struct, so tuple unpacking and .Q/.R
    access both work. mode='r' (numpy returns a bare R where torch
    returns a tuple; no in-tree victim), half/bfloat16 and complex
    dtypes (native dispatch semantics unaudited on LAPACK builds),
    zero-element inputs, grad-recording calls, MUSA tensors (the
    torch_musa geqrf kernel is probed working) and every other
    out-of-scope call pass through to the captured original and
    reproduce native behaviour.
    """

    import torch

    # Build-level metadata, constant for the process; no kernel is
    # executed. A missing attribute is not evidence of a missing
    # LAPACK: keep upstream.
    if getattr(torch._C, "has_lapack", True):
        return None
    try:
        import numpy
    except ImportError:
        # No host fallback either: keep the honest LAPACK failure.
        return None

    @functools.wraps(original)
    def qr(A, mode="reduced"):
        if (
            type(A) is torch.Tensor
            and A.device.type == "cpu"
            and mode in ("reduced", "complete")
            and A.dtype in (torch.float32, torch.float64)
            and A.ndim >= 2
            and A.numel() > 0
            and not (torch.is_grad_enabled() and A.requires_grad)
        ):
            # Detached read-only host view: numpy copies into its own
            # LAPACK workspace; the geqrf input is never mutated.
            q, r = numpy.linalg.qr(A.detach().numpy(), mode=mode)
            # Native return type (structseq), constructed with the
            # (sequence, dict) protocol probed live: tuple unpacking
            # and .Q/.R attribute access both keep working.
            return torch.return_types.linalg_qr(
                (torch.from_numpy(q), torch.from_numpy(r)), {}
            )
        return original(A, mode=mode)

    return qr


def replace_linalg_svd(original: Any) -> Any:
    """Serve CPU linalg.svd on LAPACK-less torch builds via host numpy.

    The audited 2.13 mirror torch build compiles without LAPACK
    (torch._C.has_lapack is False), so every CPU torch.linalg.svd
    raises "svd: LAPACK library not found in compilation"
    (BatchLinearAlgebraKernel.cpp:1116 TORCH_CHECK); the MUSA svd
    registration routes to the same LAPACK-less ATen CPU stub (the
    identical error fires on a MUSA tensor, probed live), so MUSA svd
    fails too and stays a separate vendor gap — the ms-swift GaLore
    patch covers its own MUSA victims. transformers 5.17.0's esmfold2
    Kabsch alignment calls torch.linalg.svd on the 3x3 weighted
    covariance with driver None (covariance.is_cuda is False on
    MUSA), dying mid-forward in CPU tests. The factory declines on
    LAPACK builds and when numpy is missing. The wrapper keeps the C
    builtin's schema signature svd(A, full_matrices=True, *,
    driver=None) and serves only plain dense CPU float32/64 tensors
    with non-empty ndim >= 2 shapes and driver None: numpy.linalg.svd
    returns (U, S, Vh) with the same full/thin shapes torch documents
    (probed) and the result is returned as the native
    torch.return_types.linalg_svd struct. driver!=None (numpy has no
    driver parameter), half/bfloat16 and complex dtypes, zero-element
    inputs, grad-recording calls, MUSA tensors and every other
    out-of-scope call pass through to the captured original and
    reproduce native behaviour.
    """

    import torch

    # Build-level metadata, constant for the process; no kernel is
    # executed. A missing attribute is not evidence of a missing
    # LAPACK: keep upstream.
    if getattr(torch._C, "has_lapack", True):
        return None
    try:
        import numpy
    except ImportError:
        # No host fallback either: keep the honest LAPACK failure.
        return None

    @functools.wraps(original)
    def svd(A, full_matrices=True, *, driver=None):
        if (
            type(A) is torch.Tensor
            and A.device.type == "cpu"
            and driver is None
            and A.dtype in (torch.float32, torch.float64)
            and A.ndim >= 2
            and A.numel() > 0
            and not (torch.is_grad_enabled() and A.requires_grad)
        ):
            # Detached read-only host view: numpy copies into its own
            # LAPACK workspace; the svd input is never mutated.
            u, s, vh = numpy.linalg.svd(A.detach().numpy(), full_matrices=full_matrices)
            # Native return type (structseq), constructed with the
            # (sequence, dict) protocol probed: tuple unpacking and
            # .U/.S/.Vh attribute access both keep working.
            return torch.return_types.linalg_svd(
                (
                    torch.from_numpy(u),
                    torch.from_numpy(s),
                    torch.from_numpy(vh),
                ),
                {},
            )
        return original(A, full_matrices=full_matrices, driver=driver)

    return svd


def replace_linalg_det(original: Any) -> Any:
    """Serve CPU linalg.det on LAPACK-less torch builds via host numpy.

    The audited 2.13 mirror torch build compiles without LAPACK
    (torch._C.has_lapack is False), so every CPU torch.linalg.det
    raises "Calling torch.linalg.lu_factor on a CPU tensor requires
    compiling PyTorch with LAPACK. Please use PyTorch built with
    LAPACK support." — det factorises through _linalg_det -> lu_factor
    and dies at the apply_lu_factor TORCH_CHECK
    (BatchLinearAlgebraKernel.cpp:983-986). transformers 5.17.0's
    esmfold2 Kabsch alignment computes the determinant of U @ Vh
    right after its svd (generation_esmfold2.py:94, inside
    torch.no_grad()), so once svd is served the same esmfold2 CPU
    failures move one line down and die at det instead (tfls_001
    rerun: all 7 failure entries advanced from the :93 svd error to
    the :94 lu_factor error). The factory declines on builds that
    report LAPACK (build-level metadata, no kernel executed) and
    when numpy is missing. The wrapper keeps the C builtin's schema
    signature det(A, *, out=None) — the public linalg_det.out variant
    makes out a real keyword, unlike qr/svd whose public schemas
    carry no out — and serves only plain dense CPU square float32/64
    tensors with non-empty ndim >= 2 shapes, out None and no grad
    recording under an enabled grad mode: numpy.linalg.det fulfils
    the same determinant contract (result shape A.shape[:-2], 0-dim
    for a single square matrix, input dtype preserved, probed) and
    the result is returned as a plain dense tensor, the native
    return kind. out!=None (the .out in-place variant has no numpy
    counterpart and no in-tree victim), non-square inputs (native's
    square-matrix error stays visible), half/bfloat16 and complex
    dtypes (native dispatch semantics unaudited on LAPACK builds),
    zero-element inputs, grad-recording calls, MUSA tensors and
    every other out-of-scope call pass through to the captured
    original and reproduce native behaviour.
    """

    import torch

    # Build-level metadata, constant for the process; no kernel is
    # executed. A missing attribute is not evidence of a missing
    # LAPACK: keep upstream.
    if getattr(torch._C, "has_lapack", True):
        return None
    try:
        import numpy
    except ImportError:
        # No host fallback either: keep the honest LAPACK failure.
        return None

    @functools.wraps(original)
    def det(A, *, out=None):
        if (
            type(A) is torch.Tensor
            and A.device.type == "cpu"
            and out is None
            and A.dtype in (torch.float32, torch.float64)
            and A.ndim >= 2
            and A.shape[-2] == A.shape[-1]
            and A.numel() > 0
            and not (torch.is_grad_enabled() and A.requires_grad)
        ):
            # Detached read-only host view: numpy copies into its own
            # LAPACK workspace; the LU input is never mutated.
            d = numpy.linalg.det(A.detach().numpy())
            # Native return: a plain dense tensor with shape
            # A.shape[:-2] (0-dim for a single square matrix), on the
            # input dtype (numpy det preserves fp32/fp64, probed).
            return torch.tensor(d, dtype=A.dtype)
        return original(A, out=out)

    return det


PATCHES += (
    AttrPatch(
        id="torch.linalg.qr.cpu-fallback",
        target="torch.linalg:qr",
        replace=replace_linalg_qr,
        version_gates=("torch_musa >=2.13,<2.14",),
        rationale=(
            "The audited 2.13 mirror torch build (2.13.0.post1, "
            "USE_EIGEN_FOR_BLAS=ON without USE_LAPACK) reports "
            "torch._C.has_lapack False, so every CPU torch.linalg.qr "
            "raises 'Calling torch.geqrf on a CPU tensor requires "
            "compiling PyTorch with LAPACK' (BatchLinearAlgebraKernel."
            "cpp:406). torch.nn.init.orthogonal_ factors its flattened "
            "matrix with linalg.qr — its only LAPACK step — so every "
            "CPU model init using an orthogonal initializer dies "
            "mid-init; transformers 5.17.0's rwkv Attention is the "
            "in-tree victim (modeling_rwkv.py:436/440 init.orthogonal_, "
            "73 failed cases in each of the tf4rb_022 and tfm26_025 "
            "rounds, all dying at geqrf)."
        ),
        strategy=(
            "The factory checks build-level metadata only (torch._C."
            "has_lapack, no kernel executed) and declines — returns "
            "None, binding untouched — on LAPACK builds and when numpy "
            "is missing, so the honest LAPACK failure stays visible in "
            "numpy-less environments. Otherwise wrap with the C "
            "builtin's schema signature qr(A, mode='reduced') (both "
            "arguments positional-or-keyword, the native_functions.yaml "
            "spelling identical across v2.7.1/v2.9.0/v2.13.0) and serve "
            "only plain dense CPU float32/64 tensors with non-empty "
            "ndim >= 2 shapes, mode 'reduced' or 'complete' and no "
            "grad recording under an enabled grad mode: numpy.linalg.qr "
            "fulfils the same factorisation contract with matching "
            "batched/complete/reduced shapes (probed), reading the "
            "input through a detached read-only host view (numpy copies "
            "into its LAPACK workspace), and the result is returned as "
            "the native torch.return_types.linalg_qr structseq "
            "(constructed with the (sequence, dict) protocol — the same "
            "type object the MUSA-native qr path returns, probed live), "
            "so tuple unpacking and .Q/.R attribute access both work. "
            "mode='r' (numpy returns a bare R while torch returns a "
            "tuple; no in-tree victim), half/bfloat16 and complex "
            "dtypes (native dispatch semantics unaudited on LAPACK "
            "builds), zero-element inputs, grad-recording calls, MUSA "
            "tensors (the torch_musa geqrf kernel is probed working) "
            "and anything else pass through to the captured original "
            "and reproduce native behaviour."
        ),
        upstream=(
            "pytorch v2.7.1 (tag commit e2d141dbde55c2a4370fac5165b"
            "0561b6af4798b), v2.9.0 (0fabc3ba44823f257e70ce397d989c8de5"
            "e362c1, raw.githubusercontent via the local socks5 proxy) "
            "and the local 2.13.0.post1 editable mirror (/opt/build/"
            "py312/pytorch) carry the byte-identical native_functions."
            "yaml schema \"linalg_qr(Tensor A, str mode='reduced') -> "
            '(Tensor Q, Tensor R)" (v2.7.1 :14347, v2.9.0 :14461, '
            "2.13 :14289) and an identical torch.nn.init.orthogonal_ "
            "body ('q, r = torch.linalg.qr(flattened)' with the same "
            "flattening/transpose/sign fix-up; v2.9.0 init.py:629, "
            "v2.7.1 :574, 2.13 local mirror), so the victim call site "
            "exists unchanged on every audited line and the difference "
            "is only the build's LAPACK presence: the 2.7.1/2.9.0.post1 "
            "rounds ran the CPU linalg family natively (solve_"
            "triangular acceptance in those rounds' GDN chunk tests, "
            "same BatchLinearAlgebraKernel.cpp TORCH_CHECK family), "
            "while the 2.13 mirror build fails a bare-process CPU qr "
            "probe with the geqrf LAPACK error (geqrf_kernel dispatch "
            "is AT_DISPATCH_FLOATING_AND_COMPLEX_TYPES, "
            "BatchLinearAlgebraKernel.cpp:449 — the 73-case rounds all "
            "reaching the :406 check proves fp32/fp64 victims). torch/"
            "linalg/__init__.py:2823 binds the C builtin via "
            "_add_docstr with no Python signature layer (inspect finds "
            "no signature; the schema is the contract), and the native "
            "return type is torch.return_types.linalg_qr (probed live "
            "on a MUSA-native qr call: same type object, unpacking and "
            ".Q/.R both working; structseq constructible with "
            "(sequence, dict)). numpy 1.26.4 in the target venv ships "
            "its own LAPACK-backed qr (numpy linalg rejects float16 and "
            "lacks bfloat16 — half dtypes stay on the passthrough "
            "under the unaudited-native-semantics rule; batched "
            "(2,2,5)/complete (5,2)/reduced shapes and empty-input "
            "behaviour probed to match torch's documented semantics). "
            "transformers 5.17.0 victim: models/rwkv/modeling_rwkv.py:"
            "436 and :440 call init.orthogonal_(module.weight, "
            "gain=gain) in Attention init; the torch_device is cpu in "
            "this environment (transformers' device probe does not "
            "recognise MUSA). The gate starts at the 2.13 mirror line — "
            "the first LAPACK-less vendor line audited; <2.14 is an "
            "unaudited conservative boundary, not a proven "
            "incompatibility; the exact build predicate is the "
            "factory's has_lapack probe, narrower than any version "
            "range (a LAPACK build anywhere in the range keeps the "
            "original path untouched)."
        ),
        remove_when=(
            "Remove once the vendor MUSA torch build enables "
            "LAPACK-backed CPU qr (torch._C.has_lapack true — the "
            "factory then declines on its own); verify by rerunning "
            "torch.nn.init.orthogonal_ on a CPU tensor and the rwkv "
            "model test file with this patch disabled in a fresh "
            "process. Retire on a disabled-patch rerun, not on "
            "upstream release notes."
        ),
    ),
    AttrPatch(
        id="torch.linalg.svd.cpu-fallback",
        target="torch.linalg:svd",
        replace=replace_linalg_svd,
        version_gates=("torch_musa >=2.13,<2.14",),
        rationale=(
            "The audited 2.13 mirror torch build compiles without "
            "LAPACK (torch._C.has_lapack False), so every CPU "
            "torch.linalg.svd raises 'svd: LAPACK library not found in "
            "compilation' (BatchLinearAlgebraKernel.cpp:1116 "
            "TORCH_CHECK); the MUSA svd registration routes to the "
            "same LAPACK-less ATen CPU stub (the identical error fires "
            "on a MUSA tensor, probed live), so MUSA svd fails too and "
            "stays a separate vendor gap — the ms-swift GaLore patch "
            "covers its own MUSA victims. transformers 5.17.0's "
            "esmfold2 Kabsch alignment calls torch.linalg.svd on the "
            "3x3 weighted covariance with driver None (covariance."
            "is_cuda is False on MUSA), dying mid-forward in 6 CPU "
            "test cases (generation_esmfold2.py:93, tf_shard_2 round)."
        ),
        strategy=(
            "The factory checks build-level metadata only (torch._C."
            "has_lapack, no kernel executed) and declines — returns "
            "None, binding untouched — on LAPACK builds and when numpy "
            "is missing. Otherwise wrap with the C builtin's schema "
            "signature svd(A, full_matrices=True, *, driver=None) (A "
            "and full_matrices positional-or-keyword, driver keyword-"
            "only, no out — the native_functions.yaml public spelling "
            "identical across v2.7.1/v2.9.0/v2.13.0) and serve only "
            "plain dense CPU float32/64 tensors with non-empty ndim >= "
            "2 shapes, driver None and no grad recording under an "
            "enabled grad mode: numpy.linalg.svd returns (U, S, Vh) "
            "with the same full/thin shapes torch documents (probed: "
            "(4,3) full -> (4,4),(3,),(3,3); thin -> (4,3),(3,),(3,3); "
            "batched (2,3,3) -> (2,3,3),(2,3),(2,3,3)), reading the "
            "input through a detached read-only host view (numpy "
            "copies into its LAPACK workspace), and the result is "
            "returned as the native torch.return_types.linalg_svd "
            "structseq (constructed with the (sequence, dict) "
            "protocol, U/S/Vh attribute access and tuple unpacking "
            "both working, probed). driver!=None (numpy has no driver "
            "parameter), half/bfloat16 and complex dtypes, zero-"
            "element inputs, grad-recording calls, MUSA tensors (the "
            "separate no-MUSA-svd-kernel vendor gap) and anything "
            "else pass through to the captured original and reproduce "
            "native behaviour."
        ),
        upstream=(
            "pytorch v2.7.1 (tag commit e2d141dbde55c2a4370fac5165b"
            "0561b6af4798b), v2.9.0 (0fabc3ba44823f257e70ce397d989c8de5"
            "e362c1, raw.githubusercontent via the local socks5 proxy) "
            "and the local 2.13.0.post1 editable mirror (/opt/build/"
            "py312/pytorch) carry the byte-identical native_functions."
            'yaml schema "linalg_svd(Tensor A, bool full_matrices='
            "True, *, str? driver=None) -> (Tensor U, Tensor S, Tensor "
            'Vh)" (v2.7.1 :14233, v2.9.0 :14347, 2.13 :14175; the '
            "public schema has no out parameter — only the internal .U "
            "out variant does). torch/linalg/__init__.py:1739 binds "
            "the C builtin via _add_docstr with no Python signature "
            "layer (inspect finds no signature; the schema is the "
            "contract). Bare-process probes on this stack: CPU svd "
            "raises 'svd: LAPACK library not found in compilation' "
            "(BatchLinearAlgebraKernel.cpp:1116) and the same error "
            "fires on a MUSA tensor (torch_musa registers no working "
            "MUSA svd kernel — the 2.9-line RegisterMUSA.cpp:3761 "
            "registration routes to the LAPACK-less ATen CPU stub per "
            "the GaLore ledger entry, and the 2.13 line fails the live "
            "probe the same way); the return-type structseq "
            "torch.return_types.linalg_svd is constructible with the "
            "(sequence, dict) protocol (U/S/Vh attrs probed). numpy "
            "1.26.4 in the target venv ships its own LAPACK-backed "
            "svd with matching full/thin/batched shape semantics "
            "(probed; float16 rejected by numpy linalg and bfloat16 "
            "absent — half dtypes stay on the passthrough under the "
            "unaudited-native-semantics rule). transformers 5.17.0 "
            "victim: models/esmfold2/generation_esmfold2.py:93 "
            'torch.linalg.svd(covariance, driver="gesvd" if '
            "covariance.is_cuda else None) in _weighted_rigid_align "
            "(Kabsch); covariance.is_cuda is False on MUSA so driver "
            "is None; 6 failed cases (tf_shard_2 round, svdLAP bucket, "
            "all reaching the :1116 check, i.e. fp32/fp64 victims). "
            "The 2.7.1/2.9.0.post1 lines compiled with LAPACK (CPU "
            "linalg family accepted natively in those rounds), so the "
            "gate starts at the 2.13 mirror line; <2.14 is an "
            "unaudited conservative boundary, not a proven "
            "incompatibility; the exact build predicate is the "
            "factory's has_lapack probe, narrower than any version "
            "range."
        ),
        remove_when=(
            "Remove once the vendor MUSA torch build enables "
            "LAPACK-backed CPU svd (torch._C.has_lapack true — the "
            "factory then declines on its own); verify by rerunning "
            "the esmfold2 generation test file with this patch "
            "disabled in a fresh process. Retire on a disabled-patch "
            "rerun, not on upstream release notes."
        ),
    ),
    AttrPatch(
        id="torch.linalg.det.cpu-fallback",
        target="torch.linalg:det",
        replace=replace_linalg_det,
        version_gates=("torch_musa >=2.13,<2.14",),
        rationale=(
            "The audited 2.13 mirror torch build compiles without "
            "LAPACK (torch._C.has_lapack False), so every CPU "
            "torch.linalg.det raises 'Calling torch.linalg.lu_factor "
            "on a CPU tensor requires compiling PyTorch with LAPACK. "
            "Please use PyTorch built with LAPACK support.' — det "
            "factorises through _linalg_det -> lu_factor and dies at "
            "the apply_lu_factor TORCH_CHECK "
            "(BatchLinearAlgebraKernel.cpp:983-986). The svd patch "
            "unblocked the esmfold2 Kabsch svd at "
            "generation_esmfold2.py:93 and exposed this second "
            "LAPACK step at :94 ('determinant = torch.linalg.det(U @ "
            "Vh)', inside torch.no_grad()): the tfls_001 rerun shows "
            "all 7 esmfold2 failure entries (6 cases plus the "
            "test_forward_runs_on_both_backends subtests) advancing "
            "from the svd error to the lu_factor error."
        ),
        strategy=(
            "The factory checks build-level metadata only (torch._C."
            "has_lapack, no kernel executed) and declines — returns "
            "None, binding untouched — on LAPACK builds and when "
            "numpy is missing. Otherwise wrap with the C builtin's "
            "schema signature det(A, *, out=None) (A positional-or-"
            "keyword, out keyword-only — the public linalg_det.out "
            "variant gives det a real out keyword, unlike qr/svd "
            "whose public schemas carry no out; the "
            "native_functions.yaml spelling is identical across "
            "v2.7.1/v2.9.0/v2.13.0) and serve only plain dense CPU "
            "square float32/64 tensors with non-empty ndim >= 2 "
            "shapes, out None and no grad recording under an enabled "
            "grad mode: numpy.linalg.det computes the determinant of "
            "the LU factorisation with the same A.shape[:-2] result "
            "shape (probed: 2-D -> 0-dim, batched (2,3,3) -> (2,)), "
            "reading the input through a detached read-only host "
            "view (numpy copies into its LAPACK workspace), and the "
            "result is returned as a plain dense tensor on the input "
            "dtype (numpy det preserves fp32/fp64, probed) — the "
            "native return kind. out!=None (the .out in-place variant "
            "has no numpy counterpart and no in-tree victim), non-"
            "square inputs (the native square-matrix error stays "
            "visible), half/bfloat16 and complex dtypes (native "
            "dispatch semantics unaudited on LAPACK builds), zero-"
            "element inputs, grad-recording calls, MUSA tensors and "
            "anything else pass through to the captured original and "
            "reproduce native behaviour."
        ),
        upstream=(
            "pytorch v2.7.1 (tag commit e2d141dbde55c2a4370fac5165b"
            "0561b6af4798b), v2.9.0 (0fabc3ba44823f257e70ce397d989c8de5"
            "e362c1, raw.githubusercontent via the local socks5 proxy) "
            "and the local 2.13.0.post1 editable mirror (/opt/build/"
            "py312/pytorch) carry the byte-identical native_functions."
            'yaml schema "linalg_det(Tensor A) -> Tensor" plus the '
            '"linalg_det.out(Tensor A, *, Tensor(a!) out) -> '
            'Tensor(a!)" public variant (v2.7.1 :13985/:13989, v2.9.0 '
            ":14099/:14103, 2.13 :13915/:13919). torch/linalg/"
            "__init__.py:390 binds the C builtin via _add_docstr "
            "(_linalg.linalg_det, documented signature 'linalg.det(A, "
            "*, out=None) -> Tensor' at :393) with no Python "
            "signature layer (inspect finds no signature; the schema "
            "is the contract), and the native return is a plain dense "
            "tensor with shape A.shape[:-2]. The failure point is the "
            "lu_factor TORCH_CHECK at BatchLinearAlgebraKernel.cpp:"
            "983-986 (apply_lu_factor, the #if !AT_BUILD_WITH_LAPACK() "
            "branch at :982) — det reaches it through _linalg_det's "
            "LU factorisation; a bare-process probe on this stack "
            "raises the verbatim lu_factor message both for det(A) "
            "and det(A, out=None) (the out keyword parses, the "
            "failure is pure LAPACK absence), and the tfls_001.xml "
            "rerun carries the same message from "
            "generation_esmfold2.py:94 on every esmfold2 failure "
            "entry. numpy 1.26.4 in the target venv ships its own "
            "LAPACK-backed det (fp32 in -> fp32 out, 0-dim/batched "
            "shapes probed to match; float16 rejected by numpy "
            "linalg and bfloat16 absent — half dtypes stay on the "
            "passthrough under the unaudited-native-semantics rule). "
            "transformers 5.17.0 victim: models/esmfold2/generation_"
            "esmfold2.py:94 'determinant = torch.linalg.det(U @ Vh)' "
            "in _weighted_rigid_align (Kabsch), @torch.no_grad() "
            "context, no out argument. The 2.7.1/2.9.0.post1 lines "
            "compiled with LAPACK (CPU linalg family accepted "
            "natively in those rounds), so the gate starts at the "
            "2.13 mirror line; <2.14 is an unaudited conservative "
            "boundary, not a proven incompatibility; the exact build "
            "predicate is the factory's has_lapack probe, narrower "
            "than any version range."
        ),
        remove_when=(
            "Remove once the vendor MUSA torch build enables "
            "LAPACK-backed CPU det (torch._C.has_lapack true — the "
            "factory then declines on its own); verify by rerunning "
            "the esmfold2 generation test file with this patch "
            "disabled in a fresh process. Retire on a disabled-patch "
            "rerun, not on upstream release notes."
        ),
    ),
)


def _is_plain_tensor(torch: Any, value: Any) -> bool:
    tensor_type = torch.Tensor
    nn_mod = getattr(torch, "nn", None)
    param_type = getattr(nn_mod, "Parameter", None)
    value_type = type(value)
    return value_type is tensor_type or (
        param_type is not None and value_type is param_type
    )


def replace_bucketize_mixed_int(original: Any) -> Any:
    """Promote mixed int32/int64 MUSA bucketize operands losslessly to int64."""
    import torch

    mixed_ints = frozenset(((torch.int64, torch.int32), (torch.int32, torch.int64)))

    # torch.bucketize exposes two native C overloads:
    #   (Tensor input, Tensor boundaries, *, bool out_int32=False, bool right=False, Tensor out=None)
    #   (Number self, Tensor boundaries, *, bool out_int32=False, bool right=False)
    # Preserve the native parser for both overloads and invalid calls; only
    # normalize mixed int32/int64 MUSA pairs (or int scalar + int32 boundaries).
    @functools.wraps(original)
    def bucketize(*args, **kwargs):
        if len(args) > 2:
            return original(*args, **kwargs)
        allowed = {"input", "self", "boundaries", "out_int32", "right", "out"}
        if set(kwargs) - allowed:
            return original(*args, **kwargs)
        if len(args) >= 1 and ("input" in kwargs or "self" in kwargs):
            return original(*args, **kwargs)
        if len(args) == 2 and "boundaries" in kwargs:
            return original(*args, **kwargs)
        if "input" in kwargs and "self" in kwargs:
            return original(*args, **kwargs)
        has_input = len(args) >= 1 or "input" in kwargs or "self" in kwargs
        has_boundaries = len(args) == 2 or "boundaries" in kwargs
        if not (has_input and has_boundaries):
            return original(*args, **kwargs)
        inp = (
            args[0]
            if len(args) >= 1
            else kwargs["input"] if "input" in kwargs else kwargs["self"]
        )
        boundaries = args[1] if len(args) == 2 else kwargs["boundaries"]
        if not (
            _is_plain_tensor(torch, boundaries)
            and boundaries.layout == torch.strided
            and not boundaries.is_nested
            and boundaries.device.type == "musa"
        ):
            return original(*args, **kwargs)
        new_inp = inp
        new_boundaries = boundaries
        if (
            _is_plain_tensor(torch, inp)
            and inp.layout == torch.strided
            and not inp.is_nested
            and inp.device == boundaries.device
            and (inp.dtype, boundaries.dtype) in mixed_ints
        ):
            if inp.dtype == torch.int32:
                new_inp = inp.to(torch.int64)
            else:
                new_boundaries = boundaries.to(torch.int64)
        elif (
            type(inp) is int
            and boundaries.dtype == torch.int32
            and "input" not in kwargs
            and "out" not in kwargs
        ):
            new_boundaries = boundaries.to(torch.int64)
        else:
            return original(*args, **kwargs)
        if len(args) == 2:
            return original(new_inp, new_boundaries, **kwargs)
        if len(args) == 1:
            return original(new_inp, **{**kwargs, "boundaries": new_boundaries})
        key = "input" if "input" in kwargs else "self"
        return original(**{**kwargs, key: new_inp, "boundaries": new_boundaries})

    return bucketize


def _make_fp8_equal(original: Any, *, method: bool) -> Any:
    """Serve FP8 MUSA equality via lossless on-device FP32 promotion."""
    import torch

    fp8_dtypes = tuple(
        dt
        for dt in (
            getattr(torch, "float8_e4m3fn", None),
            getattr(torch, "float8_e5m2", None),
        )
        if dt is not None
    )
    if not fp8_dtypes:
        return None

    def _convert_pair(left: Any, right: Any) -> tuple[Any, Any] | None:
        if (
            _is_plain_tensor(torch, left)
            and _is_plain_tensor(torch, right)
            and left.layout == right.layout == torch.strided
            and not left.is_nested
            and not right.is_nested
            and left.device.type == "musa"
            and right.device == left.device
            and left.dtype == right.dtype
            and left.dtype in fp8_dtypes
        ):
            return left.float(), right.float()
        return None

    if method:

        @functools.wraps(original)
        def equal_method(self, /, other):
            pair = _convert_pair(self, other)
            if pair is not None:
                return original(pair[0], pair[1])
            return original(self, other)

        return equal_method

    @functools.wraps(original)
    def equal(input, other):
        pair = _convert_pair(input, other)
        if pair is not None:
            return original(pair[0], pair[1])
        return original(input, other)

    return equal


def replace_fp8_equal(original: Any) -> Any:
    return _make_fp8_equal(original, method=False)


def replace_fp8_tensor_equal(original: Any) -> Any:
    return _make_fp8_equal(original, method=True)


def replace_empty_musa_norm(original: Any) -> Any:
    """Route empty MUSA strided norm calls through torch.linalg.vector_norm.

    torch_musa comments out ``_privateuse1_backend_name`` in ``torch.functional.norm``,
    sending MUSA tensors to legacy ``_VF.frobenius_norm`` / ``_VF.norm``. For 0-numel
    MUSA tensors, that legacy kernel skips writing the scalar/reduced output buffer and
    leaks stale caching-allocator memory, whereas ``torch.linalg.vector_norm`` matches
    CPU semantics (returning 0.0 for finite p and raising the same error for +/-inf).
    """
    import torch

    @functools.wraps(original)
    def norm(
        input,
        p="fro",
        dim=None,
        keepdim=False,
        out=None,
        dtype=None,
    ):
        if (
            _is_plain_tensor(torch, input)
            and input.layout == torch.strided
            and not input.is_nested
            and input.device.type == "musa"
            and input.numel() == 0
            and p != "nuc"
        ):
            _dim = [dim] if isinstance(dim, (int, torch.SymInt)) else dim
            if isinstance(p, str):
                if p == "fro" and (
                    _dim is None
                    or isinstance(dim, (int, torch.SymInt))
                    or len(_dim) <= 2
                ):
                    if out is None:
                        return torch.linalg.vector_norm(
                            input, 2, _dim, keepdim, dtype=dtype
                        )
                    return torch.linalg.vector_norm(
                        input, 2, _dim, keepdim, dtype=dtype, out=out
                    )
            else:
                _p = 2.0 if p is None else p
                if out is None:
                    return torch.linalg.vector_norm(
                        input, _p, _dim, keepdim, dtype=dtype
                    )
                return torch.linalg.vector_norm(
                    input, _p, _dim, keepdim, dtype=dtype, out=out
                )
        return original(input, p=p, dim=dim, keepdim=keepdim, out=out, dtype=dtype)

    return norm


class _EmptyMeanBuiltin:
    """Picklable TorchScript-resolvable callable for torch.mean."""

    def __init__(self, function: Any, original: Any) -> None:
        functools.update_wrapper(self, original)
        self._function = function
        self._name = getattr(original, "__name__", "mean")
        self.__dict__["_tma_cpu_double_builtin"] = (self, "aten::mean")

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._function(*args, **kwargs)

    def __reduce__(self) -> str:
        return self._name


def _make_empty_musa_mean(original: Any, *, method: bool) -> Any:
    """Return NaN on empty MUSA floating/complex mean reductions.

    torch_musa's ``Reduction``/``MeanOut`` in ``Reduce.cpp`` fills 0-numel
    reductions with ``0.0`` (and skips writing ``out`` altogether), violating
    PyTorch/CUDA/CPU semantics where empty mean produces ``NaN`` (``nan+nanj``
    for complex) when the reduced dimension has length 0. Computing
    ``torch.sum(...) / 0`` (or ``.div_(0)`` on ``out``) stays on device,
    preserves dtype/shape/keepdim/autograd/out-resize/``torch.compile`` and
    keeps non-empty/CPU/integral-error paths on the original implementation.
    """
    import torch

    names = ("input", "dim", "keepdim")
    allowed = {*names, "dtype"} | (set() if method else {"out"})

    @functools.wraps(original)
    def mean(*args, **kwargs):
        value: Any = args[0] if args else kwargs.get("input")
        if not (
            _is_plain_tensor(torch, value)
            and value.layout == torch.strided
            and not value.is_nested
            and value.device.type == "musa"
            and value.numel() == 0
        ):
            return original(*args, **kwargs)
        if (
            (method and not args)
            or len(args) > 3
            or set(kwargs) - allowed
            or set(names[: len(args)]) & set(kwargs)
        ):
            return original(*args, **kwargs)
        dtype = kwargs.get("dtype")
        # Preserve PyTorch's dtype validation: integral/bool inputs without an
        # explicit floating/complex dtype raise RuntimeError in original mean,
        # and FP64 reductions belong to torch.ops.mean.double-cpu.
        if dtype is None:
            if not (value.dtype.is_floating_point or value.dtype.is_complex):
                return original(*args, **kwargs)
            if value.dtype == torch.float64:
                return original(*args, **kwargs)
        else:
            if not isinstance(dtype, torch.dtype):
                return original(*args, **kwargs)
            if not (dtype.is_floating_point or dtype.is_complex):
                return original(*args, **kwargs)
            if dtype == torch.float64:
                return original(*args, **kwargs)
        out = kwargs.get("out")
        if out is not None and (
            not _is_plain_tensor(torch, out)
            or out.layout != torch.strided
            or out.is_nested
            or out.device != value.device
            or not (out.dtype.is_floating_point or out.dtype.is_complex)
            or out.dtype == torch.float64
        ):
            return original(*args, **kwargs)
        dim = args[1] if len(args) > 1 else kwargs.get("dim")
        keepdim = args[2] if len(args) > 2 else kwargs.get("keepdim", False)
        if not isinstance(keepdim, bool):
            return original(*args, **kwargs)
        if dim is not None:
            if isinstance(dim, int):
                dims_arg: Any = dim
            elif isinstance(dim, (tuple, list)) and all(
                isinstance(d, int) for d in dim
            ):
                dims_arg = dim
            else:
                # Named dimensions or invalid dim types delegate natively.
                return original(*args, **kwargs)
        else:
            dims_arg = ()
        sum_kwargs: dict[str, Any] = {}
        if dtype is not None:
            sum_kwargs["dtype"] = dtype
        if out is not None:
            sum_kwargs["out"] = out
            return torch.sum(value, dims_arg, keepdim, **sum_kwargs).div_(0)
        return torch.sum(value, dims_arg, keepdim, **sum_kwargs) / 0

    if not method:
        # Preserve pickle identity ("mean") and TorchScript aten::mean lookup
        # without importing sibling patch modules.
        return _EmptyMeanBuiltin(mean, original)
    return mean


def replace_empty_musa_mean(original: Any) -> Any:
    return _make_empty_musa_mean(original, method=False)


def replace_empty_musa_tensor_mean(original: Any) -> Any:
    return _make_empty_musa_mean(original, method=True)


PATCHES += (
    AttrPatch(
        id="torch.ops.bucketize.mixed-int-musa",
        target="torch._torch_docs:torch.bucketize",
        replace=replace_bucketize_mixed_int,
        # torch_musa 2.9.0.post1+ea46892 handles (int64, int32) natively;
        # torch_musa 2.13.0.post1+ea6d1ac Bucketize.mu:168-172 registers only
        # (f32,f32), (i64,i64), (i32,i32), (i32,f32), (i64,f32), rejecting
        # (i64,i32), (i32,i64) and (int scalar, i32) with "Bucketize func unsupported!".
        # <2.14 is an unverified-release boundary, not a known incompatibility.
        version_gates=("torch_musa >=2.13,<2.14",),
        rationale="torch_musa 2.13 Bucketize.mu omits mixed (int64, int32) and (int32, int64) kernel registrations, breaking Megatron Core 0.20 sequence_roll.py bucketize(int64, cu_seqlens_int32).",
        strategy="For plain dense MUSA tensors with mixed (int64, int32) or (int32, int64) dtypes (or Python int scalar with int32 boundaries), losslessly promote the int32 operand to int64 on device before calling captured bucketize. Preserve out, out_int32, right, graph capture, Dynamo traceability (via native-reduction-bindings), non-MUSA, subclasses and invalid-call errors.",
        upstream="PyTorch 2.13 torch.bucketize Tensor/Number overloads; torch_musa 2.13.0.post1+ea6d1ac Bucketize.cpp & musa/Bucketize.mu:144-201; Megatron Core 0.20.1 megatron/core/context_parallel/sequence_roll.py:20.",
        remove_when="Remove when native MUSA Bucketize.mu registers mixed int32/int64 kernels and Megatron test_contiguous_sequence_roll.py passes with this ID disabled.",
    ),
    AttrPatch(
        id="torch.ops.equal.fp8-musa",
        target="torch._torch_docs:torch.equal",
        replace=replace_fp8_equal,
        # Audited live on both torch_musa 2.9.0.post1+ea46892 (muDNN v3110) and
        # 2.13.0.post1+ea6d1ac (muDNN v3500): Binary::Run EQ rejects FP8_E4M3 and
        # FP8_E5M2; lossless FP8->FP32 promotion matches CPU eq across all 256x256
        # code pairs including +0.0==-0.0 and NaN!=NaN. <2.14 is unverified boundary.
        version_gates=("torch_musa >=2.9,<2.14",),
        rationale="muDNN Binary::Run rejects EQ on FP8_E4M3 and FP8_E5M2 tensors in torch_musa 2.9 and 2.13, causing torch.equal on MUSA FP8 tensors to fail with BinaryCall MUDNN failed in: Run EqualTensor.",
        strategy="For plain dense matching-device MUSA float8_e4m3fn or float8_e5m2 pairs, promote both operands losslessly to float32 on device (verified identical to CPU across all 256x256 bit patterns, including +0==-0 and NaN!=NaN) and delegate to captured equal. Preserve shape/dtype/device error checks and all other dtypes/devices.",
        upstream="PyTorch 2.9/2.13 torch.equal(input, other) contract; torch_musa Equal.cpp (at::musa::eq) and muDNN v3110/v3500 Binary::Run EQ gap; Core 0.20.1 test_mxfp8_utils.py.",
        remove_when="Remove alongside torch.ops.equal.fp8-tensor-musa when muDNN EQ natively supports FP8_E4M3 and FP8_E5M2 across all 256x256 pairs.",
    ),
    AttrPatch(
        id="torch.ops.equal.fp8-tensor-musa",
        target="torch._tensor:Tensor.equal",
        replace=replace_fp8_tensor_equal,
        version_gates=("torch_musa >=2.9,<2.14",),
        rationale="Tensor.equal shares the same MUSA FP8 BinaryCall EQ failure as torch.equal.",
        strategy="Apply the same lossless on-device FP8->FP32 promotion for plain dense matching-device MUSA float8_e4m3fn/float8_e5m2 pairs on Tensor.equal while keeping positional-only self binding and delegating all other calls.",
        upstream="Same audit as torch.ops.equal.fp8-musa.",
        remove_when="Remove alongside torch.ops.equal.fp8-musa.",
    ),
    AttrPatch(
        id="torch.ops.norm.empty-musa",
        target="torch.functional:norm",
        rebind_prefixes=("torch",),
        replace=replace_empty_musa_norm,
        # Audited live on torch_musa 2.9.0.post1+ea46892 and 2.13.0.post1+ea6d1ac:
        # torch_patches/torch_functional.py.patch comments out
        # _privateuse1_backend_name in torch.functional.norm, routing MUSA tensors
        # to legacy _VF.frobenius_norm/_VF.norm which leaves 0-numel output
        # buffers uninitialized (e.g. returning 1000.0 from a previously freed
        # tensor). <2.14 is an unverified-release boundary.
        version_gates=("torch_musa >=2.9,<2.14",),
        rationale="torch_musa comments out _privateuse1_backend_name in torch.functional.norm; the legacy _VF.frobenius_norm/_VF.norm fallback leaves output memory uninitialized on 0-numel MUSA tensors (e.g. Core test_tensor_metrics all-padding router logits).",
        strategy="For plain dense 0-numel MUSA tensors (p != 'nuc'), delegate to torch.linalg.vector_norm with matching p/dim/keepdim/out/dtype semantics so empty reductions return 0.0 (and +/-inf raises the same RuntimeError) while keeping non-empty, CPU, subclass, autograd and torch.compile(fullgraph=True) paths unchanged.",
        upstream="PyTorch 2.9/2.13 torch/functional.py:norm and torch_musa torch_patches/torch_functional.py.patch; Megatron Core 0.20.1 tests/unit_tests/test_tensor_metrics.py.",
        remove_when="Remove when torch_musa re-enables _privateuse1_backend_name in torch.functional.norm or fixes 0-numel _VF.frobenius_norm/_VF.norm initialization, and empty MUSA norm returns 0.0 after freeing a non-zero buffer.",
    ),
    AttrPatch(
        id="torch.ops.mean.empty-musa",
        target="torch._meta_registrations:torch.mean",
        replace=replace_empty_musa_mean,
        # Audited live on torch_musa 2.9.0.post1+ea46892 and 2.13.0.post1+ea6d1ac:
        # Reduce.cpp:Reduction() fills 0-numel MEAN outputs with 0.0 instead of
        # NaN, and ReduceCall() returns without writing out= on 0-numel tensors.
        # <2.14 is an unverified-release boundary.
        version_gates=("torch_musa >=2.9,<2.14",),
        rationale="torch_musa Reduce.cpp fills 0-numel MEAN outputs with 0.0 (and leaves out= unwritten) instead of PyTorch/CUDA NaN, breaking empty-population reductions such as Megatron Core 0.20.1 test_tensor_metrics LayerRouterDecisionEntropyMetric.",
        strategy="For plain dense 0-numel MUSA tensors with non-FP64 floating/complex output dtype, compute torch.sum(value, dims, keepdim, ...)/0 (or .div_(0) on out) on device so empty reduced axes yield NaN (nan+nanj for complex), non-reduced 0-length axes preserve empty shapes, and autograd/out-resize/torch.compile/TorchScript contracts stay intact. Delegate non-empty, CPU, FP64 (handled by torch.ops.mean.double-cpu), subclasses and invalid-call errors.",
        upstream="PyTorch 2.9/2.13 aten/src/ATen/native/ReduceOps.cpp:mean_out; torch_musa 2.9/2.13 Reduce.cpp:Reduction/Mean/MeanDim/MeanOut; Megatron Core 0.20.1 tests/unit_tests/test_tensor_metrics.py.",
        remove_when="Remove alongside torch.ops.mean.empty-tensor-musa when native torch_musa Mean/MeanDim/MeanOut return NaN on 0-numel inputs and resize/write out= consistently with CPU/CUDA.",
    ),
    AttrPatch(
        id="torch.ops.mean.empty-tensor-musa",
        target="torch._tensor:Tensor.mean",
        replace=replace_empty_musa_tensor_mean,
        version_gates=("torch_musa >=2.9,<2.14",),
        rationale="Tensor.mean shares the same torch_musa Reduce.cpp 0-numel 0.0-instead-of-NaN defect as torch.mean.",
        strategy="Apply the same on-device torch.sum(...)/0 repair to Tensor.mean for plain dense 0-numel MUSA tensors with non-FP64 floating/complex output dtype, preserving the method API (no out kwarg) and delegating all other calls.",
        upstream="Same audit as torch.ops.mean.empty-musa.",
        remove_when="Remove alongside torch.ops.mean.empty-musa.",
    ),
)
