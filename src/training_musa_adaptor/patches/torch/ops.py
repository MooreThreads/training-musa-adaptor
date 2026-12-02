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
