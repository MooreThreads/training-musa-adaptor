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

from .._engine import AttrPatch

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
    rewriting only the ``attn_mask`` slot and delegating with the original
    argument vector, so no positional contract is lost.
    """
    import torch

    @functools.wraps(original)
    def scaled_dot_product_attention(*args, **kwargs):
        mask = None
        mask_in_kwargs = "attn_mask" in kwargs
        if mask_in_kwargs:
            mask = kwargs["attn_mask"]
        elif len(args) >= 4:
            mask = args[3]
        query = args[0] if args else kwargs.get("query")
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
            if mask_in_kwargs:
                kwargs["attn_mask"] = float_mask
            else:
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
    def sdpa(*args, **kwargs):
        q: Any = args[0] if args else kwargs.get("query")
        k: Any = args[1] if len(args) > 1 else kwargs.get("key")
        v: Any = args[2] if len(args) > 2 else kwargs.get("value")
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
        if len(args) > 2:
            args = (*args[:2], padded, *args[3:])
        else:
            kwargs["value"] = padded
        return original(*args, **kwargs)[..., :width].contiguous()

    return sdpa


def replace_flash_small_head(original: Any) -> Any:
    """Serve explicitly requested flash on verified small dense head widths."""
    import math

    import torch

    @functools.wraps(original)
    def sdpa(*args, **kwargs):
        names = ("query", "key", "value", "attn_mask", "dropout_p", "is_causal")
        if (
            len(args) > 6
            or set(kwargs) - set(names) - {"scale", "enable_gqa"}
            or set(names[: len(args)]) & set(kwargs)
        ):
            return original(*args, **kwargs)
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


def _make_scatter(original: Any) -> Any:
    import torch

    @functools.wraps(original)
    def scatter(self, dim, index, *args, **kwargs):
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
    generators are rejected exactly like CUDA ones would be. accelerate builds
    sampler generators from ``torch.get_default_device()``, which the MT-TE
    musa module forces to ``musa:<current>`` -- so both the seedable sampler
    and the non-seedable distributed path end up with a MUSA generator and
    every shuffled Trainer dataloader crashes before its first batch. Normalize
    a MUSA generator to a CPU generator seeded from the *same* seed
    (``initial_seed()``). This starts a CPU RNG stream; it does not transfer
    an advanced MUSA RNG state or retarget external generator references.
    CPU generators, ``None`` (torch builds its own CPU generator) and every
    non-MUSA process delegate untouched.
    """
    import torch

    @functools.wraps(original)
    def __iter__(self):
        generator = getattr(self, "generator", None)
        if (
            generator is not None
            and getattr(getattr(generator, "device", None), "type", None) == "musa"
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
        target="torch:Tensor.scatter",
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
        target="torch:Tensor.scatter_",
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
        version_gates=_TORCH_MUSA_GATE,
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
            "seed exactly."
        ),
        strategy=(
            "Wrap RandomSampler.__iter__: when the sampler carries a "
            "generator whose device is musa, replace it with a CPU generator "
            "seeded from generator.initial_seed() on first iteration "
            "and delegate. CPU generators, generator=None (torch builds its "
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


# These defects were reproduced on the concrete 2.7.1 vendor build; unlike
# older records, no untested vendor minor release is enabled by these gates.
PATCHES += (
    AttrPatch(
        id="torch.ops.sdpa.half-bool-mask",
        target="torch.nn.functional:scaled_dot_product_attention",
        replace=replace_half_sdpa,
        version_gates=("torch_musa ==2.7.1",),
        rationale="Arcee left-padding produces NaN SDPA outputs even with finite fp16 Q/K/V; bf16 has the same fully-masked-row defect.",
        strategy="Encode half-precision MUSA bool masks with finite additive bias and zero fully masked output rows, preserving the full original signature. Other dtypes and devices delegate. Independent of the existing fp32 repair.",
        upstream="torch_musa 2.7.1 SDPA; Transformers Arcee eager_matches_sdpa left-padding; recorded CPU reference and gradient comparison in the round report",
        remove_when="Remove after half-precision partial and fully-masked rows match the independent reference in forward and backward with this patch disabled.",
    ),
    AttrPatch(
        id="torch.ops.sdpa.short-value-pad",
        target="torch.nn.functional:scaled_dot_product_attention",
        replace=replace_sdpa_value_padding,
        version_gates=("torch_musa ==2.7.1",),
        rationale="MuDNN Math SDPA rejects mixed Q/K and V widths, including fp32 48/32 and half 8/4, although the SDPA contract permits them.",
        strategy="For plain Tensor/Parameter 4D floating MUSA inputs with equal Q/K width greater than V width, zero-pad V to Q width and slice the output back. Scale, mask, backend selection and dropout stay unchanged; never retry a failed kernel.",
        upstream="torch.nn.functional.scaled_dot_product_attention independent value embedding dimension; DeepseekV3 recorded input [13,4,7,48]/[13,4,7,32]",
        remove_when="Remove when native mixed-width SDPA passes model, gradient and checkpoint tests without padding on the supported vendor build.",
    ),
    AttrPatch(
        id="torch.ops.pad.long-right-replicate",
        target="torch.nn.functional:pad",
        replace=replace_long_pad,
        version_gates=("torch_musa ==2.7.1",),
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
        version_gates=("torch_musa ==2.7.1",),
        rationale="Native small-head Flash backward differs from the CPU reference (fp16 width 4, query length 3 / key length 7); padded head width 64 passes the output and gradient checks.",
        strategy="Only when math is disabled and flash enabled, pad plain dense fp16/bf16 equal-batch/head Q/K/V widths 4/8/16/32 to 64, retain the original scale, and return contiguous output at the original V width. Scope is zero dropout, no or bool mask, and noncausal or square causal attention; other requests delegate. Temporary Q/K/V storage grows up to 16x for width 4.",
        upstream="torch.nn.functional.scaled_dot_product_attention; torch.nn.attention.sdpa_kernel; eight CPU-reference Flash forward/backward cases on torch_musa 2.7.1, round report",
        remove_when="Remove when native small-head Flash passes the same value/gradient tests without padding; do not substitute math for explicitly requested flash.",
    ),
)
