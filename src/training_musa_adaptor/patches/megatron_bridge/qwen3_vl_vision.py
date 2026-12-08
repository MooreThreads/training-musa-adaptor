"""Qwen3-VL vision encoder: shape-keyed caches instead of per-step host syncs (16017891).

Upstream derives every image's position-embedding interpolation indices,
rotary position ids and packed-sequence metadata from the device ``grid_thw``
tensor on each forward: ``.item()``/``.tolist()`` round trips, Python loops
that build lists and copy them back with ``torch.tensor``, and a device
``max``. All of it depends only on the (t, h, w) of each image, which repeats
across steps. Read ``grid_thw`` to the host once per forward, build each
per-shape tensor once, and reuse it.

The cached tensors carry no autograd history (indices, interpolation weights,
the rotary frequency table and ``cu_seqlens``); every differentiable operation
(``pos_embed`` lookup, weighting, rotary gather) still runs per call, so the
forward and backward are the upstream computation. Caches are bounded
(``_MAX_ENTRIES`` per kind, oldest evicted) and keyed by device and dtype.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

from ..._engine import AttrPatch
from ..._engine.compat import source_digest_matches

if TYPE_CHECKING:  # annotations only; runtime imports stay inside functions
    import torch

#: sha256 of the reviewed Megatron-Bridge 0.4.2 bodies; the three helpers are
#: byte-identical in 0.6.2, ``forward`` is not (see FORWARD_062_SHA).
ROT_POS_EMB_SHA = "d942484059e24716e721bd869cea4ce3bd4f452f95563dcd8aa03b00ef24796d"
FAST_POS_EMBED_INTERPOLATE_SHA = (
    "3b69d50c79a8011362b2d8e381812fc791b28d9248c52362df88ca1401ff663a"
)
BUILD_PACKED_SEQ_PARAMS_SHA = (
    "daa65c1d650a6d8796608912bb95abdae86ae2def8b09a522dc0c16c22ee6952"
)
FORWARD_SHA = "036f42779c47a9bf815a45e096e749999399a3c5d6330acda5976324a038f8f8"
#: 0.6.2-0.7.0 ``forward``: the 0.4.2 body plus the vision CUDA-graph padding path.
FORWARD_062_SHA = "aa4a6da519edfda2222eb373b760cc0b06174a5caad6301562fb2ea1e8defce9"
#: 0.7.1 ``forward``: updates the CUDA-graph padding/merger branch; eager path unchanged.
FORWARD_071_SHA = "68ca2afc51940d0f11844489758169dcf109f2f2e1591d724c05de81e49a70f5"

_MAX_ENTRIES = 128
_CACHE_ATTR = "_training_musa_adaptor_grid_caches"


def _caches(model) -> dict:
    caches = model.__dict__.get(_CACHE_ATTR)
    if caches is None:
        caches = {
            "pos_interpolate": {},
            "rot_pos_ids": {},
            "rot_freq": {},
            "packed_seq": {},
        }
        model.__dict__[_CACHE_ATTR] = caches
    return caches


def _cache_put(cache: dict, key, value):
    if len(cache) >= _MAX_ENTRIES:
        cache.pop(next(iter(cache)))
    cache[key] = value
    return value


def grid_thw_to_shape(grid_thw: torch.Tensor) -> tuple[tuple[int, int, int], ...]:
    """One host copy of ``grid_thw`` as a hashable tuple of (t, h, w)."""
    return tuple(
        (int(t), int(h), int(w)) for t, h, w in grid_thw.detach().cpu().tolist()
    )


def _pos_interpolate_tensors(model, t: int, h: int, w: int, device, dtype):
    import torch

    cache = _caches(model)["pos_interpolate"]
    key = (t, h, w, str(device), str(dtype))
    cached = cache.get(key)
    if cached is not None:
        return cached

    side = model.num_grid_per_side
    h_idxs = torch.linspace(0, side - 1, h)
    w_idxs = torch.linspace(0, side - 1, w)

    h_idxs_floor = h_idxs.int()
    w_idxs_floor = w_idxs.int()
    h_idxs_ceil = (h_idxs.int() + 1).clip(max=side - 1)
    w_idxs_ceil = (w_idxs.int() + 1).clip(max=side - 1)

    dh = h_idxs - h_idxs_floor
    dw = w_idxs - w_idxs_floor

    base_h = h_idxs_floor * side
    base_h_ceil = h_idxs_ceil * side

    idx_tensor = torch.stack(
        (
            (base_h[None].T + w_idxs_floor[None]).flatten(),
            (base_h[None].T + w_idxs_ceil[None]).flatten(),
            (base_h_ceil[None].T + w_idxs_floor[None]).flatten(),
            (base_h_ceil[None].T + w_idxs_ceil[None]).flatten(),
        )
    ).long()
    weight_tensor = torch.stack(
        (
            ((1 - dh)[None].T * (1 - dw)[None]).flatten(),
            ((1 - dh)[None].T * dw[None]).flatten(),
            (dh[None].T * (1 - dw)[None]).flatten(),
            (dh[None].T * dw[None]).flatten(),
        )
    )
    value = (idx_tensor.to(device=device), weight_tensor.to(device=device, dtype=dtype))
    return _cache_put(cache, key, value)


def _rot_freq_table(model, max_hw: int) -> torch.Tensor:
    cache = _caches(model)["rot_freq"]
    device = model.pos_embed.weight.device
    key = (max_hw, str(device))
    cached = cache.get(key)
    if cached is not None:
        return cached
    freq_table = model.rotary_pos_emb(max_hw)
    if freq_table.device != device:
        freq_table = freq_table.to(device=device)
    return _cache_put(cache, key, freq_table)


def _rot_pos_ids(model, t: int, h: int, w: int, device) -> torch.Tensor:
    import torch

    cache = _caches(model)["rot_pos_ids"]
    key = (t, h, w, str(device))
    cached = cache.get(key)
    if cached is not None:
        return cached

    merge_size = model.spatial_merge_size
    merged_h, merged_w = h // merge_size, w // merge_size
    block_rows = torch.arange(merged_h, device=device)
    block_cols = torch.arange(merged_w, device=device)
    intra_row = torch.arange(merge_size, device=device)
    intra_col = torch.arange(merge_size, device=device)

    row_idx = (
        block_rows[:, None, None, None] * merge_size + intra_row[None, None, :, None]
    )
    col_idx = (
        block_cols[None, :, None, None] * merge_size + intra_col[None, None, None, :]
    )
    row_idx = row_idx.expand(merged_h, merged_w, merge_size, merge_size).reshape(-1)
    col_idx = col_idx.expand(merged_h, merged_w, merge_size, merge_size).reshape(-1)
    pos_ids = torch.stack((row_idx, col_idx), dim=-1).long()
    if t > 1:
        pos_ids = pos_ids.repeat(t, 1)
    return _cache_put(cache, key, pos_ids.contiguous())


# ---------------------------------------------------------------------------
# Qwen3VLVisionModel methods
# ---------------------------------------------------------------------------
def rot_pos_emb(self, grid_thw: torch.Tensor, *, grid_thw_shape=None) -> torch.Tensor:
    """Upstream ``rot_pos_emb`` from per-shape cached position ids."""
    import torch

    if grid_thw_shape is None:
        grid_thw_shape = grid_thw_to_shape(grid_thw)

    max_hw = max(max(h, w) for _, h, w in grid_thw_shape)
    freq_table = _rot_freq_table(self, max_hw)
    pos_ids = [
        _rot_pos_ids(self, t, h, w, freq_table.device) for t, h, w in grid_thw_shape
    ]
    pos_ids = pos_ids[0] if len(pos_ids) == 1 else torch.cat(pos_ids, dim=0)
    embeddings = freq_table[pos_ids]  # lookup rotary embeddings
    return embeddings.flatten(1)


def fast_pos_embed_interpolate(self, grid_thw, *, grid_thw_shape=None) -> torch.Tensor:
    """Upstream bilinear position-embedding interpolation from cached indices/weights."""
    import torch

    if grid_thw_shape is None:
        grid_thw_shape = grid_thw_to_shape(grid_thw)

    device = self.pos_embed.weight.device
    dtype = self.pos_embed.weight.dtype
    idx_tensors, weight_tensors, patch_lengths = [], [], []
    for t, h, w in grid_thw_shape:
        idx_tensor, weight_tensor = _pos_interpolate_tensors(
            self, t, h, w, device, dtype
        )
        idx_tensors.append(idx_tensor)
        weight_tensors.append(weight_tensor)
        patch_lengths.append(h * w)

    idx_tensor = (
        idx_tensors[0] if len(idx_tensors) == 1 else torch.cat(idx_tensors, dim=1)
    )
    weight_tensor = (
        weight_tensors[0]
        if len(weight_tensors) == 1
        else torch.cat(weight_tensors, dim=1)
    )
    pos_embeds = self.pos_embed(idx_tensor) * weight_tensor[:, :, None]
    patch_pos_embeds = pos_embeds[0] + pos_embeds[1] + pos_embeds[2] + pos_embeds[3]
    patch_pos_embeds = patch_pos_embeds.split(patch_lengths)

    patch_pos_embeds_permute = []
    merge_size = self.config.spatial_merge_size
    for pos_embed, (t, h, w) in zip(patch_pos_embeds, grid_thw_shape, strict=False):
        pos_embed = pos_embed.repeat(t, 1)
        pos_embed = (
            pos_embed.view(
                t, h // merge_size, merge_size, w // merge_size, merge_size, -1
            )
            .permute(0, 1, 3, 2, 4, 5)
            .flatten(0, 4)
        )
        patch_pos_embeds_permute.append(pos_embed)
    return torch.cat(patch_pos_embeds_permute)


def build_packed_seq_params(
    self, grid_thw: torch.Tensor | None, *, grid_thw_shape=None
):
    """Upstream packed-sequence metadata (one sequence per frame) from host shapes.

    ``max_seqlen`` becomes a Python int instead of a 0-d device tensor, which
    is what the attention backends convert it to anyway.
    """
    import torch
    from megatron.core.packed_seq_params import PackedSeqParams

    if grid_thw_shape is None:
        grid_thw_shape = grid_thw_to_shape(grid_thw)

    cache = _caches(self)["packed_seq"]
    key = (grid_thw_shape, str(grid_thw.device))
    cached = cache.get(key)
    if cached is None:
        seqlens = []
        for t, h, w in grid_thw_shape:
            seqlens.extend([h * w] * t)
        cu_seqlens = [0]
        for seqlen in seqlens:
            cu_seqlens.append(cu_seqlens[-1] + seqlen)
        cu_seqlens = torch.tensor(cu_seqlens, dtype=torch.int32, device=grid_thw.device)
        cached = _cache_put(cache, key, (cu_seqlens, max(seqlens)))

    cu_seqlens, max_seqlen_q = cached
    return PackedSeqParams(
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_kv=cu_seqlens,
        qkv_format="thd",
        max_seqlen_q=max_seqlen_q,
        max_seqlen_kv=max_seqlen_q,
    )


def forward(
    self,
    hidden_states: torch.Tensor | None,
    grid_thw: torch.Tensor,
    inference_params=None,
    extra_block_kwargs: dict = None,
):
    """Upstream forward with one host read of ``grid_thw`` shared by all helpers."""
    import torch

    assert grid_thw is not None
    assert self.input_tensor is None
    assert inference_params is None

    hidden_states = self.patch_embed(hidden_states)
    grid_thw_shape = grid_thw_to_shape(grid_thw)

    pos_embeds = self.fast_pos_embed_interpolate(
        grid_thw, grid_thw_shape=grid_thw_shape
    )
    hidden_states = hidden_states + pos_embeds

    seq_len, _ = hidden_states.size()

    rotary_pos_emb = self.rot_pos_emb(grid_thw, grid_thw_shape=grid_thw_shape)
    rotary_pos_emb = rotary_pos_emb.reshape(seq_len, 1, 1, -1).repeat(1, 1, 1, 2)
    hidden_states = hidden_states[:, None]

    hidden_states, deepstack_feature_lists = self.decoder(
        hidden_states=hidden_states,
        attention_mask=None,
        inference_params=inference_params,
        rotary_pos_emb=rotary_pos_emb,
        packed_seq_params=self.build_packed_seq_params(
            grid_thw, grid_thw_shape=grid_thw_shape
        ),
        **(extra_block_kwargs or {}),
    )

    hidden_states = self.merger(hidden_states)

    # Encodes images into continuous embeddings that can be forwarded to the language model.
    split_sizes = [
        t * h * w // self.spatial_merge_size**2 for t, h, w in grid_thw_shape
    ]
    hidden_states = torch.split(hidden_states, split_sizes)
    hidden_states = torch.cat(hidden_states, dim=0)
    return hidden_states, deepstack_feature_lists


def wrap_forward_062(original):
    """0.6.2-0.7.x ``forward``: CUDA-graph padding runs upstream, other calls share one host read.

    0.6.2-0.7.1 differ from 0.4.2 only when ``_uses_vision_cuda_graph()`` (TE CUDA
    graphs while training: fixed-length padding and, in 0.7.1, zeroing/slicing padded
    merger rows). With that off and all three cached helper methods still owned by
    this patch (no subclass or instance override), the eager body matches 0.4.2,
    which :func:`forward` reproduces with ``grid_thw`` read once.
    """
    helpers = (fast_pos_embed_interpolate, rot_pos_emb, build_packed_seq_params)

    @functools.wraps(original)
    def wrapped(
        self,
        hidden_states: torch.Tensor | None,
        grid_thw: torch.Tensor,
        inference_params=None,
        extra_block_kwargs: dict = None,
    ):
        # An instance or subclass can override any helper after installation.
        # Only our three bound methods accept the private host-shape argument.
        if self._uses_vision_cuda_graph() or any(
            getattr(getattr(self, helper.__name__, None), "__func__", None)
            is not helper
            for helper in helpers
        ):
            return original(
                self, hidden_states, grid_thw, inference_params, extra_block_kwargs
            )
        return forward(
            self, hidden_states, grid_thw, inference_params, extra_block_kwargs
        )

    return wrapped


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

_BRIDGE_042_VARIANT_GATES = ("megatron-bridge >=0.4.2,<0.4.3",)
#: 0.6.2-0.7.x forward variant: accepts reviewed FORWARD_062_SHA (0.6.2-0.7.0)
#: and FORWARD_071_SHA (0.7.1, e5e4889); both delegate CUDA-graph padding to
#: upstream and share the identical eager body. <0.8 is a conservative boundary.
_BRIDGE_062_VARIANT_GATES = ("megatron-bridge >=0.6.2,<0.8",)
#: Helper targets source-verified identical (or contract-compatible) across
#: Megatron-Bridge 0.4.2-0.7.1; <0.8 is a conservative re-check bound
#: (no 0.8 tag exists upstream).
_BRIDGE_STABLE_GATES = ("megatron-bridge >=0.4.2,<0.8",)
_VISION = "megatron.bridge.models.qwen_vl.modelling_qwen3_vl.vision_model"
_VISION_RATIONALE = (
    "Every vision forward rebuilds per-image metadata from the device grid_thw: "
    "{what}. It depends only on each image's (t, h, w), which repeats across "
    "steps, yet costs host syncs and host-built tensors per step (16017891)."
)


def _vision_method(name: str, sha: str, patch_id: str):
    """``sha`` names the module constant holding the reviewed digest."""

    def replace(current):
        if not source_digest_matches(current, globals()[sha], patch_id):
            return None
        return globals()[name]

    return replace


def _vision_id(method: str) -> str:
    return f"megatron.bridge.qwen3-vl.vision.{method.replace('_', '-')}.shape-cache"


def _vision_record(
    method: str,
    sha: str,
    rationale: str,
    strategy: str,
    requires: tuple[str, ...] = (),
    *,
    gates: tuple[str, ...] = _BRIDGE_STABLE_GATES,
    reviewed: str = "0.4.2/0.6.2/0.7.1",
) -> AttrPatch:
    patch_id = _vision_id(method)
    return AttrPatch(
        id=patch_id,
        target=f"{_VISION}:Qwen3VLVisionModel.{method}",
        replace=_vision_method(method, sha, patch_id),
        requires=requires,
        version_gates=gates,
        rationale=rationale,
        strategy=strategy
        + f" Declines when the upstream body digest differs from the reviewed {reviewed} source.",
        upstream=(
            f"Megatron-Bridge {reviewed} models/qwen_vl/modelling_qwen3_vl/vision_model.py:"
            f"Qwen3VLVisionModel.{method}"
        ),
        remove_when=(
            "Remove when upstream derives vision grid metadata without per-step device "
            "round trips and the vision parity test passes with this id disabled."
        ),
    )


_HELPER_IDS = tuple(
    _vision_id(m)
    for m in ("fast_pos_embed_interpolate", "rot_pos_emb", "build_packed_seq_params")
)
_FORWARD_062_ID = "megatron.bridge.qwen3-vl.vision.forward.shape-cache.bridge062"


def _forward_062(current):
    from ..._engine.compat import source_sha256

    if source_sha256(current) not in (FORWARD_062_SHA, FORWARD_071_SHA):
        if not source_digest_matches(current, FORWARD_062_SHA, _FORWARD_062_ID):
            return None
    return wrap_forward_062(current)


PATCHES = (
    _vision_record(
        "fast_pos_embed_interpolate",
        "FAST_POS_EMBED_INTERPOLATE_SHA",
        _VISION_RATIONALE.format(
            what="bilinear interpolation indices and weights built in Python loops "
            "via .tolist() and copied back with torch.tensor"
        ),
        "Cache the (4, h*w) index and weight tensors per (t, h, w, device, dtype); the "
        "pos_embed lookup, weighting and permutation still run per call, so gradients "
        "reach pos_embed exactly as upstream.",
    ),
    _vision_record(
        "rot_pos_emb",
        "ROT_POS_EMB_SHA",
        _VISION_RATIONALE.format(
            what="the rotary frequency table sized by a device max().item() and the "
            "per-image rotary position ids"
        ),
        "Cache the frequency table per (max_hw, device) and position ids per "
        "(t, h, w, device); neither carries autograd history.",
    ),
    _vision_record(
        "build_packed_seq_params",
        "BUILD_PACKED_SEQ_PARAMS_SHA",
        _VISION_RATIONALE.format(
            what="cu_seqlens via repeat_interleave/cumsum and a device max"
        ),
        "Build cu_seqlens on the host once per grid shape tuple and reuse the int32 "
        "device tensor (never mutated); max_seqlen becomes a Python int, the value the "
        "attention backends convert the 0-d tensor to.",
    ),
    _vision_record(
        "forward",
        "FORWARD_SHA",
        _VISION_RATIONALE.format(
            what="grid_thw is read by each helper separately and split sizes come from "
            "a device prod().tolist()"
        ),
        "The 0.4.2 body with grid_thw copied to the host once and the (t, h, w) tuple "
        "passed to the three helpers; split sizes are computed from it. Requires the "
        "three helper patches, whose replacements accept that extra argument.",
        requires=_HELPER_IDS,
        gates=_BRIDGE_042_VARIANT_GATES,
        reviewed="0.4.2",
    ),
    AttrPatch(
        id=_FORWARD_062_ID,
        target=f"{_VISION}:Qwen3VLVisionModel.forward",
        replace=_forward_062,
        requires=_HELPER_IDS,
        version_gates=_BRIDGE_062_VARIANT_GATES,
        rationale=_VISION_RATIONALE.format(
            what="grid_thw is read by each helper separately and split sizes come from "
            "a device prod().tolist()"
        ),
        strategy=(
            "0.6.2-0.7.x variant of the forward patch: while the vision encoder uses TE "
            "CUDA graphs in training (_uses_vision_cuda_graph) or an instance/subclass "
            "overrides any of the three helper methods, the upstream forward runs "
            "unchanged (preserving 0.7.1's padded merger zeroing/slicing); otherwise the "
            "eager body matches 0.4.2 and runs with one shared grid_thw host read. "
            "Requires the three helper patches. Declines when the upstream body digest "
            "differs from the reviewed 0.6.2-0.7.0 or 0.7.1 source."
        ),
        upstream=(
            "Megatron-Bridge 0.6.2/0.7.0/0.7.1 (v0.7.1 e5e4889) "
            "models/qwen_vl/modelling_qwen3_vl/vision_model.py:"
            "Qwen3VLVisionModel.forward, _vision_forward_packed_attention_setup"
        ),
        remove_when=(
            "Remove when upstream derives vision grid metadata without per-step device "
            "round trips and the vision parity test passes with this id disabled."
        ),
    ),
)


def _vision_attention_backend(original):
    import inspect

    from ...backends import musa_available

    if not musa_available() or tuple(inspect.signature(original).parameters) != (
        "hf_config",
        "megatron_config",
    ):
        return None

    @functools.wraps(original)
    def get_vision_model_config(hf_config, megatron_config=None):
        vision = original(hf_config, megatron_config)
        if megatron_config is not None:
            vision.attention_backend = getattr(
                megatron_config, "attention_backend", vision.attention_backend
            )
            vision.flash_attention_version = getattr(
                megatron_config,
                "flash_attention_version",
                vision.flash_attention_version,
            )
        return vision

    return get_vision_model_config


PATCHES += (
    AttrPatch(
        id="megatron.bridge.qwen3-vl.vision.attention-backend",
        target="megatron.bridge.models.qwen_vl.modelling_qwen3_vl.transformer_config:get_vision_model_config",
        replace=_vision_attention_backend,
        version_gates=("megatron-bridge >=0.7,<0.8", "megatron-core >=0.20,<0.21"),
        rebind_prefixes=("megatron.bridge.models.qwen_vl",),
        rationale="The vision config defaults to auto even when the language model explicitly uses flash. Core 0.20 enforces process-wide TE settings when constructing both models.",
        strategy="Propagate the language model's attention backend and FlashAttention version to the vision config created by the shared Qwen3-VL and Qwen3.5-VL factory.",
        upstream="Megatron-Bridge 0.7.1 get_vision_model_config and Megatron Core 0.20 VisionModule initialization.",
        remove_when="Bridge propagates both process-wide choices in its vision config factory.",
    ),
)
