"""Reuse Qwen vision metadata through the upstream precomputed-kwargs seam.

Each wrapper owns weak model keys and bounded constant-only caches. Eager calls
read the grid once on the host; graph capture may only reuse the same grid
object/version warmed on that stream. No public vision helper is replaced.
"""

from __future__ import annotations

import ast
import functools
import inspect
import textwrap
import weakref
from collections import OrderedDict
from contextvars import ContextVar
from typing import Any, cast

from ..._engine import AttrPatch
from ..._engine.compat import distribution_version

_MAX_ENTRIES = 16
_MAX_BYTES = 64 * 1024 * 1024
_KEYS = ("interp_indices", "interp_weights", "position_ids", "cu_seqlens", "max_seqlen")
_CAPTURE_OWNERS: ContextVar[tuple] = ContextVar(
    "qwen_vision_capture_owners", default=()
)
_ACTIVE_METADATA: ContextVar[tuple | None] = ContextVar(
    "qwen_vision_active_metadata", default=None
)
_ACTIVE_ATTENTION_LENGTHS: ContextVar[tuple | None] = ContextVar(
    "qwen_vision_active_attention_lengths", default=None
)
_TARGETS = (
    ("qwen3_vl", "Qwen3VLVisionModel", "qwen3-vl"),
    ("qwen3_vl_moe", "Qwen3VLMoeVisionModel", "qwen3-vl-moe"),
    ("qwen3_5", "Qwen3_5VisionModel", "qwen3_5"),
    ("qwen3_5_moe", "Qwen3_5MoeVisionModel", "qwen3_5-moe"),
)
_ATTENTION_TARGETS = (
    ("qwen3_vl", "Qwen3VLVisionAttention", "qwen3-vl"),
    ("qwen3_vl_moe", "Qwen3VLMoeVisionAttention", "qwen3-vl-moe"),
    ("qwen3_5", "Qwen3_5VisionAttention", "qwen3_5"),
    ("qwen3_5_moe", "Qwen3_5MoeVisionAttention", "qwen3_5-moe"),
)


def _upstream_kwargs(kwargs, metadata):
    forwarded = {key: value for key, value in kwargs.items() if key not in _KEYS}
    forwarded.update({key: metadata[key] for key in _KEYS})
    return forwarded


def _attention_lengths(shape):
    # HF's eager VisionAttention splits one h*w segment per temporal frame;
    # spatial merge happens later in the vision merger.  This mirrors
    # get_vision_cu_seqlens without touching a device tensor or calling .tolist.
    return tuple(h * w for t, h, w in shape for _ in range(t))


def _versions(metadata):
    return tuple(getattr(value, "_version", None) for value in metadata.values())


class _Cache:
    """Owned by one weak model key in one installed wrapper."""

    def __init__(self):
        self.entries = OrderedDict()
        self.grids = OrderedDict()
        self.nbytes = 0

    def get(self, key):
        entry = self.entries.get(key)
        if entry is None:
            return None
        metadata, versions, nbytes = entry
        if versions != _versions(metadata):
            del self.entries[key]
            self.nbytes -= nbytes
            return None
        self.entries.move_to_end(key)
        return metadata

    def put(self, key, metadata):
        nbytes = sum(
            value.numel() * value.element_size()
            for value in metadata.values()
            if hasattr(value, "numel")
        )
        if nbytes > _MAX_BYTES:
            return
        previous = self.entries.pop(key, None)
        if previous is not None:
            self.nbytes -= previous[2]
        while self.entries and (
            len(self.entries) >= _MAX_ENTRIES or self.nbytes + nbytes > _MAX_BYTES
        ):
            _, (_, _, old_bytes) = self.entries.popitem(last=False)
            self.nbytes -= old_bytes
        self.entries[key] = (metadata, _versions(metadata), nbytes)
        self.nbytes += nbytes

    def attach(self, metadata, name, value):
        """Add a lazily computed constant to its owning entry.

        RotaryEmbedding is a real module call with hooks, so it must stay in
        the original forward boundary.  The first eager call computes it
        there; this updates the byte accounting without retaining a model or
        input tensor in the cache.
        """
        metadata[name] = value
        for key, (entry, _, old_bytes) in tuple(self.entries.items()):
            if entry is not metadata:
                continue
            new_bytes = sum(
                item.numel() * item.element_size()
                for item in metadata.values()
                if hasattr(item, "numel")
            )
            if new_bytes > _MAX_BYTES:
                self.entries.pop(key)
                self.nbytes -= old_bytes
                return
            self.entries[key] = (metadata, _versions(metadata), new_bytes)
            self.nbytes += new_bytes - old_bytes
            while self.entries and self.nbytes > _MAX_BYTES:
                oldest, (_, _, removed_bytes) = next(iter(self.entries.items()))
                if oldest == key and len(self.entries) == 1:
                    break
                self.entries.pop(oldest)
                self.nbytes -= removed_bytes
            return

    def remember_grid(self, grid, key):
        self.grids[id(grid)] = (weakref.ref(grid), grid._version, key)
        self.grids.move_to_end(id(grid))
        while len(self.grids) > _MAX_ENTRIES:
            self.grids.popitem(last=False)

    def captured(self, grid, settings):
        saved = self.grids.get(id(grid))
        if saved is None:
            return None
        reference, version, key = saved
        if reference() is not grid or version != grid._version or key[1] != settings:
            return None
        return self.get(key)


def _helpers(original):
    raw = inspect.unwrap(original)
    if getattr(raw, "__module__", "") not in {
        f"transformers.models.{name}.modeling_{name}" for name, _, _ in _TARGETS
    }:
        return None
    try:
        source = textwrap.dedent(inspect.getsource(raw))
    except (OSError, TypeError):
        return None
    tree = ast.parse(source)
    # These are call-contract probes, not a hash of an entire model file.
    expected = (
        "get_vision_interpolation_indices_and_weights(grid_thw, "
        "num_grid_per_side=self.num_grid_per_side, mode=self.interpolation_mode, "
        "align_corners=self.interpolation_align_corners, "
        "spatial_merge_size=self.config.spatial_merge_size, kwargs=kwargs)",
        "get_vision_position_ids(grid_thw, self.spatial_merge_size, kwargs=kwargs)",
        "get_vision_attention_seqlens(grid_thw, self.config, kwargs=kwargs)",
    )
    helpers = []
    for expression in expected:
        wanted = ast.parse(expression, mode="eval").body
        assert isinstance(wanted, ast.Call) and isinstance(wanted.func, ast.Name)
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == wanted.func.id
        ]
        if len(calls) != 1 or ast.dump(calls[0]) != ast.dump(wanted):
            return None
        helper = raw.__globals__.get(wanted.func.id)
        if getattr(helper, "__module__", None) != "transformers.vision_utils":
            return None
        helpers.append(helper)
    return tuple(helpers)


def replace_vision_forward(original: Any) -> Any:
    helpers = _helpers(original)
    if helpers is None or any(
        distribution_version(name) is None for name in ("transformers", "torch-musa")
    ):
        return None
    # HF's config/output decorators actually declare (self, *args, **kwargs).
    # Mirror that declaration and let the captured chain reject invalid calls.
    parameters = tuple(
        inspect.signature(original, follow_wrapped=False).parameters.values()
    )
    if [(p.name, p.kind) for p in parameters] != [
        ("self", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        ("args", inspect.Parameter.VAR_POSITIONAL),
        ("kwargs", inspect.Parameter.VAR_KEYWORD),
    ]:
        return None

    import torch

    interpolation, positions, attention_lengths = helpers
    caches: weakref.WeakKeyDictionary[Any, _Cache] = weakref.WeakKeyDictionary()

    @functools.wraps(original)
    def forward(self, *args, **kwargs):
        if (
            len(args) > 2
            or (args and "hidden_states" in kwargs)
            or (len(args) > 1 and "grid_thw" in kwargs)
            or any(key in kwargs for key in _KEYS)
        ):
            return original(self, *args, **kwargs)
        hidden: Any = args[0] if args else kwargs.get("hidden_states")
        grid: Any = args[1] if len(args) > 1 else kwargs.get("grid_thw")
        if (
            type(hidden) is not torch.Tensor
            or type(grid) is not torch.Tensor
            or grid.device.type != "musa"
            or hidden.device != grid.device
            or grid.dtype not in (torch.int32, torch.int64)
            or grid.ndim != 2
            or grid.shape[1] != 3
            or grid.shape[0] == 0
            or torch.is_inference(grid)
            or torch.compiler.is_compiling()
            or torch.jit.is_tracing()
            or type(self).__hash__ is None
        ):
            return original(self, *args, **kwargs)
        side = self.num_grid_per_side
        merge = self.spatial_merge_size
        interp_merge = self.config.spatial_merge_size
        mode = self.interpolation_mode
        align = self.interpolation_align_corners
        attention = self.config._attn_implementation
        if (
            any(
                type(value) is not int or value <= 0
                for value in (side, merge, interp_merge)
            )
            or mode not in ("bilinear", "bicubic")
            or type(align) is not bool
            or (attention is not None and type(attention) is not str)
        ):
            return original(self, *args, **kwargs)
        musa = cast(Any, torch).musa
        with musa.device(grid.device):
            stream = musa.current_stream().musa_stream
            capturing = musa.is_current_stream_capturing()
        settings = (
            grid.device,
            grid.dtype,
            hidden.dtype,
            stream,
            side,
            merge,
            interp_merge,
            mode,
            align,
            attention,
        )
        cache = caches.get(self)
        if capturing:
            owners = _CAPTURE_OWNERS.get()
            if not owners:
                raise RuntimeError(
                    "Qwen vision shape cache: capture needs the graph-owner patches "
                    "and torch.musa.graph, or explicitly precomputed kwargs"
                )
            metadata = None if cache is None else cache.captured(grid, settings)
            if metadata is None:
                raise RuntimeError(
                    "Qwen vision shape cache: warm the same unchanged grid and model "
                    "on the capture stream before capture"
                )
            # A graph can outlive cache eviction and uninstall. The graph itself
            # must retain the constants whose addresses were captured, just as
            # the caller retains static graph inputs. No training tensors here.
            owners[-1]._training_musa_adaptor_vision_metadata[id(metadata)] = metadata
            token = _ACTIVE_METADATA.set((None, metadata))
            lengths_token = _ACTIVE_ATTENTION_LENGTHS.set(
                metadata["_tma_attention_lengths"]
            )
            try:
                return original(
                    self,
                    *args,
                    **_upstream_kwargs(kwargs, metadata),
                )
            finally:
                _ACTIVE_ATTENTION_LENGTHS.reset(lengths_token)
                _ACTIVE_METADATA.reset(token)
        # This is the only MUSA-to-host read in an eligible eager forward.
        host_grid = grid.detach().cpu()
        shape = tuple(tuple(row) for row in host_grid.tolist())
        if any(
            t <= 0
            or h <= 0
            or w <= 0
            or h % merge
            or w % merge
            or h % interp_merge
            or w % interp_merge
            for t, h, w in shape
        ):
            return original(self, *args, **kwargs)
        key = (shape, settings)
        if cache is None:
            cache = _Cache()
            caches[self] = cache
        metadata = cache.get(key)
        if metadata is None:
            # Constants created in inference mode cannot be saved for backward
            # by a later training call. Build ordinary, gradient-free tensors.
            with torch.inference_mode(False), torch.no_grad():
                indices, weights = interpolation(
                    host_grid,
                    side,
                    mode=mode,
                    align_corners=align,
                    spatial_merge_size=interp_merge,
                )
                position_ids = positions(host_grid, merge)
                cu_seqlens, max_seqlen = attention_lengths(host_grid, self.config)
                values = (indices, weights, position_ids, cu_seqlens, max_seqlen)
                metadata = {
                    name: (
                        value.to(grid.device)
                        if isinstance(value, torch.Tensor)
                        else value
                    )
                    for name, value in zip(_KEYS, values, strict=True)
                }
                metadata["_tma_attention_lengths"] = _attention_lengths(shape)
            cache.put(key, metadata)
        cache.remember_grid(grid, key)
        token = _ACTIVE_METADATA.set((cache, metadata))
        lengths_token = _ACTIVE_ATTENTION_LENGTHS.set(
            metadata["_tma_attention_lengths"]
        )
        try:
            return original(
                self,
                *args,
                **_upstream_kwargs(kwargs, metadata),
            )
        finally:
            _ACTIVE_ATTENTION_LENGTHS.reset(lengths_token)
            _ACTIVE_METADATA.reset(token)

    return forward


# Version audit: the seam anchors are unchanged from v5.16.0
# through v5.19.0 -- the three get_vision_* precomputed-kwarg helper calls
# (one each per forward), the vision_utils helper bodies (text-equal), and
# the (self, *args, **kwargs) signature declared by the stable
# merge_with_config_defaults/capture_outputs decorators. v5.17.0+ only
# reworks the rotary call inside the wrapped original forward
# (self.rotary_pos_emb(position_ids) ->
# self.rotary_pos_emb(hidden_states, position_ids)), which does not touch
# the injection seam. Real-machine 5.17.0: applied. <5.20 is a conservative
# check boundary (5.20+ unaudited), not a proven break.
MODEL_PATCHES = tuple(
    AttrPatch(
        id=f"transformers.{patch_name}.vision.shape-cache",
        target=f"transformers.models.{module_name}.modeling_{module_name}:{class_name}.forward",
        replace=replace_vision_forward,
        version_gates=("transformers >=5.16,<5.20",),
        rationale="Repeated Qwen image/video grids rebuild constant interpolation, rotary-position and attention-length metadata every forward.",
        strategy="Wrap only the Qwen VisionModel forward after vision RoPE; inject upstream precomputed kwargs from a weak-model, bounded shape/device/dtype/config/stream cache. Preserve explicit kwargs, non-MUSA, compile/tracing and invalid grids. Eager reads grid once; capture requires same-grid warmup. Cache holds no training tensors; helper errors propagate.",
        upstream=f"Transformers {module_name}.{class_name}.forward and vision_utils precomputed kwargs audited in v5.16.0/5.16.1/5.17.0/5.18.0/5.19.0 (seam anchors and decorators unchanged); applied on installed v5.17.0.",
        remove_when="Remove when upstream reuses equivalent constant metadata or measured host-work savings no longer justify the cache.",
    )
    for module_name, class_name, patch_name in _TARGETS
)


def replace_rotary_forward(original: Any) -> Any:
    """Reuse the frequency table for the position object from the active cache."""
    if getattr(original, "__module__", "") not in {
        f"transformers.models.{name}.modeling_{name}" for name, _, _ in _TARGETS
    }:
        return None
    if any(
        distribution_version(name) is None for name in ("transformers", "torch-musa")
    ):
        return None
    parameters = tuple(
        inspect.signature(original, follow_wrapped=False).parameters.values()
    )
    if [(p.name, p.kind) for p in parameters] != [
        ("self", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        ("position_ids", inspect.Parameter.POSITIONAL_OR_KEYWORD),
    ]:
        return None
    import torch

    @functools.wraps(original)
    def forward(self, position_ids):
        active = _ACTIVE_METADATA.get()
        if (
            active is None
            or type(position_ids) is not torch.Tensor
            or active[1].get("position_ids") is not position_ids
        ):
            return original(self, position_ids)
        cache, metadata = active
        cached = metadata.get("_tma_rotary_pos_emb")
        if cached is None:
            with torch.no_grad():
                cached = original(self, position_ids)
            if cache is not None:
                cache.attach(metadata, "_tma_rotary_pos_emb", cached)
            else:
                metadata["_tma_rotary_pos_emb"] = cached
        return cached

    return forward


def _native_or_cached_lengths(lengths):
    active = _ACTIVE_ATTENTION_LENGTHS.get()
    return active if active is not None else lengths.tolist()


def _rewrite_attention(original):
    raw = inspect.unwrap(original)
    try:
        lines, start = inspect.getsourcelines(raw)
    except (OSError, TypeError):
        return None
    tree = ast.parse(textwrap.dedent("".join(lines)))
    definition = tree.body[0]
    matches = [
        node
        for node in ast.walk(definition)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "tolist"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "lengths"
    ]
    if len(matches) != 1:
        return None
    ast.increment_lineno(tree, start - 1)

    class Rewrite(ast.NodeTransformer):
        def visit_Call(self, node):
            if node is matches[0]:
                replacement = ast.parse(
                    "_tma_native_or_cached_lengths(lengths)", mode="eval"
                ).body
                return ast.copy_location(replacement, node)
            return self.generic_visit(node)

    definition = Rewrite().visit(definition)
    outer = ast.parse("def bind(_tma_native_or_cached_lengths):\n    pass").body[0]
    assert isinstance(outer, ast.FunctionDef)
    outer.body = [
        definition,
        ast.Return(value=ast.Name(id=definition.name, ctx=ast.Load())),
    ]
    tree.body = [outer]
    ast.fix_missing_locations(tree)
    namespace: dict[str, Any] = {}
    exec(
        compile(tree, raw.__code__.co_filename, "exec", dont_inherit=True),
        raw.__globals__,
        namespace,
    )
    return namespace["bind"](_native_or_cached_lengths)


def replace_attention_forward(original: Any) -> Any:
    if getattr(original, "__module__", "") not in {
        f"transformers.models.{name}.modeling_{name}"
        for name, _, _ in _ATTENTION_TARGETS
    }:
        return None
    if any(
        distribution_version(name) is None for name in ("transformers", "torch-musa")
    ):
        return None
    parameters = tuple(
        inspect.signature(original, follow_wrapped=False).parameters.values()
    )
    expected = [
        ("self", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        ("hidden_states", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        ("cu_seqlens", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        ("position_embeddings", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        ("max_seqlen", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        ("kwargs", inspect.Parameter.VAR_KEYWORD),
    ]
    if [(p.name, p.kind) for p in parameters] != expected:
        return None
    rewritten = _rewrite_attention(original)
    if rewritten is None:
        return None

    @functools.wraps(original)
    def forward(
        self,
        hidden_states,
        cu_seqlens,
        position_embeddings=None,
        max_seqlen=None,
        **kwargs,
    ):
        lengths = _ACTIVE_ATTENTION_LENGTHS.get()
        if lengths is None:
            return original(
                self,
                hidden_states,
                cu_seqlens,
                position_embeddings,
                max_seqlen,
                **kwargs,
            )
        token = _ACTIVE_ATTENTION_LENGTHS.set(tuple(lengths))
        try:
            return rewritten(
                self,
                hidden_states,
                cu_seqlens,
                position_embeddings,
                max_seqlen,
                **kwargs,
            )
        finally:
            _ACTIVE_ATTENTION_LENGTHS.reset(token)

    if inspect.signature(forward, follow_wrapped=False) != inspect.signature(
        original, follow_wrapped=False
    ):
        return None
    return forward


# Version audit: VisionAttention.forward is text-equal across
# v5.16.0/5.16.1/5.17.0/5.18.0/5.19.0 (6-param signature, exactly one
# lengths.tolist() anchor, no decorators), and the factory's rewritten-source
# probe re-derives that anchor from the installed source at runtime.
# Real-machine 5.17.0: applied. <5.20 is a conservative check boundary
# (5.20+ unaudited), not a proven break.
ATTENTION_PATCHES = tuple(
    AttrPatch(
        id=f"transformers.{patch_name}.vision.shape-cache.attention",
        target=(
            f"transformers.models.{module_name}.modeling_{module_name}:"
            f"{class_name}.forward"
        ),
        replace=replace_attention_forward,
        version_gates=("transformers >=5.16,<5.20",),
        rationale="Qwen eager vision attention calls lengths.tolist(), which is a host read forbidden during MUSA graph capture even when cu_seqlens metadata was warmed.",
        strategy="For the four audited VisionAttention sources only, replace that single split-length anchor with the tuple derived from the active shape-cache grid. Unknown source, absent internal metadata and standalone calls remain upstream; no global list or attention rewrite is installed.",
        upstream="Qwen VisionAttention.forward text-equal in v5.16.0/5.16.1/5.17.0/5.18.0/5.19.0; applied on installed v5.17.0.",
        remove_when="Remove when upstream attention accepts precomputed Python segment lengths or no longer performs a host read during capture.",
    )
    for module_name, class_name, patch_name in _ATTENTION_TARGETS
)


# Version audit: the factory contract
# forward(self, position_ids) holds in v5.15.1/5.16.0/5.16.1. v5.17.0
# reworked all four VisionRotaryEmbedding.forward signatures to
# forward(self, x, position_ids) (frequency recomposition moved into the
# rotary class via compute_axial_rope_parameters/recomposition_frequencies),
# and v5.18.0/v5.19.0 keep the two-argument form, so the factory declines
# by design on 5.17+. The gate is narrowed to the audited window so the
# declaration matches the factory's actual acceptance; a 5.17+ variant is
# a known gap (same rework root as the vision-rope-angles family).
ROTARY_PATCHES = tuple(
    AttrPatch(
        id=f"transformers.{patch_name}.vision.shape-cache.rotary",
        target=(
            f"transformers.models.{module_name}.modeling_{module_name}:"
            f"{rotary_name}.forward"
        ),
        replace=replace_rotary_forward,
        version_gates=("transformers >=5.16,<5.17",),
        rationale="A warmed Qwen vision position-id entry also owns its fixed rotary frequency table, avoiding a device multiply on every repeated grid.",
        strategy="Only return a table for the position tensor published by the active model shape-cache wrapper; standalone and explicit-call rotary paths delegate. Compute once under no_grad, update the bounded entry, and let graph ownership retain the constant after eviction or uninstall.",
        upstream="Qwen VisionRotaryEmbedding.forward with the (self, position_ids) contract in v5.15.1/5.16.0/5.16.1; v5.17.0/5.18.0/5.19.0 changed to (self, x, position_ids) and are declined (5.17+ variant tracked as a known gap).",
        remove_when="Remove when upstream reuses the rotary frequency table for repeated position IDs or measured device work no longer justifies this companion wrapper.",
    )
    for module_name, _, patch_name in _TARGETS
    for rotary_name in (
        {
            "qwen3_vl": "Qwen3VLVisionRotaryEmbedding",
            "qwen3_vl_moe": "Qwen3VLMoeVisionRotaryEmbedding",
            "qwen3_5": "Qwen3_5VisionRotaryEmbedding",
            "qwen3_5_moe": "Qwen3_5MoeVisionRotaryEmbedding",
        }[module_name],
    )
)


def replace_graph_enter(original: Any) -> Any:
    if not _graph_signature(original, ("self",)):
        return None

    @functools.wraps(original)
    def __enter__(self):
        result = original(self)
        # ONLY may select enter without exit. Do not retain an owner unless
        # the cleanup half is installed; the consumer then explicitly refuses
        # implicit metadata during capture instead of keeping stale context.
        if not getattr(type(self).__exit__, "_tma_vision_cache_exit", False):
            return result
        self.musa_graph._training_musa_adaptor_vision_metadata = {}
        _CAPTURE_OWNERS.set((*_CAPTURE_OWNERS.get(), self.musa_graph))
        return result

    return __enter__


def replace_graph_exit(original: Any) -> Any:
    if not _graph_signature(original, ("self", "exc_type", "exc_value", "traceback")):
        return None

    @functools.wraps(original)
    def __exit__(self, exc_type, exc_value, traceback):
        try:
            return original(self, exc_type, exc_value, traceback)
        finally:
            owners = _CAPTURE_OWNERS.get()
            if owners and owners[-1] is self.musa_graph:
                _CAPTURE_OWNERS.set(owners[:-1])

    cast(Any, __exit__)._tma_vision_cache_exit = True
    return __exit__


def _graph_signature(original, names):
    if getattr(original, "__module__", "") != "torch_musa.musa_graph.graphs":
        return False
    if distribution_version("torch-musa") is None:
        return False
    parameters = tuple(
        inspect.signature(original, follow_wrapped=False).parameters.values()
    )
    return len(parameters) == len(names) and all(
        parameter.name == name
        and parameter.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
        and parameter.default is inspect.Parameter.empty
        for parameter, name in zip(parameters, names, strict=True)
    )


# These two local lifecycle wrappers are needed only to give captured constants
# an owner independent of cache lifetime. No general graph/planner API is added.
GRAPH_PATCHES = tuple(
    AttrPatch(
        id=f"transformers.qwen-vision.shape-cache.graph-{phase}",
        target=f"torch_musa.musa_graph.graphs:graph.{attribute}",
        replace=factory,
        version_gates=("torch_musa >=2.9.0,<2.14",),
        requires=(
            ("transformers.qwen-vision.shape-cache.graph-enter",)
            if phase == "exit"
            else ()
        ),
        rationale="Captured vision metadata must survive cache eviction and patch uninstall while its MUSAGraph remains alive.",
        strategy="Track the active torch.musa.graph context locally; attach only captured constant metadata to its MUSAGraph owner, clear context on exit including errors. Direct capture_begin callers must supply precomputed kwargs.",
        upstream="torch_musa.musa_graph.graphs.graph.__enter__/__exit__ in the 2.9.0.post1 runtime; torch-musa 2.13.0.post1 (ea6d1ac) graphs.py keeps the audited contract (module path torch_musa.musa_graph.graphs, class graph with the self.musa_graph owner, __enter__/__exit__ lifecycle, capture_begin/capture_end call sites), so the audited range covers the verified 2.13 line; 2.14 is an unaudited conservative bound, not a known break.",
        remove_when="Remove with the Qwen metadata cache or when upstream graph capture retains these external constant tensors itself.",
    )
    for phase, attribute, factory in (
        ("enter", "__enter__", replace_graph_enter),
        ("exit", "__exit__", replace_graph_exit),
    )
)

PATCHES = MODEL_PATCHES + ROTARY_PATCHES + ATTENTION_PATCHES + GRAPH_PATCHES
