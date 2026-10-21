"""Keep observable half addmm results before FP32 attention computation."""

from __future__ import annotations

import functools
import sys
import weakref
from typing import Any

from ..._engine import HookPatch, compat

_owned: tuple[Any, Any, Any, list, Any, Any, Any] | None = None


def _protect_addmm_rounding(original: Any) -> Any:
    import torch

    aten = torch.ops.aten
    views = frozenset(
        (
            aten.view.default,
            aten.reshape.default,
            aten._unsafe_view.default,
            aten.permute.default,
            aten.transpose.int,
            aten.alias.default,
            aten.detach.default,
            aten.expand.default,
        )
    )
    conversions = frozenset(
        (aten._to_copy.default, torch.ops.prims.convert_element_type.default)
    )

    @functools.wraps(original)
    def check(match):
        allowed = original(match)
        if not allowed:
            return allowed
        node = match.output_node()
        value = node.meta.get("val")
        if getattr(getattr(value, "device", None), "type", None) != "musa" or getattr(
            value, "dtype", None
        ) not in (torch.float16, torch.bfloat16):
            return allowed
        pending = list(node.users)
        seen = set()
        while pending:
            user = pending.pop()
            if user in seen:
                continue
            seen.add(user)
            if user.op != "call_function":
                continue
            if user.target in conversions:
                dtype = user.kwargs.get("dtype")
                if (
                    user.target is torch.ops.prims.convert_element_type.default
                    and len(user.args) > 1
                ):
                    dtype = user.args[1]
                if dtype == torch.float32:
                    return False
            elif user.target in views:
                pending.extend(user.users)
        return allowed

    return check


def _install_addmm_rounding() -> bool:
    global _owned
    import torch

    if not hasattr(torch, "musa") or torch.version.cuda is not None:
        return False
    if (
        _owned is not None
        or compat.module_source_contains(
            "torch._inductor.fx_passes.post_grad",
            "def should_prefer_unfused_addmm(match):",
            "extra_check=should_prefer_unfused_addmm,",
            "def unfuse_bias_add_to_pointwise(",
            "return x1 @ x2 + inp",
            "return all(is_pointwise_use(use) for use in output.users)",
        )
        is not True
    ):
        return False
    from torch._inductor.codecache import FxGraphHashDetails
    from torch._inductor.pattern_matcher import GraphPatternEntry

    # These classes are runtime patch targets; their static method types do
    # not describe replacement/restoration of the owned constructor objects.
    pattern_entry: Any = GraphPatternEntry
    cache_details_type: Any = FxGraphHashDetails
    original = pattern_entry.__init__
    original_cache = cache_details_type.__init__
    entries = []

    @functools.wraps(original)
    def initialize(self, pattern, extra_check, handler):
        module = sys.modules.get("torch._inductor.fx_passes.post_grad")
        owned_check = None
        if (
            module is not None
            and extra_check is getattr(module, "should_prefer_unfused_addmm", None)
            and getattr(handler, "__name__", None) == "unfuse_bias_add_to_pointwise"
            and getattr(handler, "__globals__", None) is vars(module)
            and getattr(extra_check, "__globals__", None) is vars(module)
            and getattr(getattr(handler, "__code__", None), "co_filename", None)
            == getattr(module, "__file__", None)
        ):
            owned_check = _protect_addmm_rounding(extra_check)
        result = original(self, pattern, owned_check or extra_check, handler)
        if owned_check is not None:
            entries.append((weakref.ref(self), extra_check, owned_check))
        return result

    @functools.wraps(original_cache)
    def cache_details(self, gm, example_inputs, fx_kwargs, inputs_to_check):
        result = original_cache(self, gm, example_inputs, fx_kwargs, inputs_to_check)
        # Pattern choices affect generated code but are not native cache-key
        # fields. Namespace corrected artifacts without deleting user caches.
        self._tma_addmm_rounding_policy = "half-upcast-v1"
        return result

    pattern_entry.__init__ = initialize
    try:
        cache_details_type.__init__ = cache_details
    except BaseException:
        if pattern_entry.__init__ is initialize:
            pattern_entry.__init__ = original
        if cache_details_type.__init__ is cache_details:
            cache_details_type.__init__ = original_cache
        raise
    _owned = (
        GraphPatternEntry,
        original,
        initialize,
        entries,
        FxGraphHashDetails,
        original_cache,
        cache_details,
    )
    return True


def _uninstall_addmm_rounding() -> None:
    global _owned
    if _owned is None:
        return
    cls, original, replacement, entries, cache_cls, cache_before, cache_after = _owned
    for ref, before, after in entries:
        entry = ref()
        if entry is not None and entry.extra_check is after:
            entry.extra_check = before
    if cache_cls.__init__ is cache_after:
        cache_cls.__init__ = cache_before
    if cls.__init__ is replacement:
        cls.__init__ = original
    _owned = None


PATCHES = (
    HookPatch(
        id="torch.inductor.addmm-preserve-half-upcast",
        trigger="torch._inductor.fx_passes.post_grad",
        run=_install_addmm_rounding,
        undo=_uninstall_addmm_rounding,
        version_gates=("torch>=2.9.0,<2.9.1", "torch_musa>=2.9.0,<2.9.1"),
        rationale="Unfusing a half MUSA addmm into mm and pointwise bias lets a following FP32 cast fuse away the half bias-result rounding, changing EOMT attention inputs.",
        strategy="At native pattern registration, wrap only the exact bias-unfusion predicate. Preserve native addmm when its MUSA fp16/bf16 output reaches an FP32 conversion through views. Keep other devices, dtypes, patterns and choices unchanged; include a versioned field in native AOT/FX cache details so old artifacts cannot bypass the repair. Undo only owned constructors/predicates and retain later third-party writes.",
        upstream="Torch v2.7.1 and vendor 2.9.0.post1 post_grad should_prefer_unfused_addmm and unfuse_bias_add_to_pointwise share the audited predicate/handler contract; current device acceptance is limited to 2.9.",
        remove_when="Native MUSA addmm-to-FP32 compilation preserves the required half result and full EomtAttention forward/backward matches eager without the predicate repair.",
    ),
)
