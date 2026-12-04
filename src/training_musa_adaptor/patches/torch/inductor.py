"""Preserve inductor GPU-device discovery, half addmm and musagraph steps on MUSA."""

from __future__ import annotations

import functools
import sys
import weakref
from typing import Any

from ..._engine import AttrPatch, HookPatch, compat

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


def replace_get_default_gpu_device_type(original: Any) -> Any:
    """Resolve the sole real GPU backend when the cuda compat shim is live."""
    import torch

    if (
        compat.module_source_contains(
            "torch._inductor.runtime.benchmarking",
            "GPU_BENCHMARK_DEVICE_TYPES = (",
            "def _get_default_gpu_device_type() -> str:",
            "assert len(avail_gpus) <= 1",
            'return "cuda" if len(avail_gpus) == 0 else avail_gpus.pop()',
        )
        is not True
    ):
        return None

    @functools.wraps(original)
    def _get_default_gpu_device_type() -> str:
        musa = getattr(torch, "musa", None)
        if (
            torch.version.cuda is None
            and musa is not None
            and torch.cuda.is_available()
            and musa.is_available()
        ):
            # A CUDA-less torch build can only report torch.cuda
            # availability through the compat shim, so MUSA is the sole
            # real backend; the upstream collector would count the shim's
            # "cuda" plus MUSA and fail its single-backend assert.
            return "musa"
        return original()

    return _get_default_gpu_device_type


# torch_musa 2.13 swaps the tree manager behind torch.compile to
# musagraph_trees (vendored compile_fx defers to musagraphify), but the
# public torch.compiler.cudagraph_mark_step_begin() keeps stepping only the
# upstream cudagraph_trees MarkStepBox, and nothing inside torch_musa steps
# the musagraph counter.  With that counter dead, registering a second
# compiled function within one inference step looks like a new generation:
# the manager ends the current warmup early and deallocates the previous
# function's output weakrefs as overwritten, so the next registration
# raises "accessing tensor output of CUDAGraphs that has been overwritten
# by a subsequent run" while merely reading input storage.  transformers
# diffusion_gemma hits this: its compiled EB sampler marks one step per
# denoising iteration while reusing musagraph pool outputs across steps.
def replace_cudagraph_mark_step_begin(original: Any) -> Any:
    """Step the musagraph generation counter the MUSA compile stack reads."""
    if (
        compat.module_source_contains(
            "torch.compiler",
            "def cudagraph_mark_step_begin():",
            "from torch._inductor import cudagraph_trees",
            "cudagraph_trees.mark_step_begin()",
        )
        is not True
    ):
        return None
    if (
        compat.module_source_contains(
            "torch_musa._inductor.musagraph_trees",
            "def mark_step_begin() -> None:",
            "MarkStepBox.mark_step_counter -= 1",
        )
        is not True
    ):
        return None
    # The musagraph handle resolves lazily on the first call.  Applying at
    # the torch.compiler import boundary (the activation channel intercepts
    # ``import torch`` while torch/__init__ is still executing) runs this
    # factory on a partially initialized torch, and importing torch_musa
    # there fails because torch_musa touches torch.compiler at module scope.
    # By the first call the runtime is fully initialized; a damaged
    # torch_musa still raises its original error instead of declining.
    musagraph_mark_step_begin = None

    @functools.wraps(original)
    def cudagraph_mark_step_begin() -> None:
        # Native step first with its semantics untouched, then the musagraph
        # step the vendored compile stack actually consults.  Both counters
        # are plain ints, so stepping with nothing compiled yet is
        # side-effect free, exactly like the native function.
        nonlocal musagraph_mark_step_begin
        if musagraph_mark_step_begin is None:
            from torch_musa._inductor.musagraph_trees import (
                mark_step_begin as musagraph_handle,
            )

            musagraph_mark_step_begin = musagraph_handle
        original()
        musagraph_mark_step_begin()

    return cudagraph_mark_step_begin


PATCHES = (
    HookPatch(
        id="torch.inductor.addmm-preserve-half-upcast",
        trigger="torch._inductor.fx_passes.post_grad",
        run=_install_addmm_rounding,
        undo=_uninstall_addmm_rounding,
        version_gates=("torch_musa>=2.9.0,<2.10.0",),
        rationale="Unfusing a half MUSA addmm into mm and pointwise bias lets a following FP32 cast fuse away the half bias-result rounding, changing EOMT attention inputs.",
        strategy="At native pattern registration, wrap only the exact bias-unfusion predicate. Preserve native addmm when its MUSA fp16/bf16 output reaches an FP32 conversion through views. Keep other devices, dtypes, patterns and choices unchanged; include a versioned field in native AOT/FX cache details so old artifacts cannot bypass the repair. Undo only owned constructors/predicates and retain later third-party writes.",
        upstream="Torch v2.7.1 and vendor 2.9.0.post1 post_grad should_prefer_unfused_addmm and unfuse_bias_add_to_pointwise share the audited predicate/handler contract; current device acceptance is limited to 2.9.",
        remove_when="Native MUSA addmm-to-FP32 compilation preserves the required half result and full EomtAttention forward/backward matches eager without the predicate repair.",
    ),
    AttrPatch(
        id="torch.inductor.benchmark-default-device-musa",
        target="torch._inductor.runtime.benchmarking:_get_default_gpu_device_type",
        replace=replace_get_default_gpu_device_type,
        version_gates=("torch_musa>=2.13,<2.14",),
        rationale=(
            "The cuda compat shim installed for transformers.testing_utils makes"
            " torch.cuda.is_available() true on the CUDA-less MUSA torch build,"
            " so the v2.13 collector iterating GPU_BENCHMARK_DEVICE_TYPES sees"
            " the shim's 'cuda' plus torch_musa's 'musa' and fails its"
            " single-backend assert inside compile benchmarking, surfacing as"
            " BackendCompilerFailed for every compiled transformers case."
        ),
        strategy=(
            "Before delegation, when torch has no CUDA support"
            " (torch.version.cuda is None), torch.musa is available and"
            " torch.cuda.is_available() is true -- possible only through the"
            " compat shim on this build -- return 'musa', matching the"
            " shim-free single-backend result. Real CUDA builds, MUSA-absent,"
            " shim-inactive and every other state reach the original function"
            " with its assert semantics untouched. The factory fingerprints"
            " the audited v2.13 collector source and declines on drift; the"
            " wrapper keeps the argumentless signature."
        ),
        upstream=(
            "torch/_inductor/runtime/benchmarking.py compared across upstream"
            " tags v2.7.1, v2.8.0, v2.9.0, v2.10.0, v2.11.0, v2.12.0 and"
            " v2.13.0: GPU_BENCHMARK_DEVICE_TYPES and _get_default_gpu_device_type"
            " first ship in v2.13.0 (const, def and assert byte-identical in the"
            " installed editable 2.13.0.post1) with a single intra-module caller,"
            " so no rebinding is needed. torch_musa 2.13.0.post1+ea6d1ac"
            " _inductor/utils.py _apply_util_patches appends 'musa' to that tuple"
            " and registers the native musa benchmarker, so the returned device"
            " type has a real dispatch. The >=2.13 lower bound is the first"
            " torch_musa line pairing that integration with the torch 2.13"
            " collector; <2.14 is a conservative boundary for the unverified"
            " future line, not a proven incompatibility."
        ),
        remove_when=(
            "Remove when inductor device-type discovery or the vendor stack"
            " resolves shim coexistence, and the recorded compile failures"
            " pass on MUSA with this patch disabled in a fresh process."
        ),
    ),
    AttrPatch(
        id="torch.compiler.musagraph-mark-step",
        target="torch.compiler:cudagraph_mark_step_begin",
        replace=replace_cudagraph_mark_step_begin,
        version_gates=("torch_musa>=2.13,<2.14",),
        rationale=(
            "torch_musa 2.13 routes compiled functions through its musagraph"
            " tree manager (vendored compile_fx defers to musagraphify)"
            " while the public torch.compiler.cudagraph_mark_step_begin()"
            " keeps stepping only the upstream cudagraph_trees MarkStepBox,"
            " and nothing inside torch_musa steps the musagraph counter."
            " With that counter dead, registering a second compiled function"
            " in one inference step looks like a new generation, so the"
            " manager ends the current warmup early and deallocates the"
            " previous function's output weakrefs as overwritten; the next"
            " registration then raises 'accessing tensor output of"
            " CUDAGraphs that has been overwritten by a subsequent run'"
            " while merely reading input storage (transformers"
            " diffusion_gemma compiled EB sampler)."
        ),
        strategy=(
            "Keep the argumentless signature. Call the native function"
            " first with its semantics untouched, then step the musagraph"
            " MarkStepBox so generation boundaries land where the vendored"
            " compile stack actually reads them. Both counters are plain"
            " ints, so stepping before anything compiled is side-effect"
            " free, exactly like the native function. The factory"
            " fingerprints the vendored torch.compiler forwarding body and"
            " the musagraph mark_step_begin contract and declines on"
            " either drift; the musagraph handle resolves lazily on the"
            " first call and is cached, because applying at the"
            " torch.compiler import boundary runs while torch is still"
            " partially initialized and importing torch_musa there crashes"
            " on its own module-scope torch.compiler access."
        ),
        upstream=(
            "torch/compiler/__init__.py in the installed editable"
            " 2.13.0.post1 defines cudagraph_mark_step_begin() whose body"
            " imports torch._inductor.cudagraph_trees and calls"
            " mark_step_begin(); the vendored file carries no local"
            " modifications. torch_musa 2.13.0.post1+ea6d1ac"
            " musagraph_trees.py mark_step_begin() decrements"
            " MarkStepBox.mark_step_counter with the same body as upstream"
            " cudagraph_trees, while vendored compile_fx.py routes compiled"
            " functions to musagraphify_impl; the manager's generation"
            " state machine, weakref registration and overwrite marking"
            " were verified line-equivalent apart from recorded renames,"
            " and musagraph's own error message points at the"
            " non-existent torch.compiler.musagraph_mark_step_begin()."
            " 2.13 is the first torch_musa line pairing musagraph tree"
            " management with the 2.13 compile stack; earlier lines and"
            " the <2.14 upper bound are unverified conservative"
            " boundaries."
        ),
        remove_when=(
            "Remove when the MUSA stack steps the musagraph tree manager"
            " from the public mark-step entry or retires the musagraph"
            " counter, and the recorded diffusion_gemma compiled-sampler"
            " failure passes with this patch disabled in a fresh process."
        ),
    ),
)
