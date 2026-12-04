"""Lazy CUDA-to-MUSA adaptation shared by every supported framework.

``torchada`` owns the general adapter when it is installed: CUDA namespaces,
device strings, tensor factories, distributed backends, and more. When it is
absent, this module provides a native Python fallback for the CUDA-style
surface used by the supported training paths. This module also owns a few gaps:
MUSA availability, the truthful CUDA build flag, CUDA tensor type names, the
graph capture surface, the graph-safe RNG methods the adapter's ``Generator``
proxy drops, the CUDA memory-stat family, the ``torch.backends.musa``
namespace, torch's standard inductor device-op overrides, and tensor subclass
transfers, the allocator OOM-observer binding, and the fp32 matmul TF32
contract. No torch or accelerator package is imported at module load.
Computational op repairs (SDPA bool masks, scatter index dtype, sampler
generators) live as independently disableable AttrPatches in
``patches/torch/ops.py``, not here.

Idempotent shared helper
------------------------
:func:`ensure_cuda_compat` is the single device-preparation entry point every
framework hook calls at its own verified import boundary. It is idempotent, records ownership/cleanup/failure state in this
module, and returns whether *this call* installed the layer (``True``) so the
calling hook can own the undo. It declines (``False``) when the layer is
already active -- undo ownership stays with whoever installed it -- and when
no MUSA device is visible: CPU/CUDA processes keep their original behavior
and ``torchada`` is never imported.

Mutation boundary
-----------------
Importing ``torch_musa`` and ``torchada`` has process-wide side effects. In
particular, torchada may replace ``torch.cuda`` and entries in ``sys.modules``;
there is no supported general undo API for those changes. We do not copy or
reverse torchada's implementation. :func:`unapply` restores only our attribute
overrides to their *post-torchada* state, and failed activation rolls those same
overrides back. Use a fresh process to remove the external adapters completely.

Our overrides operate in place on the objects exposed by the adapter. Undo is
identity-checked so a subsequent third-party replacement is not overwritten.
References captured elsewhere while the layer was active cannot be revoked.
"""

from __future__ import annotations

import functools
import logging
import sys
from threading import RLock
from typing import Any, cast

from .._engine import compat as _compat

__all__ = [
    "apply",
    "unapply",
    "is_applied",
    "ensure_cuda_compat",
    "torchada_version",
    "availability_owner",
    "ensure_cuda_compat_torchada",
]

logger = logging.getLogger("training_musa_adaptor")

_APPLIED = False
_AVAILABILITY_OWNER = None
_LOCK = RLock()
_MISSING = object()
# owner, attribute, previous direct binding, our replacement. Direct bindings
# matter: getattr() would populate torchada's caching proxy during bookkeeping.
_OVERRIDES: list[tuple[Any, str, Any, Any]] = []
# getter, setter, previous value, our value -- process-wide state that is not
# an attribute binding, restored only while unchanged.
_FLAGS: list[tuple[Any, Any, Any, Any]] = []


def _translate_device(device: Any, torch: Any, original_device: Any) -> Any:
    """Translate CUDA device specifications for the native fallback."""
    if isinstance(device, str):
        return (
            device.replace("cuda", "musa", 1)
            if device == "cuda" or device.startswith("cuda:")
            else device
        )
    if isinstance(device, original_device) and device.type == "cuda":
        return original_device("musa", device.index)
    return device


class _DeviceFactoryMeta(type):
    def __instancecheck__(cls, instance):
        original = getattr(cls, "_original", None)
        return original is not None and isinstance(instance, original)


class _DeviceFactory(metaclass=_DeviceFactoryMeta):
    # Filled with the captured runtime constructor before publishing the proxy.
    _original: Any = None

    def __new__(cls, device=None, index=None, *, type=None):
        original = cls._original
        if type is not None:
            device = type
        if isinstance(device, original):
            if device.type == "cuda":
                index = device.index if index is None else index
                device = "musa"
            else:
                return device
        device = _translate_device(device, _DEVICE_TORCH, original)
        if device is None and index is None:
            return original()
        return original(device, index) if index is not None else original(device)


_DEVICE_TORCH: Any = None


class _GeneratorFactoryMeta(type):
    def __instancecheck__(cls, instance):
        original = getattr(cls, "_original_c", None)
        return original is not None and isinstance(instance, original)


class _GeneratorFactory(metaclass=_GeneratorFactoryMeta):
    _original: Any = None
    _original_c: Any = None
    _original_device: Any = None

    def __new__(cls, device=None):
        if device is not None:
            device = _translate_device(device, _DEVICE_TORCH, cls._original_device)
        return cls._original(device=device)


def is_applied() -> bool:
    """Whether this project's overrides (including the native fallback) are installed."""
    return _APPLIED


def torchada_version() -> str:
    """Read the adapter version without importing it or torch."""
    import importlib.metadata as md

    try:
        return md.version("torchada")
    except md.PackageNotFoundError:  # torchada is an optional host component
        return "unknown"


def _set_attr(owner: Any, name: str, replacement: Any) -> None:
    previous = vars(owner).get(name, _MISSING)
    if previous is replacement:
        return
    _OVERRIDES.append((owner, name, previous, replacement))
    setattr(owner, name, replacement)


def _set_flag(getter: Any, setter: Any, value: Any) -> None:
    previous = getter()
    if previous == value:
        return
    _FLAGS.append((getter, setter, previous, value))
    setter(value)


def _register_native_empty_jit_alias(original: Any, replacement: Any) -> None:
    """Keep the native empty wrapper visible as its existing TorchScript op."""
    from torch.jit import _builtins

    table = _builtins._get_builtin_table()
    op = table.get(id(original))
    if op != "aten::empty" or id(replacement) in table:
        return

    def get_alias():
        return table.get(id(replacement), _MISSING)

    def set_alias(value):
        if value is _MISSING:
            table.pop(id(replacement), None)
        else:
            table[id(replacement)] = value

    # The undo callbacks keep this wrapper alive while its id is registered.
    _set_flag(get_alias, set_alias, op)


def _restore_overrides() -> None:
    while _FLAGS:
        getter, setter, previous, value = _FLAGS[-1]
        if getter() != value:
            logger.debug("Leaving a backend flag that was changed after activation")
        else:
            setter(previous)
        _FLAGS.pop()
    while _OVERRIDES:
        owner, name, previous, replacement = _OVERRIDES[-1]
        if vars(owner).get(name, _MISSING) is not replacement:
            logger.debug("Leaving subsequently replaced backend attribute %s", name)
        elif previous is _MISSING:
            delattr(owner, name)
        else:
            setattr(owner, name, previous)
        # Keep a failing restoration in the journal so unapply can be retried.
        _OVERRIDES.pop()


def _refresh_transformers_device_constants() -> None:
    """Invalidate only cached probes affected by the CUDA/MUSA aliases.

    Do not import transformers or clear unrelated package-availability caches.
    Refresh both after activation and after rollback/unapply, so the cached
    result always reflects the currently owned availability binding.
    """
    module = sys.modules.get("transformers.utils.import_utils")
    if module is None:
        return
    blocked, detail = _compat.check_version_gate("transformers >=5")
    if blocked:
        # The frozen-constant mechanism this refresh targets appeared in
        # transformers 5.x; older versions re-evaluate on every call.
        logger.debug("transformers device-constant refresh skipped (%s)", detail)
        return
    refreshed = False
    names = (
        "is_torch_cuda_available",
        "is_torch_bf16_gpu_available",
        "is_torch_fp16_available_on_device",
        "is_torch_bf16_available_on_device",
        "is_torch_tf32_available",
        "is_flash_attn_2_available",
        "is_flash_attn_3_available",
    )
    for name in names:
        fn = vars(module).get(name)
        clear = getattr(fn, "cache_clear", None)
        if not callable(clear):
            continue
        clear()
        refreshed = True
    if refreshed:
        # The curated list above is bound to the transformers freeze
        # mechanism (lru_cache + compile constants, transformers 5.x);
        # re-check it when transformers changes how it freezes probes.
        logger.debug(
            "transformers device-availability caches refreshed (transformers %s)",
            _compat.distribution_version("transformers"),
        )


def _alias_availability(torch: Any, musa: Any) -> None:
    """Framework CUDA assertions must query MUSA, not report a constant True."""
    _set_attr(torch.cuda, "is_available", musa.is_available)


def _import_torchada_without_sglang() -> Any:
    """Import torchada without letting it import the real ``sgl_kernel``.

    torchada's import-time ``_patch_flash_attn`` imports ``sgl_kernel`` to hang
    ``sgl_kernel.flash_attn`` off it, and the MUSA ``sgl_kernel`` imports
    ``sglang``, whose import-time ``apply_all()`` rewrites transformers
    globally (``PretrainedConfig.from_dict``, rope validation,
    ``NemotronHConfig._pattern_to_list`` ...) for sglang's own transformers
    version. A training process would silently run with those changes
    (Megatron-Bridge's NemotronH configs no longer validate). While torchada
    imports, ``sgl_kernel`` is reported missing, so torchada takes its own
    stub branch; the stub parent is then dropped and only torchada's
    ``sgl_kernel.flash_attn`` entry is kept, so a later ``import sgl_kernel``
    (sglang inference in the same process) still loads the real package.
    Nothing is blocked once sgl_kernel or sglang is already loaded.
    """
    import importlib.abc

    if any(name in sys.modules for name in ("torchada", "sgl_kernel", "sglang")):
        import torchada

        return torchada

    class _MissingSglKernel(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name == "sgl_kernel" or name.startswith("sgl_kernel."):
                raise ModuleNotFoundError(
                    f"No module named {name!r} (deferred while torchada imports)",
                    name=name,
                )
            return None

    finder = _MissingSglKernel()
    sys.meta_path.insert(0, finder)
    try:
        import torchada
    finally:
        if finder in sys.meta_path:
            sys.meta_path.remove(finder)
        stub = sys.modules.get("sgl_kernel")
        if (
            stub is not None
            and getattr(stub, "__spec__", None) is None
            and getattr(stub, "__file__", None) is None
        ):
            del sys.modules["sgl_kernel"]
    return torchada


def _install_native_musa_fallback(torch: Any, musa: Any) -> None:
    """Provide the small CUDA compatibility layer needed without torchada.

    ``torch_musa`` exposes the real backend under ``torch.musa`` but leaves
    CUDA spellings bound to PyTorch's CUDA extension.  The fallback translates
    those spellings at the Python boundary.  It intentionally owns no C++
    operator registry; operator-specific repairs remain ordinary TMA patches.
    """
    global _DEVICE_TORCH
    _DEVICE_TORCH = torch

    # DeviceContext sees the original C factory functions, not our Python
    # wrappers. Populate its lazy cache before rebinding torch factories so
    # with torch.device('meta') and set_default_device keep injecting devices.
    # Keep PyTorch's membership unchanged: *_like must inherit the input device.
    if hasattr(torch, "utils"):
        from torch.utils._device import _device_constructors

        _device_constructors()

    # Public CUDA queries, streams, memory and RNG all have MUSA counterparts.
    names = (
        "device",
        "device_of",
        "device_count",
        "current_device",
        "set_device",
        "get_device_name",
        "get_device_capability",
        "get_device_properties",
        "empty_cache",
        "synchronize",
        "current_stream",
        "default_stream",
        "set_stream",
        "stream",
        "Stream",
        "Event",
        "is_bf16_supported",
    )
    for name in names:
        value = getattr(musa, name, None)
        if value is not None:
            _set_attr(torch.cuda, name, value)

    # torch.cuda imports these functions from torch.cuda.random by value.
    # Rebinding only the root leaves the submodule's CUDA _lazy_init closure
    # active: Megatron 0.16.1 calls random.get_rng_state inside tracker.fork.
    # Patch both surfaces in place so previously imported module references
    # see the repair, and the existing ownership journal can undo it.
    cuda_random = getattr(torch.cuda, "random", None)
    for name in (
        "get_rng_state",
        "get_rng_state_all",
        "set_rng_state",
        "set_rng_state_all",
        "manual_seed",
        "manual_seed_all",
        "seed",
        "seed_all",
        "initial_seed",
    ):
        value = getattr(musa, name, None)
        if value is not None:
            _set_attr(torch.cuda, name, value)
            if cuda_random is not None:
                _set_attr(cuda_random, name, value)

    # Modules imported through torch.cuda.* must resolve to the MUSA modules.
    for suffix, value in (
        ("amp", getattr(musa, "amp", None)),
        ("graphs", getattr(musa, "graphs", None)),
        ("profiler", getattr(musa, "profiler", None)),
    ):
        if value is not None:
            _set_attr(torch.cuda, suffix, value)
            sys.modules[f"torch.cuda.{suffix}"] = value

    # Keep CUDA memory's compatibility-only classes (Megatron imports
    # CUDAPluggableAllocator from this module), while routing allocator
    # functions to torch_musa. Replacing the entire module loses those class
    # definitions and breaks framework-first imports.
    cuda_memory = getattr(torch.cuda, "memory", None)
    musa_memory = getattr(musa, "memory", None)
    if cuda_memory is not None and musa_memory is not None:
        for name in (
            "memory_allocated",
            "max_memory_allocated",
            "memory_reserved",
            "max_memory_reserved",
            "reset_peak_memory_stats",
            "reset_accumulated_memory_stats",
            "memory_stats",
            "memory_summary",
            "set_per_process_memory_fraction",
            "empty_cache",
            "_record_memory_history",
            "_snapshot",
        ):
            value = getattr(musa_memory, name, None)
            if value is not None:
                _set_attr(cuda_memory, name, value)

    if not hasattr(torch.cuda, "nvtx"):

        class _Nvtx:
            @staticmethod
            def range_push(message):
                return 0

            @staticmethod
            def range_pop():
                return None

            @staticmethod
            def range_start(message):
                return 0

            @staticmethod
            def range_end(range_id):
                return None

            @staticmethod
            def range(message, *args, **kwargs):
                from contextlib import nullcontext

                return nullcontext()

        _set_attr(torch.cuda, "nvtx", _Nvtx())

    original_device = vars(torch).get("device")
    if original_device is not None and original_device is not _DeviceFactory:
        _DeviceFactory._original = original_device
        _set_attr(torch, "device", _DeviceFactory)
        try:
            from torch.jit._builtins import _register_builtin

            _register_builtin(_DeviceFactory, "aten::device")
        except (AttributeError, ImportError, RuntimeError, TypeError):
            logger.debug(
                "native fallback could not register torch.device for TorchScript",
                exc_info=True,
            )
        try:
            from torch.fx.graph import _register_custom_builtin

            _register_custom_builtin(
                "device", "from torch import device", _DeviceFactory
            )
        except (AttributeError, ImportError, TypeError):
            logger.debug(
                "native fallback could not register torch.device for FX", exc_info=True
            )

    original_generator = vars(torch).get("Generator")
    original_c_generator = getattr(getattr(torch, "_C", None), "Generator", None)
    if original_generator is not None and original_generator is not _GeneratorFactory:
        _GeneratorFactory._original = original_generator
        _GeneratorFactory._original_c = original_c_generator
        _GeneratorFactory._original_device = original_device
        _set_attr(torch, "Generator", _GeneratorFactory)

    # Tensor and module CUDA transfers are the most common torchada surface.
    tensor = getattr(torch, "Tensor", None)
    original_to = vars(tensor).get("to") if tensor is not None else None
    if original_to is not None and not hasattr(original_to, "__tma_native_fallback__"):

        @functools.wraps(original_to)
        def to(self, *args, **kwargs):
            translated_args = list(args)
            if translated_args and isinstance(
                translated_args[0], (str, original_device)
            ):
                translated_args[0] = _translate_device(
                    translated_args[0], torch, original_device
                )
            elif len(translated_args) > 1 and isinstance(
                translated_args[1], (str, original_device)
            ):
                translated_args[1] = _translate_device(
                    translated_args[1], torch, original_device
                )
            if "device" in kwargs:
                kwargs["device"] = _translate_device(
                    kwargs["device"], torch, original_device
                )
            return original_to(self, *translated_args, **kwargs)

        cast(Any, to).__tma_native_fallback__ = True
        _set_attr(tensor, "to", to)

    original_pin_memory = (
        getattr(tensor, "pin_memory", None) if tensor is not None else None
    )
    if original_pin_memory is not None and not hasattr(
        original_pin_memory, "__tma_native_fallback__"
    ):

        @functools.wraps(original_pin_memory)
        def pin_memory(self, device=None):
            if device is not None:
                device = _translate_device(device, torch, original_device)
            return original_pin_memory(self, device=device)

        cast(Any, pin_memory).__tma_native_fallback__ = True
        _set_attr(tensor, "pin_memory", pin_memory)

    original_cuda = getattr(tensor, "cuda", None) if tensor is not None else None
    if original_cuda is not None and not hasattr(
        original_cuda, "__tma_native_fallback__"
    ):

        @functools.wraps(original_cuda)
        def cuda(self, device=None, non_blocking=False, memory_format=None):
            if hasattr(self, "musa"):
                kwargs = {"non_blocking": non_blocking}
                if memory_format is not None:
                    kwargs["memory_format"] = memory_format
                return self.musa(device=device, **kwargs)
            target = "musa" if device is None else f"musa:{device}"
            return self.to(target, non_blocking=non_blocking)

        cast(Any, cuda).__tma_native_fallback__ = True
        _set_attr(tensor, "cuda", cuda)

    original_is_cuda = getattr(tensor, "is_cuda", None) if tensor is not None else None
    if original_is_cuda is not None and not getattr(
        original_is_cuda, "__tma_native_fallback__", False
    ):

        def is_cuda(self):
            return self.device.type in ("cuda", "musa")

        cast(Any, is_cuda).__tma_native_fallback__ = True
        _set_attr(tensor, "is_cuda", property(is_cuda))

    nn = getattr(torch, "nn", None)
    module = getattr(nn, "Module", None)
    original_module_cuda = vars(module).get("cuda") if module is not None else None
    if original_module_cuda is not None and not hasattr(
        original_module_cuda, "__tma_native_fallback__"
    ):

        @functools.wraps(original_module_cuda)
        def module_cuda(self, device=None):
            if hasattr(self, "musa"):
                return self.musa(device=device)
            return self.to("musa" if device is None else f"musa:{device}")

        cast(Any, module_cuda).__tma_native_fallback__ = True
        _set_attr(module, "cuda", module_cuda)

    # Explicit factory device= arguments bypass Tensor.to(), so translate the
    # standard top-level constructors as well.
    factory_names = (
        "tensor",
        "as_tensor",
        "asarray",
        "empty",
        "zeros",
        "ones",
        "full",
        "rand",
        "randn",
        "randint",
        "arange",
        "linspace",
        "eye",
        "empty_like",
        "zeros_like",
        "ones_like",
        "full_like",
        "normal",
    )

    def make_factory(original):
        @functools.wraps(original)
        def factory(*args, **kwargs):
            if "device" in kwargs:
                kwargs["device"] = _translate_device(
                    kwargs["device"], torch, original_device
                )
            return original(*args, **kwargs)

        cast(Any, factory).__tma_native_fallback__ = True
        return factory

    for name in factory_names:
        original = vars(torch).get(name)
        if original is None or hasattr(original, "__tma_native_fallback__"):
            continue
        replacement = make_factory(original)
        _set_attr(torch, name, replacement)
        if name == "empty":
            _register_native_empty_jit_alias(original, replacement)

    original_set_default = vars(torch).get("set_default_device")
    if original_set_default is not None and not hasattr(
        original_set_default, "__tma_native_fallback__"
    ):

        @functools.wraps(original_set_default)
        def set_default_device(device):
            return original_set_default(
                _translate_device(device, torch, original_device)
            )

        cast(Any, set_default_device).__tma_native_fallback__ = True
        _set_attr(torch, "set_default_device", set_default_device)

    # torch.amp.autocast is used by newer Transformers; its device_type is a
    # string and therefore needs the same translation as tensor factories.
    # Keep the replacement a subclass of the original when it is a class:
    # torchada (imported at the root by the TE vendor build) subclasses
    # torch.amp.autocast on import, and subclassing a plain function breaks
    # that import. Arguments pass through except the translated first one,
    # so the original signature still rejects illegal calls; the passthrough
    # covers the two verified bases (torch's original class and torchada's
    # subclass), reached only via super().__init__.
    amp = getattr(torch, "amp", None)
    autocast = vars(amp).get("autocast") if amp is not None else None
    if autocast is not None and not hasattr(autocast, "__tma_native_fallback__"):
        if isinstance(autocast, type):
            # mypy cannot statically check a dynamic base class expression
            # (mypy#1080); the isinstance branch guarantees a class at runtime.

            class autocast_musa(cast(Any, autocast)):  # type: ignore[misc]
                """torch.amp.autocast that maps a 'cuda' device_type to 'musa'."""

                __tma_native_fallback__ = True

                def __init__(self, device_type, *args, **kwargs):
                    if device_type == "cuda":
                        device_type = "musa"
                    super().__init__(device_type, *args, **kwargs)

            autocast_musa.__module__ = autocast.__module__
            _set_attr(amp, "autocast", autocast_musa)

        else:

            @functools.wraps(autocast)
            def autocast_wrapper(device_type, *args, **kwargs):
                if device_type == "cuda":
                    device_type = "musa"
                return autocast(device_type, *args, **kwargs)

            cast(Any, autocast_wrapper).__tma_native_fallback__ = True
            _set_attr(amp, "autocast", autocast_wrapper)


_MEMORY_FAMILY = (
    "memory_allocated",
    "max_memory_allocated",
    "memory_reserved",
    "max_memory_reserved",
    "reset_peak_memory_stats",
    "reset_accumulated_memory_stats",
    "memory_stats",
    "memory_summary",
    "set_per_process_memory_fraction",
    # stream entry points: the CUDA-spelled ones defer to missing
    # torch._C._cuda* symbols (default_stream/current_stream/set_stream),
    # transformers' offloaded-cache machinery calls default_stream directly.
    "default_stream",
    "current_stream",
    "set_stream",
    "synchronize",
)


def _alias_memory_stats(torch: Any, musa: Any) -> None:
    """Route the CUDA memory/stream family to MUSA implementations.

    The CUDA-spelled callables on this build defer to ``torch._C._cuda*``
    symbols that do not exist (no ATen_cuda library), so a Trainer that asks
    for ``torch.cuda.reset_peak_memory_stats`` dies with AttributeError
    instead of reporting memory statistics, and offloaded-cache machinery
    dies on ``default_stream``. The MUSA implementations expose the same
    signatures; bindings already routed by another owner (torch_musa itself
    or TransformerEngine's musa module) are left alone.
    """
    for name in _MEMORY_FAMILY:
        musa_api = getattr(musa, name, None)
        if musa_api is None:
            continue
        current = getattr(torch.cuda, name, None)
        if current is musa_api or getattr(current, "__module__", "").startswith(
            "torch_musa"
        ):
            continue
        _set_attr(torch.cuda, name, musa_api)


def _expose_backends_musa(torch: Any) -> None:
    """Expose ``torch.backends.musa`` next to the existing ``mudnn`` entry.

    transformers' musa branch (``trainer_pt_utils``/``training_args``) sets
    ``torch.backends.musa.matmul.allow_tf32`` on MUSA builds, and upstream
    torch_musa is expected to provide that namespace. This build only ships
    ``torch.backends.mudnn``; expose a minimal ``musa`` namespace whose
    ``matmul.allow_tf32`` is the same switch, so the framework's musa branch
    behaves like its cuda branch instead of raising AttributeError. No-op
    when a ``musa`` namespace already exists (a newer torch_musa).
    """
    backends = getattr(torch, "backends", None)
    if backends is None or hasattr(backends, "musa"):
        return
    mudnn: Any = getattr(backends, "mudnn", None)
    if mudnn is None:
        return

    class _AllowTF32:
        """Proxies the mudnn TF32 switch under the musa spelling."""

        @property
        def allow_tf32(self):  # noqa: D102 - trivial alias
            return mudnn.allow_tf32

        @allow_tf32.setter
        def allow_tf32(self, value) -> None:
            mudnn.allow_tf32 = value

    class _MusaBackends:
        matmul = _AllowTF32()

    _set_attr(backends, "musa", _MusaBackends())


def _restore_truthful_cuda_build_flag(torch: Any) -> None:
    """Report ``torch.backends.cuda.is_built`` by the real build flag again.

    torchada's CUDA-compat layer overrides ``is_built`` to ``True`` on this
    stack, but the CUDA C++ extension is not part of the MUSA build: the
    symbols its consumers import (``torch._C._cuda_CUDAAllocator_AllocatorState``
    and friends, read by ``torch._inductor.cudagraph_trees`` behind
    ``if torch.backends.cuda.is_built():``) do not exist, so every inductor
    import -- and with it every torch.compile -- dies with ImportError before
    any compilation. Upstream's own definition is the build flag
    ``torch._C._has_cuda``; mirror it so the flag reflects build reality while
    MUSA availability stays expressed by ``torch.cuda.is_available``. The
    override is identity-tracked and undoable like the other aliases.
    """
    backends = getattr(torch, "backends", None)
    cuda_ns = getattr(backends, "cuda", None)
    if cuda_ns is None or not callable(getattr(cuda_ns, "is_built", None)):
        return

    def is_built() -> bool:
        """Upstream semantics: the build flag, not adapter-level optimism."""
        return bool(getattr(torch._C, "_has_cuda", False))

    _set_attr(cuda_ns, "is_built", is_built)


def _register_standard_inductor_overrides(torch: Any) -> None:
    """Register torch's standard inductor device-op overrides for CPU graphs.

    torch_musa registers its ``musa`` inductor overrides at import, which
    makes ``get_device_op_overrides``' lazy standard registration never run
    (its guard is ``if not device_op_overrides_dict``): the dict then only
    carries ``'musa'`` and every torch.compile on CPU dies with
    ``InductorError: KeyError: 'cpu'`` -- e.g. transformers' compile-safe
    availability helpers, and any CPU-side compiled preprocessing in a
    training process. Register the standard CPU/MPS overrides explicitly;
    importing the modules alone is not enough (they self-register at import
    only once per process, which already happened if anything compiled
    before this point). The CUDA module drags in the Triton stack and is
    deliberately left out: on MUSA inductor graphs run under the
    already-registered ``'musa'`` overrides.

    Note: this writes torch's global registry directly and is NOT tracked in
    ``_OVERRIDES`` -- the mutation has no safe undo (other owners may have
    consumed the entries) and survives ``unapply``, like torchada's own
    effects. It is idempotent and recorded in the ledger as a persistent
    device-layer side effect.
    """
    try:
        from torch._inductor.codegen import common as inductor_common
    except ModuleNotFoundError as exc:
        if exc.name not in {
            "torch._inductor",
            "torch._inductor.codegen",
            "torch._inductor.codegen.common",
        }:
            raise
        return
    overrides = getattr(inductor_common, "device_op_overrides_dict", None)
    if not isinstance(overrides, dict) or "cpu" in overrides:
        return
    register = inductor_common.register_device_op_overrides
    # CPU is the repair target: broken dependencies must fail activation,
    # rather than reporting success and deferring the failure to compilation.
    from torch._inductor.codegen.cpu_device_op_overrides import CpuDeviceOpOverrides

    register("cpu", CpuDeviceOpOverrides())
    if "mps" not in overrides:
        try:
            from torch._inductor.codegen.mps_device_op_overrides import (
                MPSDeviceOpOverrides,
            )
        except ModuleNotFoundError as exc:
            if exc.name != "torch._inductor.codegen.mps_device_op_overrides":
                raise
        else:
            register("mps", MPSDeviceOpOverrides())


def _alias_tensor_type_names(torch: Any) -> None:
    """Translate Tensor.type() queries; leave conversions and CPU names alone."""
    original_type = torch.Tensor.type

    @functools.wraps(original_type)
    def _type(self, *args, **kwargs):
        result = original_type(self, *args, **kwargs)
        if isinstance(result, str) and result.startswith("torch.musa."):
            return "torch.cuda." + result[len("torch.musa.") :]
        return result

    _set_attr(torch.Tensor, "type", _type)


def _alias_graph_apis(torch: Any, musa: Any) -> None:
    """Route the graph capture surface to the MUSA implementations.

    ``torch.cuda.CUDAGraph`` must be ``torch.musa.MUSAGraph``, and the capture
    context, pool handle and capture-state query must follow: on MUSA builds
    the stock CUDA spellings exist but have no capture bindings behind them
    ("Cannot initialize CUDA without ATen_cuda library"), while Megatron's
    CUDA-graph paths and TE's ``make_graphed_callables`` call the CUDA
    spellings. Bindings another owner already routed to torch_musa are left
    alone.
    """
    replacements = (
        ("CUDAGraph", getattr(musa, "MUSAGraph", None)),
        ("graph", getattr(musa, "graph", None)),
        ("graph_pool_handle", getattr(musa, "graph_pool_handle", None)),
        (
            "is_current_stream_capturing",
            getattr(musa, "is_current_stream_capturing", None),
        ),
    )
    for name, musa_api in replacements:
        if musa_api is None:  # Some backend releases do not expose graph support.
            continue
        current = getattr(torch.cuda, name, None)
        if current is musa_api or getattr(current, "__module__", "").startswith(
            "torch_musa"
        ):
            continue
        _set_attr(torch.cuda, name, musa_api)
    graphs = sys.modules.get("torch.cuda.graphs", getattr(musa, "graphs", None))
    if graphs is not None:
        graph_cls = getattr(musa, "MUSAGraph", None)
        if graph_cls is not None:
            _set_attr(graphs, "CUDAGraph", graph_cls)


_GENERATOR_GRAPHS_SAFE_METHODS = (
    "graphsafe_set_state",
    "graphsafe_get_state",
    "clone_state",
)


def _restore_generator_graphsafe_api(torch: Any) -> None:
    """Re-expose graph-safe RNG methods dropped by an adapter Generator proxy.

    torchada replaces ``torch.Generator`` with a factory wrapper whose
    instances are real ``torch._C.Generator`` objects, but the wrapper class
    itself loses ``graphsafe_set_state``/``graphsafe_get_state``/
    ``clone_state``. Megatron's ``CudaRNGStatesTracker`` and TE's
    ``graph_safe_rng_available()`` probe the class, so graph-safe RNG reads as
    unavailable even though every live generator supports it. Delegate the
    methods from the real Generator class; undo removes only the attributes
    this override added. No-op when the binding is the real class (or already
    carries the methods).
    """
    generator = getattr(torch, "Generator", None)
    original = getattr(getattr(torch, "_C", None), "Generator", None)
    if generator is None or original is None or generator is original:
        return
    for name in _GENERATOR_GRAPHS_SAFE_METHODS:
        if hasattr(generator, name) or not hasattr(original, name):
            continue
        _set_attr(generator, name, getattr(original, name))


def _alias_oom_observer(torch: Any) -> None:
    """Register allocator OOM observers under the CUDA binding name.

    ``torch._C._cuda_attach_out_of_memory_observer`` does not exist on the MUSA
    build and torchada does not translate it, although it already routes
    ``torch.cuda.memory._record_memory_history`` and ``_snapshot`` to torch_musa.
    torch_musa's ``_MUSAC._musa_attach_out_of_memory_observer`` takes the same
    ``(device, alloc, device_alloc, device_free)`` integer callback and fires on
    allocator OOM (measured on device), so the binding is a plain alias.
    Megatron's ``start_memory_history_recording`` (core_v0.19.0
    ``megatron/training/utils/utils.py``) and Megatron-Bridge's memory profiling
    call it right after enabling the history. A binding already provided by the
    stack is left alone.
    """
    binding = getattr(sys.modules.get("torch_musa"), "_MUSAC", None)
    attach = getattr(binding, "_musa_attach_out_of_memory_observer", None)
    torch_c = getattr(torch, "_C", None)
    if attach is None or torch_c is None:  # Some backend releases do not expose it.
        return
    if hasattr(torch_c, "_cuda_attach_out_of_memory_observer"):
        return
    _set_attr(torch_c, "_cuda_attach_out_of_memory_observer", attach)


def _align_tf32_with_cuda(torch: Any) -> None:
    """Let PyTorch's standard fp32-matmul precision switches govern MUSA too.

    On CUDA, fp32 matmuls run in full precision unless the program opts in via
    ``torch.backends.cuda.matmul.allow_tf32`` or
    ``torch.set_float32_matmul_precision`` (one flag, default off). torch_musa
    ignores both and reads its own ``_MUSAC`` flag, which defaults to *on*, so
    every fp32 matmul silently runs as TF32. Measured on device: a 1024-position
    RoPE angle ``inv_freq @ positions`` is off by 0.35 rad (cos by 0.342) with the
    vendor default and matches CPU fp32 with it off; neither standard switch moves
    it. Mirror the standard flag into the MUSA flag now and whenever either
    standard setter runs. muDNN has one flag for matmul and convolution, so fp32
    convolutions follow the matmul switch (full precision by default, where
    CUDA's cudnn default is TF32): stricter, never looser, than CUDA.
    """
    binding = getattr(sys.modules.get("torch_musa"), "_MUSAC", None)
    get_musa = getattr(binding, "_get_allow_tf32", None)
    set_musa = getattr(binding, "_set_allow_tf32", None)
    torch_c: Any = getattr(torch, "_C", None)
    get_standard = getattr(torch_c, "_get_cublas_allow_tf32", None)
    if get_musa is None or set_musa is None or get_standard is None:
        return

    # Torch/MUSA 2.9 split MUBLAS from muDNN. Its legacy CUDA setter
    # changes MUBLAS while the ATen getter still reports the matmul policy.
    # Preserve native validation, then synchronize the policy and both engines.
    set_mublas = getattr(binding, "_set_mublas_allow_tf32", None)
    get_mublas = getattr(binding, "_get_mublas_allow_tf32", None)
    set_precision = vars(torch_c).get("_set_float32_matmul_precision")

    def mirror(enabled):
        set_musa(enabled)
        if set_mublas is not None:
            set_mublas(enabled)

    def _mirrored(original: Any, explicit_allow: bool = False) -> Any:
        @functools.wraps(original)
        def _setter(*args, **kwargs):
            result = original(*args, **kwargs)
            if explicit_allow and get_mublas is not None and set_precision is not None:
                enabled = bool(args[0])
                set_precision("high" if enabled else "highest")
            mirror(bool(get_standard()))
            return result

        return _setter

    for name in ("_set_cublas_allow_tf32", "_set_float32_matmul_precision"):
        original = vars(torch_c).get(name)
        if original is not None:
            _set_attr(
                torch_c, name, _mirrored(original, name == "_set_cublas_allow_tf32")
            )

    get_precision = vars(torch_c).get("_get_fp32_precision_getter")
    set_new_precision = vars(torch_c).get("_set_fp32_precision_setter")
    if get_precision is not None and set_new_precision is not None:

        @functools.wraps(set_new_precision)
        def _precision_setter(*args, **kwargs):
            result = set_new_precision(*args, **kwargs)
            effective = get_precision("cuda", "matmul")
            if effective in ("tf32", "ieee"):
                mirror(effective == "tf32")
            return result

        _set_attr(torch_c, "_set_fp32_precision_setter", _precision_setter)
    # torchada redirects the public CUDA matmul object's attributes directly
    # to MUBLAS on 2.9, bypassing the C setters above. Own only this object's
    # standard precision properties; leave all other backend attributes alone.
    matmul = getattr(
        getattr(getattr(torch, "backends", None), "cuda", None), "matmul", None
    )
    cls: Any = type(matmul)
    if cls.__module__ == "torch.backends.cuda" and cls.__name__ == "cuBLASModule":
        previous_setattr = cls.__setattr__
        previous_getattr = cls.__getattr__

        @functools.wraps(previous_setattr)
        def set_matmul(self, name, value):
            if self is matmul and name == "allow_tf32":
                return torch_c._set_cublas_allow_tf32(value)
            if (
                self is matmul
                and name == "fp32_precision"
                and set_new_precision is not None
            ):
                return torch_c._set_fp32_precision_setter("cuda", "matmul", value)
            return previous_setattr(self, name, value)

        @functools.wraps(previous_getattr)
        def get_matmul(self, name):
            if self is matmul and name == "allow_tf32":
                return get_standard()
            if (
                self is matmul
                and name == "fp32_precision"
                and get_precision is not None
            ):
                return get_precision("cuda", "matmul")
            return previous_getattr(self, name)

        _set_attr(cls, "__setattr__", set_matmul)
        _set_attr(cls, "__getattr__", get_matmul)
    _set_flag(get_musa, set_musa, bool(get_standard()))
    if get_mublas is not None and set_mublas is not None:
        _set_flag(get_mublas, set_mublas, bool(get_standard()))


def _fix_tensor_musa_for_subclasses(torch: Any) -> None:
    """Use aten .to() for subclasses affected by torch_musa's C dispatch shim.

    TransformerEngine FP8 Float8Tensor is one such subclass. Keep ordinary
    tensors on the original fast path and preserve transfer options on the
    subclass path. Remove this workaround when torch_musa fixes its C shim.

    The same shim also re-enters this wrapper from inside a torch function
    mode (e.g. ``with torch.device(...)``): the C implementation re-dispatches
    ``Tensor.musa`` with the real tensor shifted into ``*args`` and a
    non-Tensor placeholder in ``self``, so a naive ``type(self) is not Tensor``
    check would treat the placeholder as a tensor subclass and pass it to
    ``torch.device``.
    """
    original_musa = torch.Tensor.musa

    def _resolve_musa_device(device):
        if device is None:
            return torch.device("musa")
        if isinstance(device, int):
            return torch.device("musa", device)
        device = torch.device(device)
        return device

    def _move_subclass(
        self, device=None, non_blocking=False, *, memory_format=torch.preserve_format
    ):
        device = _resolve_musa_device(device)
        if device.type != "musa":
            raise RuntimeError(f"Invalid device, must be musa device: {device}")
        return self.to(
            device=device, non_blocking=non_blocking, memory_format=memory_format
        )

    @functools.wraps(original_musa)
    def _musa(self, *args, **kwargs):
        if type(self) is torch.Tensor:
            return original_musa(self, *args, **kwargs)
        if isinstance(self, torch.Tensor):
            return _move_subclass(self, *args, **kwargs)
        # C-shim re-entry: the real tensor arrives as args[0] while ``self``
        # is a non-Tensor placeholder. Route the tensor through the same
        # subclass transfer path instead of treating it as a device argument.
        if args and isinstance(args[0], torch.Tensor):
            return _move_subclass(args[0], *args[1:], **kwargs)
        return original_musa(self, *args, **kwargs)

    _set_attr(torch.Tensor, "musa", _musa)


def apply(*, availability: str = "tma") -> None:
    """Install the adapter and our overrides, once per apply/unapply cycle.

    ``availability="torchada"`` retains the adapter's CUDA availability policy;
    the default ``"tma"`` retains the existing TMA behavior. Conflicting owners
    cannot reuse an already active layer.

    A visible MUSA device is required. Check it before importing torchada to
    avoid installing that adapter in an unusable environment. Dependencies may
    mutate global state during import; only our own changes are transactional.

    This is the explicit, fail-loud entry point: on a machine where MUSA
    should work it raises :class:`MusaUnavailable` with an actionable message.
    Framework hooks normally use :func:`ensure_cuda_compat`, which quietly
    declines on non-MUSA processes instead.
    """
    global _APPLIED, _AVAILABILITY_OWNER
    if availability not in {"tma", "torchada"}:
        raise ValueError("availability must be tma or torchada")
    with _LOCK:
        if _APPLIED:
            if _AVAILABILITY_OWNER != availability:
                raise RuntimeError("CUDA availability owner conflict")
            return
        # A prior failed activation may itself have encountered a failing undo.
        # Finish that cleanup before taking a new post-adapter baseline.
        _restore_overrides()

        from .._engine.errors import MusaUnavailable

        try:
            import torch
            import torch_musa  # noqa: F401
        except ImportError as exc:
            raise MusaUnavailable(
                "training-musa-adaptor needs the MUSA build of PyTorch (torch_musa), "
                "which is not importable. Keep the automatic channel from "
                "loading it with TRAINING_MUSA_ADAPTOR_AUTOLOAD=0."
            ) from exc

        musa = getattr(torch, "musa", None)
        available = getattr(musa, "is_available", None)
        if not callable(available) or not available():
            raise MusaUnavailable(
                "torch_musa is importable but no MUSA device is available. "
                "Check the MUSA runtime and MUSA_VISIBLE_DEVICES, or keep the "
                "automatic channel from loading it with "
                "TRAINING_MUSA_ADAPTOR_AUTOLOAD=0."
            )

        try:
            try:
                torchada = _import_torchada_without_sglang()
            except ImportError:
                if availability == "torchada":
                    raise
                # torch_musa is sufficient for the local Python compatibility
                # layer.  torchada remains preferred because it also owns C++
                # dispatch and extension translation, but it is optional.
                _install_native_musa_fallback(torch, musa)
                adapter_name = "native fallback"
            else:
                # torchada considers its CPU/CUDA no-op branches 'patched' too.
                is_musa_platform = getattr(torchada, "is_musa_platform", None)
                if callable(is_musa_platform) and not is_musa_platform():
                    raise MusaUnavailable(
                        "torchada did not select MUSA. Check TORCHADA_PLATFORM and "
                        "initialize the MUSA runtime before importing torchada."
                    )
                if not torchada.is_patched():
                    torchada.apply_patches()
                if not torchada.is_patched():
                    raise MusaUnavailable(
                        "torchada did not finish installing its MUSA adapter."
                    )
                adapter_name = f"torchada {getattr(torchada, '__version__', 'unknown')}"

            if availability == "tma":
                _alias_availability(torch, musa)
            _restore_truthful_cuda_build_flag(torch)
            _alias_tensor_type_names(torch)
            _alias_graph_apis(torch, musa)
            _alias_memory_stats(torch, musa)
            _expose_backends_musa(torch)
            _register_standard_inductor_overrides(torch)
            _restore_generator_graphsafe_api(torch)
            _alias_oom_observer(torch)
            _align_tf32_with_cuda(torch)
            _fix_tensor_musa_for_subclasses(torch)
            _refresh_transformers_device_constants()
        except BaseException:
            _restore_overrides()
            _refresh_transformers_device_constants()
            raise

        _APPLIED = True
        _AVAILABILITY_OWNER = availability
        logger.debug(
            "torch.cuda compatibility installed (%s + project overrides)",
            adapter_name,
        )


def ensure_cuda_compat(*, availability: str = cast(str, _MISSING)) -> bool:
    """Idempotent device preparation for framework hooks.

    Every framework hook calls this one helper at its own verified import
    boundary instead of depending on another framework's patch. Returns
    ``True`` exactly when this call installed the layer, so the calling hook
    owns the undo; returns ``False`` -- declined -- when

    - the layer is already active (undo ownership stays with the original
      installer, whether that was an earlier hook or explicit caller code),
      or
    - no MUSA device is visible: CPU/CUDA processes keep their original
      behavior and ``torchada`` is never imported.

    An omitted availability reuses the active policy, or selects TMA on first
    activation. An explicit policy must agree with the active owner.

    A MUSA machine whose ``torch_musa`` stack is broken still raises the
    actionable :class:`MusaUnavailable` from :func:`apply`; silently training
    on the wrong device is worse. Missing torchada selects the native fallback.
    """
    explicit = availability is not _MISSING
    if explicit and availability not in {"tma", "torchada"}:
        raise ValueError("availability must be tma or torchada")
    with _LOCK:
        if _APPLIED:
            if explicit:
                apply(availability=availability)
            return False
        # Cheap probe first: imports torch (already imported at every hook
        # boundary) but never torch_musa-adjacent adapters just to look.
        from . import musa_available

        if not musa_available():
            return False
        apply(availability=availability if explicit else "tma")
        return True


def availability_owner() -> str | None:
    """Return the active explicit CUDA availability policy owner."""
    return _AVAILABILITY_OWNER


def ensure_cuda_compat_torchada() -> bool:
    """Activate compatibility without overriding torchada availability policy."""
    return ensure_cuda_compat(availability="torchada")


def unapply() -> None:
    """Restore project-owned overrides; leave external adapter effects intact.

    Idempotent, and safe before apply() or after a failed apply(). Subsequent
    apply() wraps the restored baseline once, without stacking old wrappers.
    """
    global _APPLIED, _AVAILABILITY_OWNER
    with _LOCK:
        _restore_overrides()
        _refresh_transformers_device_constants()
        _APPLIED = False
        _AVAILABILITY_OWNER = None
