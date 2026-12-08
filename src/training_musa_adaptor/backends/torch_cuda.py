"""Lazy CUDA-to-MUSA adaptation shared by every supported framework.

``torchada`` (>=0.1.112) is the hard prerequisite and owns the general
adapter: its CUDA module wrapper routes every CUDA spelling to ``torch.musa``
-- namespaces, device strings, tensor factories, streams, memory, distributed
backends, C++ dispatch included. This module imports it (shielded from its
import-time ``sgl_kernel`` pull), verifies the version floor, and owns only
the gaps the adapter leaves open on this stack: CUDA tensor type names, the
``torch.cuda.graphs.CUDAGraph`` module binding, the ``torch.backends.musa``
namespace for torch_musa builds that lack it, ``torch.cuda.memory._dump_snapshot``
and ``torch.cuda.device_memory_used`` when absent from torch_musa/torchada,
torch's standard inductor
device-op overrides, the graph-safe RNG methods the adapter's ``Generator``
proxy drops, the allocator OOM-observer binding, the fp32 matmul TF32
contract, and tensor subclass transfers. No torch or accelerator package is
imported at module load. Computational op repairs (SDPA bool masks, scatter
index dtype, sampler generators) live as independently disableable
AttrPatches in ``patches/torch/ops.py``, not here.

Idempotent shared helper
------------------------
:func:`ensure_cuda_compat` is the single device-preparation entry point every
framework hook calls at its own verified import boundary. It is idempotent,
records cleanup/failure state in this module, and returns whether *this call*
installed the layer (``True``) so the calling hook can own the undo. It
declines (``False``) when the layer is already active -- undo ownership stays
with whoever installed it -- and when no MUSA device is visible: CPU/CUDA
processes keep their original behavior and ``torchada`` is never imported.

Mutation boundary
-----------------
Importing ``torch_musa`` and ``torchada`` has process-wide side effects. In
particular, torchada may replace ``torch.cuda`` and entries in ``sys.modules``;
there is no supported general undo API for those changes. The
``TORCHADA_FORCE_CUDA_AVAILABLE`` default that reaches torchada before those
patches apply is owned by :mod:`training_musa_adaptor._site_bootstrap`
(interpreter startup, ahead of every import); this module does not mutate the
environment. We do not copy or reverse torchada's
implementation. :func:`unapply` restores only our attribute
overrides to their *post-torchada* state, and failed activation rolls those
same overrides back. Use a fresh process to remove the external adapters
completely.

Our overrides operate in place on the objects exposed by the adapter. Undo is
identity-checked so a subsequent third-party replacement is not overwritten.
References captured elsewhere while the layer was active cannot be revoked.
"""

from __future__ import annotations

import functools
import logging
import sys
from threading import RLock
from typing import Any

from .._engine import compat as _compat

__all__ = [
    "apply",
    "unapply",
    "is_applied",
    "ensure_cuda_compat",
    "torchada_version",
]

logger = logging.getLogger("training_musa_adaptor")

_APPLIED = False
_LOCK = RLock()
_MISSING = object()
# owner, attribute, previous direct binding, our replacement. Direct bindings
# matter: getattr() would populate torchada's caching proxy during bookkeeping.
_OVERRIDES: list[tuple[Any, str, Any, Any]] = []
# getter, setter, previous value, our value -- process-wide state that is not
# an attribute binding, restored only while unchanged.
_FLAGS: list[tuple[Any, Any, Any, Any]] = []


def is_applied() -> bool:
    """Whether this project's overrides are installed on top of torchada."""
    return _APPLIED


def torchada_version() -> str:
    """Read the adapter version without importing it or torch."""
    import importlib.metadata as md

    try:
        return md.version("torchada")
    except md.PackageNotFoundError:  # the query must not import the package
        return "unknown"


#: Minimum torchada release this layer is verified against (0.1.112 installed
#: and probed on device; current master source-audited for the same surface).
#: That release's CUDA module wrapper routes the memory/stream/graph families
#: and its ``torch._C`` export aliases defend inductor imports; older
#: adapters leave CUDA spellings silently unpatched underneath these
#: overrides.
_TORCHADA_MIN_VERSION = (0, 1, 112)


def _version_tuple(version: str) -> tuple[int, ...]:
    """Leading numeric segments of a dotted version string."""
    parts: list[int] = []
    for piece in version.split(".")[:3]:
        digits = ""
        for ch in piece:
            if not ch.isdigit():
                break
            digits += ch
        parts.append(int(digits or 0))
    return tuple(parts)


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

    torchada reads ``TORCHADA_FORCE_CUDA_AVAILABLE`` once, at import time; its
    ``1`` default (explicit user values, including ``"0"`` for torchada's
    native opt-out, win) is set by :mod:`training_musa_adaptor._site_bootstrap`
    at interpreter startup -- the only stage that precedes every possible
    torchada import, TMA-driven or external.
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


def _alias_graphs_cudagraph(musa: Any) -> None:
    """Bind ``CUDAGraph`` on the ``torch.cuda.graphs`` module.

    torchada routes ``torch.cuda.graphs`` to ``torch.musa.graphs`` and
    aliases ``torch.musa.CUDAGraph`` to ``MUSAGraph``, but it does not add
    the class to the routed graphs module itself, so ``from
    torch.cuda.graphs import CUDAGraph`` dies with ImportError on the MUSA
    stack. Bind it on whatever module object the CUDA graphs spelling
    resolves to.
    """
    graphs = sys.modules.get("torch.cuda.graphs", getattr(musa, "graphs", None))
    graph_cls = getattr(musa, "MUSAGraph", None)
    if graphs is None or graph_cls is None:
        return  # No graph support to expose on this backend release.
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


def _expose_memory_dump(torch: Any, musa: Any) -> None:
    """Serialize the MUSA allocator's full snapshot with the PyTorch file format."""
    memory = getattr(torch.cuda, "memory", None)
    snapshot = getattr(getattr(musa, "memory", None), "_snapshot", None)
    if memory is None or hasattr(memory, "_dump_snapshot") or not callable(snapshot):
        return

    def dump_snapshot(filename="dump_snapshot.pickle"):
        import pickle

        state = snapshot()
        with open(filename, "wb") as stream:
            pickle.dump(state, stream)

    _set_attr(memory, "_dump_snapshot", dump_snapshot)


def _expose_device_memory_used(torch: Any, musa: Any) -> None:
    """Expose global used bytes on ``torch.cuda`` via ``musa.mem_get_info``."""
    cuda = getattr(torch, "cuda", None)
    mem_get_info = getattr(musa, "mem_get_info", None)
    if (
        cuda is None
        or hasattr(cuda, "device_memory_used")
        or not callable(mem_get_info)
    ):
        return

    def device_memory_used(device=None):
        free, total = mem_get_info(device)
        return total - free

    _set_attr(cuda, "device_memory_used", device_memory_used)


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


def apply() -> None:
    """Install torchada and this project's overrides, once per apply/unapply cycle.

    torchada is a hard prerequisite: the compatibility layer is its module
    wrapper plus the project-owned gap fillers listed in the module docstring;
    the native Python fallback that used to cover a missing adapter was
    removed. Activation is idempotent while the layer is active; undo
    ownership stays with the first installer.

    A visible MUSA device is required. Check it before importing torchada to
    avoid installing that adapter in an unusable environment. Dependencies may
    mutate global state during import; only our own changes are transactional.

    This is the explicit, fail-loud entry point: on a machine where MUSA
    should work it raises :class:`MusaUnavailable` with an actionable message
    -- including torch_musa/torchada not importable and torchada below the
    verified floor. Framework hooks normally use :func:`ensure_cuda_compat`,
    which quietly declines on non-MUSA processes instead.
    """
    global _APPLIED
    with _LOCK:
        if _APPLIED:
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
            except ImportError as exc:
                raise MusaUnavailable(
                    "training-musa-adaptor is bound to torchada, which is not "
                    "importable. Install the MooreThreads torchada wheel "
                    f"(>={'.'.join(map(str, _TORCHADA_MIN_VERSION))}) on this "
                    "MUSA stack; there is no native fallback anymore."
                ) from exc
            found = getattr(torchada, "__version__", "")
            if _version_tuple(found) < _TORCHADA_MIN_VERSION:
                raise MusaUnavailable(
                    "training-musa-adaptor requires torchada "
                    f">={'.'.join(map(str, _TORCHADA_MIN_VERSION))} "
                    f"(imported {found or 'an unversioned copy'}): the CUDA "
                    "module-wrapper routing of that release is the base this "
                    "project's overrides expect, and older adapters leave "
                    "CUDA spellings silently unpatched. Upgrade the torchada "
                    "wheel."
                )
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

            _alias_tensor_type_names(torch)
            _alias_graphs_cudagraph(musa)
            _expose_memory_dump(torch, musa)
            _expose_device_memory_used(torch, musa)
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
        logger.debug(
            "torch.cuda compatibility installed (torchada %s + project overrides)",
            found or "unknown",
        )


def ensure_cuda_compat() -> bool:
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

    A MUSA machine whose ``torch_musa``/``torchada`` stack is broken or below
    the verified floor still raises the actionable :class:`MusaUnavailable`
    from :func:`apply`; silently training on the wrong device is worse.
    """
    with _LOCK:
        if _APPLIED:
            return False
        # Cheap probe first: imports torch (already imported at every hook
        # boundary) but never torch_musa-adjacent adapters just to look.
        from . import musa_available

        if not musa_available():
            return False
        apply()
        return True


def unapply() -> None:
    """Restore project-owned overrides; leave external adapter effects intact.

    Idempotent, and safe before apply() or after a failed apply(). Subsequent
    apply() wraps the restored baseline once, without stacking old wrappers.
    """
    global _APPLIED
    with _LOCK:
        _restore_overrides()
        _refresh_transformers_device_constants()
        _APPLIED = False
