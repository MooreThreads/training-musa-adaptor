"""Transformer Engine call-shape adapters for the MUSA port.

The two ``trigger="megatron"`` hooks use the concrete
``megatron.core.parallel_state`` boundary (megatron is a namespace package
and not an executable boundary; parallel_state is reachable in both import
orders -- see patches/platform.py's boundary analysis).

The MUSA Transformer Engine fork reports NVIDIA TE release numbering without
following NVIDIA's release API timeline, so Megatron's version thresholds do
not describe the installed API.  This module no longer overrides the version
predicate itself: ``megatron.core.utils.is_te_min_version`` keeps its real
comparison so that version-specific branches report the fork honestly.
Call-shape gaps are instead adapted at their own boundary by inspecting the
installed function (see ``_cpu_offload_context_by_signature``), or reported as
unsupported (QK-clip max-logit, ``quantized_model_init``).
"""

from __future__ import annotations

import functools
import logging
from contextlib import contextmanager
from threading import RLock
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import triton.language as tl

from .._engine import AttrPatch, HookPatch
from .._engine import compat as _compat

__all__ = ["PATCHES"]

logger = logging.getLogger("training_musa_adaptor")

#: Megatron's Transformer Engine extension module: wraps TE and owns the
#: version-gated call shapes this module adapts.
_TE_EXTENSION = "megatron.core.extensions.transformer_engine"

#: sys.modules entries this package installs for the MT-TE fork's legacy
#: ``musa_patch`` dependency, and that its undo may remove.
_mem_monitor_owned: dict[str, Any] = {}
_quantized_init_owned: tuple[Any, Any] | None = None


def _install_quantized_model_init() -> bool:
    """Expose only the verified delayed-FP8 subset of the newer TE spelling.

    Runs after Megatron activation, never during patch registration. The
    attribute is owned by this hook, not by a second import/patch system.
    """
    global _quantized_init_owned
    import importlib
    import inspect
    import sys

    if _quantized_init_owned is not None or not _te_fork_needs_mem_monitor():
        return False
    # Device adaptation is a runtime prerequisite, not a reason to initialize
    # the vendor stack inside a CPU-only or synthetic Megatron import.
    torch = sys.modules.get("torch")
    musa = getattr(torch, "musa", None)
    if musa is None or not musa.is_available() or not torch.cuda.is_available():
        return False
    te = importlib.import_module("transformer_engine.pytorch")
    if hasattr(te, "quantized_model_init"):
        return False
    original = getattr(te, "fp8_model_init", None)
    if original is None:
        return False
    signature = inspect.signature(original)
    if (
        not {"enabled", "recipe", "preserve_high_precision_init_val"}
        <= signature.parameters.keys()
    ):
        return False
    from transformer_engine.common.recipe import DelayedScaling

    @functools.wraps(original)
    def quantized_model_init(
        enabled=True, recipe=None, preserve_high_precision_init_val=False
    ):
        arguments = signature.bind(
            enabled=enabled,
            recipe=recipe,
            preserve_high_precision_init_val=preserve_high_precision_init_val,
        )
        arguments.apply_defaults()
        if arguments.arguments["enabled"] and not isinstance(
            arguments.arguments["recipe"], DelayedScaling
        ):
            raise NotImplementedError(
                "MUSA quantized_model_init compatibility requires an explicit "
                "DelayedScaling recipe; other quantization recipes need native TE support"
            )
        return original(*arguments.args, **arguments.kwargs)

    te.quantized_model_init = quantized_model_init
    _quantized_init_owned = (te, quantized_model_init)
    return True


def _uninstall_quantized_model_init() -> None:
    global _quantized_init_owned
    if _quantized_init_owned is not None:
        module, replacement = _quantized_init_owned
        if getattr(module, "quantized_model_init", None) is replacement:
            del module.quantized_model_init
        _quantized_init_owned = None


# Early TE hooks run before Megatron, but only for the installed MUSA fork.
_jit_script_owned: tuple[Any, Any, Any] | None = None
_jit_compile_lock = RLock()
_FACTORY_NAMES = ("tensor", "zeros", "ones", "empty", "rand", "arange", "empty_like")
# The vendor moved identical factory closures from musa/__init__.py (2.0,
# 651a47b7) to the root __init__.py (2.13, 213a232e). The legacy mem-monitor
# directory probe does not describe this independent TorchScript workaround.
_FACTORY_MODULES = ("transformer_engine.musa", "transformer_engine")

#: Upper bound on wrapper layers the alias guard walks through. The real MUSA
#: stack stacks two device-translation shims on one factory (torchada below
#: MT-TE); the bound only limits the search, it never loosens the terminal
#: identity check against the real ATen function.
_FACTORY_CHAIN_MAX_WRAPPERS = 32


def _reaches_aten_factory(candidate: Any, torch_module: Any, name: str) -> bool:
    """Does the captured callable delegate to the real ATen factory function?

    The eager factory chain is layered: this project's torch.cuda compat layer
    (torchada) wraps ``torch._C._VariableFunctions.<name>`` first, and MT-TE's
    ``patched_<name>`` then captures *that* wrapper, so the captured original
    is no longer the raw ATen function. Accept a bounded walk over plain-
    function closure cells that literally reaches the ATen function; anything
    else declines, so the alias is never guessed for unrelated callables.
    """
    import types

    aten = getattr(torch_module._C._VariableFunctions, name, None)
    if aten is None:
        return False
    frontier = [candidate]
    visited: set[int] = set()
    while frontier:
        if len(visited) >= _FACTORY_CHAIN_MAX_WRAPPERS:
            return False
        advancing = []
        for obj in frontier:
            if obj is aten:
                return True
            key = id(obj)
            if key in visited or not isinstance(obj, types.FunctionType):
                continue
            visited.add(key)
            for cell in obj.__closure__ or ():
                try:
                    value = cell.cell_contents
                except ValueError:  # Empty cell: nothing to delegate to.
                    continue
                if callable(value):
                    advancing.append(value)
        frontier = advancing
    return False


@contextmanager
def _script_factory_aliases(torch_module):
    """Teach TorchScript the ATen identity of known MT-TE factory wrappers.

    Never replace torch's eager bindings: another thread may allocate tensors
    while compilation is in progress. Only the compiler's builtin table is
    temporarily updated. This private PyTorch API is covered by the real
    TorchScript regression and must be rechecked when upgrading PyTorch.
    Device arguments in compiled graphs retain ATen semantics; this does not
    add CUDA-string translation inside TorchScript graphs.
    """
    import types

    from torch.jit import _builtins

    missing = object()
    with _jit_compile_lock:
        try:
            table = _builtins._get_builtin_table()
        except Exception as exc:  # noqa: BLE001 - private API, torch-version bound
            logger.info(
                "factory-shim passthrough: torch.jit._builtins._get_builtin_table "
                "unavailable in this torch build (%s: %s)",
                type(exc).__name__,
                exc,
            )
            yield
            return
        changed = []
        try:
            for name in _FACTORY_NAMES:
                wrapper = getattr(torch_module, name, None)
                if (
                    type(wrapper) is not types.FunctionType
                    or wrapper.__module__ not in _FACTORY_MODULES
                ):
                    continue
                # A function without cells has no closure at all: keep the
                # empty-mapping behavior instead of raising on the length gap.
                closure = dict(
                    zip(
                        wrapper.__code__.co_freevars,
                        wrapper.__closure__ or (),
                        strict=False,
                    )
                )
                cell = closure.get(f"original_{name}")
                if cell is None:
                    continue
                try:
                    original = cell.cell_contents
                except ValueError:  # Empty closure cell: not this vendor contract.
                    continue
                if not _reaches_aten_factory(original, torch_module, name):
                    continue
                key = id(wrapper)
                previous = table.get(key, missing)
                op = f"aten::{name}"
                if previous is not missing:
                    # Respect an existing compiler mapping, including another owner.
                    continue
                changed.append((key, wrapper, op))  # Keep function identities alive.
                table[key] = op
            yield
        finally:
            for key, _wrapper, op in reversed(changed):
                if table.get(key) is op:
                    del table[key]


def _install_jit_script_compat() -> bool:
    """Adapt scripting without temporarily disabling eager device translation."""
    global _jit_script_owned
    if _jit_script_owned is not None:
        return False
    import types

    import torch

    # Install only when a TE fork actually rebinds torch's factory functions
    # to Python wrappers: the same identity ``_script_factory_aliases`` acts
    # on, probed live on torch instead of via source sentinels. TE
    # 2.13.0+2f2df9fb ships no factory wrappers at all — torchada's persistent
    # JIT builtin aliases cover the scripting there — and torchada's own
    # wrappers name their own module, so both decline without this shim ever
    # owning torch.jit.script.
    owned = [
        name
        for name in _FACTORY_NAMES
        if (wrapper := getattr(torch, name, None)) is not None
        and type(wrapper) is types.FunctionType
        and wrapper.__module__ in _FACTORY_MODULES
    ]
    if not owned:
        logger.info(
            "factory-shim skipped: no TE-owned factory rebinding on torch "
            "(te=%s torch_musa=%s)",
            _compat.distribution_version("transformer-engine"),
            _compat.distribution_version("torch-musa"),
        )
        return False
    import inspect

    original = torch.jit.script
    signature = inspect.signature(original)

    @functools.wraps(original)
    def script(obj, optimize=None, _frames_up=0, _rcb=None, example_inputs=None):
        arguments = signature.bind(
            obj,
            optimize=optimize,
            _frames_up=_frames_up,
            _rcb=_rcb,
            example_inputs=example_inputs,
        )
        # Class scripting resolves names from the caller's frame. Account for
        # this wrapper just as torch.jit.script accounts for its own frame.
        if "_frames_up" in signature.parameters:
            arguments.arguments["_frames_up"] = (
                arguments.arguments.get("_frames_up", 0) + 1
            )
        with _script_factory_aliases(torch):
            return original(*arguments.args, **arguments.kwargs)

    torch.jit.script = script
    _jit_script_owned = (torch.jit, original, script)
    return True


def _uninstall_jit_script_compat() -> None:
    global _jit_script_owned
    if _jit_script_owned is not None:
        owner, original, replacement = _jit_script_owned
        if owner.script is replacement:
            owner.script = original
        _jit_script_owned = None


#: sys.modules entry this hook seeds for the vendor's unsafe utils module.
_utils_module_owned: tuple[str, Any] | None = None


def _install_safe_te_utils_module() -> bool:
    """Seed a safe replica of ``transformer_engine.musa.pytorch.utils``.

    The vendor module iterates ``sys.modules`` and getattr's every 'utils'
    module at import time. With transformers 5.x lazy modules that getattr
    triggers imports and crashes the whole TE import chain ("dictionary
    changed size during iteration"). The functions TE actually consumes
    (wrap_attr/replace_attr/add_attr) are trivial, so a replica without the
    fragile loop is seeded before the vendor module executes. Refuses to
    shadow an existing entry and removes only its own seeding on undo.
    """
    import sys
    import types

    global _utils_module_owned
    name = "transformer_engine.musa.pytorch.utils"
    if (
        name in sys.modules
        or _utils_module_owned is not None
        or not _te_fork_needs_mem_monitor()
    ):
        return False
    unsafe = _compat.module_source_contains(
        "transformer_engine.musa.pytorch.utils",
        "for k in sys.modules:",
        "getattr(sys.modules[k], target, None)",
    )
    if unsafe is False:
        # The installed TE fixed the fragile loop: seeding would shadow the
        # vendor's repaired module with this replica, so decline instead.
        logger.info(
            "safe-seed skipped: transformer_engine utils module no longer "
            "iterates sys.modules (te=%s)",
            _compat.distribution_version("transformer-engine"),
        )
        return False

    module = types.ModuleType(name)
    module.__package__ = name.rpartition(".")[0]
    from importlib.machinery import ModuleSpec

    module.__spec__ = ModuleSpec(name, loader=None)

    def wrap_name(src_name: str) -> str:
        return f"_orig_{src_name}"

    def add_attr(module_: Any, attr: str, target: Any) -> None:
        setattr(module_, attr, target)

    def wrap_attr(module_: Any, attr: str, wrapper: Any) -> None:
        target = getattr(module_, attr)
        setattr(module_, wrap_name(attr), target)
        setattr(module_, attr, wrapper)

    def replace_attr(module_: Any, attr: str, target: Any) -> None:
        wrap_attr(module_, attr, target)

    def musa_assert_dim_for_fp8_exec(*tensors: Any) -> None:
        return None

    module.wrap_name = wrap_name
    module.add_attr = add_attr
    module.wrap_attr = wrap_attr
    module.replace_attr = replace_attr
    module.musa_assert_dim_for_fp8_exec = musa_assert_dim_for_fp8_exec
    sys.modules[name] = module
    _utils_module_owned = (name, module)
    return True


def _uninstall_safe_te_utils_module() -> None:
    import sys

    global _utils_module_owned
    if _utils_module_owned is not None:
        name, module = _utils_module_owned
        if sys.modules.get(name) is module:
            del sys.modules[name]
        parent_name, _, child = name.rpartition(".")
        parent = sys.modules.get(parent_name)
        if parent is not None and vars(parent).get(child) is module:
            delattr(parent, child)
        _utils_module_owned = None


def _te_extension():
    """The extension module being patched, without importing it.

    It is always in ``sys.modules`` when these patches run; importing it here
    would drag Transformer Engine (and, on MUSA, its shared libraries) into
    processes and unit tests that never needed it.
    """
    import sys

    return sys.modules.get(_TE_EXTENSION)


def _five_argument_te_offload(original: Any) -> Any:
    """TE's ``get_cpu_offload_context`` when it takes exactly five arguments.

    Megatron chooses between Transformer Engine's CPU-offload signatures with
    ``is_te_min_version`` thresholds, so a fork whose reported version and
    real API disagree is called with the wrong argument count:
    ``TransformerBlock.__init__`` -- which calls this unconditionally -- raises
    ``TypeError: ... takes from 0 to 5 positional arguments but 6 were given``
    before the model is built.  Returns None (decline) when upstream's own
    dispatch is already right or the arity is anything else.
    """
    import inspect

    module = _te_extension()
    target = getattr(module, "_get_cpu_offload_context", None) if module else None
    if target is None or original is None:
        return None
    try:
        parameters = list(inspect.signature(target).parameters.values())
    except (TypeError, ValueError):
        return None
    if any(p.kind is p.VAR_POSITIONAL for p in parameters):
        return None
    accepted = sum(
        p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) for p in parameters
    )
    if accepted != 5:  # >= 6: upstream's choice is right; fewer: not this fork
        return None
    return target


def _cpu_offload_context_by_signature(original: Any) -> Any:
    """Pick TE's CPU-offload call by arity, not by version threshold
    (core <0.17 public wrapper: six arguments)."""
    target = _five_argument_te_offload(original)
    if target is None:
        return None

    @functools.wraps(original)
    def get_cpu_offload_context(
        enabled,
        num_layers,
        model_layers,
        activation_offloading,
        weight_offloading,
        double_buffering,
    ):
        """Get CPU offload context and sync function (five-argument TE)."""
        return target(
            enabled, num_layers, model_layers, activation_offloading, weight_offloading
        )

    return get_cpu_offload_context


def _cpu_offload_context_by_signature_core17(original: Any) -> Any:
    """core>=0.17 variant: Megatron's public wrapper gains
    ``retain_pinned_cpu_buffers`` (seven arguments) and TransformerBlock
    passes it positionally.  The five-argument TE receives exactly what
    upstream's own five-argument branch passes; the two newer switches are
    dropped there by upstream as well."""
    target = _five_argument_te_offload(original)
    if target is None:
        return None

    @functools.wraps(original)
    def get_cpu_offload_context(
        enabled,
        num_layers,
        model_layers,
        activation_offloading,
        weight_offloading,
        double_buffering,
        retain_pinned_cpu_buffers,
    ):
        """Get CPU offload context and sync function (five-argument TE)."""
        return target(
            enabled, num_layers, model_layers, activation_offloading, weight_offloading
        )

    return get_cpu_offload_context


def _te_fork_needs_mem_monitor() -> bool:
    """Is the installed TransformerEngine the MUSA fork that imports musa_patch?"""
    import importlib.metadata as md
    from pathlib import Path

    try:
        distribution = md.distribution("transformer_engine")
        musa_dir = Path(str(distribution.locate_file("transformer_engine/musa")))
    except Exception:  # noqa: BLE001 - distribution metadata is best effort
        return False
    return musa_dir.exists()


def _install_mem_monitor_shim() -> bool:
    """Bridge the MT-TE fork's legacy ``musa_patch.mem_utils`` import.

    ``transformer_engine/pytorch/module/grouped_linear.py`` imports
    ``musa_patch.mem_utils.MemMonitor`` unconditionally and updates
    ``MemMonitor.max_token_num``; the legacy ``musa_patch`` distribution is not
    installed. Provide the minimal accounting type the fork mutates, owned by
    this hook so undo removes exactly what it added.
    """
    import sys
    import types

    if "musa_patch" in sys.modules or "musa_patch.mem_utils" in sys.modules:
        # A real musa_patch (or another owner) is loaded: never shadow it.
        return False
    if _compat.find_spec_without_watchers("musa_patch") is not None:
        return False  # Respect installed packages without executing their imports.
    if not _te_fork_needs_mem_monitor():
        return False

    package = types.ModuleType("musa_patch")
    package.__path__ = []  # mark as a package so submodule imports resolve
    package.__doc__ = "Compatibility shim owned by training-musa-adaptor."

    mem_utils = types.ModuleType("musa_patch.mem_utils")
    mem_utils.__doc__ = "Shim for the MT-TE fork's grouped-linear memory accounting."

    class MemMonitor:
        """Tracks the largest token count seen, as the fork's import expects."""

        max_token_num = 0

    mem_utils.MemMonitor = MemMonitor
    package.mem_utils = mem_utils

    sys.modules["musa_patch"] = package
    sys.modules["musa_patch.mem_utils"] = mem_utils
    _mem_monitor_owned["musa_patch"] = package
    _mem_monitor_owned["musa_patch.mem_utils"] = mem_utils
    return True


def _uninstall_mem_monitor_shim() -> None:
    import sys

    for name in list(_mem_monitor_owned):
        module = _mem_monitor_owned.pop(name)
        if sys.modules.get(name) is module:
            del sys.modules[name]


#: (module, attribute) -> original binding replaced by the RMSNorm hook.
_rmsnorm_owned: dict[tuple[Any, str], Any] = {}
#: device -> whether the installed RMSNorm kernel drops zero_centered_gamma there.
_rmsnorm_drops_flag: dict[Any, bool] = {}


def _rmsnorm_drops_zero_centered(fwd: Any, device: Any) -> bool:
    """Measure once per device: does ``fwd(w=0, zero_centered_gamma=True)`` return 0?

    Honoring the flag scales the normalized input by ``1 + 0``; dropping it
    scales by ``0``. During graph capture the probe cannot run (it allocates and
    synchronizes), so the measured vendor behavior is assumed and not cached.
    """
    cached = _rmsnorm_drops_flag.get(device)
    if cached is not None:
        return cached
    import torch

    stream_api = getattr(torch, device.type, None)
    capturing = getattr(stream_api, "is_current_stream_capturing", None)
    if capturing is not None and capturing():
        return True
    x = torch.ones(1, 64, device=device, dtype=torch.bfloat16)
    w = torch.zeros(64, device=device, dtype=torch.bfloat16)
    y = fwd(x, w, 1e-6, None, None, _bf16_otype(), 0, True)[0]
    drops = bool(y.float().abs().max().item() < 0.5)
    _rmsnorm_drops_flag[device] = drops
    return drops


def _bf16_otype() -> Any:
    import torch
    from transformer_engine.pytorch.constants import TE_DType

    return TE_DType[torch.bfloat16]


def _one_plus(gamma: Any) -> Any:
    """``1 + gamma`` in fp32, stored back in gamma's dtype (the kernel needs it)."""
    return (gamma.float() + 1).to(gamma.dtype)


def _torch_dtype(otype: Any) -> Any:
    """The torch dtype of a TE output dtype, or None outside fp32/fp16/bf16."""
    import torch
    from transformer_engine.pytorch.constants import TE_DType

    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        if TE_DType[dtype] == otype:
            return dtype
    return None


def _rows(x: Any, gamma: Any) -> bool:
    """A [tokens, hidden] floating input normalized by a [hidden] gamma."""
    import torch

    return (
        isinstance(x, torch.Tensor)
        and isinstance(gamma, torch.Tensor)
        and x.ndim == 2
        and gamma.ndim == 1
        and x.shape[1] == gamma.numel()
        and x.device == gamma.device
        and x.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and gamma.dtype in (torch.float32, torch.float16, torch.bfloat16)
    )


def _rmsnorm_fwd_fp32(input, weight, eps, ln_out, dtype):
    # Same [output, mu=None, rsigma(fp32, [tokens])] contract as the kernel.
    # Called inside TE's autograd Functions, so no second graph is recorded.
    import torch

    with torch.no_grad():
        x = input.float()
        rsigma = torch.rsqrt(x.square().mean(-1) + eps)
        y = (x * rsigma.unsqueeze(-1) * (weight.float() + 1)).to(dtype)
        if ln_out is not None:
            ln_out.copy_(y)
            y = ln_out
    return [y, None, rsigma]


def _rmsnorm_bwd_fp32(dz, x, rsigma, gamma):
    import torch

    with torch.no_grad():
        xf, dy = x.float(), dz.float()
        inv = rsigma.float().unsqueeze(-1)
        weighted = dy * (gamma.float() + 1)
        dx = inv * (
            weighted - xf * inv.square() * (weighted * xf).mean(-1, keepdim=True)
        )
        dgamma = (dy * xf * inv).sum(0)
    return dx, dgamma


def _rmsnorm_bwd_rows(dz, x, rsigma, gamma) -> bool:
    return (
        _rows(x, gamma)
        and dz.shape == x.shape
        and dz.device == x.device
        and rsigma.shape == (x.shape[0],)
    )


def _rmsnorm_fwd_zero_centered(original: Any, fwd: Any) -> Any:
    @functools.wraps(original)
    def rmsnorm_fwd(
        input, weight, eps, ln_out, quantizer, otype, sm_margin, zero_centered_gamma
    ):
        if zero_centered_gamma and _rmsnorm_drops_zero_centered(fwd, weight.device):
            dtype = _torch_dtype(otype) if _rows(input, weight) else None
            if (
                quantizer is None
                and dtype is not None
                and (
                    ln_out is None
                    or (ln_out.shape == input.shape and ln_out.dtype == dtype)
                )
            ):
                return _rmsnorm_fwd_fp32(input, weight, eps, ln_out, dtype)
            # Quantized or unusual layouts keep the fused kernel, with 1 + gamma
            # rounded to gamma's dtype.
            weight, zero_centered_gamma = _one_plus(weight), False
        return original(
            input, weight, eps, ln_out, quantizer, otype, sm_margin, zero_centered_gamma
        )

    return rmsnorm_fwd


def _rmsnorm_bwd_zero_centered(original: Any, fwd: Any) -> Any:
    @functools.wraps(original)
    def rmsnorm_bwd(dz, x, rsigma, gamma, sm_margin, zero_centered_gamma, /):
        if zero_centered_gamma and _rmsnorm_drops_zero_centered(fwd, gamma.device):
            if _rmsnorm_bwd_rows(dz, x, rsigma, gamma):
                dx, dgamma = _rmsnorm_bwd_fp32(dz, x, rsigma, gamma)
                return [dx.to(x.dtype), dgamma.to(gamma.dtype)]
            gamma, zero_centered_gamma = _one_plus(gamma), False
        return original(dz, x, rsigma, gamma, sm_margin, zero_centered_gamma)

    return rmsnorm_bwd


def _rmsnorm_bwd_add_zero_centered(original: Any, fwd: Any) -> Any:
    @functools.wraps(original)
    def rmsnorm_bwd_add(dz, x, add, rsigma, gamma, sm_margin, zero_centered_gamma, /):
        if zero_centered_gamma and _rmsnorm_drops_zero_centered(fwd, gamma.device):
            if _rmsnorm_bwd_rows(dz, x, rsigma, gamma) and add.shape == x.shape:
                dx, dgamma = _rmsnorm_bwd_fp32(dz, x, rsigma, gamma)
                return [(dx + add.float()).to(x.dtype), dgamma.to(gamma.dtype)]
            gamma, zero_centered_gamma = _one_plus(gamma), False
        return original(dz, x, add, rsigma, gamma, sm_margin, zero_centered_gamma)

    return rmsnorm_bwd_add


_RMSNORM_ENTRY_POINTS = (
    ("rmsnorm_fwd", _rmsnorm_fwd_zero_centered),
    ("rmsnorm_bwd", _rmsnorm_bwd_zero_centered),
    ("rmsnorm_bwd_add", _rmsnorm_bwd_add_zero_centered),
)


#: The 2-argument math.lcm this process put back, for ownership-checked undo.
_lcm_restore_owned: dict[str, Any] = {}


def _is_te_two_argument_lcm(fn) -> bool:
    """The ``lcm(a, b)`` the MUSA TE root ``py_patch()`` assigns to ``math.lcm``."""
    code = getattr(fn, "__code__", None)
    return (
        getattr(fn, "__module__", None) == "transformer_engine"
        and getattr(fn, "__qualname__", None) == "py_patch.<locals>.lcm"
        and code is not None
        and code.co_argcount == 2
        and not code.co_flags & 0x04  # no *args
    )


def _restore_variadic_lcm() -> bool:
    """Put the interpreter's ``math.lcm`` back after TE replaced it."""
    import importlib.util
    import math
    import types

    current = math.lcm
    if not _is_te_two_argument_lcm(current):
        return False  # untouched, or replaced by someone else
    # A fresh instance of the (multi-phase init) math extension module carries
    # the original builtin; the shared module object only has TE's function now.
    spec = importlib.util.find_spec("math")
    if spec is None:  # Unreachable for a stdlib module; narrows for type checks.
        return False
    fresh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fresh)
    builtin = fresh.lcm
    if not isinstance(builtin, types.BuiltinFunctionType):
        return False
    math.lcm = builtin
    _lcm_restore_owned["replaced"] = current
    _lcm_restore_owned["restored"] = builtin
    return True


def _undo_variadic_lcm() -> None:
    import math

    replaced = _lcm_restore_owned.pop("replaced", None)
    restored = _lcm_restore_owned.pop("restored", None)
    if replaced is not None and math.lcm is restored:
        math.lcm = replaced


def _install_rmsnorm_zero_centered() -> bool | None:
    """Rebind every TE holder of the three RMSNorm entry points, or decline.

    TE reaches them through ``transformer_engine_torch`` attribute lookups
    (LayerNormLinear/LayerNormMLP backward, fused backward-add), the
    ``cpp_extensions`` star re-export (``module._common.apply_normalization``)
    and names imported into ``ops.basic.rmsnorm`` (``te.pytorch.RMSNorm``), so
    each module-level copy of an original is replaced. At the trigger boundary
    only the extension holds them, so every later ``from
    transformer_engine_torch import ...`` copies the wrapper.
    """
    import sys

    from ..backends import musa_available

    tex = sys.modules.get("transformer_engine_torch")
    if _rmsnorm_owned or tex is None or not musa_available():
        return False
    originals = {
        name: vars(tex).get(name)
        for name, _ in _RMSNORM_ENTRY_POINTS
        if callable(vars(tex).get(name))
    }
    fwd = originals.get("rmsnorm_fwd")
    if fwd is None:
        return False
    wrappers = {
        name: factory(originals[name], fwd)
        for name, factory in _RMSNORM_ENTRY_POINTS
        if name in originals
    }
    try:
        for module_name, module in list(sys.modules.items()):
            if module is None or not (
                module_name == "transformer_engine_torch"
                or module_name.startswith("transformer_engine.")
            ):
                continue
            for name, original in originals.items():
                if vars(module).get(name) is original:
                    setattr(module, name, wrappers[name])
                    _rmsnorm_owned[(module, name)] = original
    except BaseException:
        _uninstall_rmsnorm_zero_centered()
        raise
    return None if _rmsnorm_owned else False


def _uninstall_rmsnorm_zero_centered() -> None:
    """Restore each original while this hook still owns the binding."""
    for (module, name), original in list(_rmsnorm_owned.items()):
        current = vars(module).get(name)
        if getattr(current, "__wrapped__", None) is original:
            setattr(module, name, original)
        _rmsnorm_owned.pop((module, name), None)
    _rmsnorm_drops_flag.clear()


PATCHES: tuple[AttrPatch | HookPatch, ...] = (
    HookPatch(
        id="megatron.te.quantized-model-init.delayed-compat",
        trigger="megatron.core.parallel_state",
        run=_install_quantized_model_init,
        undo=_uninstall_quantized_model_init,
        rationale=(
            "MT-TE 2.0 exposes fp8_model_init but FSDP delayed-FP8 callers use "
            "quantized_model_init with preserve_high_precision_init_val."
        ),
        strategy=(
            "After Megatron activation, own the missing TE attribute and delegate "
            "explicit DelayedScaling contexts to the existing native implementation. "
            "Reject other enabled recipes, preserve context nesting and exceptions, "
            "and never overwrite a native or third-party implementation."
        ),
        upstream="TransformerEngine pytorch/fp8.py:fp8_model_init",
        remove_when=(
            "Remove once native quantized_model_init supports delayed FP8 with "
            "high-precision initialization and both original FSDP cases pass."
        ),
    ),
    AttrPatch(
        id="megatron.te.cpu-offload-context.signature-dispatch",
        target=f"{_TE_EXTENSION}:get_cpu_offload_context",
        # Capped at <0.17: core_v0.17.0 adds retain_pinned_cpu_buffers to the
        # public wrapper and TransformerBlock passes seven positional
        # arguments (core_v0.16.1 passes six), so the six-argument wrapper
        # below would TypeError; that contract is the core17 variant. The
        # lower bound was not re-examined in this change.
        version_gates=("megatron-core <0.17.0rc0",),
        replace=_cpu_offload_context_by_signature,
        rationale=(
            "TransformerBlock calls get_cpu_offload_context unconditionally, and "
            "Megatron picks TE's six-argument (TE >= 2.5) call from a version "
            "threshold. The MUSA TE fork reports release numbering without "
            "following NVIDIA's API timeline, so its reported version can select "
            "the six-argument call while "
            "transformer_engine.pytorch.cpu_offload.get_cpu_offload_context still "
            "takes five arguments (no double_buffering); every run that builds a "
            "TransformerBlock then dies with 'takes from 0 to 5 positional "
            "arguments but 6 were given' before the model exists -- on a path that "
            "never touches CPU offloading. Observed on the MT fork of TE 2.0.0 "
            "with Megatron core_v0.16.1."
        ),
        strategy=(
            "Keep Megatron's public six-argument wrapper and call the installed TE "
            "function with the five arguments it accepts, chosen by inspecting that "
            "function's own signature instead of a version number. Declines when the "
            "installed function takes six arguments (upstream's choice is then correct) "
            "or when its arity is anything else, so the patch never guesses."
        ),
        upstream=(
            "NVIDIA/Megatron-LM megatron/core/extensions/transformer_engine.py:"
            "get_cpu_offload_context"
        ),
        remove_when=(
            "Remove once the MUSA Transformer Engine exposes the double_buffering "
            "argument, after a pretrain run with CPU offloading enabled and disabled "
            "has been re-validated on MUSA."
        ),
    ),
    AttrPatch(
        id="megatron.te.cpu-offload-context.signature-dispatch.core17",
        target=f"{_TE_EXTENSION}:get_cpu_offload_context",
        # core_v0.17.0 adds retain_pinned_cpu_buffers (seven-argument public
        # wrapper, passed positionally by TransformerBlock); unchanged in
        # core_v0.18.0; core_v0.19.0 only adds a TE >= 2.10 branch inside the
        # same seven-argument wrapper; core_v0.20.1 keeps both the wrapper
        # signature and TransformerBlock's positional seven-argument call
        # (verified in the /home/Megatron-LM-v0.20.1 checkout: extensions
        # transformer_engine.py:3764-3804, transformer_block.py:307-317).
        # <0.21 is a conservative check boundary, not a known breaking point.
        version_gates=("megatron-core >=0.17.0rc0,<0.21",),
        replace=_cpu_offload_context_by_signature_core17,
        rationale=(
            "Same MUSA TE fork mismatch as the <0.17 patch on the core_v0.17.0+ "
            "contract: TransformerBlock calls get_cpu_offload_context with seven "
            "positional arguments (retain_pinned_cpu_buffers added), so the "
            "six-argument wrapper would raise TypeError before the model exists, "
            "while the fork's reported version can still select the six-argument "
            "TE call although the installed function takes five."
        ),
        strategy=(
            "Separate variant patch (not a wider signature bolted onto the <0.17 "
            "one): keep Megatron's seven-argument public wrapper and call the "
            "installed TE function with the five arguments upstream's own "
            "five-argument branch passes, chosen by inspecting that function's "
            "signature. Declines when TE takes six or more arguments (upstream's "
            "dispatch is then right) or any other arity."
        ),
        upstream=(
            "NVIDIA/Megatron-LM megatron/core/extensions/transformer_engine.py:"
            "get_cpu_offload_context"
        ),
        remove_when=(
            "Remove together with the <0.17 patch once the MUSA Transformer Engine "
            "exposes the double_buffering argument, after a pretrain run with CPU "
            "offloading enabled and disabled has been re-validated on MUSA."
        ),
    ),
    HookPatch(
        id="megatron.te.grouped-linear.mem-monitor-compat",
        trigger="megatron.core.parallel_state",
        run=_install_mem_monitor_shim,
        undo=_uninstall_mem_monitor_shim,
        rationale=(
            "The MUSA TransformerEngine fork's grouped_linear.py imports "
            "musa_patch.mem_utils.MemMonitor unconditionally inside "
            "TEGroupedLinear._forward and updates MemMonitor.max_token_num, but "
            "the legacy musa_patch distribution is not installed, so every MoE "
            "grouped-GEMM forward raises ModuleNotFoundError before any math. "
            "Observed on MT-TE 2.0.0 with Megatron core_v0.16.1 in "
            "a2a_overlap and dist_checkpointing grouped-expert cases."
        ),
        strategy=(
            "When Megatron is first imported, the import name is free and the "
            "installed TransformerEngine is the MUSA fork, own two sys.modules "
            "entries (musa_patch and musa_patch.mem_utils) carrying the minimal "
            "MemMonitor type with a max_token_num counter, so the fork's "
            "accounting update keeps its behavior instead of becoming a no-op "
            "mock. A pre-existing musa_patch module is never shadowed; a failing "
            "install removes its partial entries; undo deletes only modules this "
            "hook still owns. This is a bridge for one TE import, not a "
            "re-creation of the legacy package."
        ),
        upstream="transformer_engine/pytorch/module/grouped_linear.py:musa_patch import",
        remove_when=(
            "Remove when the MUSA TransformerEngine drops the external "
            "musa_patch import: disable this patch id and re-run the MoE/A2A "
            "grouped-linear forward cases; delete only if they pass without it."
        ),
    ),
    HookPatch(
        id="megatron.te.factory-shim.torchscript-compat",
        trigger="transformer_engine",
        run=_install_jit_script_compat,
        undo=_uninstall_jit_script_compat,
        rationale=(
            "MT-TE's patch_after_import_torch rebinds torch.tensor/zeros/ones/"
            "empty/rand/arange/empty_like to untyped ``*args, **kwargs`` "
            "wrappers that translate device arguments. TorchScript then "
            "rejects any eager ``torch.jit.script`` of a function calling one "
            "of those factories with torch.jit.frontend.NotSupportedError; "
            "ms-swift hits this on ``import swift.megatron`` because "
            "swift.model imports sequence_parallel/zigzag_ring_attn, whose "
            "module-level @torch.jit.script compiles torch.arange calls "
            "before Megatron is ever imported. With this project's torch.cuda "
            "compat layer active, MT-TE's wrappers capture torchada's factory "
            "wrapper instead of the raw ATen function, so the alias guard "
            "must verify the whole shim chain, not a single layer. The "
            "wrappers themselves are load-bearing: swift, mcore-bridge and "
            "Megatron-Core pass eager ``device='cuda'`` strings to factory "
            "calls on the training path."
        ),
        strategy=(
            "Only for the installed MUSA TE fork, own torch.jit.script at the "
            "TE import boundary. During scripting, register the seven known "
            "TE wrappers as their ATen builtins in TorchScript's compiler "
            "table, accepting only wrappers whose captured original provably "
            "delegates to the real ATen function -- directly or through a "
            "bounded chain of further eager shims such as torchada's factory "
            "wrappers. Serialize nested/concurrent registration and undo "
            "owned entries even on compile failure. Eager torch factories "
            "are never rebound, including during compilation. Preserve "
            "caller-frame resolution and restore script only by exact "
            "identity on undo. Scripted devices retain ATen semantics: use "
            "actual device objects, not CUDA string literals expecting eager "
            "translation. Declines when no TE-owned factory rebinding is live "
            "on torch -- probed from the rebound attributes themselves, not "
            "source sentinels; the installed 2.13.0+2f2df9fb fork ships "
            "none, so the shim never owns torch.jit.script there."
        ),
        upstream="MUSA TE 2.0 (651a47b7) transformer_engine/musa/__init__.py and TE 2.13 (213a232e) transformer_engine/__init__.py:patch_after_import_torch; all seven patched factory bodies are AST-identical, including original_<name> closure capture. Torch 2.9 / torchada 0.1.97 / ms-swift 4.5.3 Trainer import regression. Installed vendor 2.13.0+2f2df9fb removes the factory rebindings (patch_after_import_torch only overrides torch.cuda.is_available and torch._utils._get_available_device_type via a module-level getter helper), so the live probe declines there.",
        remove_when=(
            "Remove when MT-TE stops rebinding torch factory functions with "
            "untyped wrappers or ships scriptable typed wrappers: disable this "
            "patch id and re-run the standard swift.megatron import probe and "
            "the transformer-engine-bug-tests Bug 3 probes; delete only if "
            "both pass without it."
        ),
    ),
    HookPatch(
        id="megatron.te.utils-module.safe-seed",
        trigger="transformer_engine",
        run=_install_safe_te_utils_module,
        undo=_uninstall_safe_te_utils_module,
        rationale=(
            "MT-TE's transformer_engine/musa/pytorch/utils.py iterates "
            "sys.modules at import time and getattr's every module whose name "
            "contains 'utils'. With transformers 5.x lazy modules that "
            "getattr triggers submodule imports, mutating sys.modules during "
            "iteration, and the whole TE import chain dies with 'dictionary "
            "changed size during iteration' -- which breaks "
            "``import swift.megatron`` after the transformers upgrade."
        ),
        strategy=(
            "Only for the installed MUSA fork, before the vendor module executes, "
            "seed sys.modules with a "
            "replica exposing the functions TE consumes (wrap_attr, "
            "replace_attr, add_attr, wrap_name, "
            "musa_assert_dim_for_fp8_exec) without the fragile import-time "
            "loop, so the vendor module body never runs. Same seeding "
            "pattern as the musa_patch.mem_utils shim. Undo deletes the "
            "entry only if this hook still owns it; refuses to shadow an "
            "existing module. Declines when the vendor module no longer "
            "contains the fragile loop (source probe)."
        ),
        upstream="transformer_engine/musa/pytorch/utils.py",
        remove_when=(
            "Remove when the MUSA TE stops iterating sys.modules at import "
            "time: disable this patch id and re-run the standard "
            "swift.megatron import probe with transformers 5.x; delete only "
            "if it passes without it."
        ),
    ),
    HookPatch(
        id="transformer_engine.rmsnorm.zero-centered-gamma",
        # Hooks run before the trigger executes: transformer_engine.pytorch
        # loads transformer_engine_torch and then imports .module first, so at
        # this boundary the extension exists and no TE module has copied the
        # three names yet (cpp_extensions, ops.basic.rmsnorm import later).
        trigger="transformer_engine.pytorch.module",
        # Measured on vendor TE 2.13.0+213a232e (RC5): tex.rmsnorm_fwd/_bwd
        # route to muDNN FusedRMSNorm and drop zero_centered_gamma, while
        # tex.layernorm_fwd/_bwd honor it. The 2.0 line is served by the
        # unfused layer-norm patches (gated <2.1), which add 1 themselves.
        version_gates=("transformer_engine >=2.13,<2.14",),
        run=_install_rmsnorm_zero_centered,
        undo=_uninstall_rmsnorm_zero_centered,
        rationale=(
            "On the MUSA TE 2.13 fork, tex.rmsnorm_fwd/rmsnorm_bwd ignore "
            "zero_centered_gamma=True and scale by gamma instead of 1 + gamma "
            "(te.RMSNorm with gamma=0.5 returns rms 0.5, expected 1.5; "
            "LayerNormLinear RMSNorm with gamma=0 returns exactly 0). "
            "Qwen3.5 / Qwen3.8 set layernorm_zero_centered_gamma, so at random "
            "initialization every norm, every TELayerNormColumnParallelLinear "
            "and the logits are exactly zero (first-step loss = ln(vocab), "
            "grad norm 0.1), and with HF weights every norm uses the wrong "
            "scale (first-step SFT loss ~11-12 on RC5)."
        ),
        strategy=(
            "Wrap the three RMSNorm entry points in every transformer_engine "
            "module that holds them (the fused LayerNormLinear/LayerNormMLP "
            "backward calls transformer_engine_torch directly). A zero-centered "
            "[tokens, hidden] call without a quantizer is computed in fp32 with "
            "gamma + 1, as the CUDA kernel does, keeping the kernel's return "
            "contract (output dtype, explicit output, fp32 rsigma) and its "
            "analytic gradients; rmsnorm_bwd_add adds the residual gradient. "
            "Quantized or other layouts keep the fused kernel with 1 + gamma "
            "rounded to gamma's dtype and the flag off (the kernel rejects an "
            "fp32 gamma for bf16 input). Only after a one-time per-device probe "
            "(gamma=0, flag on) shows the kernel drops the flag; a kernel that "
            "honors it, non-centered calls and LayerNorm reach TE untouched. "
            "Declines without a live MUSA device; undo restores only bindings "
            "this hook still owns."
        ),
        upstream=(
            "TransformerEngine pytorch/module/_common.py:apply_normalization, "
            "module/layernorm_linear.py and layernorm_mlp.py backward, "
            "ops/basic/rmsnorm.py, ops/fused/backward_add_rmsnorm.py "
            "(vendor 2.13 213a232e). The fp32 forward/backward formulas follow "
            "the former te_normalization patch, which bound only cpp_extensions "
            "and ops.basic.rmsnorm. Native rmsnorm_bwd_add also returns "
            "non-finite values for non-centered calls on RC5 (not used by "
            "Megatron or HF Qwen paths; not patched here)."
        ),
        remove_when=(
            "Remove when the vendor RMSNorm kernel honors zero_centered_gamma: "
            "disable this id, re-run tests/te_rmsnorm_zero_centered_smoke.py "
            "and a Qwen3.5 random-init first step (loss must exceed ln(vocab), "
            "not equal it)."
        ),
    ),
)


_runtime_probe_owned: tuple[Any, Any, Any, dict] | None = None
_runtime_probe_lock = RLock()


def _install_runtime_state_probes() -> bool:
    """Wrap the vendor patcher before the root package invokes it."""
    global _runtime_probe_owned
    import sys
    import types

    with _runtime_probe_lock:
        if _runtime_probe_owned is not None:
            return False
        root = sys.modules.get("transformer_engine")
        torch = sys.modules.get("torch")
        original = getattr(root, "patch_after_import_torch", None)
        if (
            not isinstance(original, types.FunctionType)
            or original.__globals__ is not vars(root)
            or torch is None
            or _compat.module_source_contains(
                "transformer_engine",
                "torch.cuda.is_current_stream_capturing = lambda: False",
                "torch.get_default_device = get_default_device",
                "torch.is_autocast_enabled = is_autocast_enabled",
            )
            is not True
        ):
            return False
        codes = {
            code.co_name: code
            for code in original.__code__.co_consts
            if isinstance(code, types.CodeType)
        }
        names = ("get_default_device", "is_autocast_enabled", "<lambda>")
        if any(name not in codes for name in names):
            return False
        capture = getattr(
            getattr(torch, "musa", None), "is_current_stream_capturing", None
        )
        if not callable(capture):
            return False
        targets = (
            (torch, "get_default_device", codes["get_default_device"]),
            (torch, "is_autocast_enabled", codes["is_autocast_enabled"]),
            (torch.cuda, "is_current_stream_capturing", codes["<lambda>"]),
        )
        # A late install cannot recover the originals that TE discarded.
        if any(
            getattr(getattr(owner, name), "__code__", None) is code
            for owner, name, code in targets
        ):
            return False
        # Freeze native device-injectable factory identities before TE wraps
        # them. Otherwise a first DeviceContext after TE can cache only the
        # wrappers and fail to recognize the builtins they actually call.
        from torch.utils._device import _device_constructors

        _device_constructors()
        changed = {}

        @functools.wraps(original)
        def patch_after_import_torch():
            with _runtime_probe_lock:
                before = [getattr(owner, name) for owner, name, _ in targets]
                try:
                    return original()
                finally:
                    for index, (owner, name, code) in enumerate(targets):
                        current = getattr(owner, name)
                        if (
                            isinstance(current, types.FunctionType)
                            and current.__code__ is code
                            and current.__globals__ is vars(root)
                        ):
                            replacement = capture if index == 2 else before[index]
                            setattr(owner, name, replacement)
                            changed[name] = (owner, current, replacement)

        root.patch_after_import_torch = patch_after_import_torch
        _runtime_probe_owned = (root, original, patch_after_import_torch, changed)
        return True


def _uninstall_runtime_state_probes() -> None:
    global _runtime_probe_owned
    with _runtime_probe_lock:
        if _runtime_probe_owned is None:
            return
        root, original, replacement, changed = _runtime_probe_owned
        for name, (owner, before, after) in changed.items():
            if getattr(owner, name) is after:
                setattr(owner, name, before)
        if root.patch_after_import_torch is replacement:
            root.patch_after_import_torch = original
        _runtime_probe_owned = None


PATCHES += (
    HookPatch(
        id="transformer_engine.math-lcm.restore-variadic",
        # transformer_engine/__init__.py calls py_patch() and then imports
        # .pytorch, so this boundary runs right after math.lcm was replaced
        # (verified on both the 2.13 line and the 2.20.2 root layout).
        trigger="transformer_engine.pytorch",
        run=_restore_variadic_lcm,
        undo=_undo_variadic_lcm,
        # Audited: py_patch is byte-identical on the 2.13 vendor line
        # (4d33acc2, eea8c7ef, 2f2df9fb) and on installed 2.20.2+14b44a12;
        # git -L over 7e48fa1b..14b44a12 shows it introduced once (993659ac)
        # and never changed, so every vendor build on that lineage carries
        # the same broken (3.9, 0) float guard. The identity check in the
        # factory declines any build whose math.lcm is not exactly TE's
        # nested 2-argument closure. <2.21 is the conservative boundary
        # after the audited 2.20.2 line (2.21 source not fetched, not a
        # proven incompatibility).
        version_gates=("transformer_engine >=2.13,<2.21",),
        rationale=(
            "The MUSA TE 2.13 and 2.20.2 root __init__ py_patch() guards with "
            "sys.version_info >= (3.9, 0); 3 >= 3.9 is False, so on every Python "
            "it replaces the interpreter-wide math.lcm with a 2-argument lcm(a, b). "
            "Megatron-Bridge 0.6.2 calls math.lcm(*cp_multiples, *sp_multiples) "
            "while finalizing dataset configs (TypeError: lcm() takes 2 positional "
            "arguments but 4 were given) and Megatron-Core 0.19 math.lcm(dp, 128, "
            "2**16) in the optimizer parameter layout."
        ),
        strategy=(
            "Hook before transformer_engine.pytorch executes: only when math.lcm is "
            "exactly TE's nested py_patch lcm (module, qualname and a 2-argument "
            "code object), put back the builtin taken from a fresh instance of the "
            "math extension module. An untouched or third-party math.lcm is left "
            "alone; undo restores TE's function only while ours is still bound."
        ),
        upstream=(
            "MUSA TE 2.13.0+4d33acc2 transformer_engine/__init__.py:py_patch "
            "(called at import, before `from . import pytorch`); callers "
            "Megatron-Bridge 0.6.2 training/config.py (collate padding multiple) "
            "and Megatron-Core 0.19 optimizer/param_layout.py; the "
            "installed 2.20.2+14b44a12 root __init__.py lines 91-98 carry the "
            "same py_patch (called at line 101, before `from . import pytorch` "
            "at line 170); git -L over 7e48fa1b..14b44a12 shows a single "
            "introducing commit (993659ac) and no later change; the same guard "
            "form is present in 4d33acc2, eea8c7ef and 2f2df9fb, and the "
            "runtime TypeError (lcm() takes 2 positional arguments but 3 were "
            "given) reproduces on the 2.20.2 + torch 2.13 stack."
        ),
        remove_when=(
            "Remove when the MUSA TE guard compares sys.version_info >= (3, 9) "
            "(or drops py_patch) and math.lcm(4, 6, 10) == 60 after importing "
            "transformer_engine."
        ),
    ),
)


PATCHES += (
    HookPatch(
        id="te.musa.runtime-state-probes",
        trigger="transformer_engine.pytorch",
        run=_install_runtime_state_probes,
        undo=_uninstall_runtime_state_probes,
        version_gates=(
            "transformer-engine>=2.13,<2.14",
            "torch_musa>=2.9.0,<2.10.0",
        ),
        rationale="MUSA TE replaces default-device, autocast and capture queries with constant answers, breaking meta/default-device detection, mixed precision and graph state checks.",
        strategy="At the child-module exec boundary before the root vendor patcher runs, wrap that patcher. Restore captured live default-device/autocast callables and the native MUSA capture API only when the assigned function has the exact nested vendor code/globals identity. Preserve all other CUDA-to-MUSA shims, original exceptions, and third-party replacements. Undo only owned identities; refuse late installs or unknown source.",
        upstream="Vendor TE is rebuilt under 2.13.0 without version bumps, so the gate tracks the audited 2.13 release line instead of build hashes (same policy as te.musa.autocast-dtype.te2134d33). Audited builds: 651a47b7 musa/__init__.py plus 213a232e and 4d33acc2 (unchanged from 1fa7f46e) root __init__.py contain the same three query shims, and both root builds import pytorch before invoking patch_after_import_torch (see QWEN35_GDN_COMPILE_2026-10-30.md). The installed 2.13.0+2f2df9fb removed the root clobbers and the factory declines there while native queries answer truthfully; the factory's live source/identity probe is the per-build applicability proof. Torch/MUSA 2.9 query implementations are retained by identity. <2.14 is a conservative review boundary (2.14 sources not obtained), not a proven incompatibility.",
        remove_when="Native TE preserves true default-device/autocast/capture state and import-order, context, AMP, graph and HF loading regressions pass with this hook disabled.",
    ),
)


def replace_musa_autocast_dtype(original: Any) -> Any:
    import ast
    import inspect
    import textwrap

    if getattr(original, "__module__", None) != "transformer_engine.pytorch.utils":
        return None
    if inspect.signature(original).parameters:
        return None
    try:
        definition = ast.parse(textwrap.dedent(inspect.getsource(original))).body[0]
    except (OSError, TypeError):
        return None
    body = definition.body
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
    ):
        body = body[1:]
    wanted = ast.parse(
        'if torch_version() >= (2, 4, 0):\n    return torch.get_autocast_dtype("cuda")\nreturn torch.get_autocast_gpu_dtype()'
    ).body
    if [ast.dump(node) for node in body] != [ast.dump(node) for node in wanted]:
        return None
    import torch

    get_dtype = torch.get_autocast_dtype

    @functools.wraps(original)
    def torch_get_autocast_gpu_dtype():
        return get_dtype("musa")

    return torch_get_autocast_gpu_dtype


# The 4d33acc2 exact pin rejected the installed 2.13.0+2f2df9fb vendor build
# even though its helper source is AST-identical (only the gate kept the patch
# off). The gate now covers the audited 2.13 and 2.20.2 vendor lines: the
# factory AST comparison stays the per-build applicability proof, and the
# torch_musa window follows the per-device autocast contract (musa dtype
# query verified at runtime on 2.13.0.post1; across 2.9.1..2.13 core/amp
# sees only 64e0e516, which adds float32 to the supported autocast dtypes
# and does not touch the per-device state the query reads). <2.21 / <2.14
# are conservative boundaries after the audited lines, not proven
# incompatibilities.
PATCHES += (
    AttrPatch(
        id="te.musa.autocast-dtype.te2134d33",
        target="transformer_engine.pytorch.utils:torch_get_autocast_gpu_dtype",
        replace=replace_musa_autocast_dtype,
        version_gates=(
            "transformer-engine>=2.13,<2.21",
            "torch_musa>=2.9.0,<2.14",
        ),
        rebind_prefixes=("transformer_engine.pytorch",),
        rationale="The MUSA TE fork still reads CUDA autocast dtype, so a BF16 MUSA context selects CUDA's default FP16 in TE linear layers.",
        strategy="Replace only the audited no-argument TE GPU dtype helper and its direct pytorch aliases with the captured MUSA dtype query. Preserve native query errors and CPU/CUDA autocast state; no global dtype setter or query override.",
        upstream=(
            "MUSA TE 4d33acc2 pytorch/utils.py (full audit, "
            "QWEN35_GDN_COMPILE_2026-10-30.md: helper plus direct imports in "
            "pytorch/module/base.py, pytorch/ops/_common.py and fused/basic "
            "operators); installed 2.13.0+2f2df9fb audited in place: helper body "
            "AST-identical, callers pytorch/module/base.py and "
            "pytorch/transformer.py under the rebind prefix (ops/fused import "
            "sites absent on that build); helper unchanged at 1fa7f46e and "
            "816c5998. The installed 2.20.2+14b44a12 pytorch/utils.py "
            "helper byte-identical (git -L over 7e48fa1b..14b44a12: zero "
            "commits touching it); callers remain pytorch/module/base.py and "
            "pytorch/transformer.py under the rebind prefix; the defect "
            "reproduces at runtime on the 2.20.2 + torch_musa 2.13.0.post1 "
            "stack (BF16 MUSA autocast context: helper returns float16, "
            "torch.get_autocast_dtype('musa') answers bfloat16)."
        ),
        remove_when="Remove when vendor TE reads the MUSA dtype and BF16/FP16 mixed precision plus checkpoint tests pass with the patch disabled.",
    ),
)


def _prepare_qkv_for_flash_attention(original):
    """The vendor extension omits TE's optimized sbh3d packing kernels."""
    globals_map = getattr(getattr(original, "forward", None), "__globals__", None)
    if not isinstance(globals_map, dict):
        return None
    extension = globals_map.get("tex")
    if extension is None:
        # TE 2.20 routes _PrepareQKVForFA through custom_ops.fa_prepare_{fwd,bwd},
        # whose _init_fn globals bind transformer_engine_torch as ``tex``.
        op = globals_map.get("fa_prepare_fwd")
        op_globals = getattr(getattr(op, "_init_fn", None), "__globals__", None)
        if isinstance(op_globals, dict):
            extension = op_globals.get("tex")
    if extension is None:
        return None
    if all(
        callable(getattr(extension, name, None))
        for name in ("fa_prepare_fwd", "fa_prepare_bwd")
    ):
        return None

    base: Any = original

    class PrepareQKV(base):
        @classmethod
        def apply(cls, query_layer, key_layer, value_layer):
            inputs = (query_layer, key_layer, value_layer)
            if any(x.device.type != "musa" for x in inputs):
                return original.apply(*inputs)
            # The enclosing TE forward uses this same transformation for all
            # other sbhd shapes. Autograd scatters each transposed gradient to
            # its own input, including interleaved views with a shared base.
            return tuple(x.transpose(0, 1).contiguous() for x in inputs)

    return PrepareQKV


PATCHES += (
    AttrPatch(
        id="te.flash-attention.sbh3d-prepare",
        target="transformer_engine.pytorch.attention.dot_product_attention.backends:_PrepareQKVForFA",
        replace=_prepare_qkv_for_flash_attention,
        # Audited on MUSA TE 2.13.0+496599c8 and 2.20.2+14b44a12: both lack
        # tex.fa_prepare_fwd/bwd; the factory probes those symbols live.
        # <2.21 is a conservative unaudited-release boundary.
        version_gates=("transformer_engine >=2.13,<2.21",),
        rationale="Core multimodule pipeline tests reach the TE sbh3d fast path for head size 128 and at least 512 tokens. The installed extension omits its packing kernels.",
        strategy="For MUSA inputs and a missing extension kernel, perform TE's sbhd to contiguous bshd transpose on the three actual views with native autograd.",
        upstream="MUSA Transformer Engine 2.13.0+496599c8 and 2.20.2+14b44a12 FlashAttention.forward and _PrepareQKVForFA.",
        remove_when="The MUSA TE extension implements both native packing directions.",
    ),
)


def _mask_permute_without_probabilities(original):
    import inspect

    mask = getattr(original, "__globals__", {}).get("_moe_permute_mask_map")
    if mask is None or len(inspect.signature(mask.forward).parameters) != 7:
        return None

    @functools.wraps(original)
    def permute(inp, routing_map, num_out_tokens=-1, max_token_num=-1, map_type="mask"):
        if map_type == "mask" and inp.device.type == "musa":
            output, row_ids, _ = mask.apply(
                inp, routing_map, num_out_tokens, None, None, None
            )
            return output, row_ids
        return original(inp, routing_map, num_out_tokens, max_token_num, map_type)

    return permute


def _restore_routed(  # pragma: no cover
    row_map,
    probabilities,
    offsets,
    output,
    row_stride,
    slot_stride,
    probability_stride,
    offset_stride,
    experts: tl.constexpr,
    PADDED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    slot = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    row = row_map + token * row_stride
    count = tl.load(row + 2 * experts * slot_stride)
    routed = slot < count
    source = tl.load(row + slot * slot_stride, mask=routed, other=0).to(tl.int64)
    expert = tl.load(row + (experts + slot) * slot_stride, mask=routed, other=0).to(
        tl.int64
    )
    if PADDED:
        source += tl.load(offsets + expert * offset_stride, mask=routed, other=0)
    value = tl.load(probabilities + source * probability_stride, mask=routed, other=0)
    tl.store(output + token * experts + expert, value, mask=routed)


@functools.lru_cache(maxsize=1)
def _restore_routed_kernel():
    from types import FunctionType

    import triton
    import triton.language as tl

    bound = FunctionType(
        _restore_routed.__code__,
        {**_restore_routed.__globals__, "tl": tl},
        _restore_routed.__name__,
        _restore_routed.__defaults__,
    )
    bound.__annotations__ = dict(_restore_routed.__annotations__)
    return triton.jit(bound)


def _restore_probabilities(row_map, probabilities, offsets, tokens, experts):
    import triton

    # Zero and scatter on the same stream. Each routed (token, expert) then
    # has one writer and inactive experts retain their zero gradient.
    output = probabilities.new_zeros((tokens, experts))
    if tokens and experts:
        block = min(128, triton.next_power_of_2(experts))
        _restore_routed_kernel()[(tokens, triton.cdiv(experts, block))](
            row_map,
            probabilities,
            offsets,
            output,
            *row_map.stride(),
            probabilities.stride(0),
            offsets.stride(0) if offsets is not None else 0,
            experts,
            PADDED=offsets is not None,
            BLOCK=block,
        )
    return output


def _s5000_inverse_probabilities(original):
    if "torch" not in getattr(original, "__globals__", {}):
        return None
    torch = original.__globals__["torch"]

    @functools.wraps(original)
    def unpermute(
        inp,
        row_id_map,
        merging_probs,
        permuted_probs,
        pad_offsets,
        num_tokens,
        num_experts,
        hidden_size,
        preallocated_out=None,
    ):
        if (
            permuted_probs is None
            or inp.device.type != "musa"
            or permuted_probs.device != inp.device
            or row_id_map.device != inp.device
            or permuted_probs.ndim != 1
            or row_id_map.shape != (num_tokens, 2 * num_experts + 1)
            or torch.musa.get_device_capability(inp.device) != (3, 1)
        ):
            return original(
                inp,
                row_id_map,
                merging_probs,
                permuted_probs,
                pad_offsets,
                num_tokens,
                num_experts,
                hidden_size,
                preallocated_out,
            )
        with torch.musa.device(inp.device):
            activations, _ = original(
                inp,
                row_id_map,
                merging_probs,
                None,
                pad_offsets,
                num_tokens,
                num_experts,
                hidden_size,
                preallocated_out,
            )
            probabilities = _restore_probabilities(
                row_id_map, permuted_probs, pad_offsets, num_tokens, num_experts
            )
        return activations, probabilities

    return unpermute


def _s5000_mask_permutation(original):
    """Select TE's Triton row map before forward or backward consumes it."""
    import inspect
    import textwrap
    from types import CodeType, FunctionType

    if (
        not inspect.isfunction(original)
        or inspect.unwrap(original) is not original
        or original.__closure__
    ):
        return None
    try:
        lines, start = inspect.getsourcelines(original)
    except (OSError, TypeError):
        return None
    source = textwrap.dedent("".join(lines))
    selection = "use_musa_kernel = not fp8 and num_experts % 4 == 0"
    if source.count(selection) != 1:
        return None
    # The two row-map layouts are incompatible. Change only the vendor's
    # first selection, which follows validation and precedes row-map creation.
    source = source.replace(
        selection,
        selection + " and not (inp.device.type == 'musa' and "
        "torch.musa.get_device_capability(inp.device) == (3, 1))",
    )
    compiled = compile(
        "\n" * (start - 1) + source,
        original.__code__.co_filename,
        "exec",
        dont_inherit=True,
    )
    code = next(
        item
        for item in compiled.co_consts
        if isinstance(item, CodeType) and item.co_name == original.__name__
    )
    forward = FunctionType(
        code, original.__globals__, original.__name__, original.__defaults__
    )
    forward.__kwdefaults__ = original.__kwdefaults__
    return functools.update_wrapper(forward, original)


PATCHES += (
    AttrPatch(
        id="transformer_engine.moe.mask-permutation.probability-gradient",
        target="transformer_engine.pytorch.triton.permutation:unpermute_with_mask_map",
        replace=_s5000_inverse_probabilities,
        version_gates=("transformer_engine >=2.13,<2.14", "torch_musa >=2.9,<2.10"),
        rationale="On S5000 the vendor inverse occasionally overwrites a routed router gradient with zero on an otherwise identical replay.",
        strategy="Use TE for activation reduction and restore the dense router gradient on the same stream with separate initialization and one store per routed expert.",
        upstream="MUSA TE 2.13.0+496599c8 pytorch/triton/permutation.py and common/triton/permutation.py.",
        remove_when="All routed and inactive gradients agree with the independent row-map inverse on S5000 in repeated large expert replays.",
    ),
    AttrPatch(
        id="transformer_engine.moe.mask-permute.buffer-argument",
        target="transformer_engine.pytorch.permutation:moe_permute",
        rebind_prefixes=("transformer_engine.pytorch", "megatron"),
        replace=_mask_permute_without_probabilities,
        version_gates=("transformer_engine >=2.13,<2.14", "torch_musa >=2.9,<2.10"),
        rationale="The installed public no-probability mask route supplies five arguments to an autograd Function whose forward and backward use six.",
        strategy="Supply the absent optional preallocated activation buffer as None in the MUSA mask branch and retain both public return values.",
        upstream="MUSA Transformer Engine 2.13.0+496599c8 permutation.moe_permute and _moe_permute_mask_map.",
        remove_when="The vendor caller supplies all six autograd inputs.",
    ),
    AttrPatch(
        id="transformer_engine.moe.mask-permutation.s5000",
        target="transformer_engine.pytorch.permutation:_moe_permute_mask_map.forward",
        replace=_s5000_mask_permutation,
        version_gates=("transformer_engine >=2.13,<2.14", "torch_musa >=2.9,<2.10"),
        rationale="The native mask-permutation backward fails with invalid device context on an S5000 autograd thread. Supplying a primary driver context can abort the process.",
        strategy="Select the vendor Triton mask-permutation implementation at the original first-forward decision on S5000. Forward, backward, permutation and inverse permutation all use the same row-map layout.",
        upstream="MUSA TE 2.13.0+496599c8 pytorch/permutation.py, _moe_permute_mask_map and _moe_unpermute_mask_map.",
        remove_when="Remove when native mask-permutation gradients on S5000 match an independent reference on a fresh autograd worker.",
    ),
)


def _borrow_graph_storage(torch, source):
    # This is the non-owning storage constructor used by PyTorch's graph trees.
    # Use the starting address of the storage and apply the view offset exactly once.
    storage = source.untyped_storage()
    borrowed = torch._C._construct_storage_from_data_pointer(
        storage.data_ptr(), source.device, storage.nbytes()
    )
    return torch.empty(0, device=source.device, dtype=source.dtype).set_(
        borrowed, source.storage_offset(), source.size(), source.stride()
    )


def _graph_weak_ref(original):
    import torch

    dtypes = getattr(original, "__globals__", {}).get("_torch_dtype_to_np_typestr_dict")
    if (
        getattr(torch, "musa", None) is None
        or not isinstance(dtypes, dict)
        or not callable(getattr(torch._C, "_construct_storage_from_data_pointer", None))
    ):
        return None

    @functools.wraps(original)
    def make_weak_ref(x):
        if (
            type(x) in (torch.Tensor, torch.nn.Parameter)
            and x.device.type == "musa"
            and x.layout == torch.strided
            and not x.is_nested
            and not x.is_quantized
            and not x.is_neg()
            and not x.is_conj()
            and x.dtype in dtypes
            and torch.musa.get_device_capability(x.device) == (3, 1)
        ):
            return _borrow_graph_storage(torch, x)
        # TE owns recursive container handling and rejects its unsupported types.
        return original(x)

    return make_weak_ref


def _graph_pool_handle(original):

    import torch

    native = getattr(torch, "musa", None)
    dummy = getattr(original, "__globals__", {}).get("_graph_pool_handle")
    if (
        not isinstance(dummy, type)
        or dummy.__module__ != "torch._utils"
        or dummy.__name__ != "_graph_pool_handle"
        or dummy is not getattr(torch._C, "_graph_pool_handle", None)
        or native is None
        or not native.is_available()
        or not callable(getattr(native, "graph_pool_handle", None))
    ):
        return None

    @functools.wraps(original)
    def graph_pool_handle():
        if native.get_device_capability() == (3, 1):
            return native.graph_pool_handle()
        return original()

    return graph_pool_handle


PATCHES += (
    AttrPatch(
        id="transformer_engine.graph.musa-weak-storage",
        target="transformer_engine.pytorch.utils:make_weak_ref",
        rebind_prefixes=("transformer_engine.pytorch",),
        replace=_graph_weak_ref,
        # Audited on TE 2.13.0+496599c8 / torch_musa 2.9.0.post1 and
        # TE 2.20.2+14b44a12 / torch_musa 2.13.0.post1: make_weak_ref still
        # fails on MUSA tensors via CUDA array interface ("Unknown device: 49").
        version_gates=("transformer_engine >=2.13,<2.21", "torch_musa >=2.9,<2.14"),
        rationale="TE creates a non-owning reference to graph outputs through the CUDA array interface. PyTorch cannot import a MUSA pointer through that interface.",
        strategy="Construct a non-owning PrivateUse1 storage over the allocation, then restore the original dtype, sizes, strides and offset without retaining the source tensor or its storage.",
        upstream="TE 2.13/2.20.2 pytorch/utils.py make_weak_ref and PyTorch 2.9/2.13 graph trees _construct_storage_from_data_pointer.",
        remove_when="The installed TE can create a non-owning MUSA graph tensor and partial graph A2A replays with fresh inputs.",
    ),
    AttrPatch(
        id="transformer_engine.graph.musa-pool-handle",
        target="transformer_engine.pytorch.graph:graph_pool_handle",
        replace=_graph_pool_handle,
        # Audited on TE 2.13.0+496599c8 / torch_musa 2.9.0.post1 and
        # TE 2.20.2+14b44a12 / torch_musa 2.13.0.post1: TE still imports the
        # torch._utils dummy _graph_pool_handle class.
        version_gates=("transformer_engine >=2.13,<2.21", "torch_musa >=2.9,<2.14"),
        rationale="TE's graph builder imports the CUDA-only pool-handle placeholder directly from torch._C on the S5000 build.",
        strategy="Obtain the pool token from the installed MUSA graph allocator when the TE helper references the exact PyTorch dummy class. Explicit caller-supplied pools remain under TE's control.",
        upstream="Transformer Engine 2.13.0+496599c8 and 2.20.2+14b44a12 pytorch/graph.py and torch_musa musa_graph/graphs.py.",
        remove_when="The vendor TE obtains a native pool and its graphed model forward and backward replay with fresh inputs on MUSA.",
    ),
)


def _padded_mask_permute_buffer(original):
    import inspect
    from types import FunctionType, SimpleNamespace

    mask = getattr(original, "__globals__", {}).get("_moe_permute_mask_map")
    if mask is None or len(inspect.signature(mask.forward).parameters) != 7:
        return None

    def apply(inp, routing_map, count, probs, offsets):
        return mask.apply(inp, routing_map, count, probs, offsets, None)

    # Keep TE's count validation, alignment, CPU-count transfer, offsets and
    # five return values. Only the private autograd invocation lacks its last argument.
    bindings = dict(
        original.__globals__, _moe_permute_mask_map=SimpleNamespace(apply=apply)
    )
    adapted = FunctionType(
        original.__code__, bindings, original.__name__, original.__defaults__
    )

    @functools.wraps(original)
    def permute(inp, probs, routing_map, tokens_per_expert, align_size):
        call = adapted if inp.device.type == "musa" else original
        return call(inp, probs, routing_map, tokens_per_expert, align_size)

    return permute


PATCHES += (
    AttrPatch(
        id="transformer_engine.moe.padded-permute.buffer-argument",
        target="transformer_engine.pytorch.permutation:moe_permute_and_pad_with_probs",
        rebind_prefixes=("transformer_engine.pytorch", "megatron"),
        replace=_padded_mask_permute_buffer,
        version_gates=("transformer_engine >=2.13,<2.14", "torch_musa >=2.9,<2.10"),
        rationale="The S5000 TE padding entry calls its six-input autograd forward with five arguments in Core's DeepEP FP8 alignment path.",
        strategy="Supply the missing optional activation buffer to the reviewed MUSA invocation while retaining TE's row maps, router gradients and alignment metadata.",
        upstream="MUSA TE 2.13.0+496599c8 pytorch/permutation.py moe_permute_and_pad_with_probs.",
        remove_when="The vendor's padding entry passes the sixth autograd argument.",
    ),
)


def _bf16_gelu_extension(extension):
    import sys

    from ..backends import musa_available

    module = sys.modules.get("transformer_engine.pytorch.ops.basic.activation")
    gelu = getattr(module, "GELU", None)
    if gelu is None or not musa_available():
        return None
    if not callable(getattr(extension, "gelu", None)) or not callable(
        getattr(extension, "dgelu", None)
    ):
        return None

    import torch
    from transformer_engine.pytorch.quantization import FP8GlobalStateManager

    def bind(native, backward):
        @functools.wraps(native)
        def call(*args, **kwargs):
            if kwargs or len(args) != (3 if backward else 2) or args[-1] is not None:
                return native(*args, **kwargs)
            value = args[-2]
            if (
                type(value) is not torch.Tensor
                or value.device.type != "musa"
                or value.dtype != torch.bfloat16
                or not 2 <= value.ndim <= 4
                or not value.numel()
                or not value.is_contiguous()
                or torch.compiler.is_compiling()
                or torch.musa.is_current_stream_capturing()
                or torch.musa.get_device_capability(value.device) != (3, 1)
                or FP8GlobalStateManager.is_fp8_enabled()
            ):
                return native(*args, **kwargs)
            if backward:
                grad_output = args[0]
                if (
                    type(grad_output) is not torch.Tensor
                    or grad_output.device != value.device
                    or grad_output.shape != value.shape
                    or grad_output.dtype != value.dtype
                    or not grad_output.is_contiguous()
                ):
                    return native(*args, **kwargs)
                return torch.ops.aten.gelu_backward.default(
                    grad_output, value, approximate="tanh"
                )
            return torch.nn.functional.gelu(value, approximate="tanh")

        return call

    class ActivationExtension:
        gelu = staticmethod(bind(extension.gelu, False))
        dgelu = staticmethod(bind(extension.dgelu, True))

        def __getattr__(self, name):
            return getattr(extension, name)

    return ActivationExtension()


PATCHES += (
    AttrPatch(
        id="transformer_engine.ops.gelu.bf16",
        target="transformer_engine.pytorch.ops.basic.activation:tex",
        replace=_bf16_gelu_extension,
        # Audited on TE 2.13.0+496599c8 / torch_musa 2.9.0.post1 and
        # TE 2.20.2+14b44a12 / torch_musa 2.13.0.post1: te.ops.GELU() on BF16
        # MUSA fails in quantize.cuh:117 ("Rowwise-only FP8 quantization
        # provider is not enabled on MUSA") on TE 2.20.2 as well.
        version_gates=("transformer_engine >=2.13,<2.21", "torch_musa >=2.9,<2.14"),
        rationale="On S5000 the operation-based TE GELU fails or returns non-reproducible BF16 activations/gradients on non-quantized MLP calls.",
        strategy="Use the device ATen tanh-approximate GELU and its matching derivative at the reviewed TE activation boundary. The original TE fuser, linear layers, parameter hooks and bias reduction still run.",
        upstream="MUSA TE 2.13.0+496599c8 and 2.20.2+14b44a12 pytorch/ops/basic/activation.py GELU and _ActivationOperation, used by Core 0.20.1 TEFusedMLP.",
        remove_when="The vendor's GELU and dGELU match the tanh formula and the original fused MLP repeats its result and gradients under stream contention.",
    ),
)


def _fa2_s5000_capability(original: Any) -> Any:
    """Allow TE 2.20's backend selector to admit FA2 on S5000 compute cap (3, 1)."""
    import inspect

    from ..backends import musa_available

    if not musa_available() or inspect.signature(original).parameters:
        return None
    import torch

    @functools.wraps(original)
    def get_device_compute_capability():
        cap = original()
        if cap == (3, 1) and torch.musa.get_device_capability() == (3, 1):
            # sm80 satisfies the FA2 >= (8, 0) gate while keeping FA3 (==9,0),
            # FA4 (>=(9,0)) and Hopper/Blackwell paths disabled.
            return (8, 0)
        return cap

    return get_device_compute_capability


def _softmax_kernel_unavailable_on_musa(original: Any) -> Any:
    """Avoid NVRTC-compiled scaled masked softmax kernels on MUSA TE 2.20."""
    import inspect

    from ..backends import musa_available

    if not musa_available() or tuple(inspect.signature(original).parameters) != (
        "self",
        "mask",
        "b",
        "np",
        "sq",
        "sk",
    ):
        return None

    @functools.wraps(original)
    def is_kernel_available(self, mask, b, np, sq, sk):
        if (
            mask is None
            or getattr(getattr(mask, "device", None), "type", None) == "musa"
        ):
            return False
        return original(self, mask, b, np, sq, sk)

    return is_kernel_available


def _layernorm_tensors(x: Any, weight: Any, bias: Any) -> bool:
    import torch

    if not (
        isinstance(x, torch.Tensor)
        and isinstance(weight, torch.Tensor)
        and x.device.type == "musa"
        and x.ndim >= 1
        and weight.ndim == 1
        and x.shape[-1] == weight.numel()
        and x.device == weight.device
        and x.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and weight.dtype in (torch.float32, torch.float16, torch.bfloat16)
    ):
        return False
    if bias is not None and not (
        isinstance(bias, torch.Tensor)
        and bias.ndim == 1
        and bias.numel() == weight.numel()
        and bias.device == x.device
        and bias.dtype in (torch.float32, torch.float16, torch.bfloat16)
    ):
        return False
    return True


def _layernorm_fwd_musa(original: Any) -> Any:
    """FP32-accumulated LayerNorm forward when TE 2.20 lacks NVRTC norm kernels."""
    from ..backends import musa_available

    if not musa_available():
        return None
    import torch

    @functools.wraps(original)
    def layernorm_fwd(
        input,
        weight,
        bias,
        eps,
        ln_out,
        quantizer,
        otype,
        sm_margin,
        zero_centered_gamma,
    ):
        if quantizer is None and _layernorm_tensors(input, weight, bias):
            dtype = _torch_dtype(otype)
            if dtype is not None and (
                ln_out is None
                or (
                    isinstance(ln_out, torch.Tensor)
                    and ln_out.shape == input.shape
                    and ln_out.dtype == dtype
                    and ln_out.device == input.device
                )
            ):
                inner = weight.numel()
                outer = input.numel() // inner if inner > 0 else 0
                with torch.no_grad():
                    if outer == 0:
                        mu = torch.empty(0, device=input.device, dtype=torch.float32)
                        rsigma = torch.empty(
                            0, device=input.device, dtype=torch.float32
                        )
                        y = (
                            ln_out
                            if ln_out is not None
                            else torch.empty(
                                input.shape, device=input.device, dtype=dtype
                            )
                        )
                        return [y, mu, rsigma]
                    x = input.float().reshape(outer, inner)
                    mu = x.mean(-1)
                    centered = x - mu.unsqueeze(-1)
                    rsigma = torch.rsqrt(centered.square().mean(-1) + float(eps))
                    scale = (
                        weight.float() + 1.0 if zero_centered_gamma else weight.float()
                    )
                    y = centered * rsigma.unsqueeze(-1) * scale
                    if bias is not None:
                        y = y + bias.float()
                    y = y.reshape(input.shape).to(dtype)
                    if ln_out is not None:
                        ln_out.copy_(y)
                        y = ln_out
                return [y, mu, rsigma]
        return original(
            input,
            weight,
            bias,
            eps,
            ln_out,
            quantizer,
            otype,
            sm_margin,
            zero_centered_gamma,
        )

    return layernorm_fwd


def _layernorm_bwd_musa(original: Any) -> Any:
    """Matching FP32-accumulated LayerNorm backward for TE 2.20 on MUSA."""
    from ..backends import musa_available

    if not musa_available():
        return None
    import torch

    @functools.wraps(original)
    def layernorm_bwd(dz, x, mu, rsigma, gamma, sm_margin, zero_centered_gamma, /):
        if (
            _layernorm_tensors(x, gamma, None)
            and isinstance(dz, torch.Tensor)
            and isinstance(mu, torch.Tensor)
            and isinstance(rsigma, torch.Tensor)
            and dz.shape == x.shape
            and dz.device == x.device
            and mu.device == x.device
            and rsigma.device == x.device
        ):
            inner = gamma.numel()
            outer = x.numel() // inner if inner > 0 else 0
            if mu.shape == (outer,) and rsigma.shape == (outer,):
                with torch.no_grad():
                    if outer == 0:
                        return [
                            torch.empty_like(x),
                            torch.zeros_like(gamma),
                            torch.zeros_like(gamma),
                        ]
                    xf = x.float().reshape(outer, inner)
                    dy = dz.float().reshape(outer, inner)
                    inv = rsigma.float().unsqueeze(-1)
                    xhat = (xf - mu.float().unsqueeze(-1)) * inv
                    scale = (
                        gamma.float() + 1.0 if zero_centered_gamma else gamma.float()
                    )
                    dy_scaled = dy * scale
                    dx = inv * (
                        dy_scaled
                        - dy_scaled.mean(-1, keepdim=True)
                        - xhat * (dy_scaled * xhat).mean(-1, keepdim=True)
                    )
                    dgamma = (dy * xhat).sum(0)
                    dbeta = dy.sum(0)
                return [
                    dx.reshape(x.shape).to(x.dtype),
                    dgamma.to(gamma.dtype),
                    dbeta.to(gamma.dtype),
                ]
        return original(dz, x, mu, rsigma, gamma, sm_margin, zero_centered_gamma)

    return layernorm_bwd


_layernorm_owned: dict[tuple[Any, str], tuple[Any, Any]] = {}
_LAYERNORM_ENTRY_POINTS = (
    ("layernorm_fwd", _layernorm_fwd_musa),
    ("layernorm_bwd", _layernorm_bwd_musa),
)


def _install_layernorm_musa() -> bool:
    """Rebind TE's LayerNorm C++ entry points after load_framework_extension."""
    import sys

    from ..backends import musa_available

    tex = sys.modules.get("transformer_engine_torch")
    if _layernorm_owned or tex is None or not musa_available():
        return False
    originals = {
        name: vars(tex).get(name)
        for name, _ in _LAYERNORM_ENTRY_POINTS
        if callable(vars(tex).get(name))
    }
    if len(originals) != len(_LAYERNORM_ENTRY_POINTS):
        return False
    wrappers = {
        name: factory(originals[name]) for name, factory in _LAYERNORM_ENTRY_POINTS
    }
    if any(wrapper is None for wrapper in wrappers.values()):
        return False
    try:
        for module_name, module in list(sys.modules.items()):
            if module is None or not (
                module_name == "transformer_engine_torch"
                or module_name.startswith("transformer_engine.")
            ):
                continue
            for name, original in originals.items():
                if vars(module).get(name) is original:
                    setattr(module, name, wrappers[name])
                    _layernorm_owned[(module, name)] = (original, wrappers[name])
    except BaseException:
        _uninstall_layernorm_musa()
        raise
    return bool(_layernorm_owned)


def _uninstall_layernorm_musa() -> None:
    """Restore each original LayerNorm binding while this hook still owns it."""
    for (module, name), (original, wrapper) in list(_layernorm_owned.items()):
        if vars(module).get(name) is wrapper:
            setattr(module, name, original)
        _layernorm_owned.pop((module, name), None)


PATCHES += (
    AttrPatch(
        id="transformer_engine.attention.fa2-capability.s5000",
        target="transformer_engine.pytorch.attention.dot_product_attention.utils:get_device_compute_capability",
        replace=_fa2_s5000_capability,
        # Audited on MUSA TE 2.20.2+14b44a12: dpa/utils.py:640 disables FA2 when
        # compute capability < (8, 0) even though line 1035 admits (3, 1).
        # <2.21 is a conservative unaudited-release boundary.
        version_gates=("transformer_engine >=2.20,<2.21",),
        rationale="TE 2.20.2's attention backend selector disables FlashAttention-2 whenever compute capability is below (8, 0), excluding S5000 (3, 1) despite its working FA2 MUSA backend.",
        strategy="Within dot_product_attention.utils only, map S5000 capability (3, 1) to (8, 0) so FA2 is eligible while FA3, FA4 and Hopper/Blackwell paths remain off. Other TE modules keep the true capability.",
        upstream="MUSA TE 2.20.2+14b44a12 transformer_engine/pytorch/attention/dot_product_attention/utils.py:get_attention_backend (lines 546, 640, 1035).",
        remove_when="Vendor TE's get_attention_backend admits MUSA (3, 1) for FA2 without requiring sm80.",
    ),
    AttrPatch(
        id="transformer_engine.softmax.kernel-availability.musa",
        target="transformer_engine.pytorch.attention.dot_product_attention.softmax:FusedScaleMaskSoftmax.is_kernel_available",
        replace=_softmax_kernel_unavailable_on_musa,
        # Audited on MUSA TE 2.20.2+14b44a12: tex.scaled_masked_softmax_forward
        # aborts with "NVRTC compilation is unavailable in this MUSA build".
        # <2.21 is a conservative unaudited-release boundary.
        version_gates=("transformer_engine >=2.20,<2.21",),
        rationale="TE 2.20.2's FusedScaleMaskSoftmax claims its fused kernel is available for BF16/FP16 inputs, but the MUSA build lacks NVRTC and crashes inside scaled_masked_softmax_forward.",
        strategy="Report the fused softmax kernel unavailable for MUSA inputs (including causal/unmasked calls with mask=None) so TE uses its native forward_torch_softmax path.",
        upstream="MUSA TE 2.20.2+14b44a12 transformer_engine/pytorch/attention/dot_product_attention/softmax.py:FusedScaleMaskSoftmax.is_kernel_available.",
        remove_when="MUSA TE provides precompiled or runtime-compiled scaled masked softmax kernels and UnfusedDotProductAttention passes on BF16/FP16.",
    ),
    HookPatch(
        id="transformer_engine.layernorm.functional.musa",
        # load_framework_extension("torch") populates sys.modules["transformer_engine_torch"]
        # directly before transformer_engine.pytorch imports .module, so this
        # boundary intercepts before cpp_extensions or ops.basic.layer_norm copy
        # layernorm_fwd/layernorm_bwd (same pattern as rmsnorm.zero-centered-gamma).
        trigger="transformer_engine.pytorch.module",
        run=_install_layernorm_musa,
        undo=_uninstall_layernorm_musa,
        # Audited on MUSA TE 2.20.2+14b44a12: RMSNorm works natively, whereas
        # all LayerNorm entry points (te.LayerNorm, LayerNormLinear, LayerNormMLP,
        # ops.LayerNorm) invoke tex.layernorm_fwd/bwd and crash on missing NVRTC.
        # <2.21 is a conservative unaudited-release boundary.
        version_gates=("transformer_engine >=2.20,<2.21",),
        rationale="MUSA TE 2.20.2 does not compile LayerNorm kernels (NVRTC unavailable), crashing te.LayerNorm, LayerNormLinear(LayerNorm), LayerNormMLP(LayerNorm) and ops.LayerNorm.",
        strategy="Atomically wrap layernorm_fwd and layernorm_bwd in transformer_engine_torch (and any already-loaded TE submodule holding them) with FP32-accumulated non-quantized MUSA implementations matching TE's exact signatures and contracts (ND inputs, empty rows, bias=None, ln_out, zero_centered_gamma). Quantized and non-MUSA calls delegate unchanged; native RMSNorm is untouched.",
        upstream="MUSA TE 2.20.2+14b44a12 csrc/extensions/normalization.cpp:layernorm_fwd/bwd, module/_common.py, module/layernorm_linear.py, module/layernorm_mlp.py, ops/basic/layer_norm.py.",
        remove_when="MUSA TE ships working native LayerNorm forward/backward kernels and te.LayerNorm / LayerNormLinear / LayerNormMLP pass without this patch.",
    ),
)
