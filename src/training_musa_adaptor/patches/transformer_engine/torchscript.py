"""TorchScript aliases for tensor factories wrapped by TE."""

from __future__ import annotations

import functools
import logging
from contextlib import contextmanager
from threading import RLock
from typing import Any

from ..._engine import HookPatch
from ..._engine import compat as _compat

logger = logging.getLogger("training_musa_adaptor")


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


PATCHES = (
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
)
