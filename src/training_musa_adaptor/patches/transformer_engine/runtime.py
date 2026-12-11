"""TE runtime compatibility for math.lcm, device queries and autocast."""

from __future__ import annotations

import functools
from threading import RLock
from typing import Any

from ..._engine import AttrPatch, HookPatch
from ..._engine import compat as _compat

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


PATCHES = (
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
