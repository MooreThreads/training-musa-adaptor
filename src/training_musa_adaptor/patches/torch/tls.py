"""Repair TLS ownership before graph trees stash objects in the audited build."""

from __future__ import annotations

import functools
import hashlib
import sys
from pathlib import Path
from threading import RLock
from types import BuiltinFunctionType

from ..._engine import HookPatch

_BUILD = "0fabc3ba44823f257e70ce397d989c8de5e362c1"
_MUSA_TREES = "torch_musa._inductor.musagraph_trees"
_TREE_MODULES = ("torch._inductor.cudagraph_trees", _MUSA_TREES)
_KEYS = ("tree_manager_containers", "tree_manager_locks")
_owned: list[tuple[object, str, object, object]] = []
_lock = RLock()
_installing = False


def _load_stash():
    from torch.utils.cpp_extension import load

    source = Path(__file__).resolve().parents[2] / "_native" / "tls_owned.cpp"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:12]
    # Host-only, one small TU. Torch's cache and file baton handle competing
    # processes; source identity prevents stale libraries after a code update.
    extension = load(
        name=f"_tma_tls_owned_{digest}",
        sources=[str(source)],
        with_cuda=False,
        verbose=False,
    )
    return extension._stash_obj_in_tls


def _key(key):
    # Only the two audited MUSA graph-tree call sites use private keys.
    # Frame 2 is the caller of our TLS API wrapper, not this helper.
    if (
        type(key) is str
        and key in _KEYS
        and sys._getframe(2).f_globals.get("__name__") == _MUSA_TREES
    ):
        return "training_musa_adaptor.musa." + key
    return key


def uninstall_tls():
    with _lock:
        while _owned:
            owner, name, original, replacement = _owned[-1]
            if getattr(owner, name) is replacement:
                setattr(owner, name, original)
            _owned.pop()


def install_tls() -> bool:
    import torch

    global _installing
    with _lock:
        if _owned:
            return False
        if torch.version.git_version != _BUILD or torch.version.cuda is not None:
            return False
        original = torch._C._stash_obj_in_tls
        if (
            type(original) is not BuiltinFunctionType
            or original.__module__ != "torch._C"
        ):
            return False
        if any(
            getattr(sys.modules.get(name), "local", None) is not None
            for name in _TREE_MODULES
        ):
            raise RuntimeError(
                "MUSA TLS ownership repair must load before graph trees. "
                "Restart with adaptor autoload enabled before importing Inductor."
            )
        if _installing:
            raise RuntimeError(
                "Recursive graph import while building TLS ownership repair"
            )
        _installing = True
        try:
            native_stash = _load_stash()
            original_get = torch._C._get_obj_in_tls
            original_contains = torch._C._is_key_in_tls

            @functools.wraps(original)
            def stash(key, arg, /):
                return native_stash(_key(key), arg)

            @functools.wraps(original_get)
            def get(key, /):
                return original_get(_key(key))

            @functools.wraps(original_contains)
            def contains(key, /):
                return original_contains(_key(key))

            for name, before, after in (
                ("_stash_obj_in_tls", original, stash),
                ("_get_obj_in_tls", original_get, get),
                ("_is_key_in_tls", original_contains, contains),
            ):
                setattr(torch._C, name, after)
                _owned.append((torch._C, name, before, after))
        except BaseException:
            uninstall_tls()
            raise
        finally:
            _installing = False
        return True


PATCHES = tuple(
    HookPatch(
        id=f"torch.tls.owned-reference.{backend}-trees",
        trigger=module,
        run=install_tls,
        undo=uninstall_tls,
        version_gates=("torch_musa >=2.9.0,<2.10.0",),
        rationale="The audited Torch TLS pybind hands a borrowed reference to owning SafePyObject; CUDA/MUSA tree modules overwrite identical keys and can free still-referenced dictionaries.",
        strategy="Before either graph module executes, use a host-only native binding that acquires the reference before transfer. Namespace the two MUSA keys at their actual caller boundary for stash/get/contains, preserving worker TLS propagation. Reject late installation; retain third-party replacements on undo. Native extension loading is cached and not undone.",
        upstream="Torch 0fabc3ba Module.cpp _stash_obj_in_tls and SafePyObject.h (also inspected in v2.9.0/v2.9.1); MUSA 08d66e7 musagraph_trees.py uses the same two TLS keys as cudagraph_trees.py. Exact build check prevents double repair of unknown/fixed vendor binaries.",
        remove_when="Remove after native stash/reference/GC and interleaved CUDA/MUSA tree worker propagation pass in a corrected vendor build, followed by original static-cache/fullgraph nodes. Do not generalize this native ABI repair; exact-build precision stays in the factory git-version probe.",
    )
    for backend, module in zip(("cuda", "musa"), _TREE_MODULES, strict=True)
)
