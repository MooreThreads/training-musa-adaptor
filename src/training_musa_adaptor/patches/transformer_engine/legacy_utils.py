"""Early import repair for the legacy MUSA TE utility module."""

from __future__ import annotations

import logging
from typing import Any

from ..._engine import HookPatch
from ..._engine import compat as _compat
from ...backends import transformer_engine as te_backend

logger = logging.getLogger("training_musa_adaptor")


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
        or not te_backend.has_legacy_musa_layout()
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


PATCHES = (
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
)
