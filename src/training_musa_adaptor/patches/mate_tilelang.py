"""MATE 0.2.4's backward DSL boundary on the audited TileLang MUSA build."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from .._engine import AttrPatch, HookPatch
from .._engine.compat import distribution_version, module_source_contains

_COMMON = "mate.flash_attention.tilelang._flash_attention_bwd_common"
_GATES = (
    "mate ==0.2.4",
    "tilelang-musa ==0.1.12+musa.2",
    "torch >=2.9.0,<2.9.1",
    "torch_musa >=2.9.0,<2.9.1",
)


def _known_source() -> bool:
    return (
        all(
            distribution_version(name) is not None
            for name in ("mate", "tilelang-musa", "torch", "torch-musa")
        )
        and module_source_contains(_COMMON, "from tvm import tir", 'TARGET = "musa"')
        is True
    )


def prepare_tir_import() -> bool:
    if not _known_source():
        return False
    # TileLang owns the bundled TVM import path. Import it first, exactly as
    # MATE's common module does; internal dependency errors must propagate.
    import tilelang  # noqa: F401
    import tvm

    if hasattr(tvm, "tir"):
        return False
    tirx = getattr(tvm, "tirx", None)
    if tirx is None or not all(
        callable(getattr(tirx, name, None)) for name in ("Cast", "call_extern")
    ):
        return False
    # These are real compiler IR constructors, not replacement Python nodes.
    # Deliberately do not alias the complete tirx module or create tvm.tir in
    # sys.modules: the audited MATE consumers need only these two exports.
    tvm.tir = SimpleNamespace(Cast=tirx.Cast, call_extern=tirx.call_extern)
    return True


class _MateLanguage:
    def __init__(self, original: Any):
        self._original = original

    def __getattr__(self, name: str) -> Any:
        return getattr(self._original, name)

    def copy(self, src, dst, *, barrier=None, **kwargs):
        # Only the legacy user-managed barrier form needs T.tma_copy. Dropping
        # barrier would introduce synchronous waits inside the producer warp.
        # Native functions validate all other options and retain their errors.
        if barrier is not None:
            return self._original.tma_copy(src, dst, barrier=barrier, **kwargs)
        return self._original.copy(src, dst, **kwargs)


def replace_mate_language(original: Any) -> Any:
    if not _known_source() or (
        module_source_contains(
            "tilelang.language.copy_op",
            "def tma_copy(",
            "TMA copy with user-managed synchronization.",
        )
        is not True
    ):
        return None
    if not all(
        callable(getattr(original, name, None)) for name in ("copy", "tma_copy")
    ):
        return None
    return _MateLanguage(original)


PATCHES = (
    HookPatch(
        id="mate.tilelang.backward-tir-import",
        trigger=_COMMON,
        run=prepare_tir_import,
        version_gates=_GATES,
        rationale="MATE 0.2.4 backward imports tvm.tir, absent in TileLang MUSA 0.1.12+musa.2's bundled TVM tirx dialect.",
        strategy="Before MATE's common backward module executes, expose only real tirx.Cast and tirx.call_extern through a missing tvm.tir attribute. Preserve any existing tir. One-shot hook: imported MATE bindings and compiled kernels outlive Python patch uninstall, so disabling this compatibility requires a fresh process.",
        upstream="MATE v0.2.4/v0.2.6 backward common/post/split sources, TVM v0.18.0/v0.20.0 call_extern and v0.20.0 Cast, and installed tirx constructors audited. MATE 0.2.6 removes the old import. Only two-argument Cast and call_extern are used by the audited 0.2.4 consumer. See SWIFT_NEXTVIDEO_FIX_2026-10-20.md.",
        remove_when="Remove when the delivered MATE backward uses the installed compiler dialect natively; verify actual packed forward/backward compilation and independent numerical references with this hook disabled.",
    ),
) + tuple(
    AttrPatch(
        id=f"mate.tilelang.backward-copy-barrier.{plan}",
        target=f"mate.flash_attention.tilelang._flash_attention_bwd_{plan}:T",
        replace=replace_mate_language,
        version_gates=_GATES,
        rationale="MATE 0.2.4 uses T.copy(..., barrier=...) for asynchronous producer loads; the installed TileLang API moved explicit synchronization to T.tma_copy.",
        strategy="Proxy only MATE backward's language binding. Forward barrier-bearing copies to native tma_copy, all ordinary copies and other DSL attributes to the captured language module. Preserve barrier identity and options; do not replace global tilelang.language.copy or suppress compiler diagnostics.",
        upstream="MATE v0.2.4/v0.2.6 backward split caller comparison and installed TileLang copy_op.py audited. Upstream TileLang v0.1.7 copy differs, so neither old generic TileLang nor other vendor builds are included.",
        remove_when="Remove when MATE directly uses tma_copy for producer loads, after native multi-sequence causal/noncausal forward/backward validation on this stack.",
    )
    for plan in (
        "split",
        "split_dq",
        "split_dkdv",
        "unsplit",
        "unsplit_dq",
        "unsplit_dkdv",
    )
)
