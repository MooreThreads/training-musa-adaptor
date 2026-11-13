"""MUSA graph capture of fresh caching-allocator segments.

During capture torch_musa's caching allocator obtains new segments through
``musaMallocMaybeCapturing``, but the relaxed-mode guard that PyTorch wraps
around that ``cudaMalloc`` is commented out (``TODO(MUSA): unsupported API``;
neither ``libmusart`` 4.3.8 nor the driver exports a thread capture-mode
exchange).  Under the default ``global`` mode -- and under ``thread_local`` --
the first capture-time ``musaMalloc`` invalidates the capture and the next
launch reports ``operation failed due to a previous error during capture``;
the failed capture then leaves the pool recording (``beginAllocateToPool:
already recording``) and a later ``empty_cache`` trips
``captures_underway.empty()``.  Measured identically on torch_musa 2.7.1 and
2.9.0 with MUSA 4.3.8: in-place work captures in every mode, while
``x.float()``, ``x + 1`` and a fresh 256 MiB segment capture only in
``relaxed``.

The capture mode chosen at ``capture_begin`` is therefore the only lever, so
global/thread_local captures begin in relaxed mode -- the mode PyTorch itself
switches to for that allocation.  The trade-off is that other potentially
unsafe API calls made while capturing are no longer rejected by the runtime;
operations that are illegal on a capturing stream still fail.

Gate ``torch_musa >=2.7.1,<2.10.0``: release/2.7.1 (b7862e1c, tag 2.7.1.post1
15bf95a4) and release/2.9.0 (08d66e77, tag 2.9.0.post1-rc4 b0660141) share the
audited ``capture_begin`` signature and the commented-out guard; 2.7.1 is the
earliest line in the reference checkout and there is no 2.8 line.
release/2.9.1 (01a53e62, tag 2.9.1.post1 4c646b65) enables the guard natively
when built against MUSA >= 5.1, so the relaxed redirection is redundant on that
build (source-level finding, not runtime-audited); 2.9.1 built against an older
SDK keeps the commented-out guard and stays covered. The window follows the
vendor-maintained musa policy; ``<2.10.0`` is a maintenance-decision boundary
(2.10 sources not obtained), not a proven incompatibility, and the
``capture_begin`` signature probe below is the per-build applicability check.
"""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch
from ..._engine.compat import module_source_contains

__all__ = ["PATCHES"]

_GRAPHS = "torch_musa.musa_graph.graphs"
_SIGNATURE = 'def capture_begin(self, pool=None, capture_error_mode="global"):'
_RELAXED_FROM = ("global", "thread_local")


def replace_capture_begin(original: Any) -> Any:
    """Begin global/thread_local captures in relaxed mode; keep every other argument."""
    if module_source_contains(_GRAPHS, _SIGNATURE) is not True:
        return None

    @functools.wraps(original)
    def capture_begin(self, pool=None, capture_error_mode="global"):
        if capture_error_mode in _RELAXED_FROM:
            capture_error_mode = "relaxed"
        # Unknown modes still reach the native validation unchanged.
        return original(self, pool=pool, capture_error_mode=capture_error_mode)

    return capture_begin


PATCHES = (
    AttrPatch(
        id="torch.musa-graph.relaxed-capture-allocation",
        target=f"{_GRAPHS}:MUSAGraph.capture_begin",
        replace=replace_capture_begin,
        version_gates=("torch_musa >=2.7.1,<2.10.0",),
        rationale="torch_musa's caching allocator calls musaMalloc during capture without the relaxed-mode guard PyTorch uses (commented out as an unsupported API), so any global/thread_local capture that needs a fresh segment is invalidated.",
        strategy="Wrap MUSAGraph.capture_begin, which torch.musa.graph/torch.cuda.graph and make_graphed_callables all reach, and start global/thread_local captures in relaxed mode. Pool, relaxed and unknown modes pass through unchanged; the allocator, graph pools and replay are untouched. Declines unless the audited Python signature is present.",
        upstream="torch_musa release/2.7.1 b7862e1c, release/2.9.0 08d66e77 and release/2.9.1 01a53e62: MUSACachingAllocator.cpp musaMallocMaybeCapturing and musa_graph/graphs.py MUSAGraph.capture_begin; PyTorch CUDACachingAllocator cudaMallocMaybeCapturing. See MUSA_GRAPH_CAPTURE_2026-10-20.md.",
        remove_when="Remove once the delivered torch_musa enables the relaxed guard in musaMallocMaybeCapturing (2.9.1 built against MUSA >= 5.1); verify with this patch disabled that x.float(), x + 1 and a fresh segment capture and replay in global and thread_local modes.",
    ),
)
