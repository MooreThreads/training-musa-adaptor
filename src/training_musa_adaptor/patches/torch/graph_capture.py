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


def _device_capture_stream(original):
    import inspect

    params = tuple(inspect.signature(original).parameters)
    if params[:4] != ("self", "musa_graph", "pool", "stream"):
        return None
    from threading import Lock

    streams = {}
    lock = Lock()

    @functools.wraps(original)
    def init(self, musa_graph, pool=None, stream=None, capture_error_mode="global"):
        import torch

        musa = torch.musa
        if stream is None:
            with lock:
                default = type(self).default_capture_stream
                current = musa.current_device()
                if (
                    isinstance(default, musa.Stream)
                    and default.device.index != current
                    and musa.get_device_capability(current) == (3, 1)
                ):
                    if current not in streams:
                        streams[current] = musa.Stream(device=current)
                    stream = streams[current]
                return original(self, musa_graph, pool, stream, capture_error_mode)
        return original(self, musa_graph, pool, stream, capture_error_mode)

    return init


def _same_device_capture(torch, outputs):
    if not outputs or not torch.autograd.is_multithreading_enabled():
        return False
    first = outputs[0]
    return (
        type(first) in (torch.Tensor, torch.nn.Parameter)
        and first.device.type == "musa"
        and first.device.index == torch.musa.current_device()
        and torch.musa.is_current_stream_capturing()
        and torch.musa.get_device_capability(first.device) == (3, 1)
        and all(
            type(t) in (torch.Tensor, torch.nn.Parameter) and t.device == first.device
            for t in outputs[1:]
        )
    )


def _capturing_backward(original):
    import inspect

    params = tuple(inspect.signature(original).parameters)
    if not params or params[0] != "t_outputs":
        return None

    @functools.wraps(original)
    def run_backward(t_outputs, *args, **kwargs):
        import torch

        if _same_device_capture(torch, t_outputs):
            # The relaxed capture mode belongs to the calling host thread.
            with torch.autograd.set_multithreading_enabled(False):
                return original(t_outputs, *args, **kwargs)
        return original(t_outputs, *args, **kwargs)

    return run_backward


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
    AttrPatch(
        id="torch.musa-graph.backward-capture-thread",
        target="torch.autograd.graph:_engine_run_backward",
        # Audited on torch_musa 2.9.0.post1 and 2.13.0.post1+ea6d1ac: PyTorch
        # _engine_run_backward signature and autograd worker thread behavior
        # are unchanged; <2.14 is a conservative unaudited-release boundary.
        version_gates=("torch_musa >=2.9,<2.14",),
        replace=_capturing_backward,
        rebind_prefixes=("torch.autograd",),
        rationale="A fresh allocator segment in an autograd worker can invalidate a relaxed S5000 graph capture. The upstream GDN backward first hits this in a FP32 multiply.",
        strategy="While the calling stream is capturing, run an all-MUSA backward on its host thread with PyTorch's scoped autograd setting. Restore the setting on return and exception.",
        upstream="PyTorch 2.9.0 autograd.graph._engine_run_backward, torch_musa allocator and Megatron Core 0.20.1 test_torch_chunk_gated_delta_rule_cuda_graph.",
        remove_when="Fresh backward allocations and changed-input GDN replays succeed on the native autograd worker during capture.",
    ),
    AttrPatch(
        id="torch.musa-graph.device-capture-stream",
        target=f"{_GRAPHS}:graph.__init__",
        # Audited on torch_musa 2.9.0.post1 and 2.13.0.post1+ea6d1ac:
        # graph.default_capture_stream is still cached as a single class
        # attribute on device 0 when capturing on device 1.
        version_gates=("torch_musa >=2.9,<2.14",),
        replace=_device_capture_stream,
        rationale="This torch_musa context caches one implicit capture stream across devices. A graph captured after moving to a second S5000 silently replays stale results.",
        strategy="Reuse the vendor default on its device. On another S5000, pass a persistent native capture stream belonging to the current device. Explicit streams and pool handles retain their original semantics.",
        upstream="torch_musa 2.9.0.post1 musa_graph/graphs.py graph.__init__ and Transformer Engine make_graphed_callables.",
        remove_when="The vendor selects an implicit stream per device and alternating two-device forward and backward graph replays agree with eager execution.",
    ),
)
