"""Keep MUSA Triton autotuning off unrelated communication streams."""

from __future__ import annotations

import functools
import inspect
from typing import Any

from ..._engine import AttrPatch
from ..._engine.compat import distribution_version


def replace_do_bench(original: Any) -> Any:
    if getattr(original, "__module__", None) != "triton.testing":
        return None
    if any(
        distribution_version(name) is None for name in ("triton-musa", "torch-musa")
    ):
        return None

    @functools.wraps(original)
    def do_bench(
        fn,
        warmup=25,
        rep=100,
        grad_to_none=None,
        quantiles=None,
        return_mode="mean",
        device_type=None,
    ):
        assert return_mode in ("min", "max", "mean", "median", "all")
        import torch
        from triton import runtime

        driver = runtime.driver.active
        di = driver.get_device_interface()
        musa = getattr(torch, "musa", None)
        if musa is None or di is not musa:
            return original(
                fn, warmup, rep, grad_to_none, quantiles, return_mode, device_type
            )
        # Triton's benchmark callback launches on the caller's current stream.
        # A device-wide fence can wait on a pending pipeline/MoE receive whose
        # peer cannot send until this CPU finishes backward: a dependency cycle.
        stream = musa.current_stream()
        fn()
        stream.synchronize()
        cache = driver.get_empty_cache_for_benchmark()
        start = musa.Event(enable_timing=True)
        end = musa.Event(enable_timing=True)
        start.record(stream)
        for _ in range(5):
            cache.zero_()
            fn()
        end.record(stream)
        stream.synchronize()
        estimate_ms = start.elapsed_time(end) / 5
        n_warmup = max(1, int(warmup / estimate_ms))
        n_repeat = max(1, int(rep / estimate_ms))
        starts = [musa.Event(enable_timing=True) for _ in range(n_repeat)]
        ends = [musa.Event(enable_timing=True) for _ in range(n_repeat)]
        for _ in range(n_warmup):
            fn()
        for start, end in zip(starts, ends, strict=True):
            if grad_to_none is not None:
                for tensor in grad_to_none:
                    tensor.grad = None
            cache.zero_()
            start.record(stream)
            fn()
            end.record(stream)
        stream.synchronize()
        times = torch.tensor(
            [s.elapsed_time(e) for s, e in zip(starts, ends, strict=True)],
            dtype=torch.float,
        )
        if quantiles is not None:
            result = torch.quantile(
                times, torch.tensor(quantiles, dtype=torch.float)
            ).tolist()
            return result[0] if len(result) == 1 else result
        if return_mode == "all":
            return times.tolist()
        return getattr(torch, return_mode)(times).item()

    # The vendor 3.2 build retains device_type=None; released 3.2 removes it
    # and 3.1 also has fast_flush. Do not silently bind a different protocol.
    if inspect.signature(original, follow_wrapped=False) != inspect.signature(
        do_bench, follow_wrapped=False
    ):
        return None
    return do_bench


PATCHES = (
    AttrPatch(
        id="triton.musa.autotune-current-stream",
        target="triton.testing:do_bench",
        replace=replace_do_bench,
        version_gates=("triton_musa >=3.2,<3.3", "torch_musa >=2.9.0,<2.10.0"),
        rationale="122B PP=2/EP=4 backward reaches FLA convolution autotuning while MCCL work is outstanding; do_bench's device-wide synchronize waits for communication that needs the blocked CPU to advance.",
        strategy="For the native MUSA driver, preserve warmup, repetition, L2 flush, gradient resets and timing statistics, but fence and record timing events on the caller's current stream. Other drivers use the captured original. No kernel selection, compiler or communication changes.",
        upstream="Triton v3.1.0 cf34004b, v3.2.0 9641643d and v3.3.0 819e9c8c testing.py/autotuner.py compared with vendor 3.2.0 wheel e24cb4a7; the factory signature check selects the installed vendor build, hardware evidence is Torch/MUSA 2.9.0.post1. See GDN_122B_AUTOTUNE_DEADLOCK_2026-10-29.md.",
        remove_when="Remove after vendor Triton benchmarks avoid unrelated communication streams; verify the pending-MCCL regression and 122B TileLang-enabled full backward without the patch.",
    ),
)
