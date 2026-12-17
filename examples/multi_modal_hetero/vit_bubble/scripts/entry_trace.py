"""CV0 trace head: full-train-step MUSA/CPU profiler window (steps 11-12), all ranks, process-local.

This is a *diagnostic head* for the CV0 attribution experiment. It is installed as
ATTR_HEAD by the copied launchers; the last thing it does is re-execute the
ORIGINAL entry file (absolute path from TRACE_ORIG_ENTRY) with runpy, so the
whole historical entry chain (and its __file__-based lookups) is preserved.

What it does:
  * re-installs one outermost wrapper around the real per-iteration step
    function (plain: megatron.bridge.training.train.train_step; MIMO:
    train_step_megatron_mimo) right before the training loop binds it, so the
    profiler window covers data, schedule, finalize/grad reduction and the
    optimizer step;
  * creates ONE torch.profiler per rank that records CPU + PrivateUse1 (MUSA)
    only for the configured steps (default 11 and 12), each inside an explicit
    ``cv0/stepNN`` range; steps before/after are untouched;
  * adds record_function ranges (and a tiny sidecar JSONL of shapes/counts)
    around data fetch, ViT forward, LLM pipeline fwd/bwd, MIMO phases, window
    plan/chunk/transport, offload streams, grad finalize and optimizer;
  * exports the Chrome trace AFTER the training loop ends (never at step 12),
    with a per-rank unique filename, and records clock calibration.

Env:
  TRACE_ON=1            enable (0 = pass through)
  TRACE_ARM=plain|mimo
  TRACE_STEPS=11,12
  TRACE_DIR=<dir>       output dir (traces + meta_rank*.jsonl)
  TRACE_ORIG_ENTRY=<abs path to the original head file>
  TRACE_DRAIN=1         drain device before start / after stop (recorded)
"""

from __future__ import annotations

import atexit
import functools
import gc
import importlib
import json
import os
import runpy
import socket
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import torch
from vit_bubble.event_logging import emit as _emit

ACC = getattr(torch, "musa", None) or torch.cuda
ARM = os.environ.get("TRACE_ARM", os.environ.get("DCVLM_ARM", "plain"))
RANK = int(os.environ.get("RANK", "0"))
TAG = os.environ.get("TAG", "notag")
ON = os.environ.get("TRACE_ON", "1") == "1"
DRAIN = os.environ.get("TRACE_DRAIN", "1") == "1"
STEPS = tuple(
    int(x)
    for x in os.environ.get(
        "TRACE_STEPS", os.environ.get("DCVLM_TRACE_STEP", "11,12")
    ).split(",")
    if x.strip()
)
_default_trace_root = (
    os.environ.get("TRACE_DIR")
    or os.environ.get("DCVLM_TRACE_LOCAL")
    or (
        str(Path(os.environ["DCVLM_RUN"]) / "traces")
        if os.environ.get("DCVLM_RUN")
        else None
    )
    or (
        str(Path(os.environ["ALIGN_ROOT"]) / "traces")
        if os.environ.get("ALIGN_ROOT")
        else None
    )
    or "./traces"
)
OUTDIR = Path(_default_trace_root)
OUTDIR.mkdir(parents=True, exist_ok=True)

_T0 = {"wall": time.time(), "mono": time.monotonic(), "perf": time.perf_counter()}
_LOG_PATH = OUTDIR / f"cv0log_rank{RANK}.jsonl"


def _log(event, **kw):
    rec = {
        "event": event,
        "rank": RANK,
        "host": socket.gethostname(),
        "arm": ARM,
        "tag": TAG,
        "pid": os.getpid(),
        "t_wall": round(time.time(), 6),
        "t_mono": round(time.monotonic(), 6),
    }
    rec.update(kw)
    line = json.dumps(rec, default=str)
    try:
        with _LOG_PATH.open(
            "a"
        ) as fh:  # per-rank copy; stdout is shared by all 8 ranks
            fh.write(line + "\n")
    except Exception:
        pass
    _emit("[cv0trace]", line, flush=True)


def _probe_parallel_rank():
    """Best-effort pp/dp identity of this process (for stage labels in the analysis)."""
    out = {"local_rank": os.environ.get("LOCAL_RANK"), "rank": RANK}
    try:
        import torch.distributed as dist

        out["dist_rank"] = dist.get_rank() if dist.is_initialized() else None
        out["world_size"] = dist.get_world_size() if dist.is_initialized() else None
    except Exception as exc:
        out["dist_error"] = repr(exc)
    try:
        import megatron.core.parallel_state as ps

        out["ps_pp_rank"] = ps.get_pipeline_model_parallel_rank()
        out["ps_pp_size"] = ps.get_pipeline_model_parallel_world_size()
        out["ps_dp_rank"] = ps.get_data_parallel_rank()
        out["ps_tp_rank"] = ps.get_tensor_model_parallel_rank()
    except Exception as exc:
        out["ps_error"] = repr(exc)
    try:
        import gc as _gc

        from megatron.core.models.mimo.model.base import MimoModel

        for o in _gc.get_objects():
            if isinstance(o, MimoModel):
                grid = o.mimo_config.module_to_grid_map["language"]
                out["mimo_pp_rank"] = grid.get_pg("pp").rank()
                out["mimo_pp_size"] = grid.get_pg("pp").size()
                out["mimo_lang_dp_rank"] = grid.get_pg("dp").rank()
                out["mimo_lang_dp_size"] = grid.get_pg("dp").size()
                img = [k for k in o.mimo_config.module_to_grid_map if k != "language"]
                if img:
                    eg = o.mimo_config.module_to_grid_map[img[0]]
                    out["mimo_enc_dp_rank"] = eg.get_pg("dp").rank()
                    out["mimo_enc_dp_size"] = eg.get_pg("dp").size()
                break
    except Exception as exc:
        out["mimo_error"] = repr(exc)
    return out


# ─────────────────────────────────────────────────────────────── profiler control
class StepProfiler:
    """Retained StepProfiler state for the opt-in experiment."""

    def __init__(self):
        self.steps = STEPS
        self.n = 0  # 1-based step counter (== framework iteration number)
        self.fw_steps = []  # framework-reported train_state.step at each entry
        self.prof = None
        self.active = False
        self.range = None
        self.meta_rows = []
        self.state = "init"
        self.start_cost = None
        self.stop_cost = None
        self.drain_cost: dict[str, float | None] = {"start": None, "stop": None}
        self.enter_wall = {}
        self.exit_wall = {}
        self.exported = None
        self.hits = {}
        self.in_mimo_sched = False
        self.installs = []
        self.probe = {}

    # -- meta sidecar (tiny, written at export; not during capture) --------------
    def meta(self, kind, **fields):
        """Run the retained meta experiment operation."""
        if not self.active:
            return
        row = {"kind": kind, "step": self.n, "rank": RANK, "arm": ARM}
        row.update(fields)
        self.meta_rows.append(row)

    def hit(self, label):
        """Run the retained hit experiment operation."""
        if self.active:
            self.hits[label] = self.hits.get(label, 0) + 1

    # -- step boundaries --------------------------------------------------------
    def on_enter(self, args, kwargs):
        """Run the retained on enter experiment operation."""
        self.n += 1
        n = self.n
        fw = None
        try:
            for obj in list(args) + list(kwargs.values()):
                st = getattr(obj, "train_state", None)
                if st is not None and hasattr(st, "step"):
                    fw = int(st.step)
                    break
        except Exception:
            fw = None
        self.fw_steps.append(fw)
        self.enter_wall[n] = time.time()
        if n == self.steps[0]:
            self.probe = _probe_parallel_rank()
            _log("parallel_rank", step=n, **self.probe)
            if DRAIN:
                t = time.perf_counter()
                ACC.synchronize()
                self.drain_cost["start"] = round(time.perf_counter() - t, 3)
            self.prof = torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    (
                        torch.profiler.ProfilerActivity.PrivateUse1
                        if hasattr(torch, "musa")
                        else torch.profiler.ProfilerActivity.CUDA
                    ),
                ],
                record_shapes=False,
                with_stack=False,
                profile_memory=False,
            )
            t = time.perf_counter()
            ACC.synchronize()
            self.prof.start()
            self.start_cost = round(time.perf_counter() - t, 3)
            self.active = True
            self.state = "capturing"
            _log(
                "profiler_start",
                step=n,
                fw_step=fw,
                start_cost_s=self.start_cost,
                drain_s=self.drain_cost["start"],
                activities=["CPU", "PrivateUse1" if hasattr(torch, "musa") else "CUDA"],
            )
        if self.active and n in self.steps:
            self.range = torch.profiler.record_function(f"cv0/step{n}")
            self.range.__enter__()

    def on_exit(self):
        """Run the retained on exit experiment operation."""
        n = self.n
        self.exit_wall[n] = time.time()
        if self.active and n in self.steps and self.range is not None:
            self.range.__exit__(None, None, None)
            self.range = None
        if n == self.steps[-1] and self.prof is not None:
            if DRAIN:
                t = time.perf_counter()
                ACC.synchronize()
                self.drain_cost["stop"] = round(time.perf_counter() - t, 3)
            t = time.perf_counter()
            self.prof.stop()
            self.stop_cost = round(time.perf_counter() - t, 3)
            self.active = False
            self.state = "captured"
            _log(
                "profiler_stop",
                step=n,
                stop_cost_s=self.stop_cost,
                drain_s=self.drain_cost["stop"],
            )

    # -- calibration: host<->device offset bound at the capture boundary --------
    def calibrate(self):
        """Run the retained calibrate experiment operation."""
        cal: dict[str, Any] = {}
        try:
            ev = ACC.Event(enable_timing=True)
            ACC.synchronize()
            m0, p0, w0 = time.monotonic_ns(), time.perf_counter_ns(), time.time_ns()
            ev.record()
            ACC.synchronize()
            m1, p1, w1 = time.monotonic_ns(), time.perf_counter_ns(), time.time_ns()
            cal = {
                "mono0_ns": m0,
                "perf0_ns": p0,
                "wall0_ns": w0,
                "mono1_ns": m1,
                "perf1_ns": p1,
                "wall1_ns": w1,
                "device_roundtrip_ns": m1 - m0,
            }
        except Exception as exc:
            cal = {"error": repr(exc)}
        cal["t_mono_ns"] = time.monotonic_ns()
        cal["t_wall_ns"] = time.time_ns()
        cal["t_perf_ns"] = time.perf_counter_ns()
        cal["clock_note"] = (
            "host monotonic/realtime/perf counters sampled around a device "
            "synchronize+event; device stream timestamps live in the trace ts field. "
            "Upper bound on device/host offset uncertainty = device_roundtrip_ns/2."
        )
        return cal

    # -- export (after training; never inside step 12) --------------------------
    def export(self, reason="normal"):
        """Run the retained export experiment operation."""
        if self.exported or self.prof is None:
            return
        self.exported = reason
        path = OUTDIR / f"{TAG}_rank{RANK}.pt.trace.json"
        rec = {
            "event": "export_start",
            "rank": RANK,
            "reason": reason,
            "path": str(path),
            "t_wall": round(time.time(), 6),
        }
        _emit("[cv0trace]", json.dumps(rec), flush=True)
        t = time.perf_counter()
        ok, err = True, None
        try:
            self.prof.export_chrome_trace(str(path))
        except Exception as exc:
            ok, err = False, repr(exc)
            traceback.print_exc()
        dur = round(time.perf_counter() - t, 3)
        size = path.stat().st_size if path.exists() else None
        self.prof = None
        payload = {
            "event": "export_done",
            "rank": RANK,
            "arm": ARM,
            "tag": TAG,
            "host": socket.gethostname(),
            "reason": reason,
            "ok": ok,
            "error": err,
            "path": str(path),
            "bytes": size,
            "export_s": dur,
            "steps": list(self.steps),
            "n_steps_run": self.n,
            "fw_steps": self.fw_steps,
            "hits": self.hits,
            "installs": self.installs,
            "start_cost_s": self.start_cost,
            "stop_cost_s": self.stop_cost,
            "parallel_rank": self.probe,
            "drain_s": self.drain_cost,
            "enter_wall": self.enter_wall,
            "exit_wall": self.exit_wall,
            "calibration": self.calibrate(),
            "torch": torch.__version__,
            "host_env": {
                k: os.environ.get(k)
                for k in (
                    "TAG",
                    "RANK",
                    "LOCAL_RANK",
                    "WORLD_SIZE",
                    "TRACE_ARM",
                    "TRACE_STEPS",
                )
            },
        }
        (OUTDIR / f"meta_rank{RANK}.jsonl").write_text(
            "".join(
                json.dumps(r, default=str) + "\n" for r in ([payload] + self.meta_rows)
            )
        )
        _emit(
            "[cv0trace]",
            json.dumps(
                {
                    k: payload[k]
                    for k in (
                        "event",
                        "rank",
                        "ok",
                        "bytes",
                        "export_s",
                        "n_steps_run",
                        "hits",
                    )
                },
                default=str,
            ),
            flush=True,
        )


SP = StepProfiler()


# ─────────────────────────────────────────────────────────── step-function shim
_DEPTH = 0


def _make_step_wrapper(target, label):
    def wrapper(*args, **kwargs):
        """Run the retained wrapper experiment operation."""
        global _DEPTH
        outer = _DEPTH == 0
        if outer:
            SP.on_enter(args, kwargs)
        _DEPTH += 1
        try:
            return target(*args, **kwargs)
        finally:
            _DEPTH -= 1
            if outer:
                SP.on_exit()

    wrapped: Any = functools.wraps(target)(wrapper)
    wrapped.__cv0wrapper__ = label
    wrapped.__cv0target__ = target
    return wrapped


def _install_outer_step():
    if ARM == "mimo":
        modname, fname = (
            "megatron.bridge.training.train_megatron_mimo",
            "train_step_megatron_mimo",
        )
    else:
        modname, fname = "megatron.bridge.training.train", "train_step"
    try:
        mod = importlib.import_module(modname)
    except Exception as exc:
        _log("install_step_failed", module=modname, error=repr(exc))
        return
    cur = getattr(mod, fname)
    if getattr(cur, "__cv0outer__", False):
        _log("install_step_skip", module=modname, fn=fname, reason="already outermost")
        return
    new = _make_step_wrapper(cur, "outer")
    new.__cv0outer__ = True
    setattr(mod, fname, new)
    info = {
        "module": modname,
        "fn": fname,
        "wrapped_target": getattr(cur, "__qualname__", repr(cur)),
        "target_is_wrapper": bool(getattr(cur, "__cv0wrapper__", None)),
        "t_mono": round(time.monotonic(), 6),
    }
    SP.installs.append(info)
    _log("install_step", **info)


# ──────────────────────────────── generic, defensive annotation of existing calls
def _annotate(
    module_name, owner, attr, label, meta_fn=None, only_arm=None, kind="function"
):
    if only_arm and only_arm != ARM:
        return False
    try:
        mod = importlib.import_module(module_name)
    except Exception as exc:
        _log(
            "annotate_skip_import",
            target=f"{module_name}:{owner}.{attr}",
            error=repr(exc),
        )
        return False
    obj = mod if owner is None else getattr(mod, owner, None)
    if obj is None:
        _log("annotate_skip_object", target=f"{module_name}:{owner}")
        return False
    orig = getattr(obj, attr, None)
    if orig is None:
        _log("annotate_skip_attr", target=f"{module_name}:{owner}.{attr}")
        return False
    if getattr(orig, "__cv0wrapped__", False):
        return True

    def wrapper(*a, **k):
        """Run the retained wrapper experiment operation."""
        if not (SP.active):
            return orig(*a, **k)
        SP.hit(label)
        with torch.profiler.record_function(label):
            out = orig(*a, **k)
        if meta_fn is not None:
            try:
                m = meta_fn(a, k, out)
                if m:
                    SP.meta(label, **m)
            except Exception:
                pass
        return out

    wrapper_fn: Any = functools.wraps(orig)(wrapper)
    wrapper_fn.__cv0wrapped__ = True
    wrapper_fn.__cv0label__ = label
    wrapper_fn.__cv0orig__ = orig
    wrapper = wrapper_fn
    if kind == "staticmethod":
        setattr(obj, attr, staticmethod(wrapper))
    else:
        setattr(obj, attr, wrapper)
    _log("annotate", target=f"{module_name}:{owner}.{attr}", label=label)
    return True


def _count_rows(a, k):
    """Best-effort patch-row count from a vision-model input tensor / dict."""

    def rows_of(t):
        """Run the retained rows of experiment operation."""
        if isinstance(t, torch.Tensor):
            return int(t.shape[0])
        return None

    cand = []
    if a:
        cand.append(a[0])
        for x in a[1:]:
            cand.append(x)
    for v in k.values():
        cand.append(v)
    for c in cand:
        if isinstance(c, dict):
            hs = c.get("hidden_states")
            if isinstance(hs, torch.Tensor):
                grid = c.get("grid_thw")
                n = rows_of(hs)
                return {
                    "n_patches": n,
                    "n_grids": (
                        int(grid.shape[0]) if isinstance(grid, torch.Tensor) else None
                    ),
                }
        if isinstance(c, torch.Tensor) and c.dim() >= 2 and c.numel() > 0:
            return {"n_patches": int(c.shape[0])}
    return {}


def _vit_meta(a, k, out):
    m = _count_rows(a, k)
    if isinstance(out, (tuple, list)) and out and isinstance(out[0], torch.Tensor):
        m["out_rows"] = int(out[0].shape[0])
    elif isinstance(out, torch.Tensor):
        m["out_rows"] = int(out.shape[0])
    return m


def _chunk_meta(a, k, out):
    try:
        chunks = out
        sizes = []
        for c in chunks:
            d = next(iter(c.values()))
            grid = d.get("grid_thw")
            hs = d.get("hidden_states")
            sizes.append(
                {
                    "grids": (
                        int(grid.shape[0]) if isinstance(grid, torch.Tensor) else None
                    ),
                    "patches": (
                        int(hs.shape[0]) if isinstance(hs, torch.Tensor) else None
                    ),
                }
            )
        return {
            "n_chunks": len(sizes),
            "chunks": sizes,
            "total_patches": sum(s["patches"] or 0 for s in sizes),
        }
    except Exception:
        return {}


def _install_annotations():
    """All hooks are no-ops unless SP.active (steps 11-12)."""
    _annotate(
        "megatron.core.pipeline_parallel.schedules", None, "forward_step", "llm/fwd"
    )
    _annotate(
        "megatron.core.pipeline_parallel.schedules", None, "backward_step", "llm/bwd"
    )
    _annotate(
        "megatron.bridge.models.qwen_vl.modelling_qwen3_vl.vision_model",
        "Qwen3VLVisionModel",
        "forward",
        "vit/fwd",
        meta_fn=_vit_meta,
    )
    _annotate(
        "megatron.bridge.models.qwen_vl.qwen3_vl_step",
        None,
        "get_batch",
        "data/get_batch",
        only_arm="plain",
    )
    _annotate(
        "megatron.bridge.models.qwen_vl.qwen3_vl_step",
        None,
        "forward_step",
        "llm/fwd_step",
        only_arm="plain",
    )
    _annotate(
        "megatron.bridge.training.megatron_mimo_step",
        None,
        "get_batch",
        "data/get_batch",
        only_arm="mimo",
    )
    _annotate(
        "training_musa_adaptor.patches.multi_modal_hetero.bridge_mimo_train",
        None,
        "prepare_colocated_microbatch",
        "data/prepare",
        only_arm="mimo",
    )
    _annotate(
        "megatron.bridge.training.megatron_mimo_parallel_utils",
        None,
        "zero_grad_buffer_for_multimodule",
        "grad/zero",
        only_arm="mimo",
    )
    # MIMO three-phase schedule
    _annotate(
        "training_musa_adaptor.integrations.multi_modal_hetero.colocated_schedule",
        None,
        "colocated_forward_backward_with_pp",
        "mimo/sched",
        only_arm="mimo",
    )
    _annotate(
        "training_musa_adaptor.integrations.multi_modal_hetero.colocated_schedule",
        None,
        "_encode_microbatches",
        "mimo/enc_fwd",
        only_arm="mimo",
    )
    _annotate(
        "training_musa_adaptor.integrations.multi_modal_hetero.colocated_schedule",
        None,
        "_broadcast_encoder_grad",
        "mimo/grad_bcast",
        only_arm="mimo",
    )
    if ARM == "mimo":
        _annotate(
            "megatron.core.pipeline_parallel.schedules",
            None,
            "forward_backward_pipelining_without_interleaving",
            "mimo/llm",
        )
    else:
        _annotate(
            "megatron.core.pipeline_parallel.schedules",
            None,
            "forward_backward_pipelining_without_interleaving",
            "llm/pipeline",
        )
        _annotate(
            "megatron.core.pipeline_parallel.schedules",
            None,
            "forward_backward_no_pipelining",
            "llm/pipeline",
        )
    # finalize / optimizer
    _annotate(
        "training_musa_adaptor.integrations.multi_modal_hetero._finalize",
        None,
        "finalize_mimo_grads",
        "grad/finalize",
    )
    _annotate(
        "megatron.bridge.training.megatron_mimo_parallel_utils",
        None,
        "finalize_model_grads_multimodule",
        "grad/finalize",
        only_arm="mimo",
    )
    _annotate(
        "megatron.core.distributed.finalize_model_grads",
        None,
        "finalize_model_grads",
        "grad/finalize",
    )
    _annotate(
        "megatron.core.optimizer.optimizer",
        "MegatronOptimizer",
        "step",
        "optimizer/step",
    )
    _annotate(
        "megatron.core.models.mimo.optimizer", "MimoOptimizer", "step", "optimizer/step"
    )
    # bridge / window transport (MIMO only; imports may not exist on the plain arm)
    if ARM == "mimo":
        _annotate(
            "megatron.core.models.mimo.model.base",
            "MimoModel",
            "_apply_colocated_comms",
            "bridge/communicate",
        )
        _annotate(
            "megatron.core.models.mimo.comm.colocated_communicator",
            "ColocatedBridgeCommunicator",
            "communicate",
            "bridge/communicate",
        )
        _annotate("mimo_winsched", None, "window_encode", "window/plan")
        _annotate(
            "mimo_winsched", None, "_chunk_inputs", "window/chunk", meta_fn=_chunk_meta
        )
        _annotate("mimo_winsched", None, "_eligibility", "bridge/eligibility")
        _annotate(
            "mimo_winsched",
            "_WindowGather",
            "forward",
            "bridge/window_gather",
            kind="staticmethod",
        )
        _annotate(
            "mimo_winsched",
            "_WindowGather",
            "backward",
            "bridge/window_scatter",
            kind="staticmethod",
        )
        # ViT offload: side streams + reload waits
        try:
            importlib.import_module("mimo_vitoff")
            for meth, label in (
                ("commit_mb", "offload/commit"),
                ("_ensure_loaded", "offload/ensure_loaded"),
                ("_reload_mb", "offload/reload"),
                ("prefetch_first", "offload/prefetch"),
                ("start_param_shadow", "offload/param_d2h"),
                ("shrink_buffers", "offload/shrink"),
                ("restore_buffers", "offload/restore"),
                ("finish_restore", "offload/finish_restore"),
            ):
                _annotate("mimo_vitoff", "VitOffload", meth, label)
            _log("annotate_offload", ok=True)
        except Exception as exc:
            _log("annotate_offload_failed", error=repr(exc))
        # v2 BubbleVitOffload + AsyncB20ImagePrefetcher annotations
        try:
            importlib.import_module(
                "training_musa_adaptor.integrations.multi_modal_hetero.encoder_offload"
            )
            for meth, label in (
                ("_commit_key", "offload/commit"),
                ("_ensure_loaded", "offload/ensure_loaded"),
                ("prefetch_key", "offload/reload"),
                ("prefetch_first", "offload/prefetch"),
                ("start_step_param_grad_offload", "offload/param_d2h"),
                ("offload_params_after_last_forward", "offload/shrink"),
                ("start_restore_for_backward", "offload/restore"),
                ("ensure_ready_for_backward", "offload/finish_restore"),
            ):
                _annotate(
                    "training_musa_adaptor.integrations.multi_modal_hetero.encoder_offload",
                    "BubbleEncoderOffload",
                    meth,
                    label,
                )
            _log("annotate_offload_v2", ok=True)
        except Exception as exc:
            _log("annotate_offload_v2_failed", error=repr(exc))
        try:
            importlib.import_module("vit_bubble.schedule.data_pipeline")
            _annotate(
                "vit_bubble.schedule.data_pipeline",
                "AsyncB20ImagePrefetcher",
                "resolve",
                "data/async_resolve",
            )
            _log("annotate_async_decode", ok=True)
        except Exception as exc:
            _log("annotate_async_decode_failed", error=repr(exc))
    _annotate(
        "megatron.core.pipeline_parallel.p2p_communication",
        "P2PCommunicator",
        "_communicate",
        "p2p/communicate",
    )


# torch.autograd.backward is only called by the MIMO three-phase schedule for the
# encoder backward (Phase 3); gate it on an active window + the colocated schedule.
_orig_autograd_backward = torch.autograd.backward


def _autograd_backward(*a, **k):
    if SP.active and ARM == "mimo" and SP.in_mimo_sched:
        SP.hit("mimo/enc_bwd")
        with torch.profiler.record_function("mimo/enc_bwd"):
            return _orig_autograd_backward(*a, **k)
    return _orig_autograd_backward(*a, **k)


def _install_loop_shims():
    """Re-install our step wrapper outermost right before each loop binds the step fn."""
    targets = [
        ("megatron.bridge.training.pretrain", "train"),
        ("megatron.bridge.training.train", "train"),
        ("megatron.bridge.training.pretrain_megatron_mimo", "train_megatron_mimo"),
        ("megatron.bridge.training.train_megatron_mimo", "train_megatron_mimo"),
    ]
    seen = set()
    for modname, attr in targets:
        try:
            mod = importlib.import_module(modname)
        except Exception as exc:
            _log("loop_shim_skip", module=modname, error=repr(exc))
            continue
        orig = getattr(mod, attr, None)
        if orig is None or getattr(orig, "__cv0loopshim__", False) or id(orig) in seen:
            continue
        seen.add(id(orig))

        def shim(*a, _orig=orig, _name=f"{modname}:{attr}", **k):
            """Run the retained shim experiment operation."""
            _install_outer_step()
            return _orig(*a, **k)

        shim_fn: Any = functools.wraps(orig)(shim)
        shim_fn.__cv0loopshim__ = True
        shim = shim_fn
        setattr(mod, attr, shim)
        _log("loop_shim", target=f"{modname}:{attr}")


def _install_mimo_sched_flag():
    """Track whether we are inside the colocated three-phase schedule (gates the
    torch.autograd.backward wrapper that annotates the encoder backward)."""
    if ARM != "mimo":
        return
    try:
        cs = importlib.import_module(
            "training_musa_adaptor.integrations.multi_modal_hetero.colocated_schedule"
        )
        cur = cs.colocated_forward_backward_with_pp
        if getattr(cur, "__cv0flag__", False):
            return

        def flagged(*a, **k):
            """Run the retained flagged experiment operation."""
            SP.in_mimo_sched = True
            try:
                return cur(*a, **k)
            finally:
                SP.in_mimo_sched = False

        flagged_fn: Any = functools.wraps(cur)(flagged)
        flagged_fn.__cv0flag__ = True
        cs.colocated_forward_backward_with_pp = flagged_fn  # type: ignore[attr-defined]
        _log("mimo_sched_flag", ok=True)
    except Exception as exc:
        _log("mimo_sched_flag_failed", error=repr(exc))


def _install_vb_comm_annotations():
    """Diagnostic CPU labels/metadata only; return native Work objects unchanged."""
    try:
        import mimo_bubble as mb
    except ImportError:
        mb = None
    import torch.distributed as dist

    ranges: dict[tuple[int, str], Any] = {}

    def _wrap_mark(original_mark):
        def mark(timer, name):
            """Record a named timing boundary without replacing the native operation."""
            if SP.active and name.endswith("_end"):
                scope = ranges.pop((id(timer), name[:-4]), None)
                if scope is not None:
                    scope.__exit__(None, None, None)
            result = original_mark(timer, name)
            if SP.active and not name.endswith("_end"):
                key = (id(timer), name)
                if key in ranges:
                    ranges.pop(key).__exit__(None, None, None)
                scope = torch.profiler.record_function("vbtime/" + name)
                scope.__enter__()
                ranges[key] = scope
            return result

        return mark

    if mb is not None and hasattr(mb, "_Timer"):
        mb._Timer.mark = _wrap_mark(mb._Timer.mark)
    v2_eng_mod = None
    try:
        from training_musa_adaptor.integrations.multi_modal_hetero.bubble_schedule import (
            engine as _v2_eng,
        )
        from training_musa_adaptor.integrations.multi_modal_hetero.bubble_schedule import (
            transport as _v2_tr,
        )

        _v2_tr.StepTimer.mark = _wrap_mark(_v2_tr.StepTimer.mark)  # type: ignore[method-assign]
        v2_eng_mod = _v2_eng
    except Exception:
        pass

    orig_batch = dist.batch_isend_irecv
    seq = [0]

    def batch(ops):
        """Run the retained batch experiment operation."""
        if not SP.active:
            return orig_batch(ops)
        seq[0] += 1
        state = getattr(mb, "_ST", None) if mb is not None else None
        if state is None and v2_eng_mod is not None:
            eng = getattr(v2_eng_mod, "_ACTIVE_ENGINE", None)
            if eng is not None:
                state = eng.transport
        group = ops[0].group if ops else None
        role = (
            "up"
            if state is not None and group is state.g_up
            else "down" if state is not None and group is state.g_down else "pp"
        )
        active = [name for (_tid, name) in ranges]
        label = f"vbcomm/{role}/batch{seq[0]}"
        desc = []
        for op in ops:
            t = op.tensor
            desc.append(
                {
                    "peer": op.peer,
                    "op": getattr(op.op, "__name__", str(op.op)),
                    "shape": list(t.shape),
                    "dtype": str(t.dtype),
                    "bytes": t.numel() * t.element_size(),
                }
            )
        SP.meta("vbcomm", label=label, role=role, timers=active, ops=desc)
        with torch.profiler.record_function(label):
            return orig_batch(ops)

    dist.batch_isend_irecv = batch
    _log("annotate_vb_comm", ok=True, native_work_objects=True)


def main():
    """Execute the explicitly requested experiment or analysis command."""
    global SP
    if os.environ.get("CV0TRACE_ACTIVE") == "1":
        _log("double_execution_guard", action="skip")
        return
    os.environ["CV0TRACE_ACTIVE"] = "1"
    _log(
        "head_start",
        argv=sys.argv,
        steps=list(STEPS),
        outdir=str(OUTDIR),
        torch=torch.__version__,
        trace_head=__file__,
    )
    if ON:
        torch.autograd.backward = _autograd_backward
        _install_vb_comm_annotations()
        _install_annotations()
        _install_mimo_sched_flag()
        _install_loop_shims()
        _install_outer_step()

    atexit.register(lambda: SP.export("atexit"))
    rc, err = 0, None
    entry = os.environ["TRACE_ORIG_ENTRY"]
    try:
        runpy.run_path(entry, run_name="__main__")
    except BaseException as exc:  # noqa: BLE001 - re-raised after recording
        rc, err = 1, repr(exc)
        traceback.print_exc()
        raise
    finally:
        _log("head_exit", entry=entry, rc=rc, error=err, steps_run=SP.n, state=SP.state)
        SP.export("normal" if rc == 0 else "error")
        gc.collect()


if __name__ == "__main__":
    main()
