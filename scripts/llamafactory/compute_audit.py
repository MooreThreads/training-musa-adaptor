#!/usr/bin/env python3
"""Audit-only evidence runner for LF 0.9.5 SFT, packing, QLoRA and FP8.

This script never changes production modules. It enters LF through the supported
``run_exp(args=..., callbacks=...)`` API, records rank-local callbacks and
preprocessing returns, and writes JSON receipts.  The caller may launch one
copy per rank with torchrun; aggregation is explicit and fail-closed.

Examples (inside a prepared LF/TMA container)::

  python scripts/llamafactory/compute_audit.py run \
      --wheel /run/adaptor.whl --config /run/sft_packing.yaml --evidence /run/audit/packing --label neat
  torchrun --standalone --nproc-per-node=8 \
      scripts/llamafactory/compute_audit.py run \
      --wheel /run/adaptor.whl --config /run/sft_packing.yaml --evidence /run/audit/packing --label neat
  python scripts/llamafactory/compute_audit.py aggregate \
      --evidence /run/audit/packing --output /run/audit/packing.json

``run`` is intentionally the only command that imports LF.  It expects a
prepared environment and a local model/data cache.  It does not install,
modify, or delete anything.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path
from types import FrameType
from typing import Any

AUDIT_SCHEMA = 2


def _json_default(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def _finite(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        return False
    return math.isfinite(float(value))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _rank_info() -> dict[str, int]:
    return {
        "rank": int(os.environ.get("RANK", "0")),
        "local_rank": int(os.environ.get("LOCAL_RANK", "0")),
        "world_size": int(os.environ.get("WORLD_SIZE", "1")),
    }


def _module_name(obj: Any) -> str:
    cls = type(obj)
    return f"{cls.__module__}.{cls.__qualname__}"


def _tensor_summary(value: Any, *, max_items: int = 64) -> dict[str, Any] | None:
    if value is None or not hasattr(value, "shape"):
        return None
    summary: dict[str, Any] = {
        "shape": list(value.shape),
        "dtype": str(getattr(value, "dtype", "")),
    }
    try:
        flat = value.detach().reshape(-1).to(device="cpu")[:max_items]
        summary["values"] = flat.tolist()
        summary["finite"] = bool(flat.isfinite().all().item())
    except Exception as exc:  # audit receipt must retain the failure
        summary["error"] = f"{type(exc).__name__}: {exc}"
    return summary


def summarize_preprocessed(result: Any, *, limit: int = 4) -> dict[str, Any]:
    """Summarize LF processor output, including real packing boundaries."""
    if not isinstance(result, dict):
        return {
            "kind": type(result).__name__,
            "error": "processor did not return a mapping",
        }
    output: dict[str, Any] = {"keys": sorted(str(key) for key in result), "samples": []}
    rows = (
        len(result.get("input_ids", []))
        if hasattr(result.get("input_ids"), "__len__")
        else 0
    )
    output["rows"] = rows
    for index in range(min(rows, limit)):
        row: dict[str, Any] = {}
        for key in (
            "input_ids",
            "labels",
            "attention_mask",
            "position_ids",
            "packing_params",
        ):
            values = result.get(key)
            if values is None or not hasattr(values, "__getitem__"):
                continue
            try:
                value = values[index]
            except (IndexError, TypeError):
                continue
            if key == "packing_params" and isinstance(value, dict):
                row[key] = {
                    "sequence_boundaries": value.get("sequence_boundaries"),
                    "right_padding_length": value.get("right_padding_length"),
                    "image_subseq_ids": value.get("image_subseq_ids"),
                    "video_subseq_ids": value.get("video_subseq_ids"),
                    "audio_subseq_ids": value.get("audio_subseq_ids"),
                }
            else:
                row[key] = (
                    _tensor_summary(value)
                    if hasattr(value, "shape")
                    else list(value)[:256]
                )
        row["segment_mode"] = (
            "neat" if row.get("packing_params") else "plain_or_unpacked"
        )
        mask = row.get("attention_mask")
        if isinstance(mask, list):
            row["attention_unique"] = sorted(set(mask))
        elif isinstance(mask, dict) and "values" in mask:
            row["attention_unique"] = sorted(set(mask["values"]))
        output["samples"].append(row)
    boundaries = []
    for row in output["samples"]:
        params = row.get("packing_params") or {}
        if params.get("sequence_boundaries"):
            edges = params["sequence_boundaries"]
            if params.get("right_padding_length", 0):
                edges = edges[:-1]
            if len(edges) >= 3:
                boundaries.append(edges)
    output["sequence_boundaries"] = boundaries
    output["packing_mode"] = "neat" if boundaries else "plain_or_unpacked"
    return output


def _packed_batch(inputs):
    """Witness actual causal blocks in an LF SDPA/eager training input, not padding."""
    import torch

    pos, mask = inputs.get("position_ids"), inputs.get("attention_mask")
    if not torch.is_tensor(pos) or pos.ndim != 2 or not torch.is_tensor(mask):
        return None
    rows, width = pos.shape
    if mask.shape != (rows, 1, width, width) or not mask.is_floating_point():
        return None
    for index, positions in enumerate(pos.detach().cpu()):
        m = mask[index, 0].detach()
        valid = m.diagonal().eq(0).cpu()
        n = int(valid.sum())
        if not valid[:n].all() or valid[n:].any():
            continue
        starts = positions[:n].eq(0).nonzero().flatten().tolist()
        if len(starts) < 2 or starts[0] != 0:
            continue
        edges = starts + [n]
        columns = torch.arange(width, device="cpu")
        for left, right in zip(starts, edges[1:], strict=True):
            if not torch.equal(positions[left:right], columns[: right - left]):
                raise ValueError("invalid packed position reset")
            # Bound host memory even when the configured sequence is long.
            for lo in range(left, right, 64):
                hi = min(lo + 64, right)
                tile = m[lo:hi].cpu()
                allowed = (columns >= left) & (columns <= columns[lo:hi, None])
                if (
                    not (tile[allowed] == 0).all()
                    or not (tile[~allowed] <= torch.finfo(m.dtype).min).all()
                ):
                    raise ValueError("packed attention mask does not isolate segments")
        return dict(
            boundaries=edges,
            right_padding_length=width - n,
            width=width,
            position_resets=True,
            mask_block_diagonal=True,
            device=str(m.device),
        )
    return None


def _wheel_digest(wheel: Path) -> str:
    from importlib import metadata
    from zipfile import ZipFile

    dist = metadata.distribution("training-musa-adaptor")
    package = "training_musa_adaptor"
    pth = package + ".pth"
    root = Path(dist.locate_file(""))

    def runtime(name):
        return name == pth or (
            name.startswith(package + "/")
            and not name.endswith(("/", ".pyc", ".pyo"))
            and "__pycache__" not in Path(name).parts
        )

    # This proves agreement with a regular installation, not completeness
    # against a release's independent source manifest.
    installed = {str(p) for p in dist.files or () if runtime(str(p))}
    actual = {
        p.relative_to(root).as_posix()
        for p in (root / package).rglob("*")
        if p.is_file() and runtime(p.relative_to(root).as_posix())
    }
    if (root / pth).is_file():
        actual.add(pth)
    with ZipFile(wheel) as z:
        names = [n for n in z.namelist() if runtime(n)]
        members = set(names)
        if (
            len(names) != len(members)
            or not {package + "/config.toml", pth}.issubset(members)
            or members != installed
            or members != actual
        ):
            raise ValueError("wheel and installed runtime file manifests differ")
        for name in members:
            if z.read(name) != (root / name).read_bytes():
                raise ValueError(
                    f"installed adaptor differs from supplied wheel: {name}"
                )
    return _sha256(wheel)


class ProcessorReturnProfile:
    """Capture only LF supervised processor return values; no model changes."""

    def __init__(self) -> None:
        self.returns: list[dict[str, Any]] = []
        self._frames: set[int] = set()
        self.raw_losses = []
        self.neat = False
        self.packed = None

    def __call__(self, frame: FrameType, event: str, arg: Any) -> Any:
        # HF filters nonfinite losses for display *after* training_step returns.
        if (
            frame.f_code.co_name == "training_step"
            and frame.f_globals.get("__name__") == "transformers.trainer"
        ):
            if event == "return":
                step = int(frame.f_locals["self"].state.global_step) + 1
                loss = (
                    float(arg.detach().item())
                    if getattr(arg, "numel", lambda: 0)() == 1
                    else None
                )
                self.raw_losses.append(
                    dict(
                        step=step,
                        microstep=len(self.raw_losses) + 1,
                        rank=_rank_info()["rank"],
                        device=str(getattr(arg, "device", None)),
                        loss=loss if _finite(loss) else None,
                    )
                )
            return self
        if (
            self.neat
            and self.packed is None
            and event == "call"
            and frame.f_code.co_name == "compute_loss"
        ):
            caller = frame.f_back
            if (
                caller
                and caller.f_code.co_name == "training_step"
                and caller.f_globals.get("__name__") == "transformers.trainer"
            ):
                self.packed = _packed_batch(frame.f_locals.get("inputs", {}))
                if self.packed:
                    self.packed["microstep"] = len(self.raw_losses) + 1
        filename = frame.f_code.co_filename.replace("\\", "/")
        if (
            event == "call"
            and "/llamafactory/data/processor/" in filename
            and frame.f_code.co_name == "preprocess_dataset"
        ):
            self._frames.add(id(frame))
        elif event == "return" and id(frame) in self._frames:
            self._frames.discard(id(frame))
            self.returns.append(
                {
                    "source": filename,
                    "function": frame.f_code.co_name,
                    "data": summarize_preprocessed(arg),
                }
            )
        return self

    @contextlib.contextmanager
    def installed(self):
        old = sys.getprofile()
        sys.setprofile(self)
        try:
            yield self
        finally:
            sys.setprofile(old)


def _candidate_module(module: Any) -> bool:
    name = _module_name(module).lower()
    return any(
        token in name
        for token in ("transformer_engine", "fp8", "linear4bit", "quantlinear", "bnb")
    )


def _audit_model_modules(
    model: Any, *, expect_fp8: bool, expect_quant: bool
) -> dict[str, Any]:
    """Inspect TE/quant modules and attach bounded forward hooks for this process."""
    modules: list[dict[str, Any]] = []
    hooks: list[Any] = []
    forward_calls: dict[str, int] = {}
    te_manager = None
    if expect_fp8:
        from transformer_engine.pytorch.fp8 import FP8GlobalStateManager

        te_manager = FP8GlobalStateManager
    active_te_calls: dict[str, int] = {}
    for name, module in model.named_modules():
        if name and _candidate_module(module):
            row: dict[str, Any] = {"name": name, "type": _module_name(module)}
            weight = getattr(module, "weight", None)
            quant_state = (
                getattr(weight, "quant_state", None) if weight is not None else None
            )
            if quant_state is None:
                quant_state = getattr(module, "quant_state", None)
            row["quant_state"] = quant_state is not None
            row["quant_state_type"] = (
                type(quant_state).__name__ if quant_state is not None else None
            )
            if quant_state is not None:
                if weight is None:
                    for handle in hooks:
                        handle.remove()
                    raise ValueError(f"missing quantized weight: {name}")
                scale = getattr(quant_state, "absmax", None)
                row.update(
                    quant_type=getattr(quant_state, "quant_type", None),
                    scale_device=str(getattr(scale, "device", None)),
                    frozen=not weight.requires_grad,
                    packed_device=str(weight.device),
                    storage_dtype=str(weight.dtype),
                )
            modules.append(row)

            def hook(
                _mod: Any, _inputs: Any, output: Any, module_name: str = name
            ) -> None:
                forward_calls[module_name] = forward_calls.get(module_name, 0) + 1
                if (
                    te_manager is not None
                    and type(_mod).__module__.startswith("transformer_engine.")
                    and te_manager.is_fp8_enabled()
                ):
                    active_te_calls[module_name] = (
                        active_te_calls.get(module_name, 0) + 1
                    )

            hooks.append(module.register_forward_hook(hook))
    quant_rows = [row for row in modules if row["quant_state"]]
    te_rows = [row for row in modules if "transformer_engine" in row["type"].lower()]
    report = {
        "fp8": {
            "active_forward_calls": active_te_calls,
            "te_module_count": len(te_rows),
        },
        "quantization": {
            "quant_module_count": len(quant_rows),
            "modules": quant_rows[:64],
        },
        "candidate_modules": modules[:128],
        "forward_calls": forward_calls,
        "expect_fp8": expect_fp8,
        "expect_quant": expect_quant,
    }
    report["quantization"]["pass"] = (
        not expect_quant
        or bool(quant_rows)
        and all(
            row["quant_type"] == "nf4"
            and row["scale_device"].startswith("musa")
            and row["frozen"]
            for row in quant_rows
        )
    )
    report["hooks"] = hooks
    return report


def _strip_hooks(report: dict[str, Any]) -> dict[str, Any]:
    report = dict(report)
    report.pop("hooks", None)
    return report


def _all_finite(tensor):
    """Check every element, limiting the temporary device mask to 1 Mi elements."""
    if tensor.numel() <= 1 << 20:
        return tensor.isfinite().all()
    left, right = tensor.chunk(2, dim=max(range(tensor.ndim), key=tensor.size))
    return _all_finite(left) & _all_finite(right)


def _parameter_snapshot(model: Any, *, trainable_only: bool = True) -> dict[str, Any]:
    import torch

    result: dict[str, Any] = {}
    for name, parameter in model.named_parameters():
        if trainable_only and not parameter.requires_grad:
            continue
        try:
            full = parameter.detach()
            data = full.flatten()[:4096].to(device="cpu").contiguous()
            result[name] = {
                "shape": list(full.shape),
                "sampled_elements": data.numel(),
                "dtype": str(data.dtype),
                # Hash exactly the sampled FP32 bytes, without requiring NumPy
                # or including the rest of a larger underlying storage.
                "sha256": hashlib.sha256(
                    bytes(data.float().view(torch.uint8).tolist())
                ).hexdigest(),
                "finite": bool(_all_finite(full).item()),
            }
        except Exception as exc:
            result[name] = {"error": f"{type(exc).__name__}: {exc}"}
    return result


def _is_digest(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _snapshot_changed(before: Any, after: Any) -> bool | None:
    """None means there is no valid comparison; never count an error as an update."""
    for sample in (before, after):
        if (
            not isinstance(sample, dict)
            or "error" in sample
            or sample.get("finite") is not True
            or not _is_digest(sample.get("sha256"))
            or not isinstance(sample.get("dtype"), str)
            or not sample["dtype"]
            or not isinstance(sample.get("shape"), list)
            or any(type(dim) is not int or dim <= 0 for dim in sample["shape"])
            or type(sample.get("sampled_elements")) is not int
            or sample["sampled_elements"] != min(4096, math.prod(sample["shape"]))
        ):
            return None
    if before["dtype"] != after["dtype"] or before["shape"] != after["shape"]:
        return None
    return before["sha256"] != after["sha256"]


class AuditCallback:
    """Legal LF TrainerCallback; all observations are rank-local and bounded."""

    def __init__(self, output: Path, config: dict[str, Any]) -> None:
        self.output = output
        self.config = config
        self.rank = _rank_info()
        self.events: list[dict[str, Any]] = []
        self.model: Any = None
        self.module_report: dict[str, Any] | None = None
        self.before: dict[str, Any] = {}
        self.after: dict[str, Any] = {}
        self.errors: list[str] = []
        self.expected_steps = config.get("max_steps")

    def on_train_begin(
        self, args: Any, state: Any, control: Any, **kwargs: Any
    ) -> None:
        self.expected_steps = int(state.max_steps)
        requested = self.config.get("max_steps")
        if (
            requested is not None
            and int(requested) > 0
            and self.expected_steps != int(requested)
        ):
            self.errors.append("resolved training steps do not match max_steps")
        self.model = kwargs.get("model")
        self.events.append({"event": "train_begin", "step": int(state.global_step)})
        if self.model is not None:
            self.before = _parameter_snapshot(self.model)
            self.module_report = _audit_model_modules(
                self.model,
                expect_fp8=bool(
                    self.config.get("fp8") or self.config.get("fp8_format")
                ),
                expect_quant=bool(
                    self.config.get("quantization_bit")
                    or self.config.get("quantization_method")
                ),
            )

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        self.events.append({"event": "step_end", "step": int(state.global_step)})

    def on_log(
        self,
        args: Any,
        state: Any,
        control: Any,
        logs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if logs:
            safe = dict(logs)
            for key, value in logs.items():
                if isinstance(value, float) and not math.isfinite(value):
                    self.errors.append(f"nonfinite {key} at step {state.global_step}")
                    safe[key] = None
            self.events.append(
                {"event": "log", "step": int(state.global_step), "logs": safe}
            )

    def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        self.events.append(
            {
                "event": "save",
                "step": int(state.global_step),
                "output_dir": str(args.output_dir),
            }
        )

    def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        if self.model is not None:
            self.after = _parameter_snapshot(self.model)
        self.events.append({"event": "train_end", "step": int(state.global_step)})
        if self.module_report:
            for hook in self.module_report.get("hooks", []):
                hook.remove()

    def receipt(
        self, *, config_path: Path, preprocess: ProcessorReturnProfile
    ) -> dict[str, Any]:
        updates = []
        errors = list(self.errors)
        for name in dict.fromkeys((*self.before, *self.after)):
            before, after = self.before.get(name, {}), self.after.get(name, {})
            changed = _snapshot_changed(before, after)
            if changed is None:
                errors.append(f"invalid parameter snapshots: {name}")
            updates.append(
                {
                    "name": name,
                    "changed": changed is True,
                    "before": before,
                    "after": after,
                }
            )
        logs = [event for event in self.events if event["event"] == "log"]
        return {
            "schema": AUDIT_SCHEMA,
            "rank": self.rank,
            "config": str(config_path.resolve()),
            "config_sha256": _sha256(config_path),
            "stage": self.config.get("stage"),
            "neat_packing": bool(self.config.get("neat_packing")),
            "packing": bool(self.config.get("packing")),
            "events": self.events,
            "expected_steps": self.expected_steps,
            "raw_losses": preprocess.raw_losses,
            "packed_batch": preprocess.packed,
            "finite_scope": "trainable_parameters_at_begin_and_end",
            "log_count": len(logs),
            "preprocessed": preprocess.returns[:16],
            "module_audit": _strip_hooks(self.module_report or {}),
            "parameter_updates": updates,
            "all_trainable_finite": bool(updates) and not errors,
            "errors": errors,
        }


def run_training(
    config_path: Path, evidence: Path, label: str, wheel: Path
) -> dict[str, Any]:
    """Run LF through run_exp with an audit-only callback and profile."""
    import yaml

    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(config, dict) or config.get("stage") not in {"sft", "pt"}:
        raise ValueError("compute_audit.run currently audits LF SFT/PT configs only")
    evidence.mkdir(parents=True, exist_ok=True)
    rank = _rank_info()["rank"]
    destination = evidence / f"{label}.rank{rank}.json"
    if destination.exists():
        raise FileExistsError(destination)
    from importlib.metadata import version

    from training_musa_adaptor.integrations.llamafactory.trl_api import (
        check_training_stack,
    )

    check_training_stack()
    digest = _wheel_digest(wheel)
    preprocess = ProcessorReturnProfile()
    preprocess.neat = bool(config.get("neat_packing"))
    # Match LF's CLI import order. Loading TrainerCallback first can cache a
    # negative HF device probe before the LF backend is activated.
    from llamafactory.train.tuner import run_exp
    from transformers import TrainerCallback

    class Audit(AuditCallback, TrainerCallback):
        pass

    callback = Audit(evidence, config)
    with preprocess.installed():
        run_exp(args=config, callbacks=[callback])
    receipt = callback.receipt(config_path=config_path, preprocess=preprocess)
    receipt["wheel_sha256"] = digest
    receipt["versions"] = {
        n: version(n)
        for n in (
            "training-musa-adaptor",
            "torch",
            "torch-musa",
            "torchada",
            "llamafactory",
            "transformers",
            "trl",
            "accelerate",
        )
    }
    encoded = json.dumps(
        receipt, indent=2, ensure_ascii=False, default=_json_default, allow_nan=False
    )
    with destination.open("x", encoding="utf-8") as stream:
        stream.write(encoded + "\n")
    return receipt


def _verify_steps(row, rank):
    events = row.get("events") or []
    end = row.get("expected_steps")
    if (
        type(end) is not int
        or not events
        or events[0].get("event") != "train_begin"
        or events[-1] != {"event": "train_end", "step": end}
    ):
        raise ValueError(f"missing training boundaries on rank {rank}")
    start = events[0].get("step")
    if type(start) is not int or not 0 <= start < end:
        raise ValueError("no completed training steps")
    steps = [e.get("step") for e in events if e.get("event") == "step_end"]
    if len(steps) != end - start or any(
        type(s) is not int or s != start + i for i, s in enumerate(steps, 1)
    ):
        raise ValueError(f"incomplete step history on rank {rank}")
    losses = row.get("raw_losses") or []
    for i, item in enumerate(losses, 1):
        if (
            type(item.get("rank")) is not int
            or item.get("rank") != rank
            or type(item.get("microstep")) is not int
            or item.get("microstep") != i
            or not _finite(item.get("loss"))
            or not str(item.get("device")).startswith("musa")
            or type(item.get("step")) is not int
        ):
            raise ValueError(f"invalid unfiltered loss on rank {rank} microstep {i}")
    sequence = [item["step"] for item in losses]
    if sorted(set(sequence)) != steps or sorted(sequence) != sequence:
        raise ValueError(f"missing unfiltered loss on rank {rank}")
    logs = [e["logs"] for e in events if e.get("event") == "log"]
    for entry in logs:
        if any(
            not _finite(entry[k])
            for k in ("loss", "train_loss", "grad_norm")
            if k in entry
        ):
            raise ValueError(f"nonfinite training log on rank {rank}")
    if rank == 0 and not any("train_loss" in entry for entry in logs):
        raise ValueError("missing final training loss")
    return tuple(sequence)


def _verify_packing(witness, count):
    edges = witness.get("boundaries")
    pad = witness.get("right_padding_length")
    if (
        not isinstance(edges, list)
        or len(edges) < 3
        or edges[0] != 0
        or not all(type(x) is int for x in edges)
        or not all(x < y for x, y in zip(edges[:-1], edges[1:], strict=True))
        or type(pad) is not int
        or pad < 0
        or edges[-1] + pad != witness.get("width")
        or witness.get("position_resets") is not True
        or witness.get("mask_block_diagonal") is not True
        or not str(witness.get("device")).startswith("musa")
        or type(witness.get("microstep")) is not int
        or not 1 <= witness["microstep"] <= count
    ):
        raise ValueError("invalid packed training batch")


def _validate_rank(row: dict) -> tuple:
    """Validate persisted measurements, not just the producer's summary bits."""
    rank = row["rank"]["rank"]
    if row.get("schema") != AUDIT_SCHEMA or row.get("errors") != []:
        raise ValueError(f"unsupported or failed receipt on rank {rank}")
    if row.get("stage") not in ("pt", "sft") or not _is_digest(
        row.get("config_sha256")
    ):
        raise ValueError(f"invalid training stage or config digest on rank {rank}")
    if row.get("all_trainable_finite") is not True or not row.get("parameter_updates"):
        raise ValueError(f"missing or nonfinite parameter updates on rank {rank}")
    names = set()
    for item in row["parameter_updates"]:
        name = item.get("name")
        if not isinstance(name, str) or not name or name in names:
            raise ValueError(f"missing or duplicate parameter name on rank {rank}")
        names.add(name)
        changed = _snapshot_changed(item.get("before"), item.get("after"))
        if changed is None or item.get("changed") is not changed:
            raise ValueError(
                f"invalid parameter update on rank {rank}: {item.get('name')}"
            )

    module = row.get("module_audit", {})
    flags = (
        row.get("packing"),
        row.get("neat_packing"),
        module.get("expect_fp8"),
        module.get("expect_quant"),
    )
    if not all(type(x) is bool for x in flags):
        raise ValueError(f"missing audit expectations on rank {rank}")
    calls = module.get("forward_calls", {})
    if module["expect_fp8"]:
        active = module.get("fp8", {}).get("active_forward_calls", {})
        if not active or not all(
            type(n) is int and 0 < n <= calls.get(name, 0) for name, n in active.items()
        ):
            raise ValueError(
                f"No forward observed inside TE FP8 autocast on rank {rank}"
            )
    if module["expect_quant"]:
        quant = module.get("quantization", {})
        samples = quant.get("modules", [])
        if (
            quant.get("pass") is not True
            or not samples
            or quant.get("quant_module_count", 0) < len(samples)
            or not all(
                m.get("quant_type") == "nf4"
                and m.get("frozen") is True
                and m.get("quant_state") is True
                and m.get("packed_device", "").startswith("musa")
                and m.get("scale_device", "").startswith("musa")
                for m in samples
            )
            or not any(calls.get(m.get("name"), 0) > 0 for m in samples)
        ):
            raise ValueError(
                f"No active frozen MUSA NF4 module and scales on rank {rank}"
            )
    if (
        not _is_digest(row.get("wheel_sha256"))
        or not row.get("versions")
        or row.get("finite_scope") != "trainable_parameters_at_begin_and_end"
    ):
        raise ValueError("missing build or finite-check scope")
    sequence = _verify_steps(row, rank)
    if row.get("packed_batch") is not None:
        _verify_packing(row["packed_batch"], len(sequence))
    return (
        row["config_sha256"],
        row["stage"],
        flags,
        row["wheel_sha256"],
        tuple(sorted(row["versions"].items())),
        sequence,
    )


def aggregate(evidence: Path, output: Path) -> dict[str, Any]:
    paths = sorted(evidence.glob("*.rank*.json"))
    rows = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    if not rows:
        raise ValueError(f"no rank receipts in {evidence}")
    ranks = [row["rank"]["rank"] for row in rows]
    world = rows[0]["rank"]["world_size"]
    if (
        type(world) is not int
        or len(rows) != world
        or any(type(r) is not int for r in ranks)
        or sorted(ranks) != list(range(world))
    ):
        raise ValueError(f"missing or duplicate ranks: world={world}, ranks={ranks}")
    label = paths[0].name.rsplit(".rank", 1)[0]
    for path, row in zip(paths, rows, strict=True):
        rank = row["rank"]
        if type(rank["world_size"]) is not int or rank["world_size"] != world:
            raise ValueError("rank world_size mismatch")
        if path.name != f"{label}.rank{rank['rank']}.json":
            raise ValueError(f"receipt label or rank mismatch: {path.name}")
    if len({_validate_rank(row) for row in rows}) != 1:
        raise ValueError("mixed config, stage or feature expectations across ranks")
    packed = sorted(row["rank"]["rank"] for row in rows if row.get("packed_batch"))
    if rows[0]["neat_packing"] and not packed:
        raise ValueError(
            "unverified neat packing: no actual multi-segment training input"
        )
    result = {
        "schema": AUDIT_SCHEMA,
        "world_size": world,
        "ranks": rows,
        "stages": sorted({row.get("stage") for row in rows}),
        "all_finite": all(row["all_trainable_finite"] for row in rows),
        "parameter_update_ranks": [
            row["rank"]["rank"]
            for row in rows
            if any(item["changed"] for item in row["parameter_updates"])
        ],
        "packing_modes": ["neat" if packed else "plain_or_unpacked"],
        "packed_ranks": packed,
        "packed_rank_count": len(packed),
        "wheel_sha256": rows[0]["wheel_sha256"],
        "config_sha256": rows[0]["config_sha256"],
        "finite_scope": "unfiltered_microbatch_losses_and_trainable_parameters_at_begin_and_end",
    }
    if len(result["parameter_update_ranks"]) != world or not result["all_finite"]:
        raise ValueError(
            "training did not produce finite sampled parameter updates on every rank"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(
            result,
            stream,
            indent=2,
            allow_nan=False,
            ensure_ascii=False,
            default=_json_default,
        )
        stream.write("\n")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--wheel", type=Path, required=True)
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--evidence", type=Path, required=True)
    run.add_argument("--label", required=True)
    agg = sub.add_parser("aggregate")
    agg.add_argument("--evidence", type=Path, required=True)
    agg.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        result = run_training(
            args.config.resolve(),
            args.evidence.resolve(),
            args.label,
            args.wheel.resolve(),
        )
    else:
        result = aggregate(args.evidence.resolve(), args.output.resolve())
    print(json.dumps(result, indent=2, ensure_ascii=False, default=_json_default))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
