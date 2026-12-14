#!/usr/bin/env python3
"""Real two-rank Qwen3 CP parity worker.

The worker is intentionally not a toy padding test. It builds a real tiny
Qwen3ForCausalLM, computes an unsplit full-sequence logits/loss/gradient
baseline before activating the LF sequence-parallel plugin, then computes the
same values through Ulysses split and gathers the logits. It refuses CPU/CUDA
fallback and uses a bounded MCCL process-group timeout.

Run (after the candidate wheel is installed and the CP module is registered):

  MUSA_VISIBLE_DEVICES=6,7 TRAINING_MUSA_ADAPTOR_AUTOLOAD=1 \
    TMA_CP_BACKEND=mccl TMA_CP_TIMEOUT=120 \
    torchrun --standalone --nproc_per_node=2 \
    tests/_cp_parity_worker.py 33 /tmp/cp-parity-33
"""

from __future__ import annotations

import json
import os
from datetime import timedelta
from pathlib import Path
from typing import Any


def _build_model(device: str):
    import torch
    from transformers import AutoModelForCausalLM, Qwen3Config

    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=128,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        max_position_embeddings=2048,
        tie_word_embeddings=False,
        attn_implementation="flash_attention_2",
        pad_token_id=0,
        eos_token_id=1,
    )
    model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16).to(
        device=device
    )
    model.train()
    return model


def _inputs(seq_len: int, device: str) -> dict[str, Any]:
    import torch

    if seq_len < 1:
        raise ValueError(
            "real Qwen3 model parity requires seq_len >= 1; test empty padding via the CPU helper"
        )
    batch_size = 2
    ids = torch.randint(3, 127, (batch_size, seq_len), device=device)
    valid_lengths = (seq_len, max(1, seq_len // 2))
    attention = torch.zeros((batch_size, seq_len), device=device, dtype=torch.long)
    for row, length in enumerate(valid_lengths):
        attention[row, :length] = 1
        if length < seq_len:
            ids[row, length:] = 0
    position_ids = attention.cumsum(dim=-1) - attention
    labels = ids.clone()
    loss_weights = attention.to(dtype=torch.float32)
    # Concentrate supervision on the end of each variable-length sequence. This
    # makes a dropped/mis-positioned tail observable in loss and gradients.
    for row, length in enumerate(valid_lengths):
        prefix = max(0, length - max(1, length // 4))
        labels[row, :prefix] = -100
        loss_weights[row, :prefix] = 0.0
        labels[row, length:] = -100
        loss_weights[row, length:] = 0.0
    return {
        "input_ids": ids,
        "attention_mask": attention,
        "position_ids": position_ids,
        "labels": labels,
        "loss_weights": loss_weights,
    }


def _forward(model, inputs):
    return model(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        position_ids=inputs["position_ids"],
    ).logits.float()


def _loss(model, inputs):
    import torch.nn.functional as F

    logits = _forward(model, inputs)
    labels = inputs["labels"][:, 1:].reshape(-1)
    weights = inputs["loss_weights"][:, 1:].reshape(-1)
    token_loss = F.cross_entropy(
        logits[:, :-1].reshape(-1, logits.size(-1)),
        labels,
        reduction="none",
        ignore_index=-100,
    )
    return (token_loss * weights).sum() / (weights.sum() + 1e-6)


def _grads(model):
    return {
        name: parameter.grad.detach().float().cpu().clone()
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }


def _rel(lhs, rhs) -> float:
    delta = (lhs.double() - rhs.double()).pow(2).sum().sqrt()
    denom = rhs.double().pow(2).sum().sqrt().clamp_min(1e-12)
    return float(delta / denom)


def _check_empty_shards(group, rank, device):
    """Exercise LF's real bidirectional all-to-all on asymmetric/all-empty shards."""
    import torch
    from llamafactory.v1.plugins.model_plugins.parallelization.ulysses import (
        UlyssesAttention,
    )

    def check(q, k, v, mask, **kwargs):
        assert q.shape[1] == 4 and kwargs["cu_seq_lens_q"].tolist() == [0, 4]
        return q + k + v

    attention = UlyssesAttention(sequence_process_group=group, attn_fn=check)
    for value in (None, 65504.0, float("inf"), float("nan")):
        valid = value is None and rank == 0
        values = [
            torch.full(
                (1, 4, 4, 64),
                float(i) if valid else (value or 0.0),
                device=device,
                dtype=torch.float16,
                requires_grad=True,
            )
            for i in (1, 2, 3)
        ]
        mask = None if valid else torch.zeros(1, 4, device=device, dtype=torch.long)
        pos = torch.arange(4, device=device).unsqueeze(0) + rank * 4
        result = attention(*values, mask, 4, position_ids=pos)
        assert result.shape == values[0].shape and result.dtype == values[0].dtype
        torch.testing.assert_close(
            result, torch.full_like(result, 6 if valid else 0), rtol=0, atol=0
        )
        result.backward(torch.full_like(result, 1.0 if value is None else float("nan")))
        for t in values:
            torch.testing.assert_close(
                t.grad, torch.full_like(t, 1 if valid else 0), rtol=0, atol=0
            )


def main(seq_len: int, out_dir: str, broadcast: bool = False) -> int:
    import torch
    import torch.distributed as dist

    # Explicit MUSA activation is mandatory. Do not catch this import and fall
    # back to CUDA; a CUDA result must never be recorded as a MUSA parity gate.
    import torch_musa  # noqa: F401

    if not hasattr(torch, "musa") or not torch.musa.is_available():
        raise RuntimeError(
            "CP parity requires visible MUSA; refusing CPU/CUDA fallback"
        )
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world != 2:
        raise ValueError(f"CP parity requires exactly two ranks, got {world}")
    backend = os.environ.get("TMA_CP_BACKEND", "mccl")
    if backend != "mccl":
        raise ValueError(f"CP parity requires MCCL, got {backend}")
    timeout_seconds = float(os.environ.get("TMA_CP_TIMEOUT", "120"))
    timeout = timedelta(seconds=timeout_seconds)
    torch.musa.set_device(local_rank)
    # Let LF select its real backend. Calling init_process_group separately
    # would bypass LF and initialize the default process group twice.
    from training_musa_adaptor.backends import torch_cuda

    torch_cuda.ensure_cuda_compat()
    from llamafactory.v1.accelerator.interface import Dim, DistributedInterface

    dist_config = {
        "cp_mode": "ulysses",
        "cp_size": world,
        "dp_size": 1,
        "timeout": int(timeout.total_seconds()),
    }
    interface = DistributedInterface(dist_config)
    if str(dist.get_backend()).lower() != backend:
        raise RuntimeError(f"expected MCCL, got {dist.get_backend()}")

    evidence = Path(out_dir) / f"cp_parity_{seq_len}.json"
    try:
        # The baseline uses the real Qwen3 model and is computed before
        # SequenceParallelModelPlugin/sequence_parallel_loss are activated.
        model = _build_model(f"musa:{local_rank}")
        inputs = _inputs(seq_len, f"musa:{local_rank}")
        with torch.no_grad():
            baseline_logits = _forward(model, inputs).detach().cpu()
        baseline_loss = _loss(model, inputs)
        baseline_loss.backward()
        reference_grads = _grads(model)
        model.zero_grad(set_to_none=True)

        from llamafactory.v1.plugins.model_plugins.parallelization.sequence_parallel import (
            SequenceParallelModelPlugin,
            padding_and_split_data,
            sequence_parallel_loss,
        )

        SequenceParallelModelPlugin("ulysses")(model, dist_config)
        mesh = interface.get_device_mesh(Dim.CP)
        _check_empty_shards(interface.get_group(Dim.CP), rank, f"musa:{local_rank}")
        if broadcast:
            # The unsharded reference keeps explicit positions for each sample.
            inputs["position_ids"] = inputs["position_ids"][:1]
        split = padding_and_split_data(
            {key: value.clone() for key, value in inputs.items()}, mesh
        )
        assert split["position_ids"].size(0) == (1 if broadcast else 2)
        local_logits = _forward(model, split)
        gathered = [torch.empty_like(local_logits) for _ in range(world)]
        dist.all_gather(gathered, local_logits, group=interface.get_group(Dim.CP))
        cp_logits = torch.cat(gathered, dim=1).detach().cpu()
        # The LF split pads to an even shard length. Trim only that padding.
        cp_logits = cp_logits[:, :seq_len]
        valid = inputs["attention_mask"].bool().cpu()
        logits_rel = _rel(cp_logits[valid], baseline_logits[valid])

        model.zero_grad(set_to_none=True)
        cp_loss = sequence_parallel_loss(
            model, {key: value.clone() for key, value in inputs.items()}
        )
        cp_loss.backward()
        for parameter in model.parameters():
            if parameter.grad is not None:
                dist.all_reduce(
                    parameter.grad,
                    op=dist.ReduceOp.SUM,
                    group=interface.get_group(Dim.CP),
                )
                parameter.grad.div_(world)
        current_grads = _grads(model)
        assert reference_grads.keys() == current_grads.keys() and reference_grads
        assert all(
            torch.isfinite(g).all()
            for g in [*reference_grads.values(), *current_grads.values()]
        )
        grad_rel = max(
            (
                _rel(current_grads[name], reference_grads[name])
                for name in reference_grads
            ),
            default=float("inf"),
        )
        loss_value = float(cp_loss.detach().float().cpu())
        baseline_value = float(baseline_loss.detach().float().cpu())
        result = {
            "model": "Qwen3ForCausalLM",
            "device": str(torch.device(f"musa:{local_rank}")),
            "backend": str(dist.get_backend()),
            "world_size": world,
            "seq_len": seq_len,
            "batch_size": 2,
            "broadcast_positions": broadcast,
            "one_shard_empty": True,
            "all_empty_zero_outputs_and_gradients": True,
            "valid_lengths": [seq_len, max(1, seq_len // 2)],
            "baseline_computed_before_sequence_plugin": True,
            "loss_ref": baseline_value,
            "loss_cp": loss_value,
            "loss_rel": abs(loss_value - baseline_value) / (abs(baseline_value) + 1e-6),
            "logits_rel_l2": logits_rel,
            "grad_rel_l2_max": grad_rel,
            "finite": bool(
                torch.isfinite(cp_logits).all().item()
                and torch.isfinite(cp_loss).item()
            ),
            "timeout_seconds": timeout_seconds,
        }
        result.update(
            loss_ok=result["loss_rel"] <= 1e-2,
            logits_ok=logits_rel <= 2e-2,
            grad_ok=grad_rel <= 5e-2,
        )
        result["verdict"] = (
            "PASS"
            if result["finite"]
            and result["loss_ok"]
            and result["logits_ok"]
            and result["grad_ok"]
            else "FAIL"
        )
        if rank == 0:
            evidence.parent.mkdir(parents=True, exist_ok=True)
            evidence.write_text(json.dumps(result, indent=2) + "\n")
            if result["verdict"] != "PASS":
                raise AssertionError(result)
        dist.barrier()
        return 0
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _register_worker(directory: Path, run: str) -> None:
    """Register before torch import or backend initialization can block."""
    pid = os.getpid()
    rank = int(os.environ["RANK"])
    start = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19])
    row = dict(
        run=run,
        rank=rank,
        local_rank=int(os.environ["LOCAL_RANK"]),
        world=int(os.environ["WORLD_SIZE"]),
        pid=pid,
        parent=os.getppid(),
        start=start,
    )
    temp = directory / f".rank{rank}.{pid}.tmp"
    with temp.open("x", encoding="utf-8") as stream:
        json.dump(row, stream)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.link(temp, directory / f"rank{rank}.json")
    finally:
        temp.unlink()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("length", type=int)
    parser.add_argument("output")
    parser.add_argument("--broadcast", action="store_true")
    parser.add_argument("--worker-run")
    args = parser.parse_args()
    if args.worker_run:
        _register_worker(Path(args.output) / args.worker_run, args.worker_run)
    raise SystemExit(main(args.length, args.output, args.broadcast))
