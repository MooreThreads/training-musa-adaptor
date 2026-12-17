"""Exact dataset-normalized effective TFLOP/s/GPU calculation (no padding, no recompute).

Follows the Qwen3.5-35B-A3B effective-TFLOPS convention:
  - Uses exact per-document valid token lengths ``s_i`` (``sum(s_i)`` and causal ``sum(s_i^2)``)
    and exact per-image ``grid_thw`` patch counts ``p_k`` (``sum(p_k)`` and Varlen ``sum(p_k^2)``).
  - Counts 1x Forward + 2x Backward = 3x Forward (NO activation recompute, NO padding tokens).
  - Covers BOTH Language Model (GDN + Full-Attention + SwiGLU MLP + LM Head) AND Vision Encoder
    (PatchEmbed + 27-layer ViT Varlen Attention & MLP + PatchMerger).
  - Identical formula is shared by live per-step logging (``[vb_tflops]``) and offline summary
    across Plain Bridge and MIMO + ViT-in-Bubble runs.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import statistics
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelFlopsSpec:
    """Exact architectural dimensions for effective (no-padding, no-recompute) FLOPs."""

    name: str
    # Language model
    num_layers: int
    num_attn_layers: int
    num_gdn_layers: int
    hidden_size: int
    intermediate_size: int
    vocab_size: int
    num_attn_heads: int
    num_kv_heads: int
    head_dim: int
    attn_output_gate: bool
    gdn_num_k_heads: int
    gdn_k_head_dim: int
    gdn_num_v_heads: int
    gdn_v_head_dim: int
    gdn_conv_kernel: int
    # Vision encoder (Qwen3.5 ViT)
    vit_depth: int
    vit_hidden_size: int
    vit_intermediate_size: int
    vit_patch_in_dim: int
    vit_spatial_merge_size: int
    vit_out_hidden_size: int
    # Optional MoE MLP fields (when moe_num_experts > 0, replaces dense intermediate_size)
    moe_num_experts: int = 0
    moe_topk: int = 0
    moe_intermediate_size: int = 0
    shared_expert_intermediate_size: int = 0

    @property
    def llm_linear_flops_per_token_fwd(self) -> float:
        """Exact forward linear + GDN state FLOPs per valid LLM token (excl. quadratic Full-Attn)."""
        H = self.hidden_size
        # 1. SwiGLU MLP (Dense or Sparse MoE: top-k routed + shared expert + router linear)
        if self.moe_num_experts > 0:
            active_ffn = (
                self.moe_topk * self.moe_intermediate_size
                + self.shared_expert_intermediate_size
            )
            mlp_fwd = self.num_layers * (
                6.0 * H * active_ffn + 2.0 * H * self.moe_num_experts
            )
        else:
            mlp_fwd = self.num_layers * 6.0 * H * self.intermediate_size
        # 2. Full-Attention projections (Q [+ output gate if enabled], K, V, O)
        q_dim = self.num_attn_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim
        q_proj_mult = 2.0 if self.attn_output_gate else 1.0
        attn_proj_fwd = (
            self.num_attn_layers
            * 2.0
            * H
            * ((q_proj_mult + 1.0) * q_dim + 2.0 * kv_dim)
        )
        # 3. Gated Delta Net (GDN) layers — matches Megatron-Bridge flop_utils.gdn_layer_flops
        qk_dim = self.gdn_num_k_heads * self.gdn_k_head_dim
        v_dim = self.gdn_num_v_heads * self.gdn_v_head_dim
        gdn_per_layer = 2.0 * (
            H * (2.0 * qk_dim + 2.0 * v_dim + 2.0 * self.gdn_num_v_heads)
            + self.gdn_conv_kernel * (2.0 * qk_dim + v_dim)
            + 4.0 * self.gdn_num_v_heads * (self.gdn_v_head_dim**2)
            + H * v_dim
        )
        gdn_fwd = self.num_gdn_layers * gdn_per_layer
        # 4. LM head / output logits
        lm_head_fwd = 2.0 * H * self.vocab_size
        return mlp_fwd + attn_proj_fwd + gdn_fwd + lm_head_fwd

    @property
    def llm_causal_attn_flops_per_sq_token_fwd(self) -> float:
        """Forward causal QK^T + AV FLOPs per unit of ``sum(s_i^2)`` across all Full-Attn layers."""
        q_dim = self.num_attn_heads * self.head_dim
        # Per causal attention layer: 2 * (s^2 / 2) * q_dim (QK^T) + 2 * (s^2 / 2) * q_dim (AV) = 2 * s^2 * q_dim
        return self.num_attn_layers * 2.0 * q_dim

    @property
    def vit_linear_flops_per_patch_fwd(self) -> float:
        """Exact forward linear FLOPs per ViT patch (PatchEmbed + 27 blocks proj/MLP + PatchMerger)."""
        Hv = self.vit_hidden_size
        Fv = self.vit_intermediate_size
        merge_sq = self.vit_spatial_merge_size**2
        merge_dim = merge_sq * Hv
        # PatchEmbed: linear(patch_in_dim -> Hv)
        pe_fwd = 2.0 * self.vit_patch_in_dim * Hv
        # 27 ViT blocks: QKV (3*Hv) + O (Hv) = 4*Hv^2, GELU MLP (2*Hv*Fv) -> 2 * (4*Hv^2 + 2*Hv*Fv)
        blocks_fwd = self.vit_depth * 2.0 * (4.0 * (Hv**2) + 2.0 * Hv * Fv)
        # PatchMerger (runs on P / merge_sq tokens): fc1 (merge_dim -> merge_dim) + fc2 (merge_dim -> out_H)
        merger_fwd = (2.0 / merge_sq) * (
            merge_dim * merge_dim + merge_dim * self.vit_out_hidden_size
        )
        return pe_fwd + blocks_fwd + merger_fwd

    @property
    def vit_attn_flops_per_sq_patch_fwd(self) -> float:
        """Forward non-causal Varlen QK^T + AV FLOPs per unit of ``sum(p_k^2)`` across all ViT blocks."""
        # Non-causal: 2 * p^2 * Hv (QK^T) + 2 * p^2 * Hv (AV) = 4 * p^2 * Hv per layer
        return self.vit_depth * 4.0 * self.vit_hidden_size


# Exact Qwen3.5-9B-video config (32 layers: 8 Full-Attn + 24 GDN, hidden=4096, inter=12288)
QWEN35_9B_SPEC = ModelFlopsSpec(
    name="qwen35_vl_9b",
    num_layers=32,
    num_attn_layers=8,
    num_gdn_layers=24,
    hidden_size=4096,
    intermediate_size=12288,
    vocab_size=248320,
    num_attn_heads=16,
    num_kv_heads=4,
    head_dim=256,
    attn_output_gate=True,
    gdn_num_k_heads=16,
    gdn_k_head_dim=128,
    gdn_num_v_heads=32,
    gdn_v_head_dim=128,
    gdn_conv_kernel=4,
    vit_depth=27,
    vit_hidden_size=1152,
    vit_intermediate_size=4304,
    vit_patch_in_dim=3 * 2 * 16 * 16,
    vit_spatial_merge_size=2,
    vit_out_hidden_size=4096,
)


# Exact Qwen3.8-27B-video config (from HF config.json)
QWEN35_27B_SPEC = ModelFlopsSpec(
    name="qwen35_vl_27b",
    num_layers=64,
    num_attn_layers=16,
    num_gdn_layers=48,
    hidden_size=5120,
    intermediate_size=17408,
    vocab_size=248320,
    num_attn_heads=24,
    num_kv_heads=4,
    head_dim=256,
    attn_output_gate=True,
    gdn_num_k_heads=16,
    gdn_k_head_dim=128,
    gdn_num_v_heads=48,
    gdn_v_head_dim=128,
    gdn_conv_kernel=4,
    vit_depth=27,
    vit_hidden_size=1152,
    vit_intermediate_size=4304,
    vit_patch_in_dim=3 * 2 * 16 * 16,
    vit_spatial_merge_size=2,
    vit_out_hidden_size=5120,
)


# Exact Qwen3.6-35B-A3B-video MoE config (from HF config.json)
QWEN35_35B_A3B_SPEC = ModelFlopsSpec(
    name="qwen35_vl_35b_a3b",
    num_layers=40,
    num_attn_layers=10,
    num_gdn_layers=30,
    hidden_size=2048,
    intermediate_size=0,
    vocab_size=248320,
    num_attn_heads=16,
    num_kv_heads=2,
    head_dim=256,
    attn_output_gate=True,
    gdn_num_k_heads=16,
    gdn_k_head_dim=128,
    gdn_num_v_heads=32,
    gdn_v_head_dim=128,
    gdn_conv_kernel=4,
    vit_depth=27,
    vit_hidden_size=1152,
    vit_intermediate_size=4304,
    vit_patch_in_dim=3 * 2 * 16 * 16,
    vit_spatial_merge_size=2,
    vit_out_hidden_size=2048,
    moe_num_experts=256,
    moe_topk=8,
    moe_intermediate_size=512,
    shared_expert_intermediate_size=512,
)

MODEL_FLOPS_SPECS: dict[str, ModelFlopsSpec] = {
    "9b": QWEN35_9B_SPEC,
    "qwen35_vl_9b": QWEN35_9B_SPEC,
    "27b": QWEN35_27B_SPEC,
    "qwen35_vl_27b": QWEN35_27B_SPEC,
    "35b": QWEN35_35B_A3B_SPEC,
    "35b_a3b": QWEN35_35B_A3B_SPEC,
    "qwen35_vl_35b_a3b": QWEN35_35B_A3B_SPEC,
}

_SPEC_TOKEN_PATTERNS: tuple[tuple[re.Pattern[str], ModelFlopsSpec], ...] = (
    (re.compile(r"(?<![0-9a-z])(35b|a3b)(?![0-9a-z])"), QWEN35_35B_A3B_SPEC),
    (re.compile(r"(?<![0-9a-z])27b(?![0-9a-z])"), QWEN35_27B_SPEC),
    (re.compile(r"(?<![0-9a-z])9b(?![0-9a-z])"), QWEN35_9B_SPEC),
)


def _match_spec_text(text: str) -> ModelFlopsSpec | None:
    low = text.strip().lower()
    if not low or low == "auto":
        return None
    if low in MODEL_FLOPS_SPECS:
        return MODEL_FLOPS_SPECS[low]
    for pat, spec in _SPEC_TOKEN_PATTERNS:
        if pat.search(low):
            return spec
    return None


def resolve_flops_spec(
    model_hint: str | None = None,
    *,
    run_spec: dict[str, Any] | None = None,
) -> ModelFlopsSpec:
    """Resolve exact ``ModelFlopsSpec`` from explicit hint, env, CLI args, or ``run_spec.json``."""
    hint = (model_hint or os.environ.get("VB_V2_TFLOPS_MODEL", "")).strip()
    if hint and hint.lower() != "auto":
        matched = _match_spec_text(hint)
        if matched is not None:
            return matched
        raise ValueError(
            f"Unknown model FLOPs spec hint {hint!r}; known specs: "
            f"{sorted(MODEL_FLOPS_SPECS)}"
        )

    haystack_parts: list[str] = []
    if run_spec is not None:
        haystack_parts.append(str(run_spec.get("output", "")))
        haystack_parts.extend(str(a) for a in run_spec.get("arguments", ()))
        env = run_spec.get("environment", {})
        for k in ("VB_V2_TFLOPS_MODEL", "DCVLM_RUN", "HF_MODEL"):
            if env.get(k):
                haystack_parts.append(str(env[k]))
    else:
        haystack_parts.extend(str(a) for a in sys.argv)
        for k in ("DCVLM_RUN", "HF_MODEL"):
            if os.environ.get(k):
                haystack_parts.append(os.environ[k])

    hay = " ".join(haystack_parts)
    matched = _match_spec_text(hay)
    if matched is not None:
        return matched
    raise ValueError(
        f"Unable to infer ModelFlopsSpec from args/env ({hay!r}); pass an explicit "
        f"model_hint or set VB_V2_TFLOPS_MODEL to one of {sorted(MODEL_FLOPS_SPECS)}."
    )


def pack_effective_flops(
    doc_lengths: Sequence[int],
    image_grids: Sequence[Sequence[int]],
    spec: ModelFlopsSpec = QWEN35_27B_SPEC,
) -> tuple[float, float, int, int]:
    """Compute exact effective training (F+B = 3x Fwd, no recompute, no padding) FLOPs for one pack.

    Returns ``(llm_flops, vit_flops, valid_tokens, vision_patches)``.
    """
    valid_tokens = sum(int(s) for s in doc_lengths)
    seq_sq = sum(int(s) * int(s) for s in doc_lengths)
    llm_fwd = (
        valid_tokens * spec.llm_linear_flops_per_token_fwd
        + seq_sq * spec.llm_causal_attn_flops_per_sq_token_fwd
    )

    patch_counts = [int(g[0]) * int(g[1]) * int(g[2]) for g in image_grids]
    vision_patches = sum(patch_counts)
    patch_sq = sum(p * p for p in patch_counts)
    vit_fwd = (
        vision_patches * spec.vit_linear_flops_per_patch_fwd
        + patch_sq * spec.vit_attn_flops_per_sq_patch_fwd
    )

    return 3.0 * llm_fwd, 3.0 * vit_fwd, valid_tokens, vision_patches


SPLIT_START_OFFSETS: dict[str, int] = {
    "formal": 0,
    "formal_500": 0,
    "window_development": 1920,
    "target_mb0": 1088,
    "smoke_b20": 1088,
}


class StepTflopsTracker:
    """Computes exact per-step effective TFLOP/s/GPU from immutable B20 ``packs.sqlite``."""

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        gbs: int,
        world_size: int = 16,
        split: str = "formal_500",
        consumed_start: int = 0,
        spec: ModelFlopsSpec = QWEN35_27B_SPEC,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.gbs = int(gbs)
        self.world_size = max(1, int(world_size))
        self.base_offset = SPLIT_START_OFFSETS.get(split, 0) + int(consumed_start)
        self.spec = spec
        self._db: sqlite3.Connection | None = None

    def _get_db(self) -> sqlite3.Connection:
        if self._db is None:
            sqlite_path = self.cache_dir / "packs.sqlite"
            self._db = sqlite3.connect(
                sqlite_path.absolute().as_uri() + "?mode=ro&immutable=1", uri=True
            )
        return self._db

    def step_flops(self, step: int) -> tuple[float, float, int, int]:
        """Exact ``(llm_flops, vit_flops, valid_tokens, vision_patches)`` for 1-indexed ``step``."""
        lo = self.base_offset + (int(step) - 1) * self.gbs
        hi = lo + self.gbs
        db = self._get_db()
        rows = db.execute(
            "SELECT json FROM packs WHERE pack_id >= ? AND pack_id < ?", (lo, hi)
        ).fetchall()
        if len(rows) != self.gbs:
            raise RuntimeError(
                f"Expected {self.gbs} packs in [{lo}, {hi}), found {len(rows)} in {self.cache_dir}"
            )
        tot_llm = 0.0
        tot_vit = 0.0
        tot_tok = 0
        tot_pat = 0
        for (raw,) in rows:
            info = json.loads(raw)
            lengths = info.get("lengths") or [info.get("length", 0)]
            grids = [im["grid"] for im in info.get("images", ())]
            lf, vf, nt, np_ = pack_effective_flops(lengths, grids, self.spec)
            tot_llm += lf
            tot_vit += vf
            tot_tok += nt
            tot_pat += np_
        return tot_llm, tot_vit, tot_tok, tot_pat

    def record_step(self, step: int, step_seconds: float) -> dict[str, Any]:
        """Return structured per-step throughput & effective TFLOP/s/GPU record."""
        llm_f, vit_f, valid_tok, vis_pat = self.step_flops(step)
        tot_f = llm_f + vit_f
        dt = max(1e-9, float(step_seconds))
        denom = dt * self.world_size * 1e12
        return {
            "step": int(step),
            "gbs": self.gbs,
            "world_size": self.world_size,
            "step_s": round(dt, 4),
            "samples_per_s": round(self.gbs / dt, 4),
            "tokens_per_s_per_gpu": round(valid_tok / dt / self.world_size, 1),
            "eff_tflops_per_gpu": round(tot_f / denom, 2),
            "llm_tflops_per_gpu": round(llm_f / denom, 2),
            "vit_tflops_per_gpu": round(vit_f / denom, 2),
            "valid_tokens": int(valid_tok),
            "vision_patches": int(vis_pat),
            "total_pflops": round(tot_f / 1e15, 4),
        }

    def close(self) -> None:
        if self._db is not None:
            self._db.close()
            self._db = None

    @classmethod
    def from_env(cls, *, world_size: int | None = None) -> StepTflopsTracker | None:
        cache_dir = os.environ.get("DCVLM_CACHE", "").strip()
        if not cache_dir or not (Path(cache_dir) / "packs.sqlite").is_file():
            return None
        gbs = int(os.environ.get("GBS", "64"))
        ws = (
            world_size
            if world_size is not None
            else int(os.environ.get("WORLD_SIZE", "16"))
        )
        split = os.environ.get("DCVLM_B20_SPLIT", "formal_500").strip() or "formal_500"
        spec = resolve_flops_spec()
        return cls(cache_dir, gbs=gbs, world_size=ws, split=split, spec=spec)


def summarize_run_tflops(
    run_dir: str | Path,
    *,
    w0: int | None = None,
    w1: int | None = None,
    world_size: int = 16,
    spec: ModelFlopsSpec | None = None,
) -> dict[str, Any]:
    """Compute exact effective TFLOP/s/GPU summary for any completed Plain or MIMO run directory."""
    rdir = Path(run_dir)
    spec_path = rdir / "run_spec.json"
    if not spec_path.is_file():
        raise FileNotFoundError(f"Missing run_spec.json in {rdir}")
    rspec = json.loads(spec_path.read_text())
    env = rspec.get("environment", {})
    gbs = int(env.get("GBS", 64))
    cache_dir = env.get("DCVLM_CACHE", "")
    split = env.get("DCVLM_B20_SPLIT", "formal_500")
    resolved_spec = spec if spec is not None else resolve_flops_spec(run_spec=rspec)

    iters: dict[int, tuple[float, float]] = {}
    pat = re.compile(
        r"iteration\s+(\d+)/\s*\d+.*elapsed time per iteration \(ms\):\s*([\d.]+).*lm loss:\s*([\d.eE+-]+)"
    )
    for fn in ("train.node0.log", "train.node1.log", "train.log"):
        lp = rdir / fn
        if not lp.is_file():
            continue
        for line in lp.read_text(errors="replace").splitlines():
            m = pat.search(line)
            if m:
                iters[int(m.group(1))] = (float(m.group(2)) / 1000.0, float(m.group(3)))

    if not iters:
        raise RuntimeError(f"No completed iterations found in {rdir}")

    all_steps = sorted(iters)
    lo = (
        w0
        if w0 is not None
        else (5 if len(all_steps) >= 8 else (2 if len(all_steps) >= 2 else 1))
    )
    hi = w1 if w1 is not None else all_steps[-1]
    win_steps = [s for s in all_steps if lo <= s <= hi]
    tracker = StepTflopsTracker(
        cache_dir, gbs=gbs, world_size=world_size, split=split, spec=resolved_spec
    )
    try:
        recs = [tracker.record_step(s, iters[s][0]) for s in win_steps]
    finally:
        tracker.close()

    step_times = [r["step_s"] for r in recs]
    tflops_vals = [r["eff_tflops_per_gpu"] for r in recs]
    tot_flops_win = sum(r["total_pflops"] * 1e15 for r in recs)
    tot_time_win = sum(step_times)
    agg_tflops = tot_flops_win / (tot_time_win * world_size * 1e12)

    return {
        "run": rdir.name,
        "model": resolved_spec.name,
        "gbs": gbs,
        "world_size": world_size,
        "window": [win_steps[0], win_steps[-1]],
        "n_steps": len(win_steps),
        "step_mean_s": round(statistics.mean(step_times), 3),
        "step_median_s": round(statistics.median(step_times), 3),
        "step_std_s": (
            round(statistics.stdev(step_times), 3) if len(step_times) > 1 else 0.0
        ),
        "step_min_s": round(min(step_times), 3),
        "step_max_s": round(max(step_times), 3),
        "samples_per_s": round((gbs * len(win_steps)) / tot_time_win, 4),
        "eff_tflops_per_gpu": round(agg_tflops, 2),
        "eff_tflops_per_gpu_mean": round(statistics.mean(tflops_vals), 2),
        "llm_tflops_per_gpu": round(
            statistics.mean(r["llm_tflops_per_gpu"] for r in recs), 2
        ),
        "vit_tflops_per_gpu": round(
            statistics.mean(r["vit_tflops_per_gpu"] for r in recs), 2
        ),
        "avg_valid_tokens_per_pack": round(
            sum(r["valid_tokens"] for r in recs) / (gbs * len(win_steps)), 1
        ),
        "avg_vision_patches_per_pack": round(
            sum(r["vision_patches"] for r in recs) / (gbs * len(win_steps)), 1
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Compute exact effective TFLOP/s/GPU for vit_bubble v2 / Plain runs."
    )
    ap.add_argument(
        "run_dirs",
        nargs="+",
        help="One or more run directories containing run_spec.json & train*.log",
    )
    ap.add_argument(
        "--w0", type=int, default=None, help="First step of window (inclusive)"
    )
    ap.add_argument(
        "--w1", type=int, default=None, help="Last step of window (inclusive)"
    )
    ap.add_argument("--world-size", type=int, default=16)
    ap.add_argument(
        "--model",
        type=str,
        default="auto",
        help="Model FLOPs spec: auto | 27b | 35b_a3b",
    )
    args = ap.parse_args()
    override_spec = None if args.model == "auto" else resolve_flops_spec(args.model)
    for d in args.run_dirs:
        res = summarize_run_tflops(
            d, w0=args.w0, w1=args.w1, world_size=args.world_size, spec=override_spec
        )
        print(json.dumps(res))


if __name__ == "__main__":
    main()
