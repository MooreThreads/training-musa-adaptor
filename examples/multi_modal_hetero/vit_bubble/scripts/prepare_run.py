#!/usr/bin/env python3
"""Generate frozen run_spec.json directories for online ViT-in-PP-bubble training.

Examples
--------
1) Qwen3.8-27B (PP=8 x DP=2, DCVLM 8K B20, GBS=128):
    python -m vit_bubble.scripts.prepare_run \
        --preset qwen38-27b-dcvlm-gbs128 \
        --output /path/to/runs/27b_gbs128 \
        --master-addr <NODE0_IP> --master-port 36920

2) Qwen3.8-27B (GBS=64, GBS=256, or zero-bubble comparison baseline):
    python -m vit_bubble.scripts.prepare_run \
        --preset qwen38-27b-dcvlm-gbs256 \
        --output /path/to/runs/27b_gbs256 \
        --master-addr <NODE0_IP> --master-port 36921

3) Qwen3.5-35B-A3B MoE (PP=2 x DP=8 x EP=8 DeepEP SM60, DCVLM 8K B20, GBS=128):
    python -m vit_bubble.scripts.prepare_run \
        --preset qwen35-35b-dcvlm \
        --output /path/to/runs/35b_dcvlm \
        --master-addr <NODE0_IP> --master-port 36922
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
VIT_BUBBLE_ROOT = SCRIPT_DIR.parent
QWEN_DIR = VIT_BUBBLE_ROOT.parent
REPO_ROOT = VIT_BUBBLE_ROOT.parents[3]
DEFAULT_MEGATRON_LM = REPO_ROOT.parent / "Megatron-LM"

_COMMON_27B_ENV: dict[str, str] = {
    "MCCL_GDR_OFF_HOSTS": "",
    "DCVLM_B20_SPLIT": "formal_500",
    "VB_MODE": "own",
    "VB_SYNC": "device",
    "VB_V2_PLANNER": "decoupled_winplan",
    "VB_V2_STAGES": "8",
    "VB_V2_ALLOW_P1_SPILL": "1",
    "VB_V2_HYBRID_COUPLED_P2": "1",
    "VB_V2_P1_WINPLAN": "1",
    "VB_V2_P3_WINPLAN": "1",
    "VB_V2_P3_TAIL_COUNT": "1",
    "VB_V2_MIN_B_HOOK": "1",
    "VB_V2_LATE_BWD_CAP_MS": "500.0",
    "VB_V2_ENABLE_S0_D0": "1",
    "VB_V2_ENABLE_REMOTE_BD": "1",
    "VB_V2_ASYNC_B_SEND": "1",
    "VB_V2_DECOUPLED_NORC_MAX_PATCHES": "29000",
    "VB_V2_P3_WIN_MAX_PATCHES": "24000",
    "VB_V2_OFFLOAD": "1",
    "VB_V2_OFFLOAD_ACT": "1",
    "VB_V2_OFFLOAD_P2_ACT": "1",
    "VB_V2_OFFLOAD_PARAMS": "1",
    "VB_V2_OFFLOAD_LEAD": "2",
    "VB_V2_CACHE_RELEASE_MODE": "watermark",
    "VB_V2_CACHE_WATERMARK_GB": "76.0",
    "VB_V2_STAGE_RC_INDICES": "5:1,2,3,5",
    "VB_V2_VIT_VARLEN_DIRECT": "1",
    "VB_V2_LOG_TFLOPS": "1",
    "STAGE0_RC_LAYERS": "7",
    "DCVLM_B20_ASYNC_DECODE": "1",
    "DCVLM_B20_ASYNC_WORKERS": "2",
    "DCVLM_PERF_NO_INPUT_AUDIT": "1",
    "DL_PREFETCH": "16",
}

PRESETS: dict[str, dict[str, Any]] = {
    "qwen38-27b-dcvlm-gbs64": {
        "description": "Qwen3.8-27B PP=8 DP=2 online decoupled ViT-in-Bubble + WinPlan at GBS=64 (m=32, DCVLM 8K B20).",
        "model_family": "qwen38_27b",
        "global_batch_size": 64,
        "micro_batch_size": 2,
        "num_workers": 2,
        "iters": 32,
        "env_overrides": {
            **_COMMON_27B_ENV,
            "VB_V2_MICROBATCHES": "32",
        },
    },
    "qwen38-27b-dcvlm-gbs128": {
        "description": "Qwen3.8-27B PP=8 DP=2 online decoupled ViT-in-Bubble + WinPlan at GBS=128 (m=64, DCVLM 8K B20).",
        "model_family": "qwen38_27b",
        "global_batch_size": 128,
        "micro_batch_size": 2,
        "num_workers": 2,
        "iters": 16,
        "env_overrides": {
            **_COMMON_27B_ENV,
            "VB_V2_MICROBATCHES": "64",
        },
    },
    "qwen38-27b-dcvlm-gbs256": {
        "description": "Qwen3.8-27B PP=8 DP=2 online decoupled ViT-in-Bubble + WinPlan at GBS=256 (m=128, 16K P3 S0 guardrail).",
        "model_family": "qwen38_27b",
        "global_batch_size": 256,
        "micro_batch_size": 2,
        "num_workers": 2,
        "iters": 8,
        "env_overrides": {
            **_COMMON_27B_ENV,
            "VB_V2_MICROBATCHES": "128",
            "VB_V2_P3_WIN_MAX_PATCHES": "16000",
        },
    },
    "qwen38-27b-dcvlm-nobubble": {
        "description": "Qwen3.8-27B PP=8 DP=2 zero-bubble WinPlan comparison baseline at GBS=128 (m=64, all bubble caps=0).",
        "model_family": "qwen38_27b",
        "global_batch_size": 128,
        "micro_batch_size": 2,
        "num_workers": 2,
        "iters": 16,
        "env_overrides": {
            **_COMMON_27B_ENV,
            "VB_V2_MICROBATCHES": "64",
            "VB_V2_PRE_CAP_MS": "0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0",
            "VB_V2_AW0_CAP_MS": "0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0",
            "VB_V2_BWD_CAP_MS": "0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0",
            "VB_V2_LATE_BWD_CAP_MS": "0.0",
            "VB_V2_ENABLE_S0_D0": "0",
            "VB_V2_ENABLE_REMOTE_BD": "0",
            "VB_V2_MIN_B_HOOK": "7",
            "VB_V2_P3_WIN_MAX_PATCHES": "16000",
        },
    },
    "qwen35-35b-dcvlm": {
        "description": "Qwen3.5-35B-A3B MoE PP=2 DP=8 EP=8 DeepEP SM60 online decoupled ViT-in-Bubble + WinPlan (GBS=128, DCVLM 8K B20).",
        "model_family": "qwen35_35b_a3b",
        "global_batch_size": 128,
        "micro_batch_size": 8,
        "num_workers": 4,
        "iters": 12,
        "lr": "2e-5",
        "min_lr": "2e-6",
        "vision_recompute_num_layers": 9,
        "env_overrides": {
            "MCCL_GDR_OFF_HOSTS": "",
            "DCVLM_B20_SPLIT": "formal_500",
            "VB_MODE": "own",
            "VB_SYNC": "device",
            "VB_V2_PLANNER": "decoupled_winplan",
            "VB_V2_STAGES": "2",
            "VB_V2_MICROBATCHES": "16",
            "VB_V2_HYBRID_COUPLED_P2": "1",
            "VB_V2_P1_WINPLAN": "1",
            "VB_V2_P3_WINPLAN": "1",
            "VB_V2_P3_TAIL_COUNT": "1",
            "VB_V2_MIN_B_HOOK": "1",
            "VB_V2_PRE_CAP_MS": "0.0,260.0",
            "VB_V2_AW0_CAP_MS": "300.0,0.0",
            "VB_V2_BWD_CAP_MS": "0.0,620.0",
            "VB_V2_LATE_BWD_CAP_MS": "560.0",
            "VB_V2_ASYNC_B_SEND": "1",
            "VB_V2_DECOUPLED_NORC_MAX_PATCHES": "22000",
            "VB_V2_P3_WIN_MAX_PATCHES": "29000",
            "VB_V2_OFFLOAD": "1",
            "VB_V2_OFFLOAD_ACT": "1",
            "VB_V2_OFFLOAD_P2_ACT": "1",
            "VB_V2_OFFLOAD_PARAMS": "1",
            "VB_V2_OFFLOAD_LEAD": "1",
            "VB_V2_CACHE_RELEASE_MODE": "watermark",
            "VB_V2_CACHE_WATERMARK_GB": "79.5",
            "VB_V2_VIT_VARLEN_DIRECT": "1",
            "VB_V2_LOG_TFLOPS": "1",
            "STAGE0_RC_LAYERS": "8",
            "STAGE1_RC_LAYERS": "0",
            "DCVLM_B20_ASYNC_DECODE": "1",
            "DCVLM_B20_ASYNC_WORKERS": "4",
            "DCVLM_PERF_NO_INPUT_AUDIT": "1",
            "DL_PREFETCH": "16",
        },
    },
}


def build_spec(args: argparse.Namespace) -> dict[str, Any]:
    """Build a frozen run_spec dict for the chosen online ViT-in-Bubble preset."""
    preset = PRESETS[args.preset]
    backend = getattr(args, "backend", "musa")
    is_cuda = backend == "cuda"
    is_35b = preset["model_family"] == "qwen35_35b_a3b"
    out = Path(args.output).resolve()
    iters = args.iters if args.iters is not None else int(preset["iters"])
    arm_name = args.arm_name or args.preset.replace("-", "_")
    local_scratch = Path(args.local_scratch) / out.name
    megatron_lm = Path(args.megatron_lm).resolve()

    gbs = int(preset["global_batch_size"])
    mbs = int(preset["micro_batch_size"])
    num_workers = int(preset["num_workers"])
    seq_length = 8192

    pythonpath = [
        str(REPO_ROOT),
        str(REPO_ROOT / "src"),
        str(REPO_ROOT / "scripts" / "training"),
        str(megatron_lm),
        str(QWEN_DIR),
    ]

    hf_model = args.hf_model
    processor_path = args.processor_path
    pretrained_ckpt = args.pretrained_checkpoint
    if is_35b:
        if not processor_path:
            processor_path = hf_model

    env: dict[str, str] = {
        "BD_ITERS": str(iters),
        "BD_PRIVATE_TILELANG_CACHE_DIR": str(out / "cache"),
        "BD_RECORD_MEMORY": "1",
        "BD_STEP_CACHE_RELEASE": "1",
        "DCVLM_ARM": "mimo",
        "DCVLM_B20_NUM_WORKERS": str(num_workers),
        "DCVLM_B20_PACKED_STARTUP": str(out / "packed_startup"),
        "DCVLM_B20_SCHEDULE": "1",
        "DCVLM_CACHE": args.dcvlm_cache,
        "DCVLM_EXIT_INTERVAL": str(iters),
        "DCVLM_PACKED_RUNTIME": "1",
        "DCVLM_RUN": str(out),
        "DCVLM_TAR_ROOT": args.dataset_path,
        "DL": "single",
        "GBS": str(gbs),
        "GDN_HEADS": "32" if is_35b else "48",
        "HF_DATASETS_OFFLINE": "1",
        "HF_ENDPOINT": "https://hf-mirror.com",
        "HF_HOME": args.hf_home,
        "HF_HUB_OFFLINE": "1",
        "HF_MODEL": hf_model,
        "HF_PROC": processor_path,
        "MBS": str(mbs),
        "MCCL_BUFFSIZE": "1048576",
        "MUSA_LAUNCH_BLOCKING": "0",
        "NO_REDUCE_BCAST_OPT": "1",
        "OPT_STATE_BLOCK": "4096",
        "OPT_STATE_DTYPE": "fp16",
        "PP": "2" if is_35b else "8",
        "PYTORCH_MUSA_ALLOC_CONF": "expandable_segments:True",
        "SCH_NMB": str(gbs // mbs),
        "SEQ": str(seq_length),
        "TE_CE_IGNORED_ZERO": "1",
        "TEMP": str(local_scratch / "tmp"),
        "TILELANG_CACHE_DIR": str(out / "cache"),
        "TMP": str(local_scratch / "tmp"),
        "TMPDIR": str(local_scratch / "tmp"),
        "TP": "1",
        "TRITON_CACHE_DIR": str(local_scratch / "triton"),
        "UV_CACHE_DIR": str(local_scratch / "uv"),
        "VB_V2_ENCODE_BARRIER": "first_step",
        "VB_V2_FETCH_BARRIER": "first_step",
        "VITBATCH_DIRECT": "1",
        "VITOFF_LEDGER": "1",
        "VITOFF_MEMDIR": str(out / "memory"),
        "VITROPE_BF16_IO": "1",
        "VIT_HEAD_PAD": "80",
        "STAGERC_HIDDEN": "" if is_35b else "5120",
    }

    if is_35b:
        ep_sms = str(getattr(args, "ep_sms", None) or ("20" if is_cuda else "60"))
        lang_spec = "tp=1,cp=1,pp=2,dp=8,ep=8,rank_offset=0"
        env.update(
            {
                "EP": "8",
                "EP_SMS": ep_sms,
                "LMBS": "1",
                "LANG_SPEC": lang_spec,
                "MIMO_RANKMAP": "pp_node",
            }
        )
        extra_cli = [
            "--lr",
            str(preset.get("lr", "2e-5")),
            "--min-lr",
            str(preset.get("min_lr", "2e-6")),
            "--provider-override",
            "moe_token_dispatcher_type=flex",
            "--provider-override",
            "moe_flex_dispatcher_backend=deepep",
            "--provider-override",
            f"moe_flex_dispatcher_num_sms={ep_sms}",
            "--provider-override",
            "moe_router_fusion=False",
        ]
    else:
        lang_spec = "tp=1,cp=1,pp=8,dp=2,rank_offset=0"
        env.update(
            {
                "LANG_SPEC": lang_spec,
                "STAGE0_RC_LAYERS": "7",
                "STAGE1_RC_LAYERS": "6",
                "STAGE2_RC_LAYERS": "6",
                "STAGE3_RC_LAYERS": "5",
                "STAGE4_RC_LAYERS": "4",
                "STAGE5_RC_LAYERS": "4",
                "STAGE6_RC_LAYERS": "1",
                "STAGE7_RC_LAYERS": "0",
            }
        )
        extra_cli = [
            "--provider-override",
            "pipeline_model_parallel_layout=Ettttttt|tttttttt|tttttttt|tttttttt|tttttttt|ttttttttt|ttttttttt|tttttttL",
            "--provider-override",
            "hidden_dropout=0.0",
            "--provider-override",
            "attention_dropout=0.0",
        ]

    env.update(preset["env_overrides"])

    if is_cuda:
        for musa_key in (
            "BD_PRIVATE_TILELANG_CACHE_DIR",
            "DCVLM_B20_PACKED_STARTUP",
            "MCCL_BUFFSIZE",
            "MCCL_GDR_OFF_HOSTS",
            "MUSA_LAUNCH_BLOCKING",
            "PYTORCH_MUSA_ALLOC_CONF",
            "TILELANG_CACHE_DIR",
            "VITBATCH_DIRECT",
            "VITROPE_BF16_IO",
            "VB_V2_VIT_VARLEN_DIRECT",
        ):
            env.pop(musa_key, None)
        cuda_opt_dtype = getattr(args, "opt_state_dtype", None)
        if cuda_opt_dtype is None:
            cuda_opt_dtype = ""
        env.update(
            {
                "VB_BACKEND": "cuda",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                "CUDA_DEVICE_MAX_CONNECTIONS": "1",
                "OPT_STATE_DTYPE": cuda_opt_dtype,
                "OPT_FOREACH_SCALE": "1" if cuda_opt_dtype == "fp16" else "0",
                "TE_CE_IGNORED_ZERO": "0",
                "VIT_HEAD_PAD": "0",
                "VIT_PATCH_EMBED_LINEAR": "0",
                "VIT_SPAN_CACHE": "0",
                "VB_PACKED_GDN_WARMUP": "0",
                "VB_V2_CACHE_WATERMARK_GB": "88.0",
            }
        )

    if args.trace_step is not None:
        env["TRACE_ON"] = "1"
        env["DCVLM_TRACE_STEP"] = str(args.trace_step)
        env["DCVLM_TRACE_LOCAL"] = str(local_scratch / "traces")

    vision_rc_layers = int(preset.get("vision_recompute_num_layers", 9))
    arguments = [
        str(VIT_BUBBLE_ROOT / "entry.py"),
        "--hf-model",
        hf_model,
        "--processor-path",
        processor_path,
        "--pretrained-checkpoint",
        pretrained_ckpt,
        "--dataset-path",
        args.dataset_path,
        "--schema-adapter",
        "video_frames_qa",
        "--seq-length",
        str(seq_length),
        "--pad-to-seq-length",
        "true",
        "--train-iters",
        "500",
        "--global-batch-size",
        str(gbs),
        "--micro-batch-size",
        str(mbs),
        "--seed",
        "1234",
        "--log-interval",
        "1",
        "--dataloader-type",
        "single",
        "--num-workers",
        str(num_workers),
        "--experiment-root",
        str(out),
        "--run-name",
        arm_name,
        "--checkpoint-dir",
        str(out / "disabled-checkpoints"),
        "--checkpoint-interval",
        "250",
        "--component",
        f"language={lang_spec}",
        "--component",
        "images=tp=1,dp=16,rank_offset=0",
        "--dataloader-start-method",
        "spawn",
        "--recompute-granularity",
        "full",
        "--recompute-method",
        "uniform",
        "--recompute-num-layers",
        "1",
        "--vision-recompute-granularity",
        "full",
        "--vision-recompute-num-layers",
        str(vision_rc_layers),
        "--provider-override",
        "sequence_parallel=False",
        "--provider-override",
        "cross_entropy_fusion_impl=te",
        *extra_cli,
    ]

    python_bin = args.python_bin or ("python3" if is_cuda else sys.executable)
    env_script = "" if is_cuda else (args.env_script or "")

    return {
        "preset": args.preset,
        "backend": backend,
        "description": preset["description"],
        "master_addr": args.master_addr,
        "master_port": args.master_port,
        "bridge": str(REPO_ROOT),
        "megatron_lm": str(megatron_lm),
        "python_bin": python_bin,
        "env_script": env_script,
        "output": str(out),
        "pythonpath": pythonpath,
        "environment": env,
        "arguments": arguments,
    }


def parse_args() -> argparse.Namespace:
    """Parse CLI options for ViT-in-Bubble run preparation."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--preset", choices=sorted(PRESETS), required=True)
    p.add_argument(
        "--backend",
        choices=("musa", "cuda"),
        default="musa",
        help="Target accelerator stack (default: musa for MTT S5000; cuda for NVIDIA H20/Hopper).",
    )
    p.add_argument(
        "--opt-state-dtype",
        choices=("", "fp16", "fp32"),
        default=None,
        help="Override optimizer state dtype on CUDA (default: '' standard FP32 Adam on CUDA, fp16 on MUSA).",
    )
    p.add_argument(
        "--ep-sms",
        type=int,
        default=None,
        help="Override DeepEP SM count for MoE presets (default: 60 on MUSA, 20 on CUDA).",
    )
    p.add_argument(
        "--output",
        required=True,
        help="New non-existent output directory for this run.",
    )
    p.add_argument("--master-addr", default="10.20.35.20")
    p.add_argument("--master-port", type=int, default=36920)
    p.add_argument(
        "--iters",
        type=int,
        default=None,
        help="Override executed step count (BD_ITERS).",
    )
    p.add_argument("--arm-name", default=None)
    p.add_argument(
        "--trace-step",
        type=int,
        default=None,
        help="Optional step number to capture torch profiler trace.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print generated run_spec.json without creating files.",
    )
    p.add_argument(
        "--local-scratch",
        default=os.environ.get("LOCAL_SCRATCH", "/tmp/vit_bubble_runs"),
    )
    p.add_argument("--python-bin", default=os.environ.get("PYTHON_BIN", sys.executable))
    p.add_argument(
        "--env-script",
        default=os.environ.get("VB_ENV_SCRIPT", ""),
    )
    p.add_argument("--megatron-lm", default=str(DEFAULT_MEGATRON_LM))
    p.add_argument("--hf-home", default=os.environ.get("HF_HOME", ""))
    p.add_argument("--hf-model", default=os.environ.get("HF_MODEL", ""))
    p.add_argument("--processor-path", default=os.environ.get("HF_PROC", ""))
    p.add_argument(
        "--pretrained-checkpoint",
        default=os.environ.get("PRETRAINED_CKPT", ""),
    )
    p.add_argument("--dataset-path", default=os.environ.get("DATASET_ROOT", ""))
    p.add_argument(
        "--dcvlm-cache",
        default=os.environ.get("DCVLM_CACHE", ""),
    )
    return p.parse_args()


def main() -> None:
    """Generate a frozen run_spec.json directory for the chosen preset."""
    args = parse_args()
    spec = build_spec(args)
    if args.dry_run:
        print(json.dumps(spec, indent=2))
        return

    out = Path(spec["output"])
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {out}")
    out.mkdir(parents=True, exist_ok=False)
    if spec.get("backend", "musa") == "musa":
        # packed_startup is created on demand by musa_ops.packed_warmup
        (out / "cache").mkdir(parents=True, exist_ok=True)
    if spec["environment"].get("TRACE_ON") == "1":
        (out / "traces").mkdir(parents=True, exist_ok=True)

    (out / "run_spec.json").write_text(json.dumps(spec, indent=2) + "\n")
    print(f"PREPARED {args.preset} -> {out / 'run_spec.json'}")


if __name__ == "__main__":
    main()
