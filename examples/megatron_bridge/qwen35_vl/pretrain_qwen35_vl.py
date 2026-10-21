#!/usr/bin/env python3
"""Qwen3.5-VL LLaVA-Pretrain on Megatron-Bridge 0.4.2 with training-musa-adaptor.

The adaptor is activated explicitly (``install()``) before torch or Megatron is imported, so this
works in an image where the package is only on PYTHONPATH and its automatic channel is off.

This dedicated entry defaults to the local Qwen3.5-4B checkpoint, TP2/PP1 and BF16.
AutoBridge reads the architecture from MODEL_PATH or --model-path, including the
Qwen3.5 MoE variant. The ConfigContainer uses public Bridge APIs and the same VLM
data/forward-step interface as the Qwen3-VL example; no Bridge source is modified.

Data semantics are Bridge's own (PreloadedVLMConversationProvider + qwen2_5_collate_fn):
loss on assistant tokens only, image pixels clamped to [256, 1280] * 28 * 28.

Two environment gaps are bridged here, before Bridge is imported: nvidia-resiliency-ext is
not installed (_stub_nvrx_inprocess) and Megatron-Core 0.19 changed a helper's signature
(_default_is_hybrid_cp).

Any trailing ``key=value`` arguments are Hydra-style overrides applied last, e.g.
``train.train_iters=20 optimizer.optimizer_offload_fraction=0.6``.
"""

import argparse
import collections
import importlib
import os
import sys
import types

# torch_musa 2.7.1 supports eager Triton/TileLang, not the Inductor path reached
# by Core's @jit_fuser helpers. Keep direct Python and shell launches consistent.
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import training_musa_adaptor as tma  # noqa: E402

tma.install()  # register the patches; each one applies when its target module is imported


def _stub_nvrx_inprocess() -> None:
    """Let Bridge's training entry import without nvidia-resiliency-ext.

    ``megatron/bridge/training/pretrain.py`` imports ``nvidia_resiliency_ext.inprocess.CallWrapper``
    unconditionally, but uses it only as a type annotation unless ``inprocess_restart`` is
    enabled. nvrx 0.6 (what Megatron-Core 0.19 accepts) needs glibc 2.39 and is not installed
    here, so a real install is left alone and only a missing one is replaced by this stub.
    """
    try:
        importlib.import_module("nvidia_resiliency_ext.inprocess")
        return
    except ImportError:
        pass
    if "nvidia_resiliency_ext" not in sys.modules:
        try:
            importlib.import_module("nvidia_resiliency_ext")
        except ImportError:
            sys.modules["nvidia_resiliency_ext"] = types.ModuleType(
                "nvidia_resiliency_ext"
            )
    stub = types.ModuleType("nvidia_resiliency_ext.inprocess")

    class CallWrapper:  # annotation-only placeholder
        pass

    stub.CallWrapper = CallWrapper
    stub.__qwen35_vl_llava_stub__ = True
    sys.modules[stub.__name__] = stub
    setattr(sys.modules["nvidia_resiliency_ext"], "inprocess", stub)


def _default_is_hybrid_cp() -> None:
    """Bridge 0.4.2 calls Megatron-Core 0.17's ``get_batch_on_this_cp_rank(batch, cp_group=...)``.

    Megatron-Core 0.19 made ``is_hybrid_cp`` a required positional argument, so every Bridge
    forward step (qwen3_vl_step, gpt_step, llava_step, utils/common_utils) raises TypeError on
    its first batch. ``is_hybrid_cp=False`` is the 0.17 behaviour. The wrapper is installed on
    ``megatron.core.utils`` before any Bridge module binds the name, and only when the running
    Megatron-Core actually requires the argument.
    """
    import functools
    import inspect

    import megatron.core.utils as mcore_utils

    original = mcore_utils.get_batch_on_this_cp_rank
    param = inspect.signature(original).parameters.get("is_hybrid_cp")
    if param is None or param.default is not inspect.Parameter.empty:
        return

    @functools.wraps(original)
    def get_batch_on_this_cp_rank(batch, *args, **kwargs):
        if not args:
            kwargs.setdefault("is_hybrid_cp", False)
        return original(batch, *args, **kwargs)

    mcore_utils.get_batch_on_this_cp_rank = get_batch_on_this_cp_rank


_stub_nvrx_inprocess()
_default_is_hybrid_cp()

import torch  # noqa: E402
from megatron.bridge import AutoBridge  # noqa: E402
from megatron.bridge.data.vlm_datasets.preloaded_provider import (  # noqa: E402
    PreloadedVLMConversationProvider,
)
from megatron.bridge.models.qwen_vl.qwen3_vl_step import forward_step  # noqa: E402
from megatron.bridge.recipes.common import _sft_common_vlm  # noqa: E402
from megatron.bridge.recipes.utils.optimizer_utils import (  # noqa: E402
    distributed_fused_adam_with_cosine_annealing,
)
from megatron.bridge.training.mixed_precision import bf16_mixed  # noqa: E402
from megatron.bridge.training.pretrain import pretrain  # noqa: E402
from megatron.bridge.training.utils.omegaconf_utils import (  # noqa: E402
    process_config_with_overrides,
)
from megatron.core.transformer.enums import AttnBackend  # noqa: E402


def str2bool(value: str) -> bool:
    lowered = str(value).lower()
    if lowered in ("1", "true", "yes", "on"):
        return True
    if lowered in ("0", "false", "no", "off"):
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean, got {value!r}")


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    # Model / data
    p.add_argument(
        "--model-path",
        default=os.environ.get("MODEL_PATH") or "/ipfs/models/Qwen3.5-4B",
        help="local HF checkpoint (default: MODEL_PATH or /ipfs/models/Qwen3.5-4B)",
    )
    p.add_argument(
        "--load-hf-weights",
        type=str2bool,
        default=True,
        help="load the HF checkpoint weights (default); false builds the same "
        "architecture with random initialization to pretrain from scratch",
    )
    p.add_argument(
        "--train-data-path",
        required=True,
        help="LLaVA JSON (blip_laion_cc_sbu_558k.json)",
    )
    p.add_argument("--image-folder", required=True)
    p.add_argument("--output-path", required=True)
    p.add_argument("--seq-length", type=int, default=2048)
    p.add_argument("--dataloader-num-workers", type=int, default=8)
    # Schedule
    p.add_argument("--train-iters", type=int, default=20)
    p.add_argument("--micro-batch-size", type=int, default=2)
    p.add_argument("--global-batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--min-lr", type=float, default=1e-6)
    p.add_argument("--lr-warmup-iters", type=int, default=10)
    p.add_argument("--lr-decay-iters", type=int, default=None)
    p.add_argument("--save-interval", type=int, default=1000)
    p.add_argument("--manual-gc-interval", type=int, default=100)
    p.add_argument("--seed", type=int, default=1234)
    # Parallelism
    p.add_argument("--tp", type=int, default=2)
    p.add_argument("--pp", type=int, default=1)
    p.add_argument("--cp", type=int, default=1)
    p.add_argument("--sequence-parallel", type=str2bool, default=False)
    p.add_argument(
        "--first-pp-layers",
        type=int,
        default=None,
        help="decoder layers on the first PP stage",
    )
    p.add_argument(
        "--last-pp-layers",
        type=int,
        default=None,
        help="decoder layers on the last PP stage",
    )
    # Freezing (LLaVA-Pretrain in the ms-swift reference trains everything)
    p.add_argument("--freeze-llm", type=str2bool, default=False)
    p.add_argument("--freeze-vit", type=str2bool, default=False)
    p.add_argument("--freeze-aligner", type=str2bool, default=False)
    # Kernels / memory
    p.add_argument(
        "--attention-backend",
        default="flash",
        choices=["flash", "fused", "unfused", "local", "auto"],
    )
    p.add_argument(
        "--recompute-granularity", default="full", choices=["full", "selective", "none"]
    )
    p.add_argument(
        "--recompute-method", default="uniform", choices=["uniform", "block"]
    )
    p.add_argument("--recompute-num-layers", type=int, default=1)
    # Optimizer
    p.add_argument("--use-precision-aware-optimizer", type=str2bool, default=True)
    p.add_argument("--optimizer-cpu-offload", type=str2bool, default=True)
    p.add_argument("--optimizer-offload-fraction", type=float, default=0.4)
    p.add_argument("--save-optim", type=str2bool, default=False)
    # Precision
    p.add_argument("--fp8", type=str2bool, default=False)
    p.add_argument("--fp8-format", default="hybrid")
    p.add_argument("--fp8-recipe", default="delayed")
    p.add_argument("--fp8-amax-history-len", type=int, default=1)
    p.add_argument("--fp8-amax-compute-algo", default="most_recent")
    p.add_argument("--fp8-param-gather", type=str2bool, default=False)
    return p.parse_known_args()


def build_config(args: argparse.Namespace):
    cfg = _sft_common_vlm()

    # ---- model: architecture from the local HF config; HF weights are loaded before the DDP
    # wrap unless --load-hf-weights=false (random initialization, pretraining from scratch) ----
    bridge = AutoBridge.from_hf_pretrained(args.model_path)
    model = bridge.to_megatron_provider(load_weights=args.load_hf_weights)
    model.seq_length = args.seq_length
    model.tensor_model_parallel_size = args.tp
    model.pipeline_model_parallel_size = args.pp
    model.pipeline_dtype = torch.bfloat16 if args.pp > 1 else None
    model.virtual_pipeline_model_parallel_size = None
    model.context_parallel_size = args.cp
    model.sequence_parallel = args.sequence_parallel
    if args.pp > 1:
        model.num_layers_in_first_pipeline_stage = args.first_pp_layers
        model.num_layers_in_last_pipeline_stage = args.last_pp_layers
    model.freeze_language_model = args.freeze_llm
    model.freeze_vision_model = args.freeze_vit
    model.freeze_vision_projection = args.freeze_aligner
    model.transformer_impl = "transformer_engine"
    model.attention_backend = AttnBackend[args.attention_backend]
    model.cross_entropy_loss_fusion = True
    model.cross_entropy_fusion_impl = "native"
    if args.recompute_granularity == "none":
        model.recompute_granularity = None
    else:
        model.recompute_granularity = args.recompute_granularity
        if args.recompute_granularity == "full":
            model.recompute_method = args.recompute_method
            model.recompute_num_layers = args.recompute_num_layers
    cfg.model = model

    # ---- data: Bridge's LLaVA-JSON provider, read in file order (sequential sampler) ----
    cfg.dataset = PreloadedVLMConversationProvider(
        seq_length=args.seq_length,
        hf_processor_path=args.model_path,
        train_data_path=args.train_data_path,
        image_folder=args.image_folder,
        dataloader_type="single",
        num_workers=args.dataloader_num_workers,
        data_sharding=True,
        pin_memory=True,
        persistent_workers=False,
        pack_sequences_in_batch=False,
    )

    # ---- schedule ----
    cfg.train.train_iters = args.train_iters
    cfg.train.global_batch_size = args.global_batch_size
    cfg.train.micro_batch_size = args.micro_batch_size
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = args.manual_gc_interval
    cfg.train.manual_gc_eval = True
    cfg.validation.eval_iters = (
        0  # no validation split, as in the reference (split_dataset_ratio=0)
    )
    cfg.rng.seed = args.seed

    # ---- optimizer ----
    opt, sched = distributed_fused_adam_with_cosine_annealing(
        lr_warmup_iters=args.lr_warmup_iters,
        lr_decay_iters=args.lr_decay_iters or args.train_iters,
        max_lr=args.lr,
        min_lr=args.min_lr,
    )
    opt.use_precision_aware_optimizer = args.use_precision_aware_optimizer
    opt.main_grads_dtype = torch.float32
    opt.main_params_dtype = torch.float32
    opt.exp_avg_dtype = torch.float32
    opt.exp_avg_sq_dtype = torch.float32
    opt.optimizer_cpu_offload = args.optimizer_cpu_offload
    opt.optimizer_offload_fraction = (
        args.optimizer_offload_fraction if args.optimizer_cpu_offload else 0.0
    )
    cfg.optimizer = opt
    cfg.scheduler = sched
    cfg.ddp.grad_reduce_in_fp32 = True

    # ---- precision ----
    mp = bf16_mixed()
    if args.fp8:
        mp.fp8 = args.fp8_format
        mp.fp8_recipe = args.fp8_recipe
        mp.fp8_margin = 0
        mp.fp8_amax_history_len = args.fp8_amax_history_len
        mp.fp8_amax_compute_algo = args.fp8_amax_compute_algo
        mp.fp8_param_gather = args.fp8_param_gather
    cfg.mixed_precision = mp

    # ---- checkpoint / logging ----
    ckpt_dir = f"{args.output_path}/checkpoints"
    cfg.checkpoint.save = ckpt_dir
    cfg.checkpoint.load = (
        ckpt_dir  # resumes if a checkpoint exists, else from HF weights or random init
    )
    cfg.checkpoint.pretrained_checkpoint = None
    cfg.checkpoint.save_interval = args.save_interval
    cfg.checkpoint.save_optim = args.save_optim
    cfg.checkpoint.ckpt_format = "torch_dist"
    cfg.logger.log_interval = 1
    cfg.logger.tensorboard_dir = f"{args.output_path}/tb_logs"
    return cfg


def main() -> None:
    args, overrides = parse_args()
    cfg = build_config(args)
    cfg = process_config_with_overrides(cfg, cli_overrides=overrides or None)
    stubbed = getattr(
        sys.modules.get("nvidia_resiliency_ext.inprocess"),
        "__qwen35_vl_llava_stub__",
        False,
    )
    if stubbed and cfg.inprocess_restart is not None and cfg.inprocess_restart.enabled:
        raise RuntimeError(
            "inprocess_restart needs a real nvidia-resiliency-ext install"
        )
    if cfg.model.seq_length != cfg.dataset.seq_length:
        cfg.model.seq_length = cfg.dataset.seq_length
    if os.environ.get("RANK", "0") == "0":  # in-process proof that the adaptor is live
        counts = collections.Counter(r["status"] for r in tma.report()["patches"])
        print(
            f"[training-musa-adaptor] patch status before training: {dict(counts)}",
            flush=True,
        )
    pretrain(config=cfg, forward_step_func=forward_step)


if __name__ == "__main__":
    main()
