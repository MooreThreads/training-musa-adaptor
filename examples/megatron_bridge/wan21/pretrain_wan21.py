#!/usr/bin/env python3
"""Train a randomly initialized Wan2.1-14B with Bridge 0.7.1 on MUSA."""

import argparse
import os
from collections import Counter
from pathlib import Path

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import training_musa_adaptor as tma  # noqa: E402

tma.install()

import torch  # noqa: E402
from megatron.bridge.diffusion.models.wan.wan_layer_spec import (  # noqa: E402
    WanLayerWithAdaLN,
)
from megatron.bridge.diffusion.models.wan.wan_step import WanForwardStep  # noqa: E402
from megatron.bridge.diffusion.recipes.wan.wan import (  # noqa: E402
    wan_14b_pretrain_config,
)
from megatron.bridge.training.callbacks import Callback  # noqa: E402
from megatron.bridge.training.pretrain import pretrain  # noqa: E402
from megatron.bridge.training.utils.omegaconf_utils import (  # noqa: E402
    process_config_with_overrides,
)
from megatron.core import parallel_state as ps  # noqa: E402
from megatron.core.transformer.enums import AttnBackend  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument(
        "--dataset-path", default="/mnt/his_test/OpenVid-1M-sample/prepared_dataset_wds"
    )
    p.add_argument("--mock", action="store_true")
    p.add_argument("--output-path", type=Path, required=True)
    p.add_argument("--train-iters", type=int, default=20)
    p.add_argument("--global-batch-size", type=int, default=2)
    p.add_argument("--micro-batch-size", type=int, default=1)
    p.add_argument("--seq-length", type=int, default=40000)
    p.add_argument("--packing-buffer-size", type=int, default=200)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--tp", type=int)
    p.add_argument("--pp", type=int, default=1)
    p.add_argument("--cp", type=int, default=4)
    p.add_argument("--sequence-parallel", action=argparse.BooleanOptionalAction)
    p.add_argument("--mfsdp-v2", action="store_true")
    p.add_argument(
        "--recompute-granularity", choices=("full", "selective", "none"), default="full"
    )
    p.add_argument(
        "--recompute-method", choices=("uniform", "block"), default="uniform"
    )
    p.add_argument("--recompute-num-layers", type=int, default=1)
    p.add_argument("--qkv-format", choices=("thd", "sbhd"), default="thd")
    p.add_argument(
        "--bias-activation-fusion", action=argparse.BooleanOptionalAction, default=False
    )
    p.add_argument(
        "--apply-rope-fusion", action=argparse.BooleanOptionalAction, default=True
    )
    p.add_argument(
        "--gradient-accumulation-fusion",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    p.add_argument("--save-interval", type=int, default=0)
    p.add_argument("overrides", nargs="*", metavar="key=value")
    return p.parse_args()


def build_config(args):
    cfg = wan_14b_pretrain_config()
    model = cfg.model
    model.tensor_model_parallel_size = (
        args.tp if args.tp is not None else (1 if args.mfsdp_v2 else 2)
    )
    model.pipeline_model_parallel_size = args.pp
    model.context_parallel_size = args.cp
    model.sequence_parallel = (
        not args.mfsdp_v2 if args.sequence_parallel is None else args.sequence_parallel
    )
    model.recompute_granularity = (
        None if args.recompute_granularity == "none" else args.recompute_granularity
    )
    model.recompute_method = (
        args.recompute_method if model.recompute_granularity == "full" else None
    )
    model.recompute_num_layers = (
        args.recompute_num_layers if model.recompute_granularity == "full" else None
    )
    model.attention_backend = AttnBackend.flash
    model.qkv_format = args.qkv_format
    model.bias_activation_fusion = args.bias_activation_fusion
    model.apply_rope_fusion = args.apply_rope_fusion
    model.gradient_accumulation_fusion = args.gradient_accumulation_fusion
    model.bf16 = cfg.optimizer.bf16 = True
    model.params_dtype = torch.bfloat16
    model.seq_length = cfg.dataset.seq_length = args.seq_length
    cfg.dataset.path = None if args.mock else args.dataset_path
    cfg.dataset.packing_buffer_size = args.packing_buffer_size
    cfg.dataset.num_workers = args.num_workers
    cfg.train.global_batch_size = cfg.dataset.global_batch_size = args.global_batch_size
    cfg.train.micro_batch_size = cfg.dataset.micro_batch_size = args.micro_batch_size
    cfg.train.train_iters = args.train_iters
    cfg.train.eval_iters = (
        None  # The recipe also sets the deprecated TrainingConfig field.
    )
    cfg.validation.eval_iters = 0
    cfg.logger.log_interval = 1
    out = args.output_path.resolve()
    if out.is_relative_to(Path(__file__).resolve().parents[3]):
        raise ValueError("Choose an --output-path outside the adaptor repository")
    cfg.logger.tensorboard_dir = str(out / "tb_logs")
    if args.save_interval < 0:
        raise ValueError("--save-interval must be nonnegative")
    cfg.checkpoint.save = str(out / "checkpoints") if args.save_interval else None
    cfg.checkpoint.load = None
    cfg.checkpoint.pretrained_checkpoint = None
    cfg.checkpoint.save_interval = args.save_interval or None

    if args.mfsdp_v2:
        cfg.ddp.use_megatron_fsdp = cfg.dist.use_megatron_fsdp = True
        cfg.ddp.megatron_fsdp_version = 2
        cfg.ddp.data_parallel_sharding_strategy = "optim_grads_params"
        cfg.ddp.use_distributed_optimizer = cfg.optimizer.use_distributed_optimizer = (
            False
        )
        cfg.ddp.nccl_ub = False
        # Gather the current unit on demand when CP and FSDP share the eight devices.
        cfg.ddp.suggested_communication_unit_size = 0
        cfg.checkpoint.ckpt_format = "fsdp_dtensor"

    cfg = process_config_with_overrides(cfg, cli_overrides=args.overrides)
    # Both the Bridge schedule and the external Energon loader consume these settings.
    keys = {item.partition("=")[0] for item in args.overrides}
    for section, field in (
        ("model", "seq_length"),
        ("train", "global_batch_size"),
        ("train", "micro_batch_size"),
    ):
        owner = getattr(cfg, section)
        if f"dataset.{field}" in keys and f"{section}.{field}" not in keys:
            setattr(owner, field, getattr(cfg.dataset, field))
        elif f"dataset.{field}" not in keys:
            setattr(cfg.dataset, field, getattr(owner, field))
        if getattr(owner, field) != getattr(cfg.dataset, field):
            raise ValueError(f"Conflicting {section}.{field} and dataset.{field}")
    cfg.dataset.sequence_length = cfg.dataset.seq_length
    if cfg.checkpoint.pretrained_checkpoint is not None:
        raise ValueError("This example initializes Wan2.1-14B from scratch")
    for path in (cfg.logger.tensorboard_dir, cfg.checkpoint.save):
        if path and Path(path).resolve().is_relative_to(
            Path(__file__).resolve().parents[3]
        ):
            raise ValueError(
                f"Training outputs must be outside the adaptor repository: {path}"
            )
    if args.mfsdp_v2:
        if not (
            cfg.dist.use_megatron_fsdp
            and cfg.ddp.use_megatron_fsdp
            and cfg.ddp.megatron_fsdp_version == 2
        ):
            raise ValueError(
                "--mfsdp-v2 requires both FSDP switches and megatron_fsdp_version=2"
            )
        if (
            model.tensor_model_parallel_size != 1
            or model.pipeline_model_parallel_size != 1
            or model.sequence_parallel
        ):
            raise ValueError("--mfsdp-v2 requires TP=PP=1 and sequence_parallel=False")
        if (
            cfg.ddp.nccl_ub
            or model.gradient_accumulation_fusion
            or os.getenv("CUDA_DEVICE_MAX_CONNECTIONS") == "1"
        ):
            raise ValueError(
                "MFSDPv2 on MUSA requires nccl_ub=False, gradient_accumulation_fusion=False and CUDA_DEVICE_MAX_CONNECTIONS unset or >1"
            )
    return cfg


def report_patches():
    records = tma.report()["patches"]
    counts = dict(Counter(r["status"] for r in records))
    selected = {
        r["id"]: r["status"]
        for r in records
        if r["id"]
        in {
            "megatron.bridge.wan.packed-offsets.te220",
            "megatron.fsdp.v2-context.musa",
            "megatron.optimizer.tensor-clip-coefficient",
            "megatron.fsdp.premul-sum.device-prescale.core20",
        }
    }
    print(f"[adaptor] patches={counts} selected={selected}", flush=True)


class WanRunAudit(Callback):
    def on_train_start(self, context):
        if torch.distributed.get_rank() == 0:
            report_patches()
            if context.state.cfg.ddp.use_megatron_fsdp:
                from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.module import (
                    FsdpModule,
                )

                layers = [
                    m
                    for m in context.model[0].modules()
                    if isinstance(m, WanLayerWithAdaLN)
                ]
                count = sum(isinstance(m, FsdpModule) for m in layers)
                size = ps.get_data_parallel_world_size(with_context_parallel=True)
                print(
                    f"[wan] MFSDPv2 WanLayerWithAdaLN units={count}/{len(layers)} dp_cp={size}",
                    flush=True,
                )
                if count != context.state.cfg.model.num_layers:
                    raise RuntimeError(
                        "MFSDPv2 did not shard every Wan transformer layer"
                    )
                from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.parameter_group import (
                    get_containing_parameter_group,
                )

                groups = {
                    get_containing_parameter_group(p)
                    for layer in layers
                    for p in layer.parameters()
                    if p.requires_grad
                }
                for group in groups:
                    if group is None or group.mesh.size() != size:
                        raise RuntimeError(
                            "Wan layer parameter is outside the expected dp_cp mesh"
                        )
                layouts = {
                    (
                        str(g.model_weight.placements),
                        str(g.main_grad.placements),
                        str(g.main_weight.placements),
                    )
                    for g in groups
                }
                print(
                    f"[wan] layer_parameter_groups={len(groups)} mesh_size={size} "
                    f"placements(model_weight,main_grad,main_weight)={sorted(layouts)}",
                    flush=True,
                )
        if (
            ps.get_context_parallel_rank() == 0
            and ps.get_tensor_model_parallel_rank() == 0
        ):
            # WanAdapter has already split x over CP. Inspect shape without synchronizing the device.
            def log_packed_length(_module, _args, kwargs):
                tokens = kwargs["x"].shape[0] * ps.get_context_parallel_world_size()
                print(
                    f"[wan] dp_rank={ps.get_data_parallel_rank()} packed_video_tokens={tokens}",
                    flush=True,
                )

            context.model[0].register_forward_pre_hook(
                log_packed_length, with_kwargs=True
            )

    def on_train_end(self, context):
        print(
            f"[wan] rank={torch.distributed.get_rank()} peak_allocated_bytes={torch.musa.max_memory_allocated()}",
            flush=True,
        )


def main():
    cfg = build_config(parse_args())
    m = cfg.model
    if os.environ.get("RANK", "0") == "0":
        report_patches()
        print(
            f"[wan] tp={m.tensor_model_parallel_size} pp={m.pipeline_model_parallel_size} cp={m.context_parallel_size} "
            f"sp={m.sequence_parallel} mfsdp_v2={cfg.ddp.use_megatron_fsdp and cfg.ddp.megatron_fsdp_version == 2} "
            f"data={cfg.dataset.path or 'mock'} gbs={cfg.train.global_batch_size} mbs={cfg.train.micro_batch_size} "
            f"seq_length={m.seq_length} recompute={m.recompute_granularity}/{m.recompute_method}/{m.recompute_num_layers} "
            f"params_dtype={m.params_dtype} qkv={m.qkv_format} bias_fusion={m.bias_activation_fusion} "
            f"rope_fusion={m.apply_rope_fusion} grad_acc_fusion={m.gradient_accumulation_fusion}",
            flush=True,
        )
    pretrain(
        config=cfg,
        forward_step_func=WanForwardStep(mode="pretrain"),
        callbacks=[WanRunAudit()],
    )


if __name__ == "__main__":
    main()
