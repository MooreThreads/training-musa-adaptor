#!/usr/bin/env python3
"""Qwen3-30B-A3B pretraining on pure Megatron-Core 0.20.1 with training-musa-adaptor.

Tuned single-node 8 × MTT S5000 configuration (pure BF16, 100% FP32 Adam optimizer
states, zero activation recomputation) using upstream Megatron-LM ``pretrain_gpt.py``
directly (same entry point as the original baseline reproduction). Supports both the
strictly aligned 4K / GBS 64 baseline preset and the relaxed 8K / GBS 256 high-throughput
preset:

- Parallelism: TP=1, PP=1, EP=8, ETP=1, CP=1, MBS=1 (zero pipeline bubble).
- MoE dispatch: native Megatron-Core ``alltoall`` over MCCL (zero external
  DeepEP/mtshmem dependency, verified race-free across multi-run 25-step tests).
- MoE compute: example-local zero-copy MATE BF16 grouped GEMM (``--mate-grouped-gemm``)
  using ``torch.as_strided`` 3D views of Megatron DDP's ``weight0..weight{E-1}`` and
  FP32 ``main_grad``, folding DDP reverse-expert order into AllToAll's chunk-sort
  indices (zero extra copies, preserving ``dp_reshardable`` checkpoint compatibility).
- Memory: precision-aware FP32 Adam (``exp_avg`` / ``exp_avg_sq`` FP32 with lossless
  int16 ``master_param`` remainders) paired with an 8-stage race-free asynchronous
  optimizer state host swap (100% of ``exp_avg``/``exp_avg_sq``/``master_param``)
  plus optional sequence-chunked LM head checkpointing (``--head-chunks``) so all
  48 layers run without activation recomputation at both 4K and 8K.
- Native fusions: TE ``--moe-router-fusion``, ``--moe-permute-fusion``,
  ``--cross-entropy-loss-fusion --cross-entropy-fusion-impl te``,
  ``--no-bias-dropout-fusion`` (dropout=0), ``--no-create-attention-mask-in-dataloader``.

The adaptor is activated explicitly (``tma.install()``) before torch or Megatron is
imported. Wrapper-specific flags (``--megatron-lm-path``, ``--hf-model-path``,
``--load-hf-weights``, ``--head-chunks``, ``--async-mv-swap-frac``,
``--async-swap-keys``, etc.) are parsed first; all remaining flags are forwarded
verbatim to ``<megatron-lm-path>/pretrain_gpt.py``.
"""

from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import os
import re
import runpy
import sys
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import training_musa_adaptor as tma

tma.install()

import torch  # noqa: E402


def _bind_numa_affinity() -> None:
    """Bind workers 0-3 to NUMA 0 and workers 4-7 to NUMA 1 on 8-GPU hosts."""
    local_rank_env = os.environ.get("LOCAL_RANK")
    if local_rank_env is None:
        return
    local = int(local_rank_env)
    start = (local // 4) * 32 + (local % 4) * 8
    cores = set(range(start, start + 8)) | set(range(start + 64, start + 72))
    avail = os.sched_getaffinity(0)
    if avail & cores:
        os.sched_setaffinity(0, avail & cores)


@torch.no_grad()
def _load_hf_weights(model: torch.nn.Module, groups, model_path: Path) -> None:
    """Load local Qwen3-30B-A3B HF safetensors shards into a Megatron GPTModel."""
    from safetensors import safe_open

    index_path = model_path / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"HF safetensors index not found: {index_path}")
    weight_map = json.loads(index_path.read_text())["weight_map"]

    trcfg = model.config
    tp, tr = groups.tp.size(), groups.tp.rank()
    ep, er = groups.ep.size(), groups.ep.rank()
    etp, etr = groups.expt_tp.size(), groups.expt_tp.rank()
    ngroups = int(trcfg.num_query_groups)
    hidden = int(trcfg.hidden_size)
    num_experts = int(trcfg.num_moe_experts)
    moe_ffn = int(trcfg.moe_ffn_hidden_size)
    if ngroups % tp != 0 or num_experts % ep != 0 or moe_ffn % etp != 0:
        raise ValueError(
            f"Incompatible sharding: ngroups={ngroups}/tp={tp}, "
            f"experts={num_experts}/ep={ep}, moe_ffn={moe_ffn}/etp={etp}"
        )

    fixed = {
        "embedding.word_embeddings.weight": "model.embed_tokens.weight",
        "output_layer.weight": "lm_head.weight",
        "decoder.final_layernorm.weight": "model.norm.weight",
    }
    direct = {
        "self_attention.linear_qkv.layer_norm_weight": "input_layernorm.weight",
        "input_layernorm.weight": "input_layernorm.weight",
        "self_attention.q_layernorm.weight": "self_attn.q_norm.weight",
        "self_attention.k_layernorm.weight": "self_attn.k_norm.weight",
        "self_attention.linear_proj.weight": "self_attn.o_proj.weight",
        "pre_mlp_layernorm.weight": "post_attention_layernorm.weight",
        "mlp.router.weight": "mlp.gate.weight",
    }

    tally = 0
    with ExitStack() as stack:
        open_shards: dict[str, object] = {}

        def _hf(key: str) -> torch.Tensor:
            shard = weight_map[key]
            if shard not in open_shards:
                open_shards[shard] = stack.enter_context(
                    safe_open(model_path / shard, framework="pt")
                )
            return open_shards[shard].get_tensor(key)

        def _layer_param(layer_idx: int, suffix: str) -> torch.Tensor:
            layer_num = int(model.decoder.layers[layer_idx].layer_number) - 1
            prefix = f"model.layers.{layer_num}."
            if suffix in direct:
                tensor = _hf(prefix + direct[suffix])
                if suffix == "self_attention.linear_proj.weight":
                    return tensor.chunk(tp, dim=1)[tr]
                return tensor
            if suffix == "self_attention.linear_qkv.weight":
                projs = [
                    _hf(prefix + f"self_attn.{proj}_proj.weight").reshape(
                        ngroups, -1, hidden
                    )
                    for proj in ("q", "k", "v")
                ]
                return torch.cat(
                    [p.chunk(tp, dim=0)[tr] for p in projs], dim=1
                ).reshape(-1, hidden)
            expert_match = re.fullmatch(
                r"mlp\.experts\.linear_fc([12])\.weight(\d+)", suffix
            )
            if not expert_match:
                raise ValueError(f"Unmapped Qwen3-MoE parameter: {prefix}{suffix}")
            which, local_idx = expert_match.groups()
            global_id = er * (num_experts // ep) + int(local_idx)
            eprefix = f"{prefix}mlp.experts.{global_id}."
            if which == "2":
                return _hf(eprefix + "down_proj.weight").chunk(etp, dim=1)[etr]
            return torch.cat(
                [
                    _hf(eprefix + f"{proj}_proj.weight").chunk(etp, dim=0)[etr]
                    for proj in ("gate", "up")
                ],
                dim=0,
            )

        for name, param in model.named_parameters():
            if name in fixed:
                tensor = _hf(fixed[name])
                if name != "decoder.final_layernorm.weight":
                    tensor = tensor.chunk(tp, dim=0)[tr]
            else:
                match = re.fullmatch(r"decoder\.layers\.(\d+)\.(.*)", name)
                if not match:
                    raise ValueError(f"Unexpected parameter name: {name}")
                tensor = _layer_param(int(match[1]), match[2])
            if param.shape != tensor.shape:
                raise ValueError(
                    f"Shape mismatch for {name}: {param.shape} vs {tensor.shape}"
                )
            param.copy_(tensor)
            tally += 1

    if getattr(trcfg, "fp8", None) is not None or getattr(trcfg, "fp4", None):
        raise ValueError(
            "This tuned example expects pure BF16 without FP8/FP4 quantization"
        )
    rank = int(os.environ.get("RANK", "0"))
    layers = [int(layer.layer_number) for layer in model.decoder.layers]
    if rank == 0:
        print(
            f"[qwen3_30b_a3b] loaded HF weights from {model_path}: "
            f"pp={groups.pp.rank()} ep={er}/{ep} layers={layers[0]}..{layers[-1]} "
            f"({len(layers)}) params={tally}",
            flush=True,
        )


def _install_chunked_head(chunks: int) -> None:
    """Chunk GPTModel._postprocess (lm_head + CE loss) along sequence with checkpointing.

    Mathematically equivalent to the unchunked path while cutting 8K BF16 logits peak
    memory by ~3.5-4 GiB so all 48 transformer layers fit without activation recomputation.
    """
    if chunks <= 1:
        return
    from megatron.core.models.gpt.gpt_model import GPTModel
    from torch.utils.checkpoint import checkpoint

    orig_post = GPTModel._postprocess

    def _chunked_post(
        self,
        hidden_states,
        input_ids=None,
        position_ids=None,
        labels=None,
        rotary_pos_emb=None,
        rotary_pos_cos=None,
        rotary_pos_sin=None,
        mtp_in_postprocess=None,
        loss_mask=None,
        decoder_input=None,
        attention_mask=None,
        inference_params=None,
        packed_seq_params=None,
        sequence_len_offset=None,
        runtime_gather_output=None,
        extra_block_kwargs=None,
        inference_context=None,
        *args,
        **kwargs,
    ):
        if labels is None or not self.post_process or self.mtp_process:
            return orig_post(
                self,
                hidden_states,
                input_ids,
                position_ids,
                labels,
                rotary_pos_emb,
                rotary_pos_cos,
                rotary_pos_sin,
                mtp_in_postprocess,
                loss_mask,
                decoder_input,
                attention_mask,
                inference_params,
                packed_seq_params,
                sequence_len_offset,
                runtime_gather_output,
                extra_block_kwargs,
                inference_context,
                *args,
                **kwargs,
            )
        output_weight = (
            self.shared_embedding_or_output_weight()
            if self.share_embeddings_and_output_weights
            else None
        )
        hs_chunks = torch.chunk(hidden_states, chunks, dim=0)
        lb_chunks = torch.chunk(labels, chunks, dim=1)

        def _chunk_fn(h_c, l_c):
            logits_c, _ = self.output_layer(
                h_c,
                weight=output_weight,
                runtime_gather_output=runtime_gather_output,
            )
            logits_c = self._scale_logits(logits_c)
            return self.compute_language_model_loss(l_c, logits_c)

        losses = [
            checkpoint(_chunk_fn, h_c, l_c, use_reentrant=False)
            for h_c, l_c in zip(hs_chunks, lb_chunks, strict=True)
        ]
        return torch.cat(losses, dim=1)

    GPTModel._postprocess = _chunked_post
    if int(os.environ.get("RANK", "0")) == 0:
        print(f"[qwen3_30b_a3b] installed chunked LM head chunks={chunks}", flush=True)


def _load_sibling_module(filename: str, module_name: str) -> Any:
    """Load a sibling helper module without relying on sys.path[0] under PYTHONSAFEPATH=1."""
    existing = sys.modules.get(module_name)
    if existing is not None:
        return existing
    path = Path(__file__).with_name(filename)
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load sibling helper module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _str2bool(value: str) -> bool:
    lowered = str(value).lower()
    if lowered in ("1", "true", "yes", "on"):
        return True
    if lowered in ("0", "false", "no", "off"):
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean, got {value!r}")


def _parse_int_list(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument(
        "--megatron-lm-path",
        required=True,
        help="path to Megatron-LM checkout containing pretrain_gpt.py",
    )
    parser.add_argument(
        "--hf-model-path",
        default=None,
        help="local HuggingFace Qwen3-30B-A3B directory (used when --load-hf-weights true)",
    )
    parser.add_argument(
        "--load-hf-weights",
        type=_str2bool,
        default=True,
        help="load HF safetensors weights before DDP wrap (default: true); false uses random init",
    )
    parser.add_argument(
        "--head-chunks",
        type=int,
        default=1,
        help="number of sequence chunks for checkpointed lm_head + CE loss (1 disables; 4 recommended at 8K)",
    )
    parser.add_argument(
        "--mate-grouped-gemm",
        type=_str2bool,
        default=True,
        help="enable zero-copy MATE 16-bit MoE grouped GEMM on MTT S5000 (default: true)",
    )
    parser.add_argument(
        "--async-mv-swap-frac",
        type=float,
        default=1.0,
        help="fraction of selected Adam optimizer states asynchronously swapped to pinned CPU RAM (0 disables)",
    )
    parser.add_argument(
        "--async-swap-keys",
        type=str,
        default="exp_avg,exp_avg_sq,master_param",
        help="comma-separated Adam state keys to swap (e.g. exp_avg,exp_avg_sq,master_param)",
    )
    parser.add_argument(
        "--d2h-release-layers",
        type=_parse_int_list,
        default=[1, 4, 7, 10, 13, 16, 19, 22],
    )
    parser.add_argument(
        "--h2d-prefetch-layers",
        type=_parse_int_list,
        default=[36, 32, 28, 24, 20, 16, 12, 8],
    )
    parser.add_argument("--numa-affinity", type=_str2bool, default=True)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print resolved pretrain_gpt.py path, adaptor patch status, and forwarded args then exit",
    )
    return parser.parse_known_args()


def _has_cli_flag(argv: list[str], flag: str) -> bool:
    prefix = f"{flag}="
    return any(arg == flag or arg.startswith(prefix) for arg in argv)


def main() -> None:
    args, megatron_args = parse_args()
    if args.numa_affinity:
        _bind_numa_affinity()

    pretrain_gpt = Path(args.megatron_lm_path).resolve() / "pretrain_gpt.py"
    if not pretrain_gpt.is_file():
        raise FileNotFoundError(f"Megatron-LM entrypoint not found: {pretrain_gpt}")
    hf_model_path = Path(args.hf_model_path).resolve() if args.hf_model_path else None
    if args.load_hf_weights and hf_model_path is None:
        raise ValueError("--hf-model-path is required when --load-hf-weights is true")
    has_save = _has_cli_flag(megatron_args, "--save")
    if has_save and args.async_mv_swap_frac > 0.0:
        raise ValueError(
            "--save is incompatible with --async-mv-swap-frac > 0 because post-step "
            "async D2H leaves optimizer state on host pinned buffers during "
            "save_checkpoint(); pass --async-mv-swap-frac 0 when saving checkpoints."
        )

    rank = int(os.environ.get("RANK", "0"))
    if rank == 0:
        counts = collections.Counter(r["status"] for r in tma.report()["patches"])
        print(
            f"[training-musa-adaptor] patch status before training: {dict(counts)}",
            flush=True,
        )

    if args.dry_run:
        if rank == 0:
            print(f"[qwen3_30b_a3b] pretrain_gpt={pretrain_gpt}", flush=True)
            print(
                f"[qwen3_30b_a3b] load_hf_weights={args.load_hf_weights} "
                f"hf_model_path={hf_model_path} "
                f"head_chunks={args.head_chunks} "
                f"mate_grouped_gemm={args.mate_grouped_gemm} "
                f"async_mv_swap_frac={args.async_mv_swap_frac} "
                f"async_swap_keys={args.async_swap_keys} "
                f"d2h_release_layers={args.d2h_release_layers} "
                f"h2d_prefetch_layers={args.h2d_prefetch_layers}",
                flush=True,
            )
            print(
                f"[qwen3_30b_a3b] forwarded_args={' '.join(megatron_args)}", flush=True
            )
        return

    _install_chunked_head(args.head_chunks)
    if args.mate_grouped_gemm:
        _load_sibling_module(
            "_mate_grouped_gemm.py", "_tma_qwen3_30b_mate_grouped_gemm"
        ).install_mate_grouped_gemm()

    from megatron.training import get_args
    from megatron.training.models.gpt import GPTModelBuilder

    swap_keys = [k.strip() for k in args.async_swap_keys.split(",") if k.strip()]
    swap_ctrl = (
        _load_sibling_module(
            "_async_mv_swap.py", "_tma_qwen3_30b_async_mv_swap"
        ).AsyncMVSwapController(
            swap_frac=args.async_mv_swap_frac,
            swap_keys=swap_keys,
            d2h_release_layers=args.d2h_release_layers,
            h2d_prefetch_layers=args.h2d_prefetch_layers,
        )
        if args.async_mv_swap_frac > 0.0
        else None
    )
    orig_build = GPTModelBuilder.build_model

    def _build_with_optimizations(self, pg_collection, *build_args, **build_kwargs):
        model = orig_build(self, pg_collection, *build_args, **build_kwargs)
        if args.load_hf_weights:
            assert hf_model_path is not None
            _load_hf_weights(model, pg_collection, hf_model_path)
        if swap_ctrl is not None:
            margs = get_args()
            num_mbs = int(margs.global_batch_size) // (
                pg_collection.dp.size() * int(margs.micro_batch_size)
            )
            swap_ctrl.attach_model(model, num_mbs=num_mbs)
            swap_ctrl.install_optimizer_hook()
        return model

    GPTModelBuilder.build_model = _build_with_optimizations
    sys.argv = [str(pretrain_gpt), *megatron_args]
    runpy.run_path(str(pretrain_gpt), run_name="__main__")


if __name__ == "__main__":
    main()
