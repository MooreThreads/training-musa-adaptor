"""Bind the audited real B20 pack stream to the experimental MIMO training entry."""

import importlib
import inspect
import json
import os
from pathlib import Path


def pack_range(*, split, consumed, steps, count, gbs=64):
    """Return the exact manifest interval and preserve the sampler's original ordinals."""
    intervals = {
        "formal": (0, 1920),
        "formal_500": (0, 32000),
        "window_development": (1920, 3072),
        "target_mb0": (1088, 1152),
        "smoke_b20": (1088, 1344),
    }
    start, stop = intervals[split]
    if (
        type(consumed) is not int
        or consumed < 0
        or consumed % gbs
        or type(steps) is not int
        or steps <= 0
        or stop > count
        or start + consumed + gbs * steps > stop
    ):
        raise ValueError(
            "Execution would leave its B20 split or start in a partial step"
        )
    return start + consumed, start + consumed + gbs * steps


def mimo_data(cfg, infra, *, train_state=None):
    """Use global MBS=language_dp, whole-image owners (or stock balance when VB_MODE=off), and one physical THD pack per language DP rank."""
    from torch.utils.data import DataLoader
    from vit_bubble.data.cached_loader import CachedPackedDataset, FixedPackedSampler

    grids = cfg.model._grids
    language, vision = (grids[key].get_pg(["dp"]) for key in ("language", "images"))
    ldp, edp = language.size(), vision.size()
    if edp % ldp != 0 or vision.rank() // (edp // ldp) != language.rank():
        raise ValueError(
            f"Unexpected B20 language/encoder DP topology: ldp={ldp} edp={edp} vrank={vision.rank()} lrank={language.rank()}"
        )
    ds = CachedPackedDataset(
        os.environ["DCVLM_CACHE"],
        arm="mimo",
        language_dp=ldp,
        encoder_dp_rank=vision.rank(),
        encoder_dp_size=edp,
        owner_plan=None,
        tar_root=os.environ["DCVLM_TAR_ROOT"],
        processor_path=os.environ["HF_PROC"],
    )
    consumed = 0 if train_state is None else train_state.consumed_train_samples
    gbs = int(cfg.train.global_batch_size)
    start, stop = pack_range(
        split=os.environ["DCVLM_B20_SPLIT"],
        consumed=consumed,
        steps=int(os.environ["BD_ITERS"]),
        count=len(ds),
        gbs=gbs,
    )
    workers = cfg.dataset.num_workers
    options = (
        dict(
            multiprocessing_context="spawn",
            persistent_workers=True,
            prefetch_factor=int(os.environ.get("DL_PREFETCH", "2")),
        )
        if workers
        else {}
    )
    sampler = FixedPackedSampler(stop, ldp, consumed=start)
    return (
        iter(
            DataLoader(
                ds,
                batch_sampler=sampler,
                collate_fn=ds.collate_fn,
                num_workers=workers,
                pin_memory=True,
                **options,
            )
        ),
        None,
    )


def install_packed_gdn():
    """Wrap TMA native segmented GDN on MUSA with the <=64-token short-segment guard."""
    from vit_bubble.config import is_musa_runtime

    if not is_musa_runtime():
        return
    import torch
    from vit_bubble.data.packed_runtime import wrap_gdn

    gdn_mod = importlib.import_module("megatron.core.ssm.gated_delta_net")
    base_rule = gdn_mod.chunk_gated_delta_rule
    if getattr(base_rule, "_mmh_packed_wrapped", False):
        return
    run = wrap_gdn(base_rule)
    checked = False
    seq_expected = int(os.environ.get("SEQ", "8192"))
    gdn_heads_env = os.environ.get("GDN_HEADS", "").strip()
    expected_h = (
        int(gdn_heads_env) // int(os.environ.get("TP", "1")) if gdn_heads_env else None
    )

    uses_tilelang = bool(getattr(base_rule, "_training_musa_adaptor_tk_gdn", False))

    def packed(q, k, v, g, beta, *, cu_seqlens=None, **kwargs):
        nonlocal checked
        # Megatron-Core 0.20+ computes beta = beta.float().sigmoid() in FP32,
        # while TMA/torch_musa_op_extension TileLang GDN expects BF16 beta (casting
        # to FP32 inside the kernel). Cast beta to q.dtype so TileLang GDN dispatches
        # and autograd preserves FP32 dbeta.
        if uses_tilelang and q.dtype == torch.bfloat16 and beta.dtype != torch.bfloat16:
            beta = beta.to(torch.bfloat16)
        if cu_seqlens is None:
            return base_rule(q, k, v, g, beta, cu_seqlens=None, **kwargs)
        bad_heads = expected_h is not None and q.shape[2] != expected_h
        if (
            cu_seqlens.ndim != 1
            or cu_seqlens.dtype != torch.int32
            or q.shape != k.shape
            or q.shape != v.shape
            or q.shape[0] != 1
            or q.shape[1] != seq_expected
            or bad_heads
            or q.dtype != torch.bfloat16
        ):
            raise ValueError(
                f"Packed GDN requires physical (1,{seq_expected},{expected_h or '*'},D) bf16 input "
                f"and int32 document boundaries, got {tuple(q.shape)} {q.dtype}"
            )
        if not checked:
            if (beta == 0).any().item():
                raise ValueError(
                    "Native GDN encountered its known zero-beta derivative boundary"
                )
            receipt = (
                Path(os.environ["DCVLM_RUN"])
                / f"packed_gdn.rank{os.environ.get('RANK', '0')}.json"
            )
            with receipt.open("w") as stream:
                json.dump(
                    dict(
                        shape=list(q.shape),
                        boundaries=cu_seqlens.numel(),
                        dtype=str(q.dtype),
                        backend=(
                            "tma_tilelang"
                            if uses_tilelang
                            else getattr(base_rule, "__module__", "tma")
                        ),
                        minimum_chunk_guard=65,
                    ),
                    stream,
                )
            checked = True
        return run(q, k, v, g, beta, cu_seqlens=cu_seqlens, **kwargs)

    packed._mmh_packed_wrapped = True  # type: ignore[attr-defined]
    for suffix in ("", ".common", ".gdn"):
        try:
            module = importlib.import_module(
                "megatron.core.ssm.gated_delta_net" + suffix
            )
        except ImportError:
            continue
        module.chunk_gated_delta_rule = packed  # type: ignore[attr-defined]


def run(original, cfg, args, kwargs):
    """Keep the native recipe and replace its iterator and per-document data plumbing."""
    from megatron.bridge.data.sources.hf import HFDatasetSourceConfig
    from vit_bubble.data.packed_runtime import install_mimo_dp_hook

    from training_musa_adaptor.patches.multi_modal_hetero import (
        bridge_mimo_train as _bmt,
    )

    if (os.environ.get("DCVLM_PACKED_RUNTIME"), os.environ.get("SEQ")) != ("1", "8192"):
        raise ValueError(
            "Expected DCVLM_PACKED_RUNTIME=1 and SEQ=8192 for B20 packed training"
        )
    if any(
        os.environ.get(name)
        for name in ("BD_SHAPE_FIXTURE", "VB_FORWARD_FIXTURE", "VB_SPLIT")
    ):
        raise ValueError("Packed training requires whole-owner real inputs")
    exp_gbs = int(os.environ.get("GBS", str(cfg.train.global_batch_size)))
    exp_mbs = int(os.environ.get("MBS", str(cfg.train.micro_batch_size)))
    if (cfg.train.global_batch_size, cfg.train.micro_batch_size) != (exp_gbs, exp_mbs):
        raise ValueError(
            f"Unexpected global/MBS ({cfg.train.global_batch_size}/{cfg.train.micro_batch_size} vs {exp_gbs}/{exp_mbs})"
        )
    cfg.dataset.seq_length = 8192
    cfg.dataset.num_workers = int(os.environ.get("DCVLM_B20_NUM_WORKERS", "2"))
    cfg.dataset.do_validation = False
    cfg.dataset.do_test = False
    cfg.dataset.hf_processor_path = os.environ["HF_PROC"]
    cfg.dataset.source = HFDatasetSourceConfig(
        path_or_dataset=os.environ["DCVLM_TAR_ROOT"]
    )
    cfg.dataset.enable_in_batch_packing = False
    cfg.dataset.defer_in_batch_packing_to_step = False
    cfg.model.standard_provider.seq_length = 8192
    cfg.model.standard_provider.language_max_sequence_length = 8192
    bound = inspect.signature(original).bind(cfg, *args, **kwargs)
    bound.apply_defaults()
    if "build_data_iterators_fn" not in bound.arguments:
        raise ValueError("Could not resolve the native MIMO data builder")
    orig_slicer = install_mimo_dp_hook(_bmt, "language")
    install_packed_gdn()
    bound.arguments["build_data_iterators_fn"] = mimo_data
    try:
        return original(*bound.args, **bound.kwargs)
    finally:
        _bmt._slice_batch_for_colocated = orig_slicer
