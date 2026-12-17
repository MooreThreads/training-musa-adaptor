"""One fixed packed cache, identical exposure, online owner-only image decoding."""

from __future__ import annotations

import io
import json
import os
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler


class FixedPackedSampler(Sampler):
    """Already shuffled manifest; global microbatch i is contiguous DP slots."""

    def __init__(self, total, language_dp, dp_rank=None, consumed=0):
        if total % language_dp or consumed % language_dp or not 0 <= consumed <= total:
            raise ValueError((total, language_dp, consumed))
        if dp_rank is not None and not 0 <= dp_rank < language_dp:
            raise ValueError(dp_rank)
        self.total = total
        self.dp = language_dp
        self.rank = dp_rank
        self.consumed = consumed

    def __iter__(self):
        for base in range(self.consumed, self.total, self.dp):
            yield (
                list(range(base, base + self.dp))
                if self.rank is None
                else [base + self.rank]
            )

    def __len__(self):
        return (self.total - self.consumed) // self.dp


class PackedCache:
    def __init__(self, root):
        self.root = Path(root)
        self.info = json.loads((self.root / "DONE.json").read_text())
        if self.info["status"] != "PASS":
            raise ValueError("Cache not complete")
        n = self.info["packs"]
        s = self.info["width"]
        self.arrays = {
            key: np.memmap(
                self.root / (key + ".bin"), mode="r", dtype=dtype, shape=shape
            )
            for key, dtype, shape in [
                ("input_ids", np.int32, (n, s)),
                ("labels", np.int32, (n, s)),
                ("loss_mask", np.uint8, (n, s)),
                ("position_ids", np.int32, (n, 3, s)),
            ]
        }
        self.db = sqlite3.connect(
            (self.root / "packs.sqlite").absolute().as_uri() + "?mode=ro&immutable=1",
            uri=True,
        )

    def pack(self, ordinal):
        row = self.db.execute(
            "SELECT json FROM packs WHERE pack_id=?", (int(ordinal),)
        ).fetchone()
        if row is None:
            raise IndexError(ordinal)
        v = {
            k: torch.from_numpy(np.array(a[ordinal], copy=True)).to(
                torch.float32 if k == "loss_mask" else torch.int64
            )
            for k, a in self.arrays.items()
        }
        return v, json.loads(row[0])

    def pack_meta(self, ordinal):
        row = self.db.execute(
            "SELECT json FROM packs WHERE pack_id=?", (int(ordinal),)
        ).fetchone()
        if row is None:
            raise IndexError(ordinal)
        return json.loads(row[0])


class OnlineImages:
    def __init__(
        self,
        root: str | Path | None = None,
        model: str | None = None,
    ):
        self.root = Path(root or os.environ.get("DATASET_ROOT", "/ipfs/datasets/dcvlm"))
        self.model = (
            model or os.environ.get("HF_PROC") or os.environ.get("HF_MODEL", "")
        )
        self.processor: Any = None

    def __call__(self, specs, *, receipts=None):
        if not specs:
            return torch.empty((0, 1536), dtype=torch.float32), torch.empty(
                (0, 3), dtype=torch.long
            )
        if self.processor is None:
            # This CPU-only image path never uses quantized model kernels.
            # The installed optional torchao registry otherwise initializes a
            # MUSA device while importing image auto classes in CPU workers.
            import transformers.utils as utilities
            import transformers.utils.import_utils as import_utilities

            prior = (
                utilities.is_torchao_available,
                import_utilities.is_torchao_available,
            )
            utilities.is_torchao_available = lambda: False
            import_utilities.is_torchao_available = lambda: False
            try:
                from transformers import AutoImageProcessor

                self.processor = AutoImageProcessor.from_pretrained(
                    self.model, local_files_only=True, use_fast=True
                )
            finally:
                (
                    utilities.is_torchao_available,
                    import_utilities.is_torchao_available,
                ) = prior
            assert self.processor.patch_size == 16 and self.processor.merge_size == 2
        from PIL import Image
        from qwen_vl_utils.vision_process import fetch_image

        images = []
        for s in specs:
            if len(s["shard"]) != 6 or not s["shard"].isdigit():
                raise ValueError(s["shard"])
            fd = os.open(self.root / "shards" / (s["shard"] + ".tar"), os.O_RDONLY)
            try:
                if (
                    not 0
                    <= s["offset"]
                    < s["offset"] + s["bytes"]
                    <= os.fstat(fd).st_size
                ):
                    raise ValueError("Bad image tar slice")
                raw = os.pread(fd, s["bytes"], s["offset"])
            finally:
                os.close(fd)
            if len(raw) != s["bytes"]:
                raise OSError("Short image slice")
            if receipts is not None:
                import hashlib

                receipts.append(
                    [
                        s["shard"],
                        s["member"],
                        s["offset"],
                        len(raw),
                        hashlib.sha256(raw).hexdigest(),
                    ]
                )
            with Image.open(io.BytesIO(raw)) as im:
                assert im.size == (s["width"], s["height"])
                images.append(fetch_image(dict(image=im.convert("RGB"))))
        v = self.processor(
            images=images, return_tensors="pt", min_pixels=200704, max_pixels=1003520
        )
        assert v["image_grid_thw"].tolist() == [s["grid"] for s in specs]
        return v["pixel_values"], v["image_grid_thw"]


class CachedPackedDataset(Dataset):
    """DataLoader receives ordinals; collate opens immutable cache per worker."""

    def __init__(
        self,
        cache,
        *,
        arm,
        language_dp=2,
        plain_pixels=True,
        encoder_dp_rank=0,
        encoder_dp_size=16,
        projection=None,
        tar_root="/ipfs/datasets/dcvlm",
        native_helpers=None,
        owner_plan=None,
        processor_path=None,
    ):
        self.cache_path = str(cache)
        self.arm = arm
        self.language_dp = language_dp
        self.plain_pixels = plain_pixels
        self.edp_rank = encoder_dp_rank
        self.edp_size = encoder_dp_size
        self.projection = projection or {}
        self.tar_root = tar_root
        self._cache = None
        self._images: Any = None
        self.native_helpers = native_helpers
        self.processor_path = processor_path
        cache_info = json.loads((Path(cache) / "DONE.json").read_text())
        self.count = cache_info["packs"]
        self.owners = None
        if owner_plan is not None:
            from b20_online_inputs import MANIFEST_SHA, REVISION

            exp_stages = encoder_dp_size // language_dp
            if (
                arm != "mimo"
                or encoder_dp_size % language_dp != 0
                or owner_plan["stages"] != exp_stages
            ):
                raise ValueError(
                    f"Packed owner routing topology mismatch: arm={arm} ldp={language_dp} edp={encoder_dp_size} plan_stages={owner_plan['stages']}"
                )
            if (
                cache_info.get("status"),
                cache_info.get("method"),
                cache_info.get("width"),
                cache_info.get("dataset_revision"),
                (cache_info.get("pack_order") or {}).get("sha256"),
            ) != ("PASS", "1d_bestfit20", 8192, REVISION, MANIFEST_SHA):
                raise ValueError(
                    "Expected the verified B20 cache for this packing method"
                )
            schedule = owner_plan["frozen_environment"]
            if schedule["VB_SPLIT"]:
                raise ValueError(
                    "Whole-owner packed routing requires unsplit ownership"
                )
            self.owners = tuple(map(int, schedule["VB_OWNERS"].split(",")))
        if arm not in ["plain", "mimo"]:
            raise ValueError(arm)

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        if not 0 <= index < self.count:
            raise IndexError(index)
        return int(index)

    def __getstate__(self):
        v = dict(self.__dict__)
        v["_cache"] = None
        v["_images"] = None
        return v

    def collate_fn(self, ordinals):
        from vit_bubble.data.packed_runtime import packing_metadata

        if self._cache is None:
            self._cache = PackedCache(self.cache_path)
            self._images = (
                OnlineImages(self.tar_root, model=self.processor_path)
                if self.processor_path
                else OnlineImages(self.tar_root)
            )
        values = []
        infos = []
        for ordinal in ordinals:
            v, info = self._cache.pack(ordinal)
            values.append(v)
            infos.append(info)
        batch = {
            k: torch.stack([v[k] for v in values], dim=1 if k == "position_ids" else 0)
            for k in values[0]
        }
        batch["attention_mask"] = None
        image_specs = [im for info in infos for im in info["images"]]
        full_grid = torch.tensor(
            [im["grid"] for im in image_specs], dtype=torch.long
        ).reshape(-1, 3)
        metadata = [packing_metadata(info["lengths"]) for info in infos]
        image_receipts: list[Any] | None = None
        if self.arm == "plain":
            if len(values) != 1:
                raise ValueError("Packed Plain requires physical local MBS1")
            if self.native_helpers is None:
                from megatron.bridge.training.utils.visual_inputs import (
                    GenericVisualInputs,
                )
            else:
                GenericVisualInputs = self.native_helpers["visual"]
            if os.getenv("DCVLM_B20_INPUTS") == "1":
                image_receipts = []
                pixels, grid = (
                    self._images(image_specs, receipts=image_receipts)
                    if self.plain_pixels
                    else (None, full_grid)
                )
            else:
                pixels, grid = (
                    self._images(image_specs)
                    if self.plain_pixels
                    else (None, full_grid)
                )
            if not image_specs:
                pixels, grid = None, None
            batch["visual_inputs"] = GenericVisualInputs(
                pixel_values=pixels, image_grid_thw=grid
            )
            batch.update(metadata[0])
            for k in ["max_seqlen_q", "max_seqlen_kv"]:
                batch[k] = torch.tensor(batch[k], dtype=torch.int32)
        else:
            if len(values) != self.language_dp:
                raise ValueError("MIMO global MBS must equal language DP")
            counts = torch.tensor(
                [len(info["images"]) for info in infos], dtype=torch.long
            )
            is_decoupled_winplan = os.getenv("VB_MODE", "own") != "off" and os.getenv(
                "VB_V2_PLANNER", "decoupled_winplan"
            ) in ("decoupled_winplan", "no_bubble")
            if is_decoupled_winplan:
                lo, hi = 0, 0
                batch["_dcvlm_geometry_by_dp"] = [
                    {
                        "ordinal": int(i),
                        "grids": [tuple(im["grid"]) for im in info["images"]],
                    }
                    for i, info in zip(ordinals, infos, strict=True)
                ]
            elif self.owners is None:
                if self.native_helpers is None:
                    from training_musa_adaptor.integrations.multi_modal_hetero.dp_helpers import (
                        encoder_image_range,
                    )
                else:
                    encoder_image_range = self.native_helpers["image_range"]
                lo, hi = encoder_image_range(
                    full_grid, counts, self.edp_rank, self.edp_size, self.language_dp
                )
            else:
                from b20_ownership import owner_range

                lo, hi = owner_range(
                    ordinals, counts.tolist(), self.edp_rank, self.owners
                )
                # All PP ranks receive the same pack metadata, even when their
                # local image slice is empty. These are host integers.
                batch["_dcvlm_geometry_by_dp"] = [
                    {
                        "ordinal": int(i),
                        "grids": [tuple(im["grid"]) for im in info["images"]],
                    }
                    for i, info in zip(ordinals, infos, strict=True)
                ]
            scale = self.edp_size // self.language_dp
            if is_decoupled_winplan:
                default_m = (
                    str(len(self.owners))
                    if self.owners is not None
                    else os.getenv("SCH_NMB", "32")
                )
                m_step = int(os.getenv("VB_V2_MICROBATCHES", default_m))
            else:
                m_step = (
                    len(self.owners)
                    if self.owners is not None
                    else int(
                        os.getenv("VB_V2_MICROBATCHES", os.getenv("SCH_NMB", "32"))
                    )
                )
            mb_idx = (int(ordinals[0]) // self.language_dp) % m_step
            defer_min_mb = int(os.getenv("DCVLM_B20_ASYNC_DEFER_MIN_MB", str(scale)))
            if is_decoupled_winplan:
                # Decoupled / Hybrid dynamic WinPlan mode (generalized for arbitrary PP=scale, DP=language_dp, m=m_step)
                rep_idx, stage_idx = divmod(self.edp_rank, scale)
                c_list = counts.tolist()
                rep_lo = sum(c_list[:rep_idx])
                rep_hi = rep_lo + c_list[rep_idx]
                step_base = int(ordinals[0]) - self.language_dp * mb_idx
                plan_cache = getattr(self, "_vb_step_sched_cache", None)
                if plan_cache is None or plan_cache[0] != (step_base, rep_idx):
                    from vit_bubble.entry import _build_decoupled_planner

                    step_grids = []
                    step_specs = []
                    for j_st in range(m_step):
                        inf_st = self._cache.pack_meta(
                            step_base + self.language_dp * j_st + rep_idx
                        )
                        step_grids.append(
                            tuple(
                                tuple(int(x) for x in im["grid"])
                                for im in inf_st["images"]
                            )
                        )
                        step_specs.append(inf_st["images"])
                    min_bh_raw = os.getenv("VB_V2_MIN_B_HOOK", "").strip()
                    min_bh = int(min_bh_raw) if min_bh_raw else None
                    planner = _build_decoupled_planner(None, min_bh)
                    sched = planner.build_schedule(
                        stage=stage_idx, grids_by_mb=step_grids
                    )
                    p1_whole_list = (
                        [
                            sp.mb
                            for sp in sched.specs
                            if (not sp.empty)
                            and sp.forward_slot == "phase1"
                            and sp.owner == stage_idx
                        ]
                        if sched.phase1_winplan is None
                        else []
                    )
                    pre_list = list(sched.pre_mbs(stage_idx))
                    max_pre_aw0 = max(0, int(os.getenv("VB_V2_DL_PREDECODE_AW0", "4")))
                    aw0_head = list(sched.aw0_mbs(stage_idx))[:max_pre_aw0]
                    early_decode_mbs = []
                    seen_ed = set()
                    for j_ed in p1_whole_list + pre_list + aw0_head:
                        if j_ed not in seen_ed and step_specs[j_ed]:
                            seen_ed.add(j_ed)
                            early_decode_mbs.append(j_ed)
                    dl_pf = max(1, int(os.getenv("DL_PREFETCH", "2")))
                    dl_wk = max(1, int(os.getenv("DCVLM_B20_NUM_WORKERS", "2")))
                    # Only pre-decode inside the DataLoader's cross-step prefetch window
                    # (`mb_idx < dl_wk * dl_pf`, capped at 12 packs/rank to bound /dev/shm).
                    # Late microbatches (`mb_idx >= early_limit`) NEVER synchronously JPEG-decode
                    # during `all_batches` draining, eliminating Phase-1 head-of-line stalls!
                    early_limit = min(m_step, dl_wk * dl_pf)
                    slot_offset = 1 if sched.phase1_winplan is not None else 0
                    max_predec = max(0, min(12, early_limit - slot_offset))
                    early_decode_mbs = early_decode_mbs[:max_predec]
                    plan_cache = (
                        (step_base, rep_idx),
                        sched,
                        step_specs,
                        early_decode_mbs,
                        slot_offset,
                    )
                    self._vb_step_sched_cache = plan_cache
                _, sched, step_specs, early_decode_mbs, slot_offset = plan_cache

                from vit_bubble.schedule.data_pipeline import CpuDeferredVisualPayload

                from training_musa_adaptor.integrations.multi_modal_hetero.bubble_schedule import (
                    P1_WIN_SHARD_KEY,
                    PREDECODED_MB_KEY,
                )

                if mb_idx == 0 and sched.phase1_winplan is not None:
                    wp1 = sched.phase1_winplan
                    my_specs = [
                        step_specs[seg.mb][seg.entry_idx]
                        for seg in wp1.slot_segments[stage_idx]
                    ]
                    if my_specs:
                        p1_pix, p1_grid = self._images(my_specs)
                        batch[P1_WIN_SHARD_KEY] = CpuDeferredVisualPayload(
                            p1_pix, p1_grid
                        )

                early_idx = mb_idx - slot_offset
                if 0 <= early_idx < len(early_decode_mbs):
                    target_mb = early_decode_mbs[early_idx]
                    t_pix, t_grid = self._images(step_specs[target_mb])
                    batch[PREDECODED_MB_KEY] = (
                        target_mb,
                        CpuDeferredVisualPayload(t_pix, t_grid),
                    )

                # Always return lightweight deferred stub in `qv_dict` so late microbatches
                # (`mb_idx >= early_limit`) do ZERO synchronous JPEG decoding inside `DataLoader`!
                pixels = torch.empty((0, 1536), dtype=torch.float32)
                grid = torch.tensor(
                    [im["grid"] for im in image_specs[rep_lo:rep_hi]], dtype=torch.long
                ).reshape(-1, 3)
                qv_dict = dict(
                    hidden_states=pixels,
                    grid_thw=grid,
                    images_per_sample=counts,
                    encoder_presliced_range=torch.tensor([rep_lo, rep_hi]),
                    encoder_full_grid_thw=full_grid,
                    _dcvlm_deferred_image_specs=list(image_specs[rep_lo:rep_hi]),
                )
            elif (
                self.owners is not None
                and os.getenv("DCVLM_B20_ASYNC_DECODE", "0") == "1"
                and mb_idx >= defer_min_mb
                and hi > lo
            ):
                # Defer Phase-2 image decoding to background threads so Phase 1 starts after decoding 1 pack!
                # Provide host grid_thw so ownership checks pass without decoding pixels yet.
                pixels = torch.empty((0, 1536), dtype=torch.float32)
                grid = torch.tensor(
                    [im["grid"] for im in image_specs[lo:hi]], dtype=torch.long
                ).reshape(-1, 3)
                qv_dict = dict(
                    hidden_states=pixels,
                    grid_thw=grid,
                    images_per_sample=counts,
                    encoder_presliced_range=torch.tensor([lo, hi]),
                    encoder_full_grid_thw=full_grid,
                    _dcvlm_deferred_image_specs=list(image_specs[lo:hi]),
                )
            else:
                if (
                    self.owners is not None
                    and os.getenv("DCVLM_INPUT_AUDIT") == "1"
                    and os.getenv("DCVLM_PERF_NO_INPUT_AUDIT", "0") != "1"
                ):
                    image_receipts = []
                    pixels, grid = self._images(
                        image_specs[lo:hi], receipts=image_receipts
                    )
                else:
                    pixels, grid = self._images(image_specs[lo:hi])
                qv_dict = dict(
                    hidden_states=pixels,
                    grid_thw=grid,
                    images_per_sample=counts,
                    encoder_presliced_range=torch.tensor([lo, hi]),
                    encoder_full_grid_thw=full_grid,
                )
            batch["modality_inputs"] = {"images": {"qwen_visual": qv_dict}}
            if not image_specs:
                batch["modality_inputs"] = None
            batch["_dcvlm_packing_by_dp"] = metadata
            for k, enabled in self.projection.items():
                if k in batch and not enabled:
                    batch[k] = None
        if (
            os.getenv("DCVLM_INPUT_AUDIT", "0") == "1"
            and os.getenv("DCVLM_PERF_NO_INPUT_AUDIT", "0") != "1"
        ):
            batch["_dcvlm_input_audit"] = dict(
                ordinals=list(map(int, ordinals)),
                packs=[
                    dict(
                        pack_id=int(i),
                        real_tokens=info["length"],
                        vision_tokens=info["vision_tokens"],
                        loss_tokens=info["loss_tokens"],
                        images=len(info["images"]),
                        documents=len(info["samples"]),
                    )
                    for i, info in zip(ordinals, infos, strict=True)
                ],
            )
            if image_receipts is not None:
                batch["_dcvlm_input_audit"]["decoded_images"] = image_receipts
        return batch
