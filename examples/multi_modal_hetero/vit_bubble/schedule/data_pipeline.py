"""Decoupled async Phase-2 / dynamic-shard image decoding & MVBench window collate for vit_bubble v2.

Supports BOTH datasets cleanly under static and decoupled dynamic-winplan schedules:

1. **DCVLM 8K B20 (``AsyncB20ImagePrefetcher``)**:
   - Static owner mode (``DCVLM_B20_ASYNC_DECODE=1``): decodes deferred Phase-2 packs
     in background threads while GPU runs Phase 1 + LLM warmup.
   - Decoupled WinPlan mode (``VB_V2_PLANNER=decoupled_winplan``): ``CachedPackedDataset``
     defers ALL ``mb 0..31`` lightweight ``image_specs`` metadata (zero synchronous decode
     in workers!), and ``AsyncB20ImagePrefetcher`` decodes ONLY:
       * This stage's Phase-1 ``WindowShardPlan`` segment (image slice across ``mb 0..7``),
       * This stage's Phase-2 forward ``aw0/pre`` mbs,
       * This stage's Phase-2 backward ``owner_b`` mbs (25s of CPU overlap during LLM 1F1B!),
       * This stage's Phase-3 ``WindowShardPlan`` segment (25s of CPU overlap during LLM 1F1B!).
   - Furthermore, ``resolve_window_shard()`` builds a single concatenated ``{hidden_states, grid_thw}``
     tensor for a stage's Phase-1 or Phase-3 ``WindowShardPlan`` segments so the ViT runs in
     ONE fused Varlen FlashAttention call per window!

2. **MVBench 7680 (``DecoupledMVBenchWindowCollate`` + ``FlatLoader``)**:
   - Wraps ``_Qwen35HFEncoderShardCollateAdapter`` with ``K=32`` microbatches per window inside
     DataLoader workers (compatible with ``prefetch_factor`` cross-step prefetch!).
   - Runs a lazy-video pass over all 32 microbatches (zero pixel decoding), runs the EXACT same
     deterministic ``DecoupledWinPlanPlanner`` on host ``grid_thw``, and decodes ONLY the exact
     video frames needed by this rank for:
       * Phase-1 winplan segment (concatenated into ``_vb_p1_win_shard`` on mb 0),
       * Phase-2 forward mbs owned by this rank (stored on each mb),
       * Phase-2 backward mbs owned by this rank (stored on each mb, reusing forward pixels when
         ``fwd_owner == bwd_owner``!),
       * Phase-3 winplan segment (concatenated into ``_vb_p3_win_shard`` on mb 0).
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

from training_musa_adaptor.integrations.multi_modal_hetero.bubble_schedule import (
    DECOUPLED_BWD_INPUTS_KEY,
    P1_WIN_SHARD_KEY,
    P3_WIN_SHARD_KEY,
)
from training_musa_adaptor.integrations.multi_modal_hetero.bubble_schedule import (
    PREDECODED_MB_KEY as PREDECODED_MB_KEY,
)
from training_musa_adaptor.integrations.multi_modal_hetero.colocated_winplan import (
    WindowShardPlan,
    WinSegment,
)

DEFERRED_SPECS_KEY = "_dcvlm_deferred_image_specs"
REPLICA_GRIDS_KEY = "visual_grids"


def _maybe_pin(tensor: Any) -> Any:
    """Pin a CPU tensor if not already pinned (no-op in CPU-only test environments)."""
    if hasattr(tensor, "is_pinned") and tensor.is_pinned():
        return tensor
    if hasattr(tensor, "pin_memory"):
        try:
            return tensor.pin_memory()
        except Exception:
            return tensor
    return tensor


def _decode_and_pin(decoder: Any, specs: list[dict]) -> tuple[Any, Any]:
    """Run ``OnlineImages`` decode and pin tensors on the background worker thread."""
    pixels, grid = decoder(specs)
    return _maybe_pin(pixels), _maybe_pin(grid)


class CpuDeferredVisualPayload:
    """Keeps decoded visual tensors on pinned CPU host RAM until ViT needs them.

    Bypasses ``megatron_mimo_step._move_to_cuda`` (which only moves bare ``torch.Tensor`` /
    ``dict`` / ``list`` / ``tuple``) so deferred visual shards consume **0 GPU bytes**
    until materialized on device.
    """

    def __init__(self, hidden_states: Any, grid_thw: Any) -> None:
        self.hidden_states = hidden_states
        self.grid_thw = grid_thw
        self._patch_offs: list[int] | None = None

    def patch_offsets(self) -> list[int]:
        if self._patch_offs is None:
            per = self.grid_thw.prod(dim=-1).tolist()
            offs = [0]
            for p_ in per:
                offs.append(offs[-1] + int(p_))
            self._patch_offs = offs
        return self._patch_offs

    def slice_images(
        self, img_lo: int, img_hi: int, device: Any
    ) -> tuple[dict, int, int, int]:
        """Materialize ONLY images ``[img_lo, img_hi)`` on ``device`` (0 VRAM for remaining images).

        Returns ``(modality_inputs, patch_lo, patch_hi, chunk_patches)``.
        """
        offs = self.patch_offsets()
        p_lo, p_hi = offs[img_lo], offs[img_hi]
        mi = {
            "images": {
                "qwen_visual": {
                    "hidden_states": self.hidden_states[p_lo:p_hi]
                    .contiguous()
                    .to(device=device, non_blocking=True),
                    "grid_thw": self.grid_thw[img_lo:img_hi]
                    .contiguous()
                    .to(device=device, non_blocking=True),
                }
            }
        }
        return mi, p_lo, p_hi, (p_hi - p_lo)

    def pin_memory(self) -> CpuDeferredVisualPayload:
        self.hidden_states = _maybe_pin(self.hidden_states)
        self.grid_thw = _maybe_pin(self.grid_thw)
        return self

    def to_modality_inputs(self, device: Any) -> dict:
        return {
            "images": {
                "qwen_visual": {
                    "hidden_states": self.hidden_states.to(
                        device=device, non_blocking=True
                    ),
                    "grid_thw": self.grid_thw.to(device=device, non_blocking=True),
                }
            }
        }

    def apply_to_modality_inputs(
        self, modality_inputs: dict | None, device: Any
    ) -> dict:
        """Populate ``hidden_states`` / ``grid_thw`` in place, preserving all preslice metadata."""
        if not isinstance(modality_inputs, dict):
            return self.to_modality_inputs(device)
        qv = (modality_inputs.get("images") or {}).get("qwen_visual")
        if not isinstance(qv, dict):
            return self.to_modality_inputs(device)
        qv["hidden_states"] = self.hidden_states.to(device=device, non_blocking=True)
        qv["grid_thw"] = self.grid_thw.to(device=device, non_blocking=True)
        return modality_inputs


class AsyncB20ImagePrefetcher:
    """Background per-rank image decoder for deferred B20 packs and decoupled window shards."""

    def __init__(
        self, tar_root: str, processor_path: str | None = None, *, max_workers: int = 2
    ) -> None:
        from vit_bubble.data.cached_loader import OnlineImages

        self.tar_root = tar_root
        self.processor_path = processor_path
        self._max_workers = max(1, max_workers)
        self._pool = ThreadPoolExecutor(
            max_workers=self._max_workers, thread_name_prefix="b20_img_dec"
        )
        self._decoders = [
            (
                OnlineImages(tar_root, model=processor_path)
                if processor_path
                else OnlineImages(tar_root)
            )
            for _ in range(self._max_workers)
        ]
        self._futures: dict[Any, Any] = {}
        self._specs_by_mb: dict[int, list[dict]] = {}
        self._also_bwd: set[int] = set()
        self._cpu_bwd_cache: dict[int, tuple[Any, Any]] = {}
        self._next_dec = 0

    def _next_decoder(self) -> Any:
        dec = self._decoders[self._next_dec % len(self._decoders)]
        self._next_dec += 1
        return dec

    def _submit_parallel_specs(self, key: Any, specs: list[dict]) -> None:
        """Fan out a window shard across up to ``max_workers`` decoder threads to slash P1 latency."""
        if self._max_workers <= 1 or len(specs) < 4:
            self._futures[key] = self._pool.submit(
                _decode_and_pin, self._next_decoder(), specs
            )
            return
        n_chunks = min(self._max_workers, len(specs))
        futs: list[Future] = []
        for c in range(n_chunks):
            lo = (c * len(specs)) // n_chunks
            hi = ((c + 1) * len(specs)) // n_chunks
            if hi > lo:
                futs.append(self._pool.submit(self._decoders[c], specs[lo:hi]))
        self._futures[key] = futs

    def _extract_specs_table(self, batches: list[dict]) -> None:
        """Cache and pop lightweight deferred image_specs dicts from all microbatches."""
        self._specs_by_mb.clear()
        for j, b in enumerate(batches):
            mi = b.get("modality_inputs") or {}
            images_mod = mi.get("images") or {}
            qv = images_mod.get("qwen_visual")
            if isinstance(qv, dict) and DEFERRED_SPECS_KEY in qv:
                self._specs_by_mb[j] = qv.pop(DEFERRED_SPECS_KEY)

    def submit_step(self, ordered_mbs: list[int], batches: list[dict]) -> int:
        """Legacy/coupled path: submit deferred Phase-2 packs in ``pre -> aw0`` order."""
        self.clear()
        self._extract_specs_table(batches)
        submitted = 0
        for j in ordered_mbs:
            specs = self._specs_by_mb.get(j)
            if not specs:
                continue
            self._futures[j] = self._pool.submit(
                _decode_and_pin, self._next_decoder(), specs
            )
            submitted += 1
        return submitted

    def submit_decoupled_step(
        self,
        *,
        stage: int,
        p1_winplan: WindowShardPlan | None,
        p3_winplan: WindowShardPlan | None,
        fwd_mbs: list[int],
        bwd_mbs: list[int],
        batches: list[dict],
        skip_p1_win: bool = False,
    ) -> int:
        """Decoupled WinPlan path: submit ONLY this stage's P1 shard, P2 fwd, P2 bwd, and P3 shard.

        Submitted in strict execution priority order:
          1. Phase-1 winplan shard (skipped if already pre-decoded in DataLoader worker!)
          2. Phase-2 forward mbs (``pre -> aw0``)
          3. Phase-2 backward ``owner_b`` mbs (25s overlap during LLM 1F1B!)
          4. Phase-3 winplan shard (25s overlap during LLM 1F1B, pinned on background thread!)
        """
        self.clear()
        self._extract_specs_table(batches)
        submitted = 0

        def _collect_win_specs(wp: WindowShardPlan | None) -> list[dict]:
            if wp is None:
                return []
            segs = wp.slot_segments[stage]
            out_specs: list[dict] = []
            for seg in segs:
                mb_specs = self._specs_by_mb.get(seg.mb)
                if not mb_specs:
                    continue
                # DCVLM images have t == 1 (atomic image per entry_idx)
                if seg.t_lo != 0 or seg.t_hi != 1:
                    raise RuntimeError(
                        f"B20 image entry expected t=[0,1), got [{seg.t_lo},{seg.t_hi}) for mb={seg.mb}"
                    )
                out_specs.append(mb_specs[seg.entry_idx])
            return out_specs

        # 1. Phase-1 winplan shard (parallelized across worker threads if not already pre-decoded!)
        if not skip_p1_win:
            p1_specs = _collect_win_specs(p1_winplan)
            if p1_specs:
                self._submit_parallel_specs("p1_win", p1_specs)
                submitted += 1

        # 2. Phase-2 forward mbs (pinned in worker thread -> zero main-thread pin_memory stall!)
        seen_mb: set[int] = set()
        for j in fwd_mbs:
            specs = self._specs_by_mb.get(j)
            if specs:
                self._futures[j] = self._pool.submit(
                    _decode_and_pin, self._next_decoder(), specs
                )
                seen_mb.add(j)
                submitted += 1

        # 3. Phase-2 backward mbs (reuse CPU decoded pixels when fwd_owner == bwd_owner!)
        for j in bwd_mbs:
            if j in seen_mb:
                self._also_bwd.add(j)
                continue
            specs = self._specs_by_mb.get(j)
            if specs:
                self._futures[("bwd", j)] = self._pool.submit(
                    _decode_and_pin, self._next_decoder(), specs
                )
                submitted += 1

        # 4. Phase-3 winplan shard (single contiguous decode + background pin_memory during 50s LLM 1F1B ->
        #    eliminates 200+ ms synchronous main-thread pin_memory() at Phase 3 entry!)
        p3_specs = _collect_win_specs(p3_winplan)
        if p3_specs:
            self._futures["p3_win"] = self._pool.submit(
                _decode_and_pin, self._next_decoder(), p3_specs
            )
            submitted += 1

        return submitted

    def resolve(self, j: int, modality_inputs: dict, device: Any) -> dict:
        """Materialize ``hidden_states`` and ``grid_thw`` on ``device`` for forward ``mb j``."""
        fut = self._futures.pop(j, None)
        if fut is None:
            return modality_inputs
        pixels, grid = fut.result()
        pixels = _maybe_pin(pixels)
        grid = _maybe_pin(grid)
        if j in self._also_bwd:
            # Keep pinned CPU copy so we can free GPU pixels immediately after no_grad forward
            # and reuse without re-decoding JPEG in owner_b!
            self._cpu_bwd_cache[j] = (pixels, grid)
            self._also_bwd.discard(j)
        dev_p = pixels.to(device=device, non_blocking=True)
        dev_g = grid.to(device=device, non_blocking=True)
        qv = modality_inputs["images"]["qwen_visual"]
        qv["hidden_states"] = dev_p
        qv["grid_thw"] = dev_g
        return modality_inputs

    def resolve_bwd_cpu(self, j: int) -> CpuDeferredVisualPayload | None:
        """Return pinned CPU visual payload for decoupled backward ``mb j`` (0 GPU bytes)."""
        cached = self._cpu_bwd_cache.pop(j, None)
        if cached is not None:
            pixels, grid = cached
            return CpuDeferredVisualPayload(_maybe_pin(pixels), _maybe_pin(grid))
        fut = self._futures.pop(("bwd", j), None)
        if fut is None:
            return None
        pixels, grid = fut.result()
        return CpuDeferredVisualPayload(_maybe_pin(pixels), _maybe_pin(grid))

    def resolve_bwd(self, j: int, modality_inputs: dict, device: Any) -> dict:
        """Materialize ``hidden_states`` and ``grid_thw`` on ``device`` for decoupled backward ``mb j``."""
        cached = self._cpu_bwd_cache.pop(j, None)
        if cached is not None:
            pixels, grid = cached
            qv = modality_inputs["images"]["qwen_visual"]
            qv["hidden_states"] = pixels.to(device=device, non_blocking=True)
            qv["grid_thw"] = grid.to(device=device, non_blocking=True)
            return modality_inputs
        fut = self._futures.pop(("bwd", j), None)
        if fut is None:
            # Already decoded on this stage or pre-decoded by collate
            return modality_inputs
        pixels, grid = fut.result()
        pixels = _maybe_pin(pixels)
        grid = _maybe_pin(grid)
        qv = modality_inputs["images"]["qwen_visual"]
        qv["hidden_states"] = pixels.to(device=device, non_blocking=True)
        qv["grid_thw"] = grid.to(device=device, non_blocking=True)
        return modality_inputs

    def resolve_window_shard(self, key: str, device: Any) -> dict | None:
        """Materialize ``{'images': {'qwen_visual': {'hidden_states', 'grid_thw'}}}`` for ``'p1_win'`` or ``'p3_win'``."""
        import torch

        fut = self._futures.pop(key, None)
        if fut is None:
            return None
        if isinstance(fut, list):
            parts = [f.result() for f in fut]
            pixels = _maybe_pin(torch.cat([p for p, _ in parts], dim=0))
            grid = _maybe_pin(torch.cat([g for _, g in parts], dim=0))
        else:
            pixels, grid = fut.result()
            pixels = _maybe_pin(pixels)
            grid = _maybe_pin(grid)
        return {
            "images": {
                "qwen_visual": {
                    "hidden_states": pixels.to(device=device, non_blocking=True),
                    "grid_thw": grid.to(device=device, non_blocking=True),
                }
            }
        }

    def clear(self) -> None:
        for fut in self._futures.values():
            if isinstance(fut, list):
                for f in fut:
                    f.cancel()
            else:
                fut.cancel()
        self._futures.clear()
        self._specs_by_mb.clear()
        self._also_bwd.clear()
        self._cpu_bwd_cache.clear()

    def shutdown(self) -> None:
        self.clear()
        self._pool.shutdown(wait=False)


class DecoupledMVBenchWindowCollate:
    """DataLoader window collate (``K=m`` mbs/window) for MVBench & generic lazy-video MIMO datasets.

    Runs inside spawned DataLoader workers:
      1. Runs the lazy-video metadata pass for all ``K`` microbatches (zero pixel decode).
      2. Extracts identical per-replica ``grid_thw`` lists and invokes ``DecoupledWinPlanPlanner``
         deterministically (zero cross-rank communication).
      3. Decodes ONLY the exact video frame rows required by this rank for:
         - Phase-1 winplan shard (attached on ``adapted[0][P1_WIN_SHARD_KEY]``),
         - Phase-2 forward mbs owned by this rank,
         - Phase-2 backward ``owner_b`` mbs owned by this rank,
         - Phase-3 winplan shard (attached on ``adapted[0][P3_WIN_SHARD_KEY]``).
    """

    def __init__(
        self,
        inner: Any,
        *,
        K: int,
        language_dp_size: int,
        encoder_dp_size: int,
        planner_cfg: Any,
    ) -> None:
        self.inner = inner
        self.K = K
        self.ldp = language_dp_size
        self.edp = encoder_dp_size
        self.scale = encoder_dp_size // language_dp_size
        self.rank = inner.encoder_dp_rank
        self.replica = self.rank // self.scale
        self.stage = self.rank % self.scale
        self.planner_cfg = planner_cfg
        self._planner: Any = None

    def _get_planner(self) -> Any:
        if self._planner is None:
            from training_musa_adaptor.integrations.multi_modal_hetero.bubble_schedule.planner import (
                DecoupledWinPlanPlanner,
            )

            self._planner = DecoupledWinPlanPlanner(self.planner_cfg)
        return self._planner

    def _lazy_mb(self, items: list[Any]) -> tuple[dict, Any]:
        import finetune_qwen35_vl as fq

        inner = self.inner
        vp = inner.processor.video_processor
        rec = fq._LazyVideoRecorder()
        with fq._lazy_video_pass(vp, rec):
            raw = inner.base_collate(items)
        adapted = fq._adapt_qwen35_hf_batch(
            raw,
            inner.spec,
            seq_length=inner.seq_length,
            pad_to_seq_length=inner.pad_to_seq_length,
            batch_spec=inner.batch_spec,
            pad_to_multiple_of=inner.pad_to_multiple_of,
        )

        def _decode_rows(rows):
            return fq._decode_video_rows(vp, rec, rows)

        return adapted, _decode_rows

    def _decode_win_segments(
        self,
        segs: Sequence[WinSegment],
        encs: list[dict | None],
        decoders: list[Any],
        rep_entry_offsets: list[list[int]],
        rep_img_lo: list[int],
    ) -> dict | None:
        import torch

        if not segs:
            return None
        hs_parts = []
        grid_rows = []
        for seg in segs:
            m = seg.mb
            global_k = rep_img_lo[m] + seg.entry_idx
            enc_m = encs[m]
            assert enc_m is not None
            idx_col = enc_m["hidden_states"][:, 0]
            base_off = rep_entry_offsets[m][global_k]
            frame_p = seg.h * seg.w
            lo_p = base_off + seg.t_lo * frame_p
            hi_p = base_off + seg.t_hi * frame_p
            rows = idx_col[lo_p:hi_p].to(torch.long)
            hs_parts.append(decoders[m](rows))
            grid_rows.append([seg.t, seg.h, seg.w])
        return {
            "images": {
                "qwen_visual": {
                    "hidden_states": torch.cat(hs_parts, dim=0),
                    "grid_thw": torch.tensor(grid_rows, dtype=torch.long).reshape(
                        -1, 3
                    ),
                }
            }
        }

    def __call__(self, items: list[Any]) -> list[dict]:
        import torch

        from training_musa_adaptor.integrations.multi_modal_hetero.dp_helpers import (
            ENCODER_FULL_GRID_KEY,
            ENCODER_PRESLICED_KEY,
            IMAGES_PER_SAMPLE_KEY,
        )

        K = self.K
        if len(items) % K != 0:
            raise ValueError(
                f"DecoupledMVBenchWindowCollate expected multiple of K={K}, got {len(items)}"
            )
        gbs_mb = len(items) // K
        groups = [items[i * gbs_mb : (i + 1) * gbs_mb] for i in range(K)]

        spec = self.inner.spec
        adapted: list[dict] = []
        decoders: list[Any] = []
        encs: list[dict | None] = []
        rep_grids: list[tuple[tuple[int, int, int], ...]] = []
        rep_img_lo: list[int] = []
        rep_img_hi: list[int] = []
        global_entry_offs: list[list[int]] = []

        for m in range(K):
            ad, dec = self._lazy_mb(groups[m])
            adapted.append(ad)
            decoders.append(dec)
            mi = ad.get("modality_inputs") or {}
            enc = (mi.get(spec.image_modality_name) or {}).get(spec.image_encoder_key)
            encs.append(enc)
            if enc is None:
                rep_grids.append(())
                rep_img_lo.append(0)
                rep_img_hi.append(0)
                global_entry_offs.append([0])
                continue
            g = enc["grid_thw"]
            cnts = enc[IMAGES_PER_SAMPLE_KEY].tolist()
            per = len(cnts) // self.ldp
            lo_img = sum(cnts[: self.replica * per])
            hi_img = sum(cnts[: (self.replica + 1) * per])
            rep_img_lo.append(lo_img)
            rep_img_hi.append(hi_img)
            g_list = g.tolist()
            rep_grids.append(
                tuple(
                    (int(row[0]), int(row[1]), int(row[2]))
                    for row in g_list[lo_img:hi_img]
                )
            )
            offs = [0] + g.prod(dim=-1).cumsum(0).tolist()
            global_entry_offs.append(offs)

        planner = self._get_planner()
        sched = planner.build_schedule(stage=self.stage, grids_by_mb=rep_grids)

        # Decode Phase-1 and Phase-3 window shards for this stage
        p1_shard = (
            self._decode_win_segments(
                sched.phase1_winplan.slot_segments[self.stage],
                encs,
                decoders,
                global_entry_offs,
                rep_img_lo,
            )
            if sched.phase1_winplan is not None
            else None
        )
        p3_shard_raw = (
            self._decode_win_segments(
                sched.phase3_winplan.slot_segments[self.stage],
                encs,
                decoders,
                global_entry_offs,
                rep_img_lo,
            )
            if sched.phase3_winplan is not None
            else None
        )
        # Keep P3 window shard on CPU RAM during LLM 1F1B (0 GPU bytes!)
        if p3_shard_raw is not None:
            qv3 = p3_shard_raw["images"]["qwen_visual"]
            p3_shard: Any = CpuDeferredVisualPayload(
                qv3["hidden_states"], qv3["grid_thw"]
            )
        else:
            p3_shard = None

        # Decode per-mb pixels ONLY where this stage needs whole-mb forward or backward
        p1_wp_mbs = sched.p1_winplan_mbs
        p3_wp_mbs = sched.p3_winplan_mbs
        ip = self.inner.processor.image_processor
        feat_dim = 3 * ip.temporal_patch_size * (ip.patch_size**2)

        for m in range(K):
            ad = adapted[m]
            ad[REPLICA_GRIDS_KEY] = rep_grids[m]
            enc = encs[m]
            if enc is None:
                continue
            sp = sched.spec_of(m)
            needs_fwd = (
                (not sp.empty) and (m not in p1_wp_mbs) and (sp.owner == self.stage)
            )
            needs_decoupled_bwd = (
                (not sp.empty)
                and (m not in p3_wp_mbs)
                and (sp.effective_bwd_owner == self.stage)
                and sp.is_decoupled_bwd
            )
            g = enc["grid_thw"]
            cnts = enc[IMAGES_PER_SAMPLE_KEY]
            lo_img, hi_img = rep_img_lo[m], rep_img_hi[m]
            if needs_fwd or needs_decoupled_bwd:
                offs = global_entry_offs[m]
                rows = enc["hidden_states"][offs[lo_img] : offs[hi_img], 0].to(
                    torch.long
                )
                hs_dec = decoders[m](rows)
                local_grid_dec = g[lo_img:hi_img].contiguous()
            else:
                hs_dec = None
                local_grid_dec = None

            if needs_decoupled_bwd and hs_dec is not None:
                # Store decoupled backward payload on CPU RAM (0 GPU bytes during LLM 1F1B!)
                ad[DECOUPLED_BWD_INPUTS_KEY] = CpuDeferredVisualPayload(
                    hs_dec, local_grid_dec
                )

            if needs_fwd and hs_dec is not None:
                hs = hs_dec
                local_grid = local_grid_dec
                preslice = torch.tensor([lo_img, hi_img], dtype=torch.long)
            else:
                hs = torch.empty((0, feat_dim), dtype=torch.float32)
                local_grid = torch.empty((0, 3), dtype=torch.long)
                preslice = torch.tensor([lo_img, lo_img], dtype=torch.long)

            ad["modality_inputs"][spec.image_modality_name][spec.image_encoder_key] = {
                "hidden_states": hs,
                "grid_thw": local_grid,
                IMAGES_PER_SAMPLE_KEY: cnts,
                ENCODER_PRESLICED_KEY: preslice,
                ENCODER_FULL_GRID_KEY: g,
            }

        adapted[0][P1_WIN_SHARD_KEY] = p1_shard
        adapted[0][P3_WIN_SHARD_KEY] = p3_shard
        return adapted


class FlatWindowLoader:
    """Iterate a window DataLoader (yielding lists of K microbatches) as single microbatches."""

    def __init__(self, loader: Any) -> None:
        self.loader = loader

    def __iter__(self):
        for window in self.loader:
            if isinstance(window, dict):
                yield window
            else:
                yield from window

    def __len__(self) -> int:
        return len(self.loader)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.loader, name)
