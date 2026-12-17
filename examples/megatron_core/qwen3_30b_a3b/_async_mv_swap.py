"""Race-free asynchronous slab host swap for FP32 Adam optimizer states.

Moves selected optimizer states (``exp_avg``, ``exp_avg_sq``, ``master_param``)
into ``256 MiB`` pinned host slabs after each optimizer step, releases GPU slabs
progressively during microbatch 1 forward once D2H events complete, and
prefetches H2D into compute-stream-allocated slabs during the last microbatch's
backward pass.
"""

from __future__ import annotations

import os
import time

import torch


class AsyncMVSwapController:
    """Multi-stage race-free async D2H/H2D slab swap for FP32 Adam optimizer states.

    - D2H launches on a dedicated swap stream after ``ChainedOptimizer.step()`` and keeps
      GPU tensor references alive in ``pending_d2h`` until ``ev.synchronize()`` completes
      at ``d2h_release_layers`` during microbatch 1 forward.
    - H2D allocates destination tensors on the compute stream (reusing freed activation
      blocks in the same caching-allocator pool) and copies asynchronously on the swap
      stream at ``h2d_prefetch_layers`` during the last microbatch's backward.
    """

    def __init__(
        self,
        *,
        swap_frac: float,
        swap_keys: list[str],
        d2h_release_layers: list[int],
        h2d_prefetch_layers: list[int],
    ) -> None:
        if len(d2h_release_layers) != len(h2d_prefetch_layers):
            raise ValueError(
                "--d2h-release-layers and --h2d-prefetch-layers must have equal length "
                f"(got {len(d2h_release_layers)} vs {len(h2d_prefetch_layers)})"
            )
        self.swap_frac = swap_frac
        self.swap_keys = tuple(swap_keys)
        self.d2h_release_layers = list(d2h_release_layers)
        self.h2d_prefetch_layers = list(h2d_prefetch_layers)
        self.rank = int(os.environ.get("RANK", "0"))
        self._stream: torch.cuda.Stream | None = None
        # Per-group list of (device, dtype, pinned_host_slab, entries), where each entry
        # is (state_dict, key, shape, offset, numel, host_view).
        self._groups: list[
            list[
                tuple[
                    torch.device,
                    torch.dtype,
                    torch.Tensor,
                    list[tuple[dict, str, torch.Size, int, int, torch.Tensor]],
                ]
            ]
        ] = []
        self._pending_d2h: dict[int, tuple[torch.cuda.Event, list[torch.Tensor]]] = {}
        self._prefetched_slabs: dict[tuple[int, int], torch.Tensor] = {}
        self._live_gpu_slabs: dict[tuple[int, int], torch.Tensor] = {}
        self._h2d_events: dict[int, torch.cuda.Event] = {}
        self._mb = 0
        self._h2d_started: set[int] = set()
        self._d2h_wait_ms = 0.0
        self._optimizer_hooked = False

    def _swap_stream(self) -> torch.cuda.Stream:
        if self._stream is None:
            self._stream = torch.cuda.Stream(device=torch.cuda.current_device())
        return self._stream

    @staticmethod
    def _walk_inner(opt):
        children = getattr(opt, "chained_optimizers", None)
        if children is not None:
            out = []
            for child in children:
                out.extend(AsyncMVSwapController._walk_inner(child))
            return out
        inner = getattr(opt, "optimizer", None)
        return [inner] if inner is not None else []

    @staticmethod
    def _partition_items(items, n_groups: int):
        groups: list[list] = [[] for _ in range(n_groups)]
        totals = [0] * n_groups
        for item in items:
            idx = min(range(n_groups), key=lambda i: totals[i])
            groups[idx].append(item)
            totals[idx] += item[0]
        return groups

    def _release_d2h_group(self, gidx: int) -> None:
        entry = self._pending_d2h.pop(gidx, None)
        if entry is None:
            return
        ev, tensors = entry
        t0 = time.monotonic()
        ev.synchronize()
        self._d2h_wait_ms += (time.monotonic() - t0) * 1000.0
        tensors.clear()

    def _finish_all_d2h(self) -> None:
        for gidx in list(self._pending_d2h.keys()):
            self._release_d2h_group(gidx)

    def _start_h2d_group(self, gidx: int) -> None:
        if not self._groups or gidx in self._h2d_started:
            return
        self._finish_all_d2h()
        group_slabs = self._groups[gidx]
        if not group_slabs:
            self._h2d_started.add(gidx)
            return
        cur = torch.cuda.current_stream()
        ev_bwd = torch.cuda.Event()
        ev_bwd.record(cur)
        stream = self._swap_stream()
        stream.wait_event(ev_bwd)
        allocated = []
        for slab_idx, (dev, dt, h_slab, _entries) in enumerate(group_slabs):
            # Allocate one contiguous slab per (group, dtype) on the compute stream so
            # freed activation blocks are reused directly with minimal launch overhead.
            g_slab = torch.empty(h_slab.shape, dtype=dt, device=dev)
            g_slab.record_stream(stream)
            allocated.append((slab_idx, g_slab, h_slab))
        with torch.cuda.stream(stream):
            for slab_idx, g_slab, h_slab in allocated:
                g_slab.copy_(h_slab, non_blocking=True)
                self._prefetched_slabs[(gidx, slab_idx)] = g_slab
        ev_h2d = torch.cuda.Event()
        ev_h2d.record(stream)
        self._h2d_events[gidx] = ev_h2d
        self._h2d_started.add(gidx)

    def attach_model(self, model: torch.nn.Module, num_mbs: int) -> None:
        d2h_map = {
            layer_num: idx for idx, layer_num in enumerate(self.d2h_release_layers)
        }
        h2d_map = {
            layer_num: idx for idx, layer_num in enumerate(self.h2d_prefetch_layers)
        }

        for layer in model.decoder.layers:
            lnum = int(layer.layer_number)
            hook_mod = layer.mlp.experts.linear_fc1
            if lnum == 1:

                def _pre_l1(_mod, _inp):
                    if not _mod.training or not torch.is_grad_enabled():
                        return
                    self._mb += 1

                hook_mod.register_forward_pre_hook(_pre_l1)

            if lnum in d2h_map:
                gidx = d2h_map[lnum]

                def _make_rel(idx: int):
                    def _pre_rel(_mod, _inp):
                        if not _mod.training or not torch.is_grad_enabled():
                            return
                        if self._mb >= 1 and idx in self._pending_d2h:
                            self._release_d2h_group(idx)

                    return _pre_rel

                hook_mod.register_forward_pre_hook(_make_rel(gidx))

            if lnum in h2d_map:
                gidx = h2d_map[lnum]

                def _make_pref(idx: int):
                    def _fwd_attach_bwd(_mod, _inp, out):
                        if not _mod.training or not torch.is_grad_enabled():
                            return
                        if (
                            self._mb >= num_mbs
                            and self._groups
                            and idx not in self._h2d_started
                        ):
                            tensor = out[0] if isinstance(out, tuple) else out
                            if torch.is_tensor(tensor) and tensor.requires_grad:

                                def _on_grad(_grad):
                                    self._start_h2d_group(idx)

                                tensor.register_hook(_on_grad)

                    return _fwd_attach_bwd

                hook_mod.register_forward_hook(_make_pref(gidx))

    def install_optimizer_hook(self) -> None:
        if self._optimizer_hooked:
            return
        import megatron.core.optimizer as mopt

        orig_chained_step = mopt.ChainedOptimizer.step
        ctrl = self

        def _wrapped_step(opt_self, *args, **kwargs):
            t0 = time.monotonic()
            ctrl._finish_all_d2h()
            if not ctrl._groups:
                # First step only: clear fragmented activation cache before Adam allocates states.
                torch.cuda.empty_cache()
            if ctrl._groups:
                for gidx in range(len(ctrl._groups)):
                    if gidx not in ctrl._h2d_started:
                        ctrl._start_h2d_group(gidx)
                cur = torch.cuda.current_stream()
                for ev in ctrl._h2d_events.values():
                    cur.wait_event(ev)
                ctrl._h2d_events.clear()
                for gidx, group_slabs in enumerate(ctrl._groups):
                    for slab_idx, (_dev, _dt, _h_slab, entries) in enumerate(
                        group_slabs
                    ):
                        g_slab = ctrl._prefetched_slabs.pop((gidx, slab_idx))
                        g_slab.record_stream(cur)
                        ctrl._live_gpu_slabs[(gidx, slab_idx)] = g_slab
                        for st, key, shape, off, numel, _hbuf in entries:
                            st[key] = g_slab[off : off + numel].view(shape)
                ctrl._h2d_started.clear()
            t1 = time.monotonic()
            res = orig_chained_step(opt_self, *args, **kwargs)
            t2 = time.monotonic()
            ctrl._mb = 0

            if not ctrl._groups:
                candidates = []
                for inner in ctrl._walk_inner(opt_self):
                    for st in inner.state.values():
                        for key in ctrl.swap_keys:
                            tensor = st.get(key)
                            if torch.is_tensor(tensor) and tensor.is_cuda:
                                nbytes = tensor.numel() * tensor.element_size()
                                candidates.append((nbytes, id(st), key, st, tensor))
                candidates.sort(key=lambda item: -item[0])
                total_bytes = sum(item[0] for item in candidates)
                target_bytes = total_bytes * ctrl.swap_frac
                moved = 0
                chosen = []
                for item in candidates:
                    if moved >= target_bytes:
                        break
                    chosen.append(item)
                    moved += item[0]
                raw_groups = ctrl._partition_items(chosen, len(ctrl.d2h_release_layers))
                max_slab_bytes = 256 * 1024 * 1024
                slab_count = 0
                for raw_items in raw_groups:
                    by_key: dict[tuple[torch.device, torch.dtype], list] = {}
                    for _nb, _sid, key, st, tensor in raw_items:
                        by_key.setdefault((tensor.device, tensor.dtype), []).append(
                            (st, key, tensor.shape, tensor.numel(), _nb)
                        )
                    group_slabs = []
                    for (dev, dt), items in by_key.items():
                        # Cap slab size at ~256 MiB so H2D slabs reuse freed activation
                        # blocks cleanly (retries=0) while cutting DMA launches ~30x.
                        chunks: list[list] = []
                        cur_chunk: list = []
                        cur_bytes = 0
                        for item in items:
                            if cur_chunk and cur_bytes + item[4] > max_slab_bytes:
                                chunks.append(cur_chunk)
                                cur_chunk = []
                                cur_bytes = 0
                            cur_chunk.append(item)
                            cur_bytes += item[4]
                        if cur_chunk:
                            chunks.append(cur_chunk)
                        for chunk in chunks:
                            total_elems = sum(it[3] for it in chunk)
                            h_slab = torch.empty(
                                total_elems, dtype=dt, device="cpu", pin_memory=True
                            )
                            entries = []
                            off = 0
                            for st, key, shape, numel, _nb in chunk:
                                hbuf = h_slab[off : off + numel].view(shape)
                                entries.append((st, key, shape, off, numel, hbuf))
                                off += numel
                            group_slabs.append((dev, dt, h_slab, entries))
                            slab_count += 1
                    ctrl._groups.append(group_slabs)
                if ctrl.rank == 0:
                    print(
                        f"[async_mv_swap] init keys={list(ctrl.swap_keys)} "
                        f"moved={moved / 1024**3:.2f}/"
                        f"{total_bytes / 1024**3:.2f} GiB tensors={len(chosen)} "
                        f"slabs={slab_count} "
                        f"d2h_layers={ctrl.d2h_release_layers} "
                        f"h2d_layers={ctrl.h2d_prefetch_layers}",
                        flush=True,
                    )

            if ctrl._groups:
                ev_opt = torch.cuda.Event()
                ev_opt.record(torch.cuda.current_stream())
                stream = ctrl._swap_stream()
                stream.wait_event(ev_opt)
                with torch.cuda.stream(stream):
                    for gidx, group_slabs in enumerate(ctrl._groups):
                        kept = []
                        for slab_idx, (_dev, _dt, h_slab, entries) in enumerate(
                            group_slabs
                        ):
                            g_slab = ctrl._live_gpu_slabs.pop((gidx, slab_idx), None)
                            slab_intact = False
                            if g_slab is not None:
                                slab_ptr = g_slab.untyped_storage().data_ptr()
                                slab_intact = all(
                                    torch.is_tensor(gt := st[key])
                                    and gt.is_cuda
                                    and gt.is_contiguous()
                                    and gt.storage_offset() == off
                                    and gt.untyped_storage().data_ptr() == slab_ptr
                                    for st, key, _shape, off, _numel, _hbuf in entries
                                )
                            if slab_intact and g_slab is not None:
                                g_slab.record_stream(stream)
                                h_slab.copy_(g_slab, non_blocking=True)
                                kept.append(g_slab)
                                for st, key, _shape, _off, _numel, hbuf in entries:
                                    st[key] = hbuf
                            else:
                                for st, key, _shape, _off, _numel, hbuf in entries:
                                    gt = st[key]
                                    if torch.is_tensor(gt) and gt.is_cuda:
                                        gt.record_stream(stream)
                                        hbuf.copy_(gt, non_blocking=True)
                                        kept.append(gt)
                                        st[key] = hbuf
                        ev_g = torch.cuda.Event()
                        ev_g.record(stream)
                        ctrl._pending_d2h[gidx] = (ev_g, kept)
            t3 = time.monotonic()
            d2h_wait = ctrl._d2h_wait_ms
            ctrl._d2h_wait_ms = 0.0
            if ctrl.rank == 0:
                stats = torch.cuda.memory_stats()
                retries = stats.get("num_alloc_retries", -1)
                alloc_gib = torch.cuda.memory_allocated() / 1024**3
                res_gib = torch.cuda.memory_reserved() / 1024**3
                print(
                    f"[async_mv_swap] d2h_wait={d2h_wait:.1f}ms "
                    f"h2d_wait={(t1 - t0) * 1000:.1f}ms "
                    f"opt={(t2 - t1) * 1000:.1f}ms "
                    f"d2h_launch={(t3 - t2) * 1000:.1f}ms "
                    f"alloc={alloc_gib:.2f}GiB res={res_gib:.2f}GiB retries={retries}",
                    flush=True,
                )
            return res

        mopt.ChainedOptimizer.step = _wrapped_step
        self._optimizer_hooked = True
