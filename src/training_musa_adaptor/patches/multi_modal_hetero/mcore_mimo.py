"""Zero-edit AttrPatches for Megatron-LM v0.20.1 colocated MIMO modules.

Targets only 4 existing Megatron-Core files:
  - megatron.core.models.mimo.optimizer (MimoOptimizer.step decoupled_grad fix)
  - megatron.core.models.mimo.config.role (RankRole colocated PP>1 stage info)
  - megatron.core.models.mimo.model.base (MimoModel colocated PP>1 + variable-row comms)
  - megatron.core.models.mimo.comm.colocated_communicator (PP>1 / CP>1 / variable rows)
"""

from __future__ import annotations

import functools
import logging
from typing import TYPE_CHECKING, Any

from ..._engine import AttrPatch
from ...integrations.multi_modal_hetero._mimo_ops import (
    _PRECOMPUTED_ATTR,
    encode_and_communicate,
)

if TYPE_CHECKING:
    import torch
    import torch.distributed as dist

__all__ = ["PATCHES"]

_MCORE_GATE = ("megatron-core >=0.20,<0.21",)
_MCORE_REVIEWED = "v0.20.1 (f7aa73b2d9cd)"


# ── 1. MimoOptimizer.step (decoupled_grad fix) ──────────────────────────────


def _patch_mimo_optimizer_step(original):
    import torch

    @functools.wraps(original)
    @torch.no_grad()
    def step(self) -> tuple[bool, float | None, int | None]:
        import torch
        from megatron.core.models.mimo.optimizer import clip_grad_by_total_norm_fp32

        from ...integrations.multi_modal_hetero._accel import (
            current_device as _current_device,
        )

        found_inf = self.prepare_grads()
        dev = _current_device()
        found_inf_tensor = torch.tensor([found_inf], dtype=torch.float32, device=dev)
        torch.distributed.all_reduce(
            found_inf_tensor, op=torch.distributed.ReduceOp.MAX
        )
        found_inf = found_inf_tensor.item() > 0
        if found_inf:
            return False, None, None

        grad_norm = self.get_grad_norm()

        for opt in self._active_optimizers:
            if getattr(opt, "is_stub_optimizer", False):
                continue
            params = opt.get_parameters()
            if params and opt.config.clip_grad > 0.0:
                clip_grad_by_total_norm_fp32(
                    params,
                    max_norm=opt.config.clip_grad,
                    total_norm=grad_norm,
                    use_decoupled_grad=opt.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8,
                )

        num_zeros = self.count_zeros() if self.config.log_num_zeros_in_grad else None
        success = self.step_with_ready_grads()

        success_tensor = torch.tensor(
            [1 if success else 0], dtype=torch.int, device=dev
        )
        torch.distributed.all_reduce(success_tensor, op=torch.distributed.ReduceOp.MIN)
        success = bool(success_tensor.item())

        return success, grad_norm, num_zeros

    return step


# ── 2. RankRole (colocated PP>1 stage info) ─────────────────────────────────


def _patch_rank_role_build(original):
    @functools.wraps(original)
    def build(cls, modality_module_names: list[str], module_to_grid_map=None):
        if module_to_grid_map is None:
            return cls._colocated(modality_module_names)
        if cls._all_grids_colocated(module_to_grid_map):
            from megatron.core.models.mimo.config.role import (
                MIMO_LANGUAGE_MODULE_KEY,
                ModuleLayout,
                ModuleStageInfo,
            )

            all_module_names = list(modality_module_names) + [MIMO_LANGUAGE_MODULE_KEY]
            modules = {}
            for name in all_module_names:
                grid = module_to_grid_map.get(name)
                if grid is not None and "pp" in grid.dim_names:
                    pp_group = grid.get_pg("pp")
                    pp_rank, pp_size = pp_group.rank(), pp_group.size()
                    modules[name] = ModuleStageInfo(
                        is_first_stage=(pp_rank == 0),
                        is_last_stage=(pp_rank == pp_size - 1),
                    )
                else:
                    modules[name] = ModuleStageInfo(
                        is_first_stage=True, is_last_stage=True
                    )
            return cls(modules=modules, mode=ModuleLayout.COLOCATED)
        return cls._from_grid_map(module_to_grid_map)

    return build


# ── 3. MimoModel (colocated PP>1 + variable-row comms + precomputed Phase-1) ──


def _patch_mimo_model_init(original):
    @functools.wraps(original)
    def __init__(self, mimo_config, cp_group=None, tp_group=None) -> None:
        original(self, mimo_config, cp_group=cp_group, tp_group=tp_group)
        from megatron.core.models.mimo.config.role import MIMO_LANGUAGE_MODULE_KEY

        lang_info = self.role.modules.get(MIMO_LANGUAGE_MODULE_KEY)
        self.lm_has_pp = lang_info is not None and not (
            lang_info.is_first_stage and lang_info.is_last_stage
        )

    return __init__


def _patch_mimo_model_forward(original):
    @functools.wraps(original)
    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        loss_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        modality_inputs: dict[str, dict[str, Any]] | None = None,
        packing_kwargs: dict | None = None,
        modality_token_indices: dict[str, torch.Tensor] | None = None,
    ):
        from megatron.core.models.mimo.config.role import (
            MIMO_LANGUAGE_MODULE_KEY,
            ModuleLayout,
        )

        input_tensors = getattr(self, "input_tensors", None)

        if self.role.mode == ModuleLayout.COLOCATED:
            if getattr(self, "lm_has_pp", False) and input_tensors is not None:
                lm_result, loss_mask = self._forward_language_module(
                    input_ids,
                    position_ids,
                    attention_mask,
                    loss_mask,
                    labels,
                    {MIMO_LANGUAGE_MODULE_KEY: input_tensors},
                    packing_kwargs=packing_kwargs,
                    modality_token_indices=modality_token_indices,
                )
                if isinstance(lm_result, dict):
                    lm_result = lm_result[MIMO_LANGUAGE_MODULE_KEY]
                return lm_result, loss_mask

            return self._forward_all_modules(
                input_ids,
                position_ids,
                attention_mask,
                loss_mask,
                labels,
                modality_inputs,
                packing_kwargs=packing_kwargs,
                modality_token_indices=modality_token_indices,
            )

        if self.role.mode == ModuleLayout.NON_COLOCATED:
            if self.role.has_modality_modules:
                return (
                    self._forward_encoders(input_ids, modality_inputs, input_tensors),
                    loss_mask,
                )
            if self.role.has_language_module:
                return self._forward_language_module(
                    input_ids,
                    position_ids,
                    attention_mask,
                    loss_mask,
                    labels,
                    input_tensors,
                    packing_kwargs=packing_kwargs,
                    modality_token_indices=modality_token_indices,
                )
            raise RuntimeError(f"Rank has no modules assigned in role: {self.role}")

        raise NotImplementedError(
            f"Pipeline mode {self.role.mode} is not yet supported"
        )

    return forward


def _patch_mimo_model_forward_all_modules(original):
    @functools.wraps(original)
    def _forward_all_modules(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None,
        attention_mask: torch.Tensor | None,
        loss_mask: torch.Tensor | None,
        labels: torch.Tensor | None,
        modality_inputs: dict[str, dict[str, Any]] | None,
        packing_kwargs: dict | None = None,
        modality_token_indices: dict[str, torch.Tensor] | None = None,
    ):
        packed_seq_params = self._build_packed_seq_params(packing_kwargs)
        owns_mtp = self._language_model_owns_mtp()

        encoder_embeddings = getattr(self, _PRECOMPUTED_ATTR, None)
        if encoder_embeddings is not None:
            modality_embeddings = dict(encoder_embeddings)
        else:
            modality_embeddings = encode_and_communicate(
                self, modality_inputs, input_ids=input_ids
            )

        text_embeddings = self.get_text_embeddings(
            input_ids,
            position_ids,
            self.special_token_ids,
            text_token_indices=(modality_token_indices or {}).get("text"),
        )
        modality_embeddings["text"] = text_embeddings

        combined_embeddings = self.align_embeddings_by_token_positions(
            modality_embeddings=modality_embeddings,
            input_ids=input_ids,
            special_token_ids=self.special_token_ids,
            modality_token_indices=modality_token_indices,
        )

        combined_embeddings, labels, loss_mask, packed_seq_params = (
            self._shard_language_inputs(
                embeddings=combined_embeddings,
                labels=labels,
                loss_mask=loss_mask,
                packed_seq_params=packed_seq_params,
            )
        )
        mtp_input_ids, position_ids, mtp_input_mask = self._prepare_mtp_inputs(
            input_ids=input_ids,
            position_ids=position_ids,
            packed_seq_params=packed_seq_params,
            owns_mtp=owns_mtp,
            text_token_indices=(modality_token_indices or {}).get("text"),
        )

        lm_output = self.language_model(
            input_ids=mtp_input_ids,
            position_ids=position_ids,
            decoder_input=combined_embeddings,
            labels=labels,
            loss_mask=loss_mask,
            mtp_input_mask=mtp_input_mask,
            attention_mask=None,
            packed_seq_params=packed_seq_params,
        )
        return lm_output, loss_mask

    return _forward_all_modules


# ── 4. ColocatedBridgeCommunicator (dest PP>1 / CP>1 / variable rows) ───────


def _sum_over_dest_cp(grad: torch.Tensor, comm) -> torch.Tensor:
    import torch.distributed as dist

    grad = grad.contiguous()
    if getattr(comm, "dest_cp_pg", None) is not None:
        dist.all_reduce(grad, group=comm.dest_cp_pg)
    return grad


def _all_gather_rows(tensor: torch.Tensor, group: dist.ProcessGroup, counts: list[int]):
    import torch
    import torch.distributed as dist

    longest = max(max(counts), 1)
    src = tensor.contiguous()
    if src.shape[0] != longest:
        padded = src.new_zeros((longest,) + tuple(src.shape[1:]))
        padded[: src.shape[0]] = src
        src = padded
    out = torch.empty(
        (longest * len(counts),) + tuple(src.shape[1:]),
        dtype=src.dtype,
        device=src.device,
    )
    dist.all_gather_into_tensor(out, src, group=group)
    return torch.cat(
        [out[i * longest : i * longest + n] for i, n in enumerate(counts)], dim=0
    )


def _comm_build_fan_out_gather_groups(comm) -> list[list[int]]:
    groups: list[list[int]] = []
    for src_dp_idx in range(comm.src_dp_size):
        siblings = range(src_dp_idx * comm.scale, (src_dp_idx + 1) * comm.scale)
        for local_idx in range(comm.dest_replica_size):
            groups.append([comm.dest_replicas[d][local_idx] for d in siblings])
    return groups


def _comm_validate_sample_alignment(comm) -> None:
    from megatron.core.models.mimo.comm.colocated_communicator import BridgeDirection

    for rank, (src_dp, _) in comm.rank_to_src_pos.items():
        dest_dp = comm.rank_to_dest_pos[rank][0]
        if comm.direction is BridgeDirection.FAN_IN:
            aligned = src_dp // comm.scale == dest_dp
        elif comm.direction is BridgeDirection.FAN_OUT:
            aligned = dest_dp // comm.scale == src_dp
        else:
            aligned = src_dp == dest_dp
        if not aligned:
            raise ValueError(
                f"ColocatedBridgeCommunicator: rank {rank} is src DP {src_dp} but dest "
                f"DP {dest_dp} ({comm.direction.value}, scale={comm.scale}); the two "
                "layouts assign it unrelated samples. Order the destination grid so "
                "each DP replica is a contiguous block of ranks (dp outermost, e.g. "
                f"[tp, cp, pp, dp]); src dims={comm.src_grid.dim_names}, "
                f"dest dims={comm.dest_grid.dim_names}."
            )


def _comm_validate_gather_order(comm) -> None:
    import torch.distributed as dist
    from megatron.core.models.mimo.comm.colocated_communicator import BridgeDirection

    positions = (
        comm.rank_to_dest_pos
        if comm.direction is BridgeDirection.FAN_OUT
        else comm.rank_to_src_pos
    )
    if comm.current_rank not in positions:
        return
    slot = positions[comm.current_rank][0] % comm.scale
    group_rank = dist.get_rank(comm.gather_pg)
    if group_rank != slot:
        raise RuntimeError(
            f"ColocatedBridgeCommunicator: rank {comm.current_rank} has gather-group "
            f"rank {group_rank} but DP slot {slot}"
        )


def _comm_gather_slot(comm) -> int:
    import torch.distributed as dist

    return dist.get_rank(comm.gather_pg)


def _comm_exchange_row_counts(comm, num_rows: int, device: torch.device) -> list[int]:
    import torch
    import torch.distributed as dist

    world_size = dist.get_world_size(comm.gather_pg)
    local = torch.tensor([num_rows], dtype=torch.int64, device=device)
    counts = torch.empty(world_size, dtype=torch.int64, device=device)
    dist.all_gather_into_tensor(counts, local, group=comm.gather_pg)
    return counts.tolist()


_COLOCATED_COMMUNICATE_ROWS_CLS = None


def _get_colocated_communicate_rows_cls():
    global _COLOCATED_COMMUNICATE_ROWS_CLS
    if _COLOCATED_COMMUNICATE_ROWS_CLS is not None:
        return _COLOCATED_COMMUNICATE_ROWS_CLS
    import torch

    class _ColocatedCommunicateRows(torch.autograd.Function):
        @staticmethod
        def forward(ctx, tensor: torch.Tensor, comm, num_dest_rows: int):
            from megatron.core.models.mimo.comm.colocated_communicator import (
                BridgeDirection,
            )

            ctx.comm = comm
            slot = _comm_gather_slot(comm)
            if comm.direction is BridgeDirection.FAN_OUT:
                counts = _comm_exchange_row_counts(comm, num_dest_rows, tensor.device)
                if sum(counts) != tensor.shape[0]:
                    raise ValueError(
                        f"ColocatedBridgeCommunicator: dest ranks consume {sum(counts)} rows "
                        f"({counts}) but the src output has {tensor.shape[0]}"
                    )
                ctx.counts = counts
                start = sum(counts[:slot])
                return tensor.narrow(0, start, counts[slot]).contiguous()

            counts = _comm_exchange_row_counts(comm, tensor.shape[0], tensor.device)
            if sum(counts) != num_dest_rows:
                raise ValueError(
                    f"ColocatedBridgeCommunicator: src ranks produce {sum(counts)} rows "
                    f"({counts}) but this dest rank consumes {num_dest_rows}"
                )
            ctx.counts = counts
            ctx.start = sum(counts[:slot])
            ctx.size = counts[slot]
            return _all_gather_rows(tensor, comm.gather_pg, counts)

        @staticmethod
        def backward(ctx, grad_output: torch.Tensor):
            from megatron.core.models.mimo.comm.colocated_communicator import (
                BridgeDirection,
            )

            comm = ctx.comm
            grad_output = _sum_over_dest_cp(grad_output, comm)
            if comm.direction is BridgeDirection.FAN_OUT:
                return (
                    _all_gather_rows(grad_output, comm.gather_pg, ctx.counts),
                    None,
                    None,
                )
            return grad_output.narrow(0, ctx.start, ctx.size).contiguous(), None, None

    _COLOCATED_COMMUNICATE_ROWS_CLS = _ColocatedCommunicateRows
    return _COLOCATED_COMMUNICATE_ROWS_CLS


def _patch_comm_init(original):
    @functools.wraps(original)
    def __init__(
        self,
        src_grid,
        dest_grid,
        src_module_name: str = "src",
        dest_module_name: str = "dest",
        dim_mapping: dict[str, int] | None = None,
    ):
        import torch.distributed as dist
        from megatron.core.models.mimo.comm import colocated_communicator as _cc_mod

        BridgeDirection = _cc_mod.BridgeDirection
        _dist = _cc_mod.dist  # Respect TMA's nccl->mccl proxy bound on this module!

        self.src_grid = src_grid
        self.dest_grid = dest_grid
        self.src_module_name = src_module_name
        self.dest_module_name = dest_module_name
        self.dim_mapping = dim_mapping or {"b": 0, "s": 1, "h": 2}
        self.current_rank = _dist.get_rank()

        self._validate_grids()
        self._extract_parallelism_info()
        self._build_rank_mappings()

        self.gather_pg = None
        self.gather_group_ranks = []
        self.dest_cp_pg = self.dest_grid.get_pg("cp") if self.dest_cp_size > 1 else None

        if self.src_dp_size > self.dest_dp_size:
            self.direction = BridgeDirection.FAN_IN
            self.scale = self.src_dp_size // self.dest_dp_size
        elif self.dest_dp_size > self.src_dp_size:
            self.direction = BridgeDirection.FAN_OUT
            self.scale = self.dest_dp_size // self.src_dp_size
        else:
            self.direction = BridgeDirection.EQUAL
            self.scale = 1

        _comm_validate_sample_alignment(self)

        if self.direction is BridgeDirection.FAN_IN:
            self.gather_group_ranks = self._build_gather_groups(
                iter_size=self.dest_dp_size,
                sibling_tp_size=self.src_tp_size,
                scale=self.scale,
                rank_to_pos=self.rank_to_src_pos,
            )
        elif self.direction is BridgeDirection.FAN_OUT:
            self.gather_group_ranks = _comm_build_fan_out_gather_groups(self)
        if self.gather_group_ranks:
            backend = "gloo" if dist.get_backend() == "gloo" else "nccl"
            self.gather_pg, _ = _dist.new_subgroups_by_enumeration(
                self.gather_group_ranks, backend=backend
            )
            _comm_validate_gather_order(self)

        logging.info(
            f"[Rank {self.current_rank}] ColocatedBridgeCommunicator: "
            f"{src_module_name}({self.src_tp_size}TP/{self.src_dp_size}DP) -> "
            f"{dest_module_name}({self.dest_tp_size}TP/{self.dest_dp_size}DP), "
            f"direction={self.direction.value}, scale={self.scale}"
        )

    return __init__


def _patch_comm_validate_grids(original):
    @functools.wraps(original)
    def _validate_grids(self):
        if self.src_grid.size != self.dest_grid.size:
            raise ValueError(
                f"Grids must span same number of ranks: "
                f"src={self.src_grid.size}, dest={self.dest_grid.size}"
            )
        if self.src_grid.rank_offset != self.dest_grid.rank_offset:
            raise ValueError(
                f"Grids must have same rank offset: "
                f"src={self.src_grid.rank_offset}, dest={self.dest_grid.rank_offset}"
            )
        for name, grid in [("src", self.src_grid), ("dest", self.dest_grid)]:
            for required in ("tp", "dp"):
                if required not in grid.dim_names:
                    raise ValueError(
                        f"{name} grid must have '{required}' dimension, "
                        f"got dim_names={grid.dim_names}"
                    )
            if name == "src" and "cp" in grid.dim_names:
                cp_size = grid.shape[grid.dim_names.index("cp")]
                if cp_size != 1:
                    raise ValueError(
                        f"{name} CP must be 1 for ColocatedBridgeCommunicator, got {cp_size}"
                    )
            for forbidden in ("ep", "expt_dp"):
                if forbidden in grid.dim_names:
                    sz = grid.shape[grid.dim_names.index(forbidden)]
                    if sz != 1:
                        raise ValueError(
                            f"{name} {forbidden} must be 1 for "
                            f"ColocatedBridgeCommunicator, got {sz}"
                        )
        if "pp" in self.src_grid.dim_names:
            src_pp = self.src_grid.shape[self.src_grid.dim_names.index("pp")]
            if src_pp != 1:
                raise ValueError(
                    f"src PP must be 1 for ColocatedBridgeCommunicator, got {src_pp}"
                )
        src_dp = self.src_grid.shape[self.src_grid.dim_names.index("dp")]
        dest_dp = self.dest_grid.shape[self.dest_grid.dim_names.index("dp")]
        if src_dp % dest_dp != 0 and dest_dp % src_dp != 0:
            raise ValueError(
                f"DP sizes must be evenly divisible: src_dp={src_dp}, dest_dp={dest_dp}"
            )

    return _validate_grids


def _patch_comm_extract_parallelism(original):
    @functools.wraps(original)
    def _extract_parallelism_info(self):
        self.src_tp_size = self.src_grid.shape[self.src_grid.dim_names.index("tp")]
        self.src_dp_size = self.src_grid.shape[self.src_grid.dim_names.index("dp")]
        self.dest_tp_size = self.dest_grid.shape[self.dest_grid.dim_names.index("tp")]
        self.dest_dp_size = self.dest_grid.shape[self.dest_grid.dim_names.index("dp")]
        self.dest_pp_size = (
            self.dest_grid.shape[self.dest_grid.dim_names.index("pp")]
            if "pp" in self.dest_grid.dim_names
            else 1
        )
        self.dest_cp_size = (
            self.dest_grid.shape[self.dest_grid.dim_names.index("cp")]
            if "cp" in self.dest_grid.dim_names
            else 1
        )
        self.dest_replica_size = (
            self.dest_tp_size * self.dest_cp_size * self.dest_pp_size
        )

    return _extract_parallelism_info


def _patch_comm_build_rank_mappings(original):
    @functools.wraps(original)
    def _build_rank_mappings(self):
        self.rank_to_src_pos = {}
        self.rank_to_dest_pos = {}

        src_tp_groups = self.src_grid.get_rank_enum(["tp"])
        for dp_idx, tp_group in enumerate(src_tp_groups):
            for tp_idx, rank in enumerate(tp_group):
                self.rank_to_src_pos[rank] = (dp_idx, tp_idx)

        dest_replica_dims = [
            d for d in ("tp", "cp", "pp") if d in self.dest_grid.dim_names
        ]
        self.dest_replicas = self.dest_grid.get_rank_enum(dest_replica_dims)
        for dp_idx, replica in enumerate(self.dest_replicas):
            for local_idx, rank in enumerate(replica):
                self.rank_to_dest_pos[rank] = (dp_idx, local_idx)

    return _build_rank_mappings


def _patch_comm_communicate(original):
    @functools.wraps(original)
    def communicate(
        self, tensor: torch.Tensor, num_dest_rows: int | None = None
    ) -> torch.Tensor:
        from megatron.core.models.mimo.comm.colocated_communicator import (
            BridgeDirection,
            _ColocatedCommunicate,
        )

        if num_dest_rows is not None and self.direction is not BridgeDirection.EQUAL:
            if self.dim_mapping["b"] != 0:
                raise ValueError(
                    "num_dest_rows requires rows on dim 0 (dim_mapping['b'] == 0)"
                )
            return _get_colocated_communicate_rows_cls().apply(
                tensor, self, int(num_dest_rows)
            )
        if self.direction is BridgeDirection.FAN_OUT:
            self._check_divisible(tensor.shape[self.dim_mapping["b"]])
        return _ColocatedCommunicate.apply(tensor, self)

    return communicate


def _patch_colocated_communicate_backward(original):
    @functools.wraps(original)
    def backward(ctx, grad_output: torch.Tensor):
        from megatron.core.models.mimo.comm.colocated_communicator import (
            BridgeDirection,
            _all_gather_along_batch_dim,
        )

        comm = ctx.comm
        batch_dim = ctx.batch_dim
        grad_output = _sum_over_dest_cp(grad_output, comm)

        if comm.direction is BridgeDirection.FAN_OUT:
            return (
                _all_gather_along_batch_dim(grad_output, comm.gather_pg, batch_dim),
                None,
            )
        if comm.direction is BridgeDirection.FAN_IN:
            slice_info = comm.get_slice_info(grad_output.shape[batch_dim])
            return (
                grad_output.narrow(
                    batch_dim, slice_info.start, slice_info.size
                ).contiguous(),
                None,
            )
        return grad_output.contiguous(), None

    return backward


PATCHES = (
    AttrPatch(
        id="multi_modal_hetero.mcore.mimo.optimizer.step",
        target="megatron.core.models.mimo.optimizer:MimoOptimizer.step",
        replace=_patch_mimo_optimizer_step,
        version_gates=_MCORE_GATE,
        rationale="Pass use_precision_aware_optimizer_no_fp8_or_ds_fp8 as decoupled_grad in MimoOptimizer.step.",
        strategy=(
            "Replace MimoOptimizer.step while keeping exact upstream signature; forward "
            "opt.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8 to clip_grad_by_total_norm_fp32 "
            "and allocate collective scalar tensors on current_device() for MUSA/CUDA portability."
        ),
        upstream=f"Megatron-Core {_MCORE_REVIEWED} megatron/core/models/mimo/optimizer.py:MimoOptimizer.step",
        remove_when=(
            "Remove once Megatron-Core upstream passes use_decoupled_grad in MimoOptimizer.step "
            "(tracked by NVIDIA/Megatron-LM PR #10350) and test_mimo_optimizer_clip_grad passes disabled."
        ),
    ),
    AttrPatch(
        id="multi_modal_hetero.mcore.mimo.role.build",
        target="megatron.core.models.mimo.config.role:RankRole.build",
        replace=_patch_rank_role_build,
        version_gates=_MCORE_GATE,
        rationale="Derive per-module PP stage info from module_to_grid_map when grids are colocated.",
        strategy=(
            "Replace RankRole.build with exact upstream signature; delegate gridless calls to "
            "RankRole._colocated and compute per-module ModuleStageInfo from each colocated grid's pp PG."
        ),
        upstream=f"Megatron-Core {_MCORE_REVIEWED} megatron/core/models/mimo/config/role.py:RankRole.build",
        remove_when=(
            "Remove once Megatron-Core upstream supports colocated LLM PP>1 stage info in RankRole.build "
            "and colocated PP role unit tests pass with this id disabled."
        ),
    ),
    AttrPatch(
        id="multi_modal_hetero.mcore.mimo.model.init",
        target="megatron.core.models.mimo.model.base:MimoModel.__init__",
        replace=_patch_mimo_model_init,
        version_gates=_MCORE_GATE,
        rationale="Record self.lm_has_pp on colocated MimoModel instances with LLM PP>1.",
        strategy=(
            "Wrap MimoModel.__init__ with exact upstream signature (mimo_config, cp_group=None, tp_group=None); "
            "delegate to original then compute self.lm_has_pp from self.role.modules without mutating the class."
        ),
        upstream=f"Megatron-Core {_MCORE_REVIEWED} megatron/core/models/mimo/model/base.py:MimoModel.__init__",
        remove_when=(
            "Remove once Megatron-Core upstream tracks colocated LLM pipeline stages in MimoModel.__init__."
        ),
    ),
    AttrPatch(
        id="multi_modal_hetero.mcore.mimo.model.forward",
        target="megatron.core.models.mimo.model.base:MimoModel.forward",
        replace=_patch_mimo_model_forward,
        version_gates=_MCORE_GATE,
        rationale="Support colocated LLM PP>1 non-first stage P2P input_tensors while preserving unknown-mode error.",
        strategy=(
            "Replace MimoModel.forward with exact upstream signature; route colocated non-first PP stages "
            "with P2P input_tensors through _forward_language_module and preserve upstream NotImplementedError."
        ),
        upstream=f"Megatron-Core {_MCORE_REVIEWED} megatron/core/models/mimo/model/base.py:MimoModel.forward",
        remove_when=(
            "Remove once Megatron-Core upstream supports colocated LLM PP>1 P2P forwarding in MimoModel.forward."
        ),
    ),
    AttrPatch(
        id="multi_modal_hetero.mcore.mimo.model.forward_all_modules",
        target="megatron.core.models.mimo.model.base:MimoModel._forward_all_modules",
        replace=_patch_mimo_model_forward_all_modules,
        version_gates=_MCORE_GATE,
        rationale="Reuse scoped Phase-1 precomputed encoder embeddings or run variable-row encode_and_communicate.",
        strategy=(
            "Replace MimoModel._forward_all_modules with exact upstream signature; read temporary Phase-1 "
            "embeddings scoped via core._mimo_ops.precomputed_encoder_embeddings or invoke encode_and_communicate."
        ),
        upstream=f"Megatron-Core {_MCORE_REVIEWED} megatron/core/models/mimo/model/base.py:MimoModel._forward_all_modules",
        remove_when=(
            "Remove once Megatron-Core upstream integrates three-phase colocated MIMO scheduling natively."
        ),
    ),
    AttrPatch(
        id="multi_modal_hetero.mcore.mimo.comm.init",
        target="megatron.core.models.mimo.comm.colocated_communicator:ColocatedBridgeCommunicator.__init__",
        replace=_patch_comm_init,
        version_gates=_MCORE_GATE,
        rationale="Enable colocated bridge for dest PP>1, dest CP>1, sample alignment checks, and fan-out gather groups.",
        strategy=(
            "Replace ColocatedBridgeCommunicator.__init__ with exact upstream signature; keep helper logic "
            "in module-local functions so zero extra attributes are attached to the upstream class."
        ),
        upstream=f"Megatron-Core {_MCORE_REVIEWED} megatron/core/models/mimo/comm/colocated_communicator.py:ColocatedBridgeCommunicator.__init__",
        remove_when=(
            "Remove once Megatron-Core upstream supports dest PP>1, dest CP>1, and fan-out gather groups in ColocatedBridgeCommunicator."
        ),
    ),
    AttrPatch(
        id="multi_modal_hetero.mcore.mimo.comm.validate_grids",
        target="megatron.core.models.mimo.comm.colocated_communicator:ColocatedBridgeCommunicator._validate_grids",
        replace=_patch_comm_validate_grids,
        version_gates=_MCORE_GATE,
        rationale="Allow dest PP>1 and dest CP>1 while rejecting src PP/CP>1 and ep/expt_dp>1.",
        strategy=(
            "Replace _validate_grids with exact upstream signature; intentionally relaxes upstream's "
            "dest PP==1 and dest CP==1 restriction (documented single expected upstream unit-test divergence)."
        ),
        upstream=f"Megatron-Core {_MCORE_REVIEWED} megatron/core/models/mimo/comm/colocated_communicator.py:ColocatedBridgeCommunicator._validate_grids",
        remove_when=(
            "Remove once Megatron-Core upstream allows dest PP>1 and dest CP>1 in ColocatedBridgeCommunicator._validate_grids."
        ),
    ),
    AttrPatch(
        id="multi_modal_hetero.mcore.mimo.comm.extract_parallelism",
        target="megatron.core.models.mimo.comm.colocated_communicator:ColocatedBridgeCommunicator._extract_parallelism_info",
        replace=_patch_comm_extract_parallelism,
        version_gates=_MCORE_GATE,
        rationale="Extract dest_pp_size, dest_cp_size, and dest_replica_size.",
        strategy=(
            "Replace _extract_parallelism_info with exact upstream signature to record dest PP/CP/replica dimensions."
        ),
        upstream=f"Megatron-Core {_MCORE_REVIEWED} megatron/core/models/mimo/comm/colocated_communicator.py:ColocatedBridgeCommunicator._extract_parallelism_info",
        remove_when=(
            "Remove once Megatron-Core upstream extracts dest_pp_size and dest_cp_size in ColocatedBridgeCommunicator."
        ),
    ),
    AttrPatch(
        id="multi_modal_hetero.mcore.mimo.comm.build_rank_mappings",
        target="megatron.core.models.mimo.comm.colocated_communicator:ColocatedBridgeCommunicator._build_rank_mappings",
        replace=_patch_comm_build_rank_mappings,
        version_gates=_MCORE_GATE,
        rationale="Enumerate full dest DP replicas (TP x CP x PP) when mapping ranks to DP slots.",
        strategy=(
            "Replace _build_rank_mappings with exact upstream signature so dest DP replicas span (tp, cp, pp)."
        ),
        upstream=f"Megatron-Core {_MCORE_REVIEWED} megatron/core/models/mimo/comm/colocated_communicator.py:ColocatedBridgeCommunicator._build_rank_mappings",
        remove_when=(
            "Remove once Megatron-Core upstream enumerates (tp, cp, pp) dest replicas in _build_rank_mappings."
        ),
    ),
    AttrPatch(
        id="multi_modal_hetero.mcore.mimo.comm.communicate",
        target="megatron.core.models.mimo.comm.colocated_communicator:ColocatedBridgeCommunicator.communicate",
        replace=_patch_comm_communicate,
        version_gates=_MCORE_GATE,
        rationale="Support optional num_dest_rows variable-length row routing via _ColocatedCommunicateRows.",
        strategy=(
            "Extend communicate with one backward-compatible optional trailing kwarg (num_dest_rows=None); "
            "when None, behavior matches upstream _ColocatedCommunicate.apply; when set, exchanges per-rank row counts."
        ),
        upstream=f"Megatron-Core {_MCORE_REVIEWED} megatron/core/models/mimo/comm/colocated_communicator.py:ColocatedBridgeCommunicator.communicate",
        remove_when=(
            "Remove once Megatron-Core upstream supports variable-length row routing in ColocatedBridgeCommunicator.communicate."
        ),
    ),
    AttrPatch(
        id="multi_modal_hetero.mcore.mimo.comm.backward",
        target="megatron.core.models.mimo.comm.colocated_communicator:_ColocatedCommunicate.backward",
        replace=_patch_colocated_communicate_backward,
        version_gates=_MCORE_GATE,
        rationale="All-reduce row gradients over dest_cp_pg before fan-out/fan-in backward.",
        strategy=(
            "Replace _ColocatedCommunicate.backward with exact upstream signature; sum gradients across dest_cp_pg "
            "before fan-out all-gather or fan-in narrow."
        ),
        upstream=f"Megatron-Core {_MCORE_REVIEWED} megatron/core/models/mimo/comm/colocated_communicator.py:_ColocatedCommunicate.backward",
        remove_when=(
            "Remove once Megatron-Core upstream reduces gradients over dest_cp_pg in _ColocatedCommunicate.backward."
        ),
    ),
)
