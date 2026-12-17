"""Shared Megatron-Core grid and MIMO model builders for colocated unit tests.

Self-contained with zero dependency on Megatron-LM's ``examples.mimo.training``
checkout or ``megatron.training`` global ``run_config`` state.
"""

from __future__ import annotations

import random
from contextlib import ExitStack, contextmanager

import numpy as np
import torch
import torch.distributed as dist
from megatron.core.distributed import (
    DistributedDataParallel,
    DistributedDataParallelConfig,
)
from megatron.core.hyper_comm_grid import HyperCommGrid
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_with_transformer_engine_spec,
)
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.models.mimo.config.base_configs import MimoModelConfig
from megatron.core.models.mimo.config.role import MIMO_LANGUAGE_MODULE_KEY
from megatron.core.models.mimo.model.base import MimoModel
from megatron.core.models.mimo.submodules.vision import VisionModalitySubmodules
from megatron.core.models.vision.multimodal_projector import MultimodalProjector
from megatron.core.pipeline_parallel.bridge_communicator import BridgeCommunicator
from megatron.core.pipeline_parallel.utils import is_pp_first_stage, is_pp_last_stage
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel import random as tp_random
from megatron.core.tensor_parallel.layers import ColumnParallelLinear
from megatron.core.transformer.mlp import MLP, MLPSubmodules
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_config import TransformerConfig

try:
    from megatron.core.extensions.transformer_engine import (
        TEColumnParallelLinear,
        TERowParallelLinear,
    )
except ImportError:
    TEColumnParallelLinear = None
    TERowParallelLinear = None


def _configure_module_rng(
    seed: int, pg_collection: ProcessGroupCollection, role_seed_offset: int
) -> None:
    """Seed one module role deterministically from its explicit process groups."""
    pp_rank = dist.get_rank(pg_collection.pp) if pg_collection.pp is not None else 0
    tp_rank = dist.get_rank(pg_collection.tp) if pg_collection.tp is not None else 0
    ep_rank = dist.get_rank(pg_collection.ep) if pg_collection.ep is not None else 0
    etp_rank = (
        dist.get_rank(pg_collection.expt_tp) if pg_collection.expt_tp is not None else 0
    )
    pp_seed = seed + role_seed_offset + (100 * pp_rank)
    random.seed(pp_seed)
    np.random.seed(pp_seed)
    torch.manual_seed(pp_seed)
    if torch.cuda.device_count() > 0:
        tp_random.model_parallel_cuda_manual_seed(
            pp_seed,
            tp_rank=tp_rank,
            ep_rank=ep_rank,
            etp_rank=etp_rank,
        )


_active_grids: list = []
_embedding_pg_cache: dict = {}


def build_no_sync_func(mimo_model):
    """Build a no_sync_func that stacks DDP no_sync over each sub-module."""

    @contextmanager
    def no_sync_func():
        with ExitStack() as stack:
            if mimo_model.language_model is not None:
                stack.enter_context(mimo_model.language_model.no_sync())
            for submodule in mimo_model.modality_submodules.values():
                if submodule is not None:
                    stack.enter_context(submodule.no_sync())
            yield

    return no_sync_func


def create_hypercomm_grid(offset=0, tp=1, cp=1, pp=1, dp=1):
    """Create a HyperCommGrid (base view) plus a dense expert view, matching the topology builder.

    These tests are dense (ep=1); the expert view relabels the base axes over the same ranks
    (expt_tp=tp, ep=cp=1, expt_dp=dp), so the optimizer's expert groups resolve to the dense
    collapse (tp_ep_pp = tp x pp, expt_dp = dp) without changing the base rank layout.
    """
    grid = HyperCommGrid(
        shape=[tp, cp, 1, pp, dp],
        dim_names=["tp", "cp", "gtp_remat", "pp", "dp"],
        rank_offset=offset,
        backend=(
            "mccl"
            if (
                not dist.is_nccl_available()
                and hasattr(torch, "musa")
                and torch.musa.is_available()
            )
            else "nccl"
        ),
    )
    grid.register_view(
        "expert",
        shape=[tp, cp, 1, pp, dp],
        dim_names=["expt_tp", "ep", "expt_gtp_remat", "pp", "expt_dp"],
        shared_dims=["pp"],
    )
    for dims in (
        ["tp"],
        ["cp"],
        ["gtp_remat"],
        ["tp", "cp"],
        ["pp"],
        ["dp"],
        ["dp", "cp"],
        ["tp", "pp"],
        ["tp", "cp", "dp", "pp"],
    ):
        grid.create_pg(dims)
    for dims in (["ep"], ["expt_gtp_remat"], ["expt_dp"], ["expt_tp", "ep", "pp"]):
        grid.create_pg(dims, view="expert")
    _active_grids.append(grid)
    return grid


def destroy_all_grids():
    """Destroy all tracked grids and bridge communicator PGs."""
    if _active_grids and torch.cuda.is_available():
        torch.cuda.synchronize()
    for grid in _active_grids:
        grid.destroy()
    _active_grids.clear()
    _embedding_pg_cache.clear()
    BridgeCommunicator.destroy_broadcast_pgs()
    BridgeCommunicator.destroy_bridge_pgs()


def get_pg_collection(grid):
    """Get ProcessGroupCollection from grid."""
    pg_collection = ProcessGroupCollection()
    pg_collection.tp = grid.get_pg("tp")
    pg_collection.cp = grid.get_pg("cp")
    pg_collection.tp_cp = grid.get_pg(["tp", "cp"])
    pg_collection.pp = grid.get_pg("pp")
    pg_collection.ep = grid.get_pg("ep", view="expert")
    pg_collection.dp = grid.get_pg("dp")
    pg_collection.dp_cp = grid.get_pg(["dp", "cp"])
    pg_collection.expt_dp = grid.get_pg("expt_dp", view="expert")
    pg_collection.expt_tp = pg_collection.tp
    pg_collection.gtp_remat = grid.get_pg("gtp_remat")
    pg_collection.expt_gtp_remat = grid.get_pg("expt_gtp_remat", view="expert")
    # Expert groups from the expert view (dense here, so tp_ep_pp resolves to tp x pp).
    pg_collection.mp = grid.get_pg(["tp", "pp"])
    pg_collection.tp_ep_pp = grid.get_pg(["expt_tp", "ep", "pp"], view="expert")
    pg_collection.intra_dist_opt = grid.get_pg(["tp", "cp", "dp", "pp"])
    if is_rank_in_grid(grid):
        assert pg_collection.gtp_remat.size() == 1
        assert pg_collection.expt_gtp_remat.size() == 1
    return pg_collection


def create_all_embedding_groups(grids):
    """Create embedding PGs for all grids upfront.

    dist.new_group is a collective — ALL ranks must call it, even non-members.
    Enumerate every PP subgroup from each grid so all ranks create the same
    deduplicated sequence of embedding groups. Looking only at ``grid.get_pg("pp")``
    would expose the caller's local subgroup and make different ranks issue
    different ``new_group`` calls.

    Args:
        grids: List of all HyperCommGrids that need embedding groups.
    """
    for grid in grids:
        for pp_ranks in grid.get_rank_enum("pp"):
            pp_ranks = sorted(pp_ranks)
            cache_key = tuple(pp_ranks)

            if cache_key not in _embedding_pg_cache:
                pos_embd_ranks = [pp_ranks[0]]
                embd_ranks = [pp_ranks[0]]
                if pp_ranks[-1] != pp_ranks[0]:
                    embd_ranks.append(pp_ranks[-1])
                _embedding_pg_cache[cache_key] = (
                    dist.new_group(ranks=pos_embd_ranks),
                    dist.new_group(ranks=embd_ranks),
                )


def add_embedding_groups(pg_collection, is_language_model=False):
    """Add cached embedding groups to a process group collection.

    Must call create_all_embedding_groups() first to ensure PGs exist.

    Args:
        pg_collection: ProcessGroupCollection to add embedding groups to.
        is_language_model: If True, set embd group for word embedding sync.
    """
    if not pg_collection.pp:
        return pg_collection

    pp_ranks = sorted(dist.get_process_group_ranks(pg_collection.pp))
    cache_key = tuple(pp_ranks)
    pos_embd_pg, embd_pg = _embedding_pg_cache[cache_key]

    pg_collection.pos_embd = (
        pos_embd_pg if is_pp_first_stage(pg_collection.pp) else None
    )

    if is_language_model:
        pg_collection.embd = (
            embd_pg
            if (
                is_pp_last_stage(pg_collection.pp)
                or is_pp_first_stage(pg_collection.pp)
            )
            else None
        )
    else:
        # Encoder submodules have no shared word embeddings to sync
        pg_collection.embd = None

    return pg_collection


def get_pg_collection_with_embedding_groups(grid, is_language_model=False):
    """Get ProcessGroupCollection with embedding groups (PGs must be pre-created)."""
    return add_embedding_groups(
        get_pg_collection(grid), is_language_model=is_language_model
    )


def is_rank_in_grid(grid):
    """Check if current rank is in grid."""
    rank = dist.get_rank()
    return grid.rank_offset <= rank < grid.rank_offset + grid.size


# ============================================================================
# Model Spec Helpers
# ============================================================================


def get_language_model_spec(
    num_layers,
    hidden_size,
    num_attention_heads,
    vocab_size,
    seq_len,
    pg_collection,
    bf16=True,
    bias=True,
    dropout=True,
    per_token_loss=False,
    share_embeddings_and_output_weights=False,
):
    """Get the language model spec.

    ``bf16=False`` switches pipeline dtype and autocast to fp32. Correctness
    tests also pass ``bias=False, dropout=False`` to remove bias-update and
    stochastic noise from the cross-config diff signal.

    ``per_token_loss=True`` sets ``calculate_per_token_loss=True`` on the
    TransformerConfig, which pins DDP's gradient_scaling_factor to 1.0
    (pure SUM reduction). Callers that flip this must supply a 3-tuple
    loss_func and drive the external divide in their finalize hook.
    """
    pp_rank = dist.get_rank(pg_collection.pp)
    pp_size = dist.get_world_size(pg_collection.pp)
    tp_size = pg_collection.tp.size() if pg_collection.tp is not None else 1
    cp_size = pg_collection.cp.size() if pg_collection.cp is not None else 1

    pipeline_dtype = torch.bfloat16 if bf16 else torch.float32
    extra_kwargs = {}
    if not bias:
        extra_kwargs["add_bias_linear"] = False
    if not dropout:
        extra_kwargs["attention_dropout"] = 0.0
        extra_kwargs["hidden_dropout"] = 0.0

    lm_config = TransformerConfig(
        num_layers=num_layers,
        hidden_size=hidden_size,
        num_attention_heads=num_attention_heads,
        use_cpu_initialization=True,
        variable_seq_lengths=True,
        moe_token_dispatcher_type="alltoall",
        tensor_model_parallel_size=tp_size,
        pipeline_model_parallel_size=pp_size,
        pipeline_dtype=pipeline_dtype,
        bf16=bf16,
        normalization="RMSNorm",
        cross_entropy_loss_fusion=True,
        cross_entropy_fusion_impl="native",
        calculate_per_token_loss=per_token_loss,
        context_parallel_size=cp_size,
        **extra_kwargs,
    )
    return ModuleSpec(
        module=GPTModel,
        params={
            "config": lm_config,
            "transformer_layer_spec": get_gpt_layer_with_transformer_engine_spec(),
            "vocab_size": vocab_size,
            "max_sequence_length": seq_len,
            "pre_process": (pp_rank == 0),
            "post_process": (pp_rank == pp_size - 1),
            "share_embeddings_and_output_weights": share_embeddings_and_output_weights,
            "pg_collection": pg_collection,
        },
    )


def get_projection_config(hidden_size, bias=True):
    """Return a TransformerConfig for the vision projection MLP."""
    cfg = TransformerConfig(
        num_layers=1, hidden_size=hidden_size, num_attention_heads=1
    )
    cfg.ffn_hidden_size = hidden_size
    cfg.bias_activation_fusion = bool(bias)
    cfg.add_bias_linear = bool(bias)
    cfg.activation_func = torch.nn.functional.gelu
    return cfg


def get_projection_layer_spec(projection_type="mlp"):
    """Layer spec for the vision-projection MLP."""
    if TEColumnParallelLinear is None or TERowParallelLinear is None:
        raise RuntimeError(
            "TEColumnParallelLinear and TERowParallelLinear are required"
        )
    return ModuleSpec(
        module=MLP,
        submodules=MLPSubmodules(
            linear_fc1=(
                ColumnParallelLinear
                if projection_type == "affine"
                else TEColumnParallelLinear
            ),
            linear_fc2=TERowParallelLinear,
        ),
    )


def get_vision_submodules_spec(
    num_layers,
    hidden_size,
    num_attention_heads,
    language_hidden_size,
    pg_collection,
    bf16=True,
    bias=True,
    dropout=True,
    per_token_loss=False,
    projection_type="mlp",
):
    """Get the submodule spec for the vision modality.

    ``bias=False`` / ``dropout=False`` mirror the LM-spec kwargs for
    correctness tests. ``per_token_loss=True`` sets
    ``calculate_per_token_loss=True`` on the encoder's TransformerConfig so
    the encoder DDP also pure-SUMs across DP (needed for the heterogeneous-DP
    colocated path).
    """
    from megatron.core.transformer.transformer_block import TransformerBlock

    tp_size = pg_collection.tp.size() if pg_collection.tp is not None else 1
    pp_size = pg_collection.pp.size() if pg_collection.pp is not None else 1
    pp_rank = dist.get_rank(pg_collection.pp)

    pipeline_dtype = torch.bfloat16 if bf16 else torch.float32
    extra_kwargs = {}
    if not bias:
        extra_kwargs["add_bias_linear"] = False
    if not dropout:
        extra_kwargs["attention_dropout"] = 0.0
        extra_kwargs["hidden_dropout"] = 0.0

    vision_config = TransformerConfig(
        normalization="RMSNorm",
        num_layers=num_layers,
        hidden_size=hidden_size,
        num_attention_heads=num_attention_heads,
        use_cpu_initialization=True,
        variable_seq_lengths=True,
        moe_token_dispatcher_type="alltoall",
        tensor_model_parallel_size=tp_size,
        pipeline_model_parallel_size=pp_size,
        pipeline_dtype=pipeline_dtype,
        bf16=bf16,
        calculate_per_token_loss=per_token_loss,
        **extra_kwargs,
    )
    vision_encoder_spec = ModuleSpec(
        module=TransformerBlock,
        params={
            "config": vision_config,
            "spec": get_gpt_layer_with_transformer_engine_spec(),
            "pg_collection": pg_collection,
            "pre_process": (pp_rank == 0),
            "post_process": (pp_rank == pp_size - 1),
        },
    )

    vision_projection_spec = ModuleSpec(
        module=MultimodalProjector,
        params={
            "config": get_projection_config(
                hidden_size=language_hidden_size, bias=bias
            ),
            "submodules": get_projection_layer_spec(projection_type).submodules,
            "projector_type": projection_type,
            "input_size": vision_config.hidden_size,
            "tp_group": pg_collection.tp,
            "pg_collection": pg_collection,
        },
    )

    return ModuleSpec(
        module=VisionModalitySubmodules,
        params={"pg_collection": pg_collection},
        submodules={
            "encoders": {"clip_encoder": vision_encoder_spec},
            "input_projections": [vision_projection_spec],
        },
    )


def get_mimo_model(
    encoder_name,
    encoder_grid,
    llm_grid,
    hidden_size,
    num_layers,
    vocab_size,
    seq_len,
    ddp_config=None,
    bf16=True,
    bias=True,
    dropout=True,
    per_token_loss=False,
    use_layer_wise_distributed_optimizer=False,
    share_embeddings_and_output_weights=False,
    encoder_hidden_size=None,
    language_rank_input_projection=False,
    freeze_encoder=False,
    projection_type="mlp",
    language_pg_collection=None,
    vision_pg_collection=None,
):
    """Create MIMO model with TransformerBlock encoder and GPTModel LLM.

    Args:
        ddp_config: Optional override for the Megatron DDP config. Default
            matches the 1F1B schedule tests' config.
        bf16: If True (default) build the model in bf16; if False build in
            fp32 end-to-end for deterministic numerics in correctness tests.
        bias: If False, disable ``add_bias_linear`` in LM/vision configs and
            the projection MLP — removes bias-update noise from diffs.
        dropout: If False, force attention/hidden dropout to 0.0.
        per_token_loss: If True, set ``calculate_per_token_loss=True`` on
            both sub-model configs. This pins the encoder and LLM DDP
            gradient_scaling_factor to 1.0 (pure SUM across DP). The caller
            MUST supply a 3-tuple loss_func ``(sum_loss, num_tokens,
            log_dict)`` and a custom ``finalize_model_grads_func`` that
            divides grads by the correct global divisor on both sides;
            hetero-DP callers use this to land ``1/B_full`` on both encoder
            and LLM without relying on the per-DDP built-in scaling.
        use_layer_wise_distributed_optimizer: Whether to wrap active modules through the
            production MIMO LayerWise parameter-layout path.
        share_embeddings_and_output_weights: If True, tie the LLM word embedding and
            output-layer weights (GPTModel kwarg of the same name).
    """
    encoder_hidden_size = encoder_hidden_size or hidden_size
    language_pg = language_pg_collection
    if language_pg is None:
        language_pg = get_pg_collection_with_embedding_groups(
            llm_grid, is_language_model=True
        )
    vision_pg = vision_pg_collection
    if vision_pg is None:
        vision_pg = get_pg_collection_with_embedding_groups(
            encoder_grid, is_language_model=False
        )

    if is_rank_in_grid(encoder_grid):
        _configure_module_rng(123, vision_pg, 10_000)
    if is_rank_in_grid(llm_grid):
        _configure_module_rng(123, language_pg, 0)

    language_model_spec = get_language_model_spec(
        num_layers=num_layers,
        hidden_size=hidden_size,
        num_attention_heads=8,
        vocab_size=vocab_size,
        seq_len=seq_len,
        pg_collection=language_pg,
        bf16=bf16,
        bias=bias,
        dropout=dropout,
        per_token_loss=per_token_loss,
        share_embeddings_and_output_weights=share_embeddings_and_output_weights,
    )
    language_gtp_size = (
        llm_grid.shape[llm_grid.dim_names.index("gtp_remat")]
        if "gtp_remat" in llm_grid.dim_names
        else 1
    )
    language_config = language_model_spec.params["config"]
    language_config.use_cpu_initialization = language_gtp_size == 1
    language_config.gtp_weight_remat_size = language_gtp_size
    language_config.tensor_parallel_num_weight_shards = (
        language_config.tensor_model_parallel_size * language_gtp_size
    )
    vision_submodule_spec = get_vision_submodules_spec(
        num_layers=num_layers,
        hidden_size=encoder_hidden_size,
        num_attention_heads=8,
        language_hidden_size=hidden_size,
        pg_collection=vision_pg,
        bf16=bf16,
        bias=bias,
        dropout=dropout,
        per_token_loss=per_token_loss,
        projection_type=projection_type,
    )
    language_input_projections = {}
    if language_rank_input_projection:
        projection_config = get_projection_config(hidden_size=hidden_size, bias=bias)
        projection_config.tensor_model_parallel_size = llm_grid.shape[
            llm_grid.dim_names.index("tp")
        ]
        projection_config.gtp_weight_remat_size = language_gtp_size
        projection_config.tensor_parallel_num_weight_shards = (
            projection_config.tensor_model_parallel_size * language_gtp_size
        )
        language_input_projections[encoder_name] = ModuleSpec(
            module=MultimodalProjector,
            params={
                "config": projection_config,
                "submodules": get_projection_layer_spec(projection_type).submodules,
                "projector_type": projection_type,
                "input_size": encoder_hidden_size,
                "tp_group": language_pg.tp,
                "pg_collection": language_pg,
            },
        )
        vision_submodule_spec.submodules["input_projections"] = []

    module_to_grid_map = {
        encoder_name: encoder_grid,
        MIMO_LANGUAGE_MODULE_KEY: llm_grid,
    }
    topology = {encoder_name: [MIMO_LANGUAGE_MODULE_KEY], MIMO_LANGUAGE_MODULE_KEY: []}

    mimo_config = MimoModelConfig(
        language_model_spec=language_model_spec,
        modality_submodules_spec={encoder_name: vision_submodule_spec},
        language_model_input_projections_spec=language_input_projections,
        special_token_ids={encoder_name: 50257},
        module_to_grid_map=module_to_grid_map,
    )

    mimo_model = MimoModel(
        mimo_config, cp_group=language_pg.cp, tp_group=language_pg.tp
    )
    mimo_model.to(torch.device("cuda"))
    if bf16:
        mimo_model.to(torch.bfloat16)

    # Wrap with DDP (caller may override e.g. for heterogeneous-DP scaling).
    if ddp_config is None:
        ddp_config = DistributedDataParallelConfig(
            overlap_grad_reduce=True,
            overlap_param_gather=use_layer_wise_distributed_optimizer,
            bucket_size=10000,
            use_distributed_optimizer=True,
        )

    if use_layer_wise_distributed_optimizer or freeze_encoder:
        raise NotImplementedError(
            "LayerWise/frozen wrapper is not needed by colocated MIMO helpers."
        )
    else:
        if mimo_model.language_model is not None:
            mimo_model.language_model = DistributedDataParallel(
                config=mimo_model.language_model.config,
                ddp_config=ddp_config,
                module=mimo_model.language_model,
                pg_collection=language_pg,
            )

        if encoder_name in mimo_model.modality_submodules:
            submodule = mimo_model.modality_submodules[encoder_name]
            if submodule is not None:
                submodule = DistributedDataParallel(
                    config=submodule.encoders["clip_encoder"].config,
                    ddp_config=ddp_config,
                    module=submodule,
                    pg_collection=vision_pg,
                )
                mimo_model.modality_submodules[encoder_name] = submodule

    return mimo_model, module_to_grid_map, topology, language_pg, vision_pg
