"""The patch ledger.

Every patch this package applies lives in one of the modules below as
declarative data.  ``_REGISTRATION`` is the single registration list: every
module appears once as a ``(suite, module)`` pair in apply order, and
``MODULES`` / ``PATCHES`` / ``SUITES`` / ``PATCH_SUITES`` are derived from
it.  Order is behavioural (earlier factories build the inner wrappers for
patches touching the same symbol); the device compatibility layer goes first
so anything reading ``torch.cuda`` while its own replacement is being built
already sees a working namespace.

Adding a patch means adding a record in the matching module -- you should
never need to copy an upstream file into this repository.  Modules imported
here must stay standard-library + this package's lightweight modules at top
level; torch, frameworks and optional accelerator libraries load inside
factories or safe initialization functions.
"""

from __future__ import annotations

__all__ = ["PATCHES", "MODULES", "SUITES", "PATCH_SUITES"]

from . import deepspeed, flash_attn, mate, peft, platform, transformer_engine
from .accelerate import data_loader as accelerate_data_loader
from .accelerate import ddp as accelerate_ddp
from .automodel import checkpoint as automodel_checkpoint
from .automodel import deepep as automodel_deepep
from .automodel import device_consumers as automodel_device_consumers
from .automodel import distributed as automodel_distributed
from .automodel import dsa_indexer_tilelang as automodel_dsa_indexer_tilelang
from .automodel import kda_tilelang as automodel_kda_tilelang
from .automodel import moe_fused as automodel_moe_fused
from .automodel import moe_permute_zerosync as automodel_moe_permute_zerosync
from .automodel import moe_public as automodel_moe_public
from .automodel import moe_repairs as automodel_moe_repairs
from .automodel import norm as automodel_norm
from .automodel import platform as automodel_platform
from .automodel import recipe_collectives as automodel_recipe_collectives
from .automodel import rng as automodel_rng
from .automodel import signal as automodel_signal
from .automodel import situ_triton as automodel_situ_triton
from .llamafactory import checkpoint_rng as lf_checkpoint_rng
from .llamafactory import cp as lf_cp
from .llamafactory import distribution as lf_distribution
from .llamafactory import fp8 as lf_fp8
from .llamafactory import params as lf_params
from .llamafactory import preference as lf_preference
from .mcore_bridge import qwen35_gdn_compile as mcore_bridge_qwen35_gdn_compile
from .mcore_bridge import qwen_mlp_spec as mcore_bridge_qwen_mlp_spec
from .mcore_bridge import ssm as mcore_bridge_ssm
from .megatron import (
    attention,
    batch_invariant,
    checkpointing,
    context_parallel,
    control_collectives,
    cuda_graphs,
    deterministic_embedding,
    device_arch,
    distributed,
    dsa,
    graph_pool,
    inference,
    layer_norm,
    moe,
    offloading,
    pipeline_control,
    rope,
    softmax,
    ssm,
    training,
)
from .megatron_bridge import energon as megatron_bridge_energon
from .megatron_bridge import modelopt_optional as megatron_bridge_modelopt_optional
from .megatron_bridge import muon_checkpointing as megatron_bridge_muon_checkpointing
from .megatron_bridge import muon_comm_overlap as megatron_bridge_muon_comm_overlap
from .megatron_bridge import muon_compat as megatron_bridge_muon_compat
from .megatron_bridge import muon_config as megatron_bridge_muon_config
from .megatron_bridge import muon_model_provider as megatron_bridge_muon_model_provider
from .megatron_bridge import muon_optim as megatron_bridge_muon_optim
from .megatron_bridge import muon_setup as megatron_bridge_muon_setup
from .megatron_bridge import muon_train as megatron_bridge_muon_train
from .megatron_bridge import peft as megatron_bridge_peft
from .megatron_bridge import qwen3_vl_data as megatron_bridge_qwen3_vl_data
from .megatron_bridge import qwen3_vl_model as megatron_bridge_qwen3_vl_model
from .megatron_bridge import (
    qwen3_vl_patch_embed as megatron_bridge_qwen3_vl_patch_embed,
)
from .megatron_bridge import qwen3_vl_rope as megatron_bridge_qwen3_vl_rope
from .megatron_bridge import qwen3_vl_step as megatron_bridge_qwen3_vl_step
from .megatron_bridge import qwen3_vl_vision as megatron_bridge_qwen3_vl_vision
from .megatron_bridge import training as megatron_bridge_training
from .megatron_bridge import wan as megatron_bridge_wan
from .ms_swift import attention_backend as swift_attention_backend
from .ms_swift import channel_loss as swift_channel_loss
from .ms_swift import cli_cleanup as swift_cli_cleanup
from .ms_swift import control_collectives as swift_control_collectives
from .ms_swift import dummy_optim as swift_dummy_optim
from .ms_swift import galore_svd as swift_galore_svd
from .ms_swift import gradient_fusion as swift_gradient_fusion
from .ms_swift import persistent_workers as swift_persistent_workers
from .multi_modal_hetero import bridge_mimo_data as mmh_bridge_mimo_data
from .multi_modal_hetero import bridge_mimo_model as mmh_bridge_mimo_model
from .multi_modal_hetero import bridge_mimo_train as mmh_bridge_mimo_train
from .multi_modal_hetero import bridge_qwen_vl as mmh_bridge_qwen_vl
from .multi_modal_hetero import mcore_mimo as mmh_mcore_mimo
from .torch import bmm as torch_bmm
from .torch import checkpoint as torch_checkpoint
from .torch import checkpoint_validation as torch_checkpoint_validation
from .torch import device as torch_device
from .torch import distributed as distributed_backend
from .torch import double as torch_double
from .torch import dynamo as torch_dynamo
from .torch import flex_attention as torch_flex_attention
from .torch import fx as torch_fx
from .torch import graph_capture as torch_graph_capture
from .torch import graph_markers as torch_graph_markers
from .torch import inductor as torch_inductor
from .torch import ops as torch_ops
from .torch import optimizer as torch_optimizer
from .torch import sdpa_flash as torch_sdpa_flash
from .torch import silu as torch_silu
from .torch import sort as torch_sort
from .torch import streams as torch_streams
from .torch import tls as torch_tls
from .torch import triton as triton_compat
from .torch import triton_bench
from .torch import ue8m0 as torch_ue8m0
from .transformers import (
    asr_inputs,
    audio_decode,
    buffer_planning,
    cache_offload,
    diffusion_rope,
    dtensor_compat,
    fa2_optional_sink,
    fa2_unequal,
    flash_attention_loader,
    flash_attention_probes,
    flash_linear_attention_probes,
    fp8_block,
    fp8_loading,
    fp8_offload,
    generation_outputs,
    gguf_metadata,
    grouped_mm_alignment,
    hub_kernels,
    image_codecs,
    image_numeric,
    local_flash_attention,
    mamba2,
    mimo_flash_attention,
    model_initialization,
    model_loading,
    model_shapes,
    moe_counts,
    pooling_query,
    position_embeddings,
    query_offload,
    qwen35,
    qwen_vision_shape_cache,
    qwen_vl_patch_embed,
    resize_embeddings,
    rms_norm,
    static_cache,
    timm_meta,
    trainer_optimizer,
    vision_rope,
    zaya_norm,
    zero_init,
    zero_init_shapes,
)

#: (suite, module) pairs in apply order -- the single registration list.
#: Suite names are accepted in ``only`` (TOML file) and ``disable`` (TOML
#: file or environment) and expand to every patch id of that suite, so a
#: whole domain can be toggled at once (e.g. when another team owns the
#: Megatron MUSA adaptation).
_REGISTRATION = (
    ("platform", platform),
    ("llamafactory", lf_params),
    ("llamafactory", lf_checkpoint_rng),
    ("llamafactory", lf_preference),
    ("llamafactory", lf_cp),
    ("llamafactory", lf_distribution),
    ("automodel", automodel_platform),
    ("automodel", automodel_distributed),
    ("automodel", automodel_rng),
    ("automodel", automodel_signal),
    ("automodel", automodel_checkpoint),
    ("automodel", automodel_device_consumers),
    ("automodel", automodel_norm),
    ("automodel", automodel_kda_tilelang),
    ("automodel", automodel_moe_fused),
    ("automodel", automodel_moe_permute_zerosync),
    ("automodel", automodel_situ_triton),
    ("automodel", automodel_dsa_indexer_tilelang),
    ("automodel", automodel_recipe_collectives),
    ("automodel", automodel_deepep),
    ("automodel", automodel_moe_public),
    ("automodel", automodel_moe_repairs),
    ("flash_attn", flash_attn),
    ("ms_swift", swift_control_collectives),
    ("ms_swift", swift_cli_cleanup),
    ("ms_swift", swift_gradient_fusion),
    ("ms_swift", swift_attention_backend),
    ("ms_swift", swift_galore_svd),
    ("ms_swift", swift_dummy_optim),
    ("ms_swift", swift_channel_loss),
    ("ms_swift", swift_persistent_workers),
    ("platform", torch_sort),
    ("megatron", deterministic_embedding),
    ("megatron", device_arch),
    ("megatron", distributed),
    *(("transformer_engine", module) for module in transformer_engine.MODULES),
    ("megatron", graph_pool),
    ("megatron", cuda_graphs),
    ("megatron", attention),
    ("megatron", dsa),
    ("megatron", context_parallel),
    ("megatron", layer_norm),
    ("megatron", moe),
    ("megatron", offloading),
    ("megatron", inference),
    ("megatron", batch_invariant),
    ("megatron", rope),
    ("megatron", softmax),
    ("megatron", training),
    ("megatron", checkpointing),
    ("megatron", control_collectives),
    ("megatron", pipeline_control),
    ("megatron", ssm),
    ("mcore_bridge", mcore_bridge_ssm),
    ("mcore_bridge", mcore_bridge_qwen_mlp_spec),
    ("mcore_bridge", mcore_bridge_qwen35_gdn_compile),
    ("megatron_bridge", megatron_bridge_qwen3_vl_model),
    ("megatron_bridge", megatron_bridge_qwen3_vl_vision),
    ("megatron_bridge", megatron_bridge_qwen3_vl_step),
    ("megatron_bridge", megatron_bridge_qwen3_vl_data),
    ("megatron_bridge", megatron_bridge_qwen3_vl_rope),
    ("megatron_bridge", megatron_bridge_qwen3_vl_patch_embed),
    ("megatron_bridge", megatron_bridge_energon),
    ("megatron_bridge", megatron_bridge_training),
    ("megatron_bridge", megatron_bridge_wan),
    ("megatron_bridge", megatron_bridge_muon_compat),
    ("megatron_bridge", megatron_bridge_muon_config),
    ("megatron_bridge", megatron_bridge_muon_model_provider),
    ("megatron_bridge", megatron_bridge_muon_optim),
    ("megatron_bridge", megatron_bridge_muon_checkpointing),
    ("megatron_bridge", megatron_bridge_muon_comm_overlap),
    ("megatron_bridge", megatron_bridge_muon_setup),
    ("megatron_bridge", megatron_bridge_muon_train),
    ("megatron_bridge", megatron_bridge_modelopt_optional),
    ("megatron_bridge", megatron_bridge_peft),
    ("torch_ops", torch_checkpoint),
    ("torch_ops", torch_checkpoint_validation),
    ("torch_ops", torch_optimizer),
    ("torch_ops", torch_bmm),
    ("torch_ops", torch_double),
    ("torch_ops", torch_device),
    ("torch_ops", torch_tls),
    ("torch_ops", torch_dynamo),
    ("torch_ops", torch_streams),
    ("torch_ops", torch_graph_markers),
    ("torch_ops", torch_ue8m0),
    ("torch_ops", torch_silu),
    ("torch_ops", torch_fx),
    ("torch_ops", torch_flex_attention),
    ("torch_ops", torch_inductor),
    ("torch_ops", torch_ops),
    ("torch_ops", torch_sdpa_flash),
    ("torch_ops", torch_graph_capture),
    ("torch_ops", triton_compat),
    ("torch_ops", triton_bench),
    ("torch_ops", distributed_backend),
    ("transformers", flash_attention_probes),
    ("transformers", flash_linear_attention_probes),
    ("transformers", flash_attention_loader),
    ("transformers", fp8_block),
    ("transformers", fp8_loading),
    ("transformers", fp8_offload),
    ("transformers", generation_outputs),
    ("transformers", gguf_metadata),
    ("transformers", image_numeric),
    ("transformers", image_codecs),
    ("transformers", hub_kernels),
    ("transformers", local_flash_attention),
    ("transformers", fa2_optional_sink),
    ("transformers", fa2_unequal),
    ("transformers", mamba2),
    ("transformers", mimo_flash_attention),
    ("transformers", model_initialization),
    ("transformers", model_loading),
    ("transformers", model_shapes),
    ("transformers", grouped_mm_alignment),
    ("transformers", moe_counts),
    ("transformers", position_embeddings),
    ("transformers", pooling_query),
    ("transformers", qwen35),
    ("transformers", qwen_vl_patch_embed),
    ("transformers", query_offload),
    ("transformers", resize_embeddings),
    ("transformers", diffusion_rope),
    ("transformers", dtensor_compat),
    ("transformers", zero_init),
    ("transformers", zero_init_shapes),
    ("transformers", zaya_norm),
    ("transformers", asr_inputs),
    ("transformers", audio_decode),
    ("transformers", static_cache),
    ("transformers", trainer_optimizer),
    ("transformers", timm_meta),
    ("transformers", buffer_planning),
    ("transformers", cache_offload),
    ("transformers", rms_norm),
    ("transformers", vision_rope),
    ("transformers", qwen_vision_shape_cache),
    ("peft", peft),
    *(("deepspeed", module) for module in deepspeed.MODULES),
    ("accelerate", accelerate_data_loader),
    ("accelerate", accelerate_ddp),
    # DDP inspects the original HF constructor. LF must wrap its result.
    ("llamafactory", lf_fp8),
    ("mate", mate),
    ("multi_modal_hetero", mmh_mcore_mimo),
    ("multi_modal_hetero", mmh_bridge_qwen_vl),
    ("multi_modal_hetero", mmh_bridge_mimo_model),
    ("multi_modal_hetero", mmh_bridge_mimo_data),
    ("multi_modal_hetero", mmh_bridge_mimo_train),
)

#: Apply order; derived from ``_REGISTRATION`` (order is behavioural).
MODULES = tuple(module for _, module in _REGISTRATION)

PATCHES = tuple(patch for module in MODULES for patch in module.PATCHES)

#: Suite name -> its modules, in registration order; derived from
#: ``_REGISTRATION``.
SUITES = {
    suite: tuple(module for name, module in _REGISTRATION if name == suite)
    for suite, _ in _REGISTRATION
}

#: patch id -> suite name (covers every registered patch exactly once).
PATCH_SUITES = {
    patch.id: suite
    for suite, modules in SUITES.items()
    for module in modules
    for patch in module.PATCHES
}
