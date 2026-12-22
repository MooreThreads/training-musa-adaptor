"""The patch ledger.

Every patch this package applies lives in one of the modules below as
declarative data.  ``MODULES`` order matters for patches touching the same
symbol (earlier factories build the inner wrappers); the device
compatibility layer goes first so anything reading ``torch.cuda`` while its
own replacement is being built already sees a working namespace.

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
from .mcore_bridge import qwen35_gdn_compile as mcore_bridge_qwen35_gdn_compile
from .mcore_bridge import qwen_mlp_spec as mcore_bridge_qwen_mlp_spec
from .mcore_bridge import ssm as mcore_bridge_ssm
from .megatron import (
    attention,
    checkpointing,
    control_collectives,
    cuda_graphs,
    delayed_wgrad,
    device_arch,
    distributed,
    dsa,
    frozen_linear,
    grouped_gemm,
    layer_norm,
    moe,
    moe_host_ready,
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
from .megatron_bridge import qwen3_vl_data as megatron_bridge_qwen3_vl_data
from .megatron_bridge import qwen3_vl_model as megatron_bridge_qwen3_vl_model
from .megatron_bridge import (
    qwen3_vl_patch_embed as megatron_bridge_qwen3_vl_patch_embed,
)
from .megatron_bridge import qwen3_vl_rope as megatron_bridge_qwen3_vl_rope
from .megatron_bridge import qwen3_vl_step as megatron_bridge_qwen3_vl_step
from .megatron_bridge import qwen3_vl_vision as megatron_bridge_qwen3_vl_vision
from .megatron_bridge import training as megatron_bridge_training
from .ms_swift import cli_cleanup as swift_cli_cleanup
from .ms_swift import control_collectives as swift_control_collectives
from .torch import bmm as torch_bmm
from .torch import checkpoint as torch_checkpoint
from .torch import checkpoint_validation as torch_checkpoint_validation
from .torch import device as torch_device
from .torch import distributed as distributed_backend
from .torch import double as torch_double
from .torch import dynamo as torch_dynamo
from .torch import export as torch_export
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
    audio_quantization,
    buffer_planning,
    cache_offload,
    diffusion_rope,
    dtensor_compat,
    fa2_unequal,
    flash_attention_loader,
    flash_attention_probes,
    flash_linear_attention_probes,
    fp8_block,
    fp8_loading,
    fp8_offload,
    generation_outputs,
    gguf_metadata,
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

MODULES = (
    platform,
    flash_attn,
    swift_control_collectives,
    swift_cli_cleanup,
    torch_sort,
    delayed_wgrad,
    device_arch,
    distributed,
    dsa,
    frozen_linear,
    transformer_engine,
    cuda_graphs,
    attention,
    layer_norm,
    moe,
    moe_host_ready,
    offloading,
    grouped_gemm,
    rope,
    softmax,
    training,
    checkpointing,
    control_collectives,
    pipeline_control,
    ssm,
    mcore_bridge_ssm,
    mcore_bridge_qwen_mlp_spec,
    mcore_bridge_qwen35_gdn_compile,
    megatron_bridge_qwen3_vl_model,
    megatron_bridge_qwen3_vl_vision,
    megatron_bridge_qwen3_vl_step,
    megatron_bridge_qwen3_vl_data,
    megatron_bridge_qwen3_vl_rope,
    megatron_bridge_qwen3_vl_patch_embed,
    megatron_bridge_energon,
    megatron_bridge_training,
    megatron_bridge_muon_compat,
    megatron_bridge_muon_config,
    megatron_bridge_muon_model_provider,
    megatron_bridge_muon_optim,
    megatron_bridge_muon_checkpointing,
    megatron_bridge_muon_comm_overlap,
    megatron_bridge_muon_setup,
    megatron_bridge_muon_train,
    megatron_bridge_modelopt_optional,
    torch_checkpoint,
    torch_checkpoint_validation,
    torch_optimizer,
    torch_bmm,
    torch_double,
    torch_device,
    torch_tls,
    torch_dynamo,
    torch_streams,
    torch_graph_markers,
    torch_export,
    torch_ue8m0,
    torch_silu,
    torch_fx,
    torch_flex_attention,
    torch_inductor,
    torch_ops,
    torch_sdpa_flash,
    torch_graph_capture,
    triton_compat,
    triton_bench,
    distributed_backend,
    flash_attention_probes,
    flash_linear_attention_probes,
    flash_attention_loader,
    fp8_block,
    fp8_loading,
    fp8_offload,
    generation_outputs,
    gguf_metadata,
    image_numeric,
    image_codecs,
    hub_kernels,
    local_flash_attention,
    fa2_unequal,
    mamba2,
    mimo_flash_attention,
    model_initialization,
    model_loading,
    model_shapes,
    moe_counts,
    position_embeddings,
    pooling_query,
    qwen35,
    qwen_vl_patch_embed,
    query_offload,
    resize_embeddings,
    diffusion_rope,
    dtensor_compat,
    zero_init,
    zero_init_shapes,
    zaya_norm,
    asr_inputs,
    audio_decode,
    static_cache,
    trainer_optimizer,
    timm_meta,
    audio_quantization,
    buffer_planning,
    cache_offload,
    rms_norm,
    vision_rope,
    qwen_vision_shape_cache,
    peft,
    deepspeed,
    accelerate_data_loader,
    accelerate_ddp,
    mate,
)

PATCHES = tuple(patch for module in MODULES for patch in module.PATCHES)

#: Adaptation domain a patch belongs to.  Suite names are accepted in
#: ONLY/DISABLE (environment and TOML) and expand to every patch id of that
#: suite, so a whole domain can be toggled at once (e.g. when another team
#: owns the Megatron MUSA adaptation).
SUITES = {
    "platform": (platform, torch_sort),
    "flash_attn": (flash_attn,),
    "ms_swift": (swift_control_collectives, swift_cli_cleanup),
    "megatron": (
        delayed_wgrad,
        device_arch,
        distributed,
        dsa,
        frozen_linear,
        cuda_graphs,
        attention,
        layer_norm,
        moe,
        moe_host_ready,
        offloading,
        grouped_gemm,
        rope,
        softmax,
        training,
        checkpointing,
        control_collectives,
        pipeline_control,
        ssm,
    ),
    "transformer_engine": (transformer_engine,),
    "transformers": (
        flash_attention_probes,
        flash_linear_attention_probes,
        flash_attention_loader,
        fp8_block,
        fp8_loading,
        fp8_offload,
        generation_outputs,
        gguf_metadata,
        image_numeric,
        image_codecs,
        hub_kernels,
        local_flash_attention,
        fa2_unequal,
        mamba2,
        mimo_flash_attention,
        model_initialization,
        model_loading,
        model_shapes,
        moe_counts,
        position_embeddings,
        pooling_query,
        qwen35,
        qwen_vl_patch_embed,
        qwen_vision_shape_cache,
        query_offload,
        resize_embeddings,
        diffusion_rope,
        dtensor_compat,
        zero_init,
        zero_init_shapes,
        zaya_norm,
        asr_inputs,
        audio_decode,
        static_cache,
        trainer_optimizer,
        timm_meta,
        audio_quantization,
        buffer_planning,
        cache_offload,
        rms_norm,
        vision_rope,
    ),
    "torch_ops": (
        torch_checkpoint,
        torch_checkpoint_validation,
        torch_optimizer,
        torch_bmm,
        torch_double,
        torch_device,
        torch_tls,
        torch_dynamo,
        torch_streams,
        torch_graph_markers,
        torch_export,
        torch_ue8m0,
        torch_silu,
        torch_fx,
        torch_flex_attention,
        torch_inductor,
        torch_ops,
        torch_sdpa_flash,
        torch_graph_capture,
        triton_compat,
        triton_bench,
        distributed_backend,
    ),
    "peft": (peft,),
    "deepspeed": (deepspeed,),
    "accelerate": (accelerate_data_loader, accelerate_ddp),
    "mate": (mate,),
    "mcore_bridge": (
        mcore_bridge_ssm,
        mcore_bridge_qwen_mlp_spec,
        mcore_bridge_qwen35_gdn_compile,
    ),
    "megatron_bridge": (
        megatron_bridge_qwen3_vl_model,
        megatron_bridge_qwen3_vl_vision,
        megatron_bridge_qwen3_vl_step,
        megatron_bridge_qwen3_vl_data,
        megatron_bridge_qwen3_vl_rope,
        megatron_bridge_qwen3_vl_patch_embed,
        megatron_bridge_energon,
        megatron_bridge_training,
        megatron_bridge_muon_compat,
        megatron_bridge_muon_config,
        megatron_bridge_muon_model_provider,
        megatron_bridge_muon_optim,
        megatron_bridge_muon_checkpointing,
        megatron_bridge_muon_comm_overlap,
        megatron_bridge_muon_setup,
        megatron_bridge_muon_train,
        megatron_bridge_modelopt_optional,
    ),
}

#: patch id -> suite name (covers every registered patch exactly once).
PATCH_SUITES = {
    patch.id: suite
    for suite, modules in SUITES.items()
    for module in modules
    for patch in module.PATCHES
}
