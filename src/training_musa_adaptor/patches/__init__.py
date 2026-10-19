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

from . import deepspeed, mate, peft, platform, python_compat, transformer_engine
from .mcore_bridge import ssm as mcore_bridge_ssm
from .megatron import (
    attention,
    checkpointing,
    control_collectives,
    cuda_graphs,
    delayed_wgrad,
    device_arch,
    distributed,
    grouped_gemm,
    layer_norm,
    moe,
    offloading,
    rope,
    softmax,
    ssm,
    training,
)
from .megatron_bridge import energon as megatron_bridge_energon
from .megatron_bridge import qwen3_vl_data as megatron_bridge_qwen3_vl_data
from .megatron_bridge import qwen3_vl_model as megatron_bridge_qwen3_vl_model
from .megatron_bridge import (
    qwen3_vl_patch_embed as megatron_bridge_qwen3_vl_patch_embed,
)
from .megatron_bridge import qwen3_vl_rope as megatron_bridge_qwen3_vl_rope
from .megatron_bridge import qwen3_vl_step as megatron_bridge_qwen3_vl_step
from .megatron_bridge import qwen3_vl_vision as megatron_bridge_qwen3_vl_vision
from .megatron_bridge import training as megatron_bridge_training
from .torch import checkpoint as torch_checkpoint
from .torch import distributed as distributed_backend
from .torch import double as torch_double
from .torch import export as torch_export
from .torch import fx as torch_fx
from .torch import ops as torch_ops
from .torch import sdpa_flash as torch_sdpa_flash
from .torch import silu as torch_silu
from .torch import sort as torch_sort
from .torch import triton as triton_compat
from .torch import ue8m0 as torch_ue8m0
from .transformers import (
    asr_inputs,
    audio_decode,
    audio_quantization,
    buffer_planning,
    dtensor_compat,
    flash_attention_loader,
    flash_attention_probes,
    fp8_block,
    fp8_loading,
    fp8_offload,
    gguf_metadata,
    hub_kernels,
    image_numeric,
    local_flash_attention,
    mamba2,
    mimo_flash_attention,
    model_initialization,
    model_loading,
    model_shapes,
    moe_counts,
    position_embeddings,
    qwen35,
    resize_embeddings,
    rms_norm,
    zero_init,
    zero_init_shapes,
)

MODULES = (
    platform,
    torch_sort,
    python_compat,
    delayed_wgrad,
    device_arch,
    distributed,
    transformer_engine,
    cuda_graphs,
    attention,
    layer_norm,
    moe,
    offloading,
    grouped_gemm,
    rope,
    softmax,
    training,
    checkpointing,
    control_collectives,
    ssm,
    mcore_bridge_ssm,
    megatron_bridge_qwen3_vl_model,
    megatron_bridge_qwen3_vl_vision,
    megatron_bridge_qwen3_vl_step,
    megatron_bridge_qwen3_vl_data,
    megatron_bridge_qwen3_vl_rope,
    megatron_bridge_qwen3_vl_patch_embed,
    megatron_bridge_energon,
    megatron_bridge_training,
    torch_checkpoint,
    torch_double,
    torch_export,
    torch_ue8m0,
    torch_silu,
    torch_fx,
    torch_ops,
    torch_sdpa_flash,
    triton_compat,
    distributed_backend,
    flash_attention_probes,
    flash_attention_loader,
    fp8_block,
    fp8_loading,
    fp8_offload,
    gguf_metadata,
    image_numeric,
    hub_kernels,
    local_flash_attention,
    mamba2,
    mimo_flash_attention,
    model_initialization,
    model_loading,
    model_shapes,
    moe_counts,
    position_embeddings,
    qwen35,
    resize_embeddings,
    dtensor_compat,
    zero_init,
    zero_init_shapes,
    asr_inputs,
    audio_decode,
    audio_quantization,
    buffer_planning,
    rms_norm,
    peft,
    deepspeed,
    mate,
)

PATCHES = tuple(patch for module in MODULES for patch in module.PATCHES)

#: Adaptation domain a patch belongs to.  Suite names are accepted in
#: ONLY/DISABLE (environment and TOML) and expand to every patch id of that
#: suite, so a whole domain can be toggled at once (e.g. when another team
#: owns the Megatron MUSA adaptation).
SUITES = {
    "platform": (platform, torch_sort),
    "python_compat": (python_compat,),
    "megatron": (
        delayed_wgrad,
        device_arch,
        distributed,
        cuda_graphs,
        attention,
        layer_norm,
        moe,
        offloading,
        grouped_gemm,
        rope,
        softmax,
        training,
        checkpointing,
        control_collectives,
        ssm,
    ),
    "transformer_engine": (transformer_engine,),
    "transformers": (
        flash_attention_probes,
        flash_attention_loader,
        fp8_block,
        fp8_loading,
        fp8_offload,
        gguf_metadata,
        image_numeric,
        hub_kernels,
        local_flash_attention,
        mamba2,
        mimo_flash_attention,
        model_initialization,
        model_loading,
        model_shapes,
        moe_counts,
        position_embeddings,
        qwen35,
        resize_embeddings,
        dtensor_compat,
        zero_init,
        zero_init_shapes,
        asr_inputs,
        audio_decode,
        audio_quantization,
        buffer_planning,
        rms_norm,
    ),
    "torch_ops": (
        torch_checkpoint,
        torch_double,
        torch_export,
        torch_ue8m0,
        torch_silu,
        torch_fx,
        torch_ops,
        torch_sdpa_flash,
        triton_compat,
        distributed_backend,
    ),
    "peft": (peft,),
    "deepspeed": (deepspeed,),
    "mate": (mate,),
    "mcore_bridge": (mcore_bridge_ssm,),
    "megatron_bridge": (
        megatron_bridge_qwen3_vl_model,
        megatron_bridge_qwen3_vl_vision,
        megatron_bridge_qwen3_vl_step,
        megatron_bridge_qwen3_vl_data,
        megatron_bridge_qwen3_vl_rope,
        megatron_bridge_qwen3_vl_patch_embed,
        megatron_bridge_energon,
        megatron_bridge_training,
    ),
}

#: patch id -> suite name (covers every registered patch exactly once).
PATCH_SUITES = {
    patch.id: suite
    for suite, modules in SUITES.items()
    for module in modules
    for patch in module.PATCHES
}
