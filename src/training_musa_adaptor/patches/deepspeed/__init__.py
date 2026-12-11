"""DeepSpeed patch suite. MODULES follows the established registration order."""

import os

from . import (
    accelerator_selection,
    autotp,
    backward,
    batched_grad,
    comm,
    cpu_adam,
    device,
    fp16_unfused,
    fused_adam,
    inference,
    jit,
    lr_scheduler,
    precision,
    tensor_pickle,
    zero_gather,
    zero_quant,
)

__all__ = ["PATCHES"]

# DeepSpeed builders read this import-time environment default before probing nvcc.
os.environ.setdefault("DS_IGNORE_CUDA_DETECTION", "1")

MODULES = (
    zero_gather,
    cpu_adam,
    lr_scheduler,
    precision,
    fused_adam,
    device,
    jit,
    inference,
    zero_quant,
    fp16_unfused,
    tensor_pickle,
    accelerator_selection,
    batched_grad,
    autotp,
    backward,
    comm,
)

PATCHES = tuple(patch for module in MODULES for patch in module.PATCHES)

# Keep direct imports of the original module-level factories and hook callbacks valid.
replace_gathered_parameter_depth = zero_gather.replace_gathered_parameter_depth
replace_cpu_adam_jit_load = cpu_adam.replace_cpu_adam_jit_load
replace_zero_warmup_get_lr = lr_scheduler.replace_zero_warmup_get_lr
replace_warmup_lr_init = lr_scheduler.replace_warmup_lr_init
replace_fp16_supported = precision.replace_fp16_supported
replace_get_norm_dtype = precision.replace_get_norm_dtype
replace_fused_adam_load = fused_adam.replace_fused_adam_load
replace_on_accelerator = device.replace_on_accelerator
replace_on_device_enter = device.replace_on_device_enter
replace_visible_devices_envs = device.replace_visible_devices_envs
replace_device_name = device.replace_device_name
replace_musa_jit_extension_load = jit.replace_musa_jit_extension_load
replace_musa_cuda_nvcc_args = jit.replace_musa_cuda_nvcc_args
replace_musa_compute_capability_args = jit.replace_musa_compute_capability_args
replace_blas_lib_linear = inference.replace_blas_lib_linear
replace_quant_reduce_fallback = zero_quant.replace_quant_reduce_fallback
replace_unfused_initial_gradients = fp16_unfused.replace_unfused_initial_gradients
repair_tensor_pickle_name = tensor_pickle.repair_tensor_pickle_name
restore_tensor_pickle_name = tensor_pickle.restore_tensor_pickle_name
replace_explicit_musa_accelerator = (
    accelerator_selection.replace_explicit_musa_accelerator
)
include_musa_accelerator = accelerator_selection.include_musa_accelerator
install_batched_threshold = batched_grad.install_batched_threshold
uninstall_batched_threshold = batched_grad.uninstall_batched_threshold
replace_autotp_input_check = autotp.replace_autotp_input_check
replace_ulysses_fetch_order = backward.replace_ulysses_fetch_order
replace_fused_adam_initial_state = backward.replace_fused_adam_initial_state
replace_fused_adam_backward_scale = backward.replace_fused_adam_backward_scale
replace_mccl_local_binding = comm.replace_mccl_local_binding
