"""Actual wrapper declarations against audited upstream call contracts.

The expected signatures are snapshots of upstream sources, not of the patch.
Snapshots come from the upstream call-contract audit; per-ID conclusions
live in docs/PATCH_LEDGER.md.
Annotations are copied by wraps; parameter binding/defaults must exist in code.
"""

import ast
import inspect
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor.patches.torch import ops as torch_ops
from training_musa_adaptor.patches.transformers import rms_norm

# Transformers v5.16.1, DeepSpeed 0.19.7, Torch/MUSA 2.7.1, TE vendor 2.0.
CONTRACTS = [
    # LF 0.9.5, both reviewed Transformers boards and Accelerate 1.11.0.
    (
        "llamafactory.checkpoint_rng",
        "replace_get_accelerator_rng_state._get_accelerator_rng_state",
        "",
    ),
    (
        "llamafactory.checkpoint_rng",
        "replace_set_accelerator_rng_state._set_accelerator_rng_state",
        "state",
    ),
    (
        "llamafactory.cp",
        "replace_padding_and_split_data.padding_and_split_data",
        "data, device_mesh=None",
    ),
    (
        "llamafactory.distribution",
        "replace_group_backend.get_process_group_backend",
        "",
    ),
    (
        "llamafactory.distribution",
        "replace_norm_warmup._warmup_grad_norm",
        "self, model",
    ),
    ("llamafactory.preference", "replace_test_utils_lookup.__getattr__", "self, name"),
    ("llamafactory.fp8", "replace_lf_global_setup.patch_accelerator_for_fp8", ""),
    ("llamafactory.fp8", "replace_creation.create_accelerator_and_postprocess", "self"),
    ("llamafactory.fp8", "replace_capability.check_cuda_fp8_capability", ""),
    (
        "llamafactory.params",
        "replace_check_version.check_version",
        "requirement, mandatory=False",
    ),
    ("llamafactory.params", "replace_parse_train_args._parse_train_args", "args=None"),
    (
        "llamafactory.params",
        "replace_training_options._parse_args",
        "parser, args=None, allow_extra_keys=False",
    ),
    (
        "llamafactory.preference",
        "_replace_dpo_029.run_dpo",
        "model_args, data_args, training_args, finetuning_args, callbacks=None",
    ),
    (
        "llamafactory.preference",
        "_replace_ppo_native.run_ppo",
        "model_args, data_args, training_args, finetuning_args, generating_args, callbacks=None",
    ),
    (
        "transformers.fa2_optional_sink",
        "replace_attention_lookup.__getitem__",
        "self, key",
    ),
    (
        "llamafactory.distribution",
        "replace_grad_norm_report._call",
        "self, event, args, state, **kwargs",
    ),
    (
        "llamafactory.cp",
        "replace_ulysses_forward.forward",
        "self, query, key, value, attention_mask, query_length, dropout_p=0.0, softmax_scale=None, position_ids=None, causal=True, deterministic=False, target_dtype=None, *args",
    ),
    (
        "llamafactory.fp8",
        "replace_constructor_arguments._build_accelerator_args",
        "self, **kwargs",
    ),
    (
        "transformers.fa2_optional_sink",
        "replace_flash_forward.flash_attention_forward",
        "module, query, key, value, attention_mask, dropout=0.0, scaling=None, sliding_window=None, softcap=None, is_causal=None, s_aux=None, **kwargs",
    ),
    (
        "megatron.batch_invariant",
        "_persistent_matmul.matmul_persistent",
        "a, b, bias=None",
    ),
    (
        "megatron.checkpointing",
        "_persistent_worker_device.start_worker",
        "self, rank",
    ),
    (
        "megatron.distributed",
        "_tensor_coefficient_clipping.clip",
        "parameters, max_norm, total_norm, use_decoupled_grad=False",
    ),
    (
        "megatron.distributed",
        "_fsdp_context_musa.init",
        "self, device=None, use_symmetric_memory=False, unify_communication_stream=False, parameter_to_owner=None, caller_managed_grad_sync=False",
    ),
    (
        "megatron.inference",
        "_paged_kv_append.append",
        "layer_number, key, value, memory_buffer, padded_active_token_count, token_to_block_idx, token_to_local_position_within_kv_block, dummy_block_idx",
    ),
    (
        "megatron.inference",
        "_paged_prefill.varlen",
        "q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, dropout_p=0.0, softmax_scale=None, causal=False, window_size=(-1, -1), softcap=0.0, alibi_slopes=None, deterministic=False, return_attn_probs=False, block_table=None",
    ),
    (
        "megatron.inference",
        "_paged_decode.decode",
        "q, k_cache, v_cache, k=None, v=None, rotary_cos=None, rotary_sin=None, cache_seqlens=None, cache_batch_idx=None, cache_leftpad=None, block_table=None, softmax_scale=None, causal=False, window_size=(-1, -1), softcap=0.0, rotary_interleaved=True, alibi_slopes=None, num_splits=0, return_softmax_lse=False",
    ),
    (
        "mcore_bridge.qwen35_gdn_compile",
        "replace_gdn.forward",
        "self, hidden_states, attention_mask, key_value_states=None, inference_context=None, attention_bias=None, packed_seq_params=None, sequence_len_offset=None, *, inference_params=None, **kwargs",
    ),
    ("transformers.qwen35_gdn_compile", "replace_gdn.forward", "self, *args, **kwargs"),
    (
        "transformers.qwen35_gdn_compile",
        "replace_norm.forward",
        (
            "self, hidden_states, gate=None",
            "self, hidden_states, gate",
        ),
    ),
    (
        "transformers.qwen_vl_patch_embed",
        "replace_patch_embed_forward.forward",
        "self, hidden_states",
    ),
    (
        "transformers.qwen_vision_shape_cache",
        "replace_vision_forward.forward",
        "self, *args, **kwargs",
    ),
    (
        "transformers.qwen_vision_shape_cache",
        "replace_rotary_forward.forward",
        "self, position_ids",
    ),
    ("transformers.qwen_vision_shape_cache", "replace_graph_enter.__enter__", "self"),
    (
        "transformers.qwen_vision_shape_cache",
        "replace_graph_exit.__exit__",
        "self, exc_type, exc_value, traceback",
    ),
    (
        "torch.triton_bench",
        "replace_do_bench.do_bench",
        'fn, warmup=25, rep=100, grad_to_none=None, quantiles=None, return_mode="mean", device_type=None',
    ),
    ("accelerate.data_loader", "replace_seedable_random_sampler_iter.__iter__", "self"),
    ("ms_swift.cli_cleanup", "replace_cli_main.main", "args=None"),
    (
        "ms_swift.galore_svd",
        "replace_get_orthogonal_matrix.get_orthogonal_matrix",
        "self, weights, rank, type",
    ),
    (
        "ms_swift.dummy_optim",
        "replace_create_optimizer.create_optimizer",
        "self, model=None",
    ),
    (
        "ms_swift.channel_loss",
        "replace_per_token_loss_func_sp.per_token_loss_func_sp",
        "outputs, labels, enable_dft_loss=False, return_labels=False, **kwargs",
    ),
    (
        "ms_swift.channel_loss",
        "replace_compute_loss.compute_loss",
        "self, model, inputs, return_outputs=False, num_items_in_batch=None",
    ),
    (
        "ms_swift.persistent_workers",
        "replace_post_init.post_init",
        "self",
    ),
    ("megatron.pipeline_control", "replace_initializer.init", "self, pp_group, config"),
    (
        "megatron.pipeline_control",
        "replace_shape_exchange.communicate_shapes",
        "self, tensor_send_next, tensor_send_prev, recv_prev, recv_next",
    ),
    (
        "flash_attn",
        "replace_dense_gqa.flash_attn_func",
        "q, k, v, dropout_p=0.0, softmax_scale=None, causal=False, window_size=(-1, -1), softcap=0.0, alibi_slopes=None, deterministic=False, return_attn_probs=False",
    ),
    (
        "torch.optimizer",
        "replace_adamw_load_policy.load_policy",
        "param, value, param_id, param_groups, key=None",
    ),
    (
        "ms_swift.control_collectives",
        "replace_safe_context.safe_ddp_context",
        "hash_id, use_barrier=True",
    ),
    (
        "ms_swift.gradient_fusion",
        "replace_post_init.post_init",
        "self",
    ),
    (
        "transformers.fa2_unequal",
        "replace_feature_imports.load",
        "implementation, attention_wrapper=None, allow_all_kernels=False",
    ),
    (
        "transformers.fa2_unequal",
        "replace_imports.load",
        "implementation, attention_wrapper=None, allow_all_kernels=False",
    ),
    (
        "transformers.fa2_unequal",
        "replace_dense.flash_attn_func",
        "q, k, v, dropout_p=0.0, softmax_scale=None, causal=False, window_size=(-1, -1), softcap=0.0, alibi_slopes=None, deterministic=False, return_attn_probs=False",
    ),
    (
        "mate",
        "replace_sink_gradient.flash_attn_varlen_func",
        'q, k, v, cu_seqlens_q=None, cu_seqlens_k=None, max_seqlen_q=None, max_seqlen_k=None, seqused_q=None, seqused_k=None, page_table=None, softmax_scale=None, causal=False, qv=None, q_descale=None, k_descale=None, v_descale=None, window_size=(-1, -1), learnable_sink=None, attention_chunk=0, softcap=0.0, scheduler_metadata=None, num_splits=0, pack_gqa=None, deterministic=False, sm_margin=0, return_softmax_lse=False, backend="auto", cp_world_size=1, cp_rank=0, cp_tot_seqused_k=None, out=None',
    ),
    (
        # MATE 0.2.8 appends return_max_logits and bwd_backend.
        "mate",
        "replace_sink_gradient_028.flash_attn_varlen_func",
        'q, k, v, cu_seqlens_q=None, cu_seqlens_k=None, max_seqlen_q=None, max_seqlen_k=None, seqused_q=None, seqused_k=None, page_table=None, softmax_scale=None, causal=False, qv=None, q_descale=None, k_descale=None, v_descale=None, window_size=(-1, -1), learnable_sink=None, attention_chunk=0, softcap=0.0, scheduler_metadata=None, num_splits=0, pack_gqa=None, deterministic=False, sm_margin=0, return_softmax_lse=False, backend="auto", cp_world_size=1, cp_rank=0, cp_tot_seqused_k=None, out=None, return_max_logits=False, bwd_backend="auto"',
    ),
    (
        "transformers.fa2_unequal",
        "replace_feature_dense.flash_attn_func",
        "q, k, v, dropout_p=0.0, softmax_scale=None, causal=False, window_size=(-1, -1), softcap=0.0, alibi_slopes=None, deterministic=False, return_attn_probs=False",
    ),
    (
        "transformers.fa2_unequal",
        "replace_feature_varlen.flash_attn_varlen_func",
        "q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, dropout_p=0.0, softmax_scale=None, causal=False, window_size=(-1, -1), softcap=0.0, alibi_slopes=None, deterministic=False, return_attn_probs=False, block_table=None",
    ),
    (
        "transformers.trainer_optimizer",
        "replace_optimizer_selection.get_optimizer_cls_and_kwargs",
        "args, model=None",
    ),
    (
        "torch.graph_capture",
        "replace_capture_begin.capture_begin",
        'self, pool=None, capture_error_mode="global"',
    ),
    ("transformers.fp8_offload", "replace_reader.load", "weight_file, weight_info"),
    (
        "transformers.fp8_offload",
        "replace_writer.offload",
        "weight, weight_name, offload_folder, index=None",
    ),
    (
        "transformers.fp8_loading",
        "replace_validate_environment.validate",
        "self, *args, **kwargs",
    ),
    ("transformers.fp8_loading", "replace_update_tp_plan.update", "self, config"),
    ("transformers.fp8_block", "replace_expert_lookup.lookup", "self, key"),
    (
        "transformers.fp8_block",
        "_expert_forward.forward",
        "self, hidden_states, top_k_index, top_k_weights",
    ),
    ("torch.silu", "_replace_silu.silu", "input, inplace=False"),
    (
        "transformers.fp8_block",
        "_replace_linear.linear",
        (
            # v5.16.x declares the deprecated argument...
            "input, weight, weight_scale_inv, block_size=None, bias=None, activation_scale=None, output_dtype=None",
            # ...and v5.17.0 removed it together with its decorator.
            "input, weight, weight_scale_inv, block_size=None, bias=None, activation_scale=None",
        ),
    ),
    (
        "transformers.gguf_metadata",
        "replace_package_probe.available",
        "pkg_name, return_version=False",
    ),
    (
        "torch.ue8m0",
        "replace_float.float",
        "self, *, memory_format=torch.preserve_format",
    ),
    ("torch.ue8m0", "replace_copy.copy_", "self, src, non_blocking=False"),
    ("transformers.buffer_planning", "replace_bool_size.size", "dtype"),
    (
        "transformers.buffer_planning",
        "replace_hf_init.initialize",
        "model, max_memory=None, no_split_module_classes=None, tied_parameters=None, hf_quantizer=None",
    ),
    (
        "transformers.buffer_planning",
        "replace_accelerate_init.initialize",
        "model, max_memory=None, no_split_module_classes=None, dtype=None, special_dtypes=None",
    ),
    (
        "transformers.image_numeric",
        "replace_preprocess.preprocess",
        "self, images, *args, **kwargs",
    ),
    (
        "torch.sdpa_flash",
        "replace_sdpa.sdpa",
        "query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, *, scale=None, enable_gqa=False",
    ),
    (
        "transformers.asr_inputs",
        "replace_preprocess.preprocess",
        "self, inputs, chunk_length_s=0, stride_length_s=None",
    ),
    (
        "torch.ue8m0",
        "replace_contiguous.contiguous",
        "self, *, memory_format=torch.contiguous_format",
    ),
    (
        "torch.ue8m0",
        "replace_zero_.zero_",
        "self, /",
    ),
    (
        "torch.ue8m0",
        "_wrap_ue8m0_zeros_like.zeros_like",
        "input, *, dtype=None, layout=None, device=None, requires_grad=False, memory_format=torch.preserve_format, pin_memory=False",
    ),
    (
        "torch.ops",
        "_make_fp8_equal.equal",
        "input, other",
    ),
    (
        "torch.ops",
        "_make_fp8_equal.equal_method",
        "self, /, other",
    ),
    (
        "transformers.mimo_flash_attention",
        "replace_wide_value_head.forward",
        (
            "module, query, key, value, attention_mask, dropout=0.0, scaling=None, sliding_window=None, softcap=None, is_causal=None, s_aux=None, **kwargs",
            "module, query, key, value, attention_mask, dropout=0.0, scaling=None, sliding_window=None, softcap=None, is_causal=None, s_aux=None, cache=None, **kwargs",
        ),
    ),
    (
        "transformers.zero_init_shapes",
        "replace_oneformer_initializer.initialize",
        "self, module",
    ),
    ("transformers.zero_init_shapes", "replace_oneformer_clones.clones", "module, N"),
    (
        "megatron.moe",
        "_moe_permute_unfused_core17.permute",
        "tokens, routing_map, probs=None, num_out_tokens=None, fused=False, drop_and_pad=False, tokens_per_expert=None, align_size=align_size",
    ),
    (
        "megatron.moe",
        "_moe_unpermute_unfused_core17.unpermute",
        "permuted_tokens, sorted_indices, restore_shape, probs=None, routing_map=None, fused=False, drop_and_pad=False, pad_offsets=None",
    ),
    (
        "megatron.moe",
        "_moe_permute_unfused_core20.permute",
        "tokens, routing_map, probs=None, num_out_tokens=None, fused=False, drop_and_pad=False, tokens_per_expert=None, align_size=0, return_batch_invariant_inverse_map=False",
    ),
    (
        "megatron.moe",
        "_moe_unpermute_unfused_core20.unpermute",
        "permuted_tokens, sorted_indices, restore_shape, probs=None, routing_map=None, fused=False, drop_and_pad=False, pad_offsets=None, batch_invariant_inverse_map=None",
    ),
    (
        "megatron.training",
        "_skip_compile_helpers_if_prebuilt.compile_helpers",
        "",
    ),
    (
        "megatron.training",
        "_enable_pytorch_profile_validate_args.validate_args",
        "args, defaults=defaults",
    ),
    (
        "megatron.training",
        "_ignore_overlap_flags_validate_args.validate_args",
        "args, defaults=defaults",
    ),
    ("torch.ops", "replace_torchada_cpp_multinomial_loader.load", "force_reload=False"),
    (
        "transformers.flash_attention_loader",
        "replace_lazy_loader.load",
        "implementation, attention_wrapper=None, allow_all_kernels=False",
    ),
    ("transformers.hub_kernels", "replace_api_factory.create", "user_agent=None"),
    (
        "transformers.qwen35",
        "replace_small_head_reference.factory",
        "func_name, package, internal_path=None",
    ),
    (
        "transformers.model_initialization",
        "replace_fixed_point_double_round.forward",
        "ctx, pre_act, pre_act_scaling_factor, bit_num, z_scaling_factor, identity=None, identity_scaling_factor=None",
    ),
    (
        "transformers.model_initialization",
        "replace_double_exp_scope.forward",
        "self, contrastive_queries_logits, text_queries",
    ),
    (
        "transformers.model_initialization",
        "replace_silog_target.forward",
        "self, pred, target",
    ),
    (
        "transformers.model_loading",
        "replace_empty_no_split_balance.balance",
        "model, max_memory=None, no_split_module_classes=None, hf_quantizer=None, low_zero=False",
    ),
    (
        "transformers.model_loading",
        "replace_offload_fallback.infer",
        "model, device_map, max_memory, hf_quantizer",
    ),
    (
        "transformers.model_loading",
        "replace_tied_disk_index.dispatch",
        "model, hf_quantizer, device_map, offload_folder, offload_index, offload_buffers",
    ),
    (
        "transformers.model_shapes",
        "replace_scale_plan.plan",
        "temporal_patch_size, patch_size, n_layers, n_channels, device='cpu'",
    ),
    ("transformers.model_shapes", "replace_projector.forward", "self, hidden_states"),
    (
        "transformers.model_shapes",
        "replace_qwen4_eager_masked_rows.forward",
        "module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs",
    ),
    (
        "transformers.model_shapes",
        "replace_deepseek_router_topk.forward",
        "self, hidden_states",
    ),
    (
        "transformers.model_shapes",
        "replace_eomt_sdpa_mask_dtype.forward",
        "self, hidden_states, attention_mask=None, **kwargs",
    ),
    (
        "transformers.model_shapes",
        "replace_bark_flash_cache_layout.forward",
        "self, hidden_states, attention_mask=None, past_key_values=None, use_cache=False, output_attentions=False, **kwargs",
    ),
    (
        "transformers.model_shapes",
        "replace_moshi_eager_missing_mask.forward",
        "self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None, inputs_embeds=None, use_cache=None, output_attentions=None, output_hidden_states=None, return_dict=None, **kwargs",
    ),
    (
        "transformers.position_embeddings",
        "replace_position_embedding.build",
        "height, width, embed_dim=256, temperature=10000.0, cls_token=False, device=None, dtype=torch.float32",
    ),
    (
        "transformers.position_embeddings",
        "replace_relation_initialization.initialize",
        "self, module",
    ),
    (
        "transformers.position_embeddings",
        "replace_diffusion_linear_rope_init.initialize",
        "self, config, device=None",
    ),
    (
        "transformers.position_embeddings",
        "replace_diffusion_rope_outer_product.forward",
        "self, x, position_ids, layer_type",
    ),
    (
        "transformers.dtensor_compat",
        "replace_shard_tensor.shard_tensor",
        "self, source, tensor_idx=None, device=None, dtype=None",
    ),
    (
        "transformers.zero_init",
        "replace_initialize_weights.initialize",
        "self, module, is_custom_code=False",
    ),
    (
        "transformers.zero_init",
        "replace_nested_zero_config.from_config",
        "cls, config, **kwargs",
    ),
    ("transformers.zero_init", "replace_child_initializer.initialize", "self, module"),
    (
        "transformers.zero_init",
        "replace_model_owned_initializer.initialize",
        "self, module",
    ),
    ("transformers.zero_init", "replace_siglip_initializer.initialize", "self, module"),
    (
        "transformers.zero_init",
        "replace_detector_child_initializer.initialize",
        "self, module",
    ),
    (
        "transformers.zero_init",
        "replace_blt_child_initializer.initialize",
        "self, module",
    ),
    ("transformers.rms_norm", "replace_rms_norm.forward", "self, hidden_states"),
    (
        "deepspeed.lr_scheduler",
        "replace_warmup_lr_init.initialize",
        "self, optimizer, warmup_min_lr=0.0, warmup_max_lr=None, warmup_num_steps=1000, warmup_type='log', last_batch_iteration=-1",
    ),
    ("deepspeed.precision", "replace_fp16_supported.is_fp16_supported", "self"),
    (
        "transformers.flash_attention_probes",
        "replace_musa_availability.is_flash_attn_2_available",
        "kernels_fallback_ok=False",
    ),
    (
        "transformers.flash_linear_attention_probes",
        "replace_musa_fla_availability.is_flash_linear_attention_available",
        "",
    ),
    (
        "transformers.flash_attention_probes",
        "replace_fa2_probe.is_flash_attn_2_available",
        "kernels_fallback_ok=False",
    ),
    (
        "deepspeed.fused_adam",
        "replace_fused_adam_load.load",
        (
            # OpBuilder.load declares verbose=False...
            "self, verbose=False",
            # ...while the MUSA fork's builder subclass declares verbose=True.
            "self, verbose=True",
        ),
    ),
    (
        "transformers.zero_init",
        "_non_overlapping_gather_factory.gather",
        "params, modifier_rank=None, fwd_module=None, enabled=True",
    ),
    (
        "transformer_engine.megatron",
        "_install_quantized_model_init.quantized_model_init",
        "enabled=True, recipe=None, preserve_high_precision_init_val=False",
    ),
    (
        "torch.triton",
        "replace_fla_fp32_dot_launch.run",
        "self, *args, grid, warmup, **kwargs",
    ),
    (
        "torch.ops",
        "replace_sdpa_value_padding.sdpa",
        "query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, *, scale=None, enable_gqa=False",
    ),
    (
        "torch.ops",
        "replace_sdpa_broadcast_mask.sdpa",
        "query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, *, scale=None, enable_gqa=False",
    ),
    (
        "torch.ops",
        "replace_sdpa_last_dim_layout.sdpa",
        "query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, *, scale=None, enable_gqa=False",
    ),
    (
        "torch.ops",
        "replace_sdpa_odd_half_head.sdpa",
        "query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, *, scale=None, enable_gqa=False",
    ),
    (
        "torch.ops",
        "replace_sdpa_empty_additive_rows.sdpa",
        "query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, *, scale=None, enable_gqa=False",
    ),
    (
        "torch.ops",
        "replace_solve_triangular.solve_triangular",
        "A, B, *, upper, left=True, unitriangular=False, out=None",
    ),
    (
        "torch.ops",
        "replace_linalg_qr.qr",
        "A, mode='reduced'",
    ),
    (
        "torch.ops",
        "replace_linalg_svd.svd",
        "A, full_matrices=True, *, driver=None",
    ),
    (
        "torch.ops",
        "replace_linalg_det.det",
        "A, *, out=None",
    ),
    (
        "torch.ops",
        "replace_empty_musa_norm.norm",
        "input, p='fro', dim=None, keepdim=False, out=None, dtype=None",
    ),
    (
        "megatron.context_parallel",
        "_forward_te220.forward",
        "use_flash_attn_3, use_flash_attn_4, qkv_format, fa_forward_kwargs, flash_attn_fwd, max_seqlen_q, max_seqlen_kv, pad_between_seqs, cu_seqlens_q_padded, cu_seqlens_kv_padded, q_part, k_part, v_part, cu_seqlens_q_per_step, cu_seqlens_kv_per_step, section",
    ),
    (
        "megatron.context_parallel",
        "_backward_te220.backward",
        "use_flash_attn_3, use_flash_attn_4, qkv_format, max_seqlen_q, max_seqlen_kv, cu_seqlens_q_per_step, cu_seqlens_kv_per_step, step, cp_size, fa_backward_kwargs, flash_attn_bwd, rng_states, softmax_lse, softmax_lse_, pad_between_seqs, cu_seqlens_q_padded, cu_seqlens_kv_padded, q_part, k_part, v_part, out_part, dout_part, section",
    ),
    (
        "megatron.context_parallel",
        "_padded_cp_backend_selector_te220.get_attention_backend",
        "attention_params=None",
    ),
    (
        "torch.distributed",
        "replace_mccl_coalescing_manager.coalescing_manager",
        "group=None, device=None, async_ops=False",
    ),
    (
        "torch.distributed",
        "replace_device_mesh_init_group.init_one_process_group",
        "sub_layout, rank_map, dim_name, backend_override",
    ),
    (
        "torch.double",
        "replace_jit_builtin_lookup.lookup",
        "fn",
    ),
    (
        "megatron.rope",
        "_unfused_where_apex_cannot_fuse_core20.apply_rotary_pos_emb",
        "t, freqs, config, cu_seqlens=None, mscale=1.0, cp_group=None, mla_rotary_interleaved=False, inverse=False, mla_output_remove_interleaving=False, max_seqlen=None",
    ),
    (
        "megatron.distributed",
        "_fsdp_gradient_reduce_prescale_core20.gradient_reduce_preprocessing",
        "grad_data, scaling_factor, ddp_config, group_size=None",
    ),
    ("megatron.offloading", "_offloadable_device_core20.can_manage", "tensor"),
    (
        "megatron.attention",
        "_tedpa_forward_core20.forward",
        "self, query, key, value, attention_mask, attn_mask_type, attention_bias=None, packed_seq_params=None, num_splits=None, bf16_backward=None",
    ),
    (
        "megatron_bridge.qwen3_vl_patch_embed",
        "wrap_patch_embed_init.__init__",
        "self, config",
    ),
    (
        "megatron_bridge.qwen3_vl_model",
        "wrap_attention_forward.forward",
        "self, hidden_states, attention_mask, key_value_states=None, inference_context=None, rotary_pos_emb=None, rotary_pos_cos=None, rotary_pos_sin=None, attention_bias=None, packed_seq_params=None, sequence_len_offset=None, *, inference_params=None, rotary_pos_cos_sin=None",
    ),
    (
        "megatron_bridge.energon",
        "wrap_chatml_init.__init__",
        "self, path, *, auto_decode=True, image_decode_spec=None, vision_root=None, **kwargs",
    ),
    (
        "megatron_bridge.energon",
        "video_handler_with_paths.videohandler.__init__",
        "self, imagespec, *, vision_root=None",
    ),
    (
        "megatron_bridge.qwen3_vl_vision",
        "rot_pos_emb",
        "self, grid_thw, *, grid_thw_shape=None",
    ),
    (
        "megatron_bridge.qwen3_vl_vision",
        "fast_pos_embed_interpolate",
        "self, grid_thw, *, grid_thw_shape=None",
    ),
    (
        "megatron_bridge.qwen3_vl_vision",
        "build_packed_seq_params",
        "self, grid_thw, *, grid_thw_shape=None",
    ),
    (
        "transformers.resize_embeddings",
        "replace_diffusion_tied_embeddings.resize",
        "self, old_embeddings, new_num_tokens=None, pad_to_multiple_of=None, mean_resizing=True",
    ),
    (
        "transformers.zero_init_shapes",
        "replace_shape_child_initializer.initialize",
        "self, module",
    ),
    (
        "transformers.zero_init_shapes",
        "replace_audio_initializer.initialize",
        "self, module",
    ),
    (
        "transformers.zero_init_shapes",
        "replace_mamba_state_initializer.initialize",
        "self",
    ),
    (
        "transformers.zero_init_shapes",
        "replace_mamba_parent_initializer.initialize",
        "self, module",
    ),
    (
        "transformers.zero_init_shapes",
        "replace_omdet_initializer.initialize",
        "self, module",
    ),
    (
        "transformers.zero_init_shapes",
        "replace_grounding_initializer.initialize",
        "self, module",
    ),
    (
        "transformers.zero_init_shapes",
        "_maskformer_initializer.initialize",
        "self, module",
    ),
    (
        "transformers.zero_init_shapes",
        "replace_detr_family_initializer.initialize",
        "self, module",
    ),
    (
        "transformers.zero_init_shapes",
        "replace_chinese_clip_initializer.initialize",
        "self, module",
    ),
    (
        "transformers.zero_init_shapes",
        "replace_table_position_initializer.initialize",
        "self, module",
    ),
]


def _arguments(signature):
    arguments = ast.parse(f"def contract({signature}): pass").body[0].args
    for argument in [
        *arguments.posonlyargs,
        *arguments.args,
        *arguments.kwonlyargs,
        arguments.vararg,
        arguments.kwarg,
    ]:
        if argument is not None:
            argument.annotation = None
    return ast.dump(arguments)


def _declarations(tree, name):
    """Every function/class named ``name`` in this scope.

    Every non-definition node is traversed, so a factory that declares one
    wrapper per audited upstream signature inside sibling ``if`` branches is
    covered. Nested definitions are recorded but never descended into: their
    names belong to a deeper qualname.
    """
    found, pending = [], [tree]
    while pending:
        for child in ast.iter_child_nodes(pending.pop()):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if child.name == name:
                    found.append(child)
            else:
                pending.append(child)
    return found


@pytest.mark.parametrize("module, qualname, expected", CONTRACTS)
def test_actual_parameter_declaration(module, qualname, expected):
    root = Path(__file__).parents[1] / "src/training_musa_adaptor/patches"
    tree = ast.parse(root.joinpath(*module.split(".")).with_suffix(".py").read_text())
    parts = qualname.split(".")
    for name in parts[:-1]:
        tree = _declarations(tree, name)[0]
    expected_variants = (expected,) if isinstance(expected, str) else tuple(expected)
    actual = {
        _arguments(ast.unparse(node.args)) for node in _declarations(tree, parts[-1])
    }
    assert actual == {_arguments(item) for item in expected_variants}


@pytest.mark.parametrize(
    "factory",
    [
        torch_ops.replace_sdpa_value_padding,
        torch_ops.replace_sdpa_broadcast_mask,
        torch_ops.replace_sdpa_last_dim_layout,
        torch_ops.replace_sdpa_odd_half_head,
        torch_ops.replace_sdpa_empty_additive_rows,
    ],
)
def test_sdpa_rejects_invalid_binding_before_dispatch(factory):
    original = Mock()
    wrapped = factory(original)
    value = object()
    for args, kwargs in [
        ((value, value), {}),
        ((value, value, value), {"query": value}),
        ((value, value, value, None, 0.0, False, 0.5), {}),
        ((value, value, value), {"unknown": True}),
    ]:
        with pytest.raises(TypeError):
            wrapped(*args, **kwargs)
    original.assert_not_called()


def test_rmsnorm_real_signature_keyword_call_and_rejection():
    calls = []

    def original(self, hidden_states: torch.Tensor) -> torch.Tensor:
        calls.append(hidden_states)
        return hidden_states

    wrapped = rms_norm.replace_rms_norm(original)
    assert inspect.signature(wrapped, follow_wrapped=False) == inspect.signature(
        original
    )
    value = torch.ones(2, 4, requires_grad=True)
    assert wrapped(None, hidden_states=value) is value
    assert calls == [value]
    for args, kwargs in [
        ((None, value, 1), {}),
        ((None, value), {"epsilon": 1e-6}),
        ((None, value), {"hidden_states": value}),
    ]:
        with pytest.raises(TypeError):
            wrapped(*args, **kwargs)
    assert len(calls) == 1


@pytest.mark.parametrize(
    "factory_name",
    ["_enable_pytorch_profile_validate_args", "_ignore_overlap_flags_validate_args"],
)
def test_validation_defaults_and_errors_precede_mutation(monkeypatch, factory_name):
    from types import SimpleNamespace

    from training_musa_adaptor.patches.megatron import training

    monkeypatch.setattr(training, "musa_available", lambda: True)
    defaults = {}

    def original(args, defaults=defaults):
        return args

    wrapped = getattr(training, factory_name)(original)
    assert inspect.signature(wrapped, follow_wrapped=False) == inspect.signature(
        original
    )
    assert wrapped.__defaults__[0] is defaults
    arguments = SimpleNamespace(overlap_grad_reduce=True)
    with pytest.raises(TypeError):
        wrapped(arguments, defaults, defaults=defaults)
    assert arguments.overlap_grad_reduce is True


# Every remaining variadic definition has an audited upstream/generic role.
AUDITED_VARIADIC = {
    (
        "llamafactory/distribution.py",
        "replace_grad_norm_report._call",
    ): "LF v1 CallbackHandler._call takes event-specific **kwargs, including logs, model and optimizer; unrelated callback arguments are forwarded unchanged.",
    (
        "llamafactory/cp.py",
        "replace_ulysses_forward.forward",
    ): "Exact LF 0.9.5 UlyssesAttention.forward accepts trailing *args; original receives all values unaltered.",
    (
        "llamafactory/cp.py",
        "replace_ulysses_forward.forward.run_with_layout",
    ): "Call-local HF flash attention wrapper receives LF native query_length, scaling, causal flags and upstream keyword arguments; only token layout is changed.",
    (
        "llamafactory/fp8.py",
        "replace_constructor_arguments._build_accelerator_args",
    ): "Transformers 5.6.0 and 5.16.1 Trainer._build_accelerator_args(self, **kwargs) forwards DDP/FSDP plugins and kwargs to the single trainer instance.",
    (
        "transformers/fa2_optional_sink.py",
        "replace_flash_forward.flash_attention_forward",
    ): "Transformers 5.6.0 FA2 explicitly forwards **kwargs including position_ids. Only the absent optional sink's cast differs on MUSA.",
    (
        "automodel/deepep.py",
        "replace_buffer.MusaDeepEPBuffer.__init__",
    ): "vendor deep_ep.Buffer constructors vary across builds; consume explicitly_destroy and forward all remaining arguments to super().__init__",
    (
        "automodel/deepep.py",
        "replace_init_token_dispatcher._config",
    ): "internal TokenDispatcherConfig proxy forces moe_permute_fusion=False on MUSA meshes while forwarding all release-specific constructor keywords",
    (
        "automodel/device_consumers.py",
        "replace_apply.apply_model_infrastructure",
    ): "matches the upstream keyword catch-all and forwards every extra keyword",
    (
        "automodel/kda_tilelang.py",
        "replace_chunk_kda.chunk_kda",
    ): "fla chunk_kda kernels add and drop keyword-only flags across releases; the dispatch wrapper names the audited flags and forwards the rest verbatim to the kda_basic fallback, where they also mark the call out-of-profile for the TileLang operator",
    (
        "automodel/moe_public.py",
        "_guard_native_factory.build",
    ): "upstream from_config and from_pretrained classmethods declare *model_args and **kwargs; bind against original signature before validation and forward unchanged",
    (
        "automodel/moe_public.py",
        "_guard_native_factory.build._observed_get_hf_config",
    ): "upstream get_hf_config declares **kwargs; observe resolved config via bind_function_globals and forward arguments unchanged",
    (
        "transformer_engine/gelu.py",
        "_bf16_gelu_extension.bind.call",
    ): "Vendor TE GELU/dGELU forward all arguments to their pybind kernels. Only the original unquantized positional contract selects ATen.",
    (
        "megatron/batch_invariant.py",
        "_PersistentKernel.__getitem__.run",
    ): "Core matmul_persistent submits 13 positional operands and keyword tile, launch and stride metadata to Triton's variadic grid launcher. The public function is covered by CONTRACTS.",
    (
        "megatron/ssm.py",
        "_mamba_combined_training_convolution.CombinedTraining.apply",
    ): "PyTorch 2.9 autograd.Function.apply(cls, *args, **kwargs) owns argument binding. The locked mamba_split_conv1d_scan_combined passes its twenty operands positionally. Other call forms use the upstream apply unchanged.",
    (
        "torch/graph_capture.py",
        "_capturing_backward.run_backward",
    ): "PyTorch 2.9.0 graph._engine_run_backward explicitly declares t_outputs, *args, **kwargs. The shared grad/backward entry forwards the complete engine call inside the capture-thread context.",
    (
        "mcore_bridge/qwen35_gdn_compile.py",
        "replace_gdn.forward",
    ): "Audited bridge GatedDeltaNet.forward explicitly declares trailing **kwargs; fixed positional and keyword-only defaults are preserved and compared to the actual original declaration",
    (
        "transformers/qwen35_gdn_compile.py",
        "replace_gdn.forward",
    ): "HF force_accelerate_hooks wrapper actually declares self, *args, **kwargs; raw forward is structurally rewritten with its original declaration and decorator closure preserved",
    (
        "transformers/qwen_vision_shape_cache.py",
        "replace_vision_forward.forward",
    ): "HF Qwen VisionModel config/output decorators declare self, *args, **kwargs; preserve their chain and invalid-call rejection while injecting only absent precomputed metadata",
    (
        "transformers/qwen_vision_shape_cache.py",
        "replace_attention_forward.forward",
    ): "HF Qwen VisionAttention forwards backend-specific **kwargs; consume only the private active-length context and preserve all public arguments",
    (
        "ms_swift/control_collectives.py",
        "_DistributedProxy.barrier",
    ): "namespace proxy binds the actual native barrier signature before routing only original argument-free safe_ddp_context calls; all other call forms are forwarded untouched",
    (
        "ms_swift/channel_loss.py",
        "replace_per_token_loss_func_sp.per_token_loss_func_sp",
    ): "ms-swift 4.5.3 per_token_loss_func_sp declares **kwargs and 4.6.0 adds return_labels beside it; fixed parameters are covered by CONTRACTS and every other keyword is forwarded once",
    (
        "ms_swift/channel_loss.py",
        "_CapturedForward.__init__.compute_sft_loss",
    ): "records the one template.compute_sft_loss call already made by the 4.5.3 body; the template method's own arguments are forwarded unchanged",
    (
        "ms_swift/channel_loss.py",
        "_finish_without_channel",
    ): "resumes the original compute_loss with the return_outputs and num_items_in_batch the failed call received; those two are forwarded, not rebound",
    (
        "ms_swift/channel_loss.py",
        "_finish_without_channel.compute_sft_loss",
    ): "replays the outputs the failed attempt already stored, so the resumed 4.5.3 body does not run the model again; the template method's own arguments are ignored for that one call",
    (
        "transformers/cache_offload.py",
        "replace_bart_cross_cache.forward",
    ): "native BartAttention.forward has model-specific backend **kwargs; preserve all arguments and original invocation",
    (
        "transformers/generation_outputs.py",
        "replace_compiled_call.get_compiled_call.call",
    ): "native compiled Module.__call__ accepts model-specific positional and keyword arguments; preserve forwarding and return structures",
    (
        "torch/bmm.py",
        "replace_bmm.bmm",
    ): "native bmm C overloads and torchada out_dtype wrapper require untouched variadic forwarding, including invalid duplicate/unknown calls",
    (
        "torch/bmm.py",
        "replace_baddbmm.baddbmm",
    ): "native baddbmm C overloads include legacy positional scalar forms; normalize only canonical tensor calls and forward legacy, duplicate and unknown calls untouched",
    (
        "transformers/query_offload.py",
        "replace_eomt_query_read.forward",
    ): "native EOMT forward accepts backend **kwargs; preserve its explicit arguments and forwarding",
    (
        "transformers/query_offload.py",
        "replace_videomt_query_read.forward",
    ): "native VideoMT forward accepts backend **kwargs; preserve its explicit arguments and forwarding",
    (
        "transformers/pooling_query.py",
        "replace_videoprism_pool_query.forward",
    ): "upstream VideoPrism pooling forward accepts attention backend **kwargs; preserve forwarding",
    (
        "deepspeed/zero_gather.py",
        "replace_gathered_parameter_depth.GatheredParameters.__exit__",
    ): "native GatheredParameters.__exit__(self, *exc) contract; forward all exception information unchanged",
    (
        "transformers/mamba2.py",
        "replace_mamba2_init.initialize",
    ): "Mamba2Mixer.__init__ is a kernel decorator with version-dependent variadic constructor arguments",
    (
        "transformers/fp8_loading.py",
        "replace_validate_environment.validate",
    ): "HF 5.15.1/5.16.1/5.17.0 validate_environment declares self, *args, **kwargs; wrapper preserves it and reads the existing device_map keyword",
    (
        "transformers/zero_init_shapes.py",
        "replace_oneformer_initializer.is_kind",
    ): "internal isinstance helper accepts audited candidate class names; public initializer stays (self, module)",
    (
        "megatron/ssm.py",
        "_mamba_chunk_scan.InitialStateLaunch.__getitem__.run",
    ): "The private Triton launch forwards the reviewed upstream kernel's keyword-only operands, constexpr flags, configuration and strides at a fixed grid. The public _chunk_scan_fwd signature is preserved by its original code object.",
    (
        "megatron/attention.py",
        "_native_dispatch.call_original",
    ): "internal dispatcher callback forwards normalized upstream arguments",
    (
        "megatron/ssm.py",
        "_gdp_state_pointers.StatePointerHeuristics.run",
    ): "Triton 3.2 Heuristics.run(self, *args, **kwargs) forwards launch metadata and arbitrary positional kernel operands",
    (
        "megatron/ssm.py",
        "_gdn_wide_state_tile.WideStateTile.run",
    ): "FLA Heuristics.run receives Triton launch operands and constexpr keywords for both dense state kernels",
    (
        "megatron/ssm.py",
        "_dense_dqkwg_tile.DenseGradientTile.run",
    ): "Preserve the installed Triton launch convention including all named operands and compiler options for the same native FLA backward kernel.",
    (
        "megatron/ssm.py",
        "_gdp_prefill_tile.PrefillTile.run",
    ): "Triton 3.2 Heuristics.run forwards the original FLA kernel operands and launch metadata to the selected autotuner",
    (
        "megatron/rope.py",
        "_dispatch_rope",
    ): "internal body shared by fixed-signature pre-0.19 and 0.19 dispatcher variants",
    (
        "megatron_bridge/energon.py",
        "wrap_chatml_init.__init__",
    ): "upstream has kwargs; auto_decode/image_decode_spec and documented vision_root are keyword-only",
    (
        "megatron_bridge/qwen3_vl_data.py",
        "_warn_once",
    ): "internal logging format arguments",
    (
        "megatron_bridge/qwen3_vl_data.py",
        "wrap_qwen2_5_collate_062.collate",
    ): "Bridge qwen2_5_collate_fn forwards processor and batching arguments after normalizing JSON null media fields",
    (
        "megatron_bridge/qwen3_vl_model.py",
        "qwen3_vl_forward_062",
    ): "signature-checked Bridge 0.6.2 model forwards extra kwargs to the language model",
    (
        "torch/sort.py",
        "_argsort_via_uint8.argsort",
    ): "native Torch sorting overloads retain positional and keyword argument parsing",
    (
        "torch/sort.py",
        "_sort_via_uint8.sort",
    ): "native Torch sorting overloads retain positional and keyword argument parsing",
    (
        "torch/distributed.py",
        "replace_group_creation.create",
    ): "different init_process_group/new_group signatures; bind before mapping",
    (
        "torch/distributed.py",
        "replace_mccl_sync_collective.collective",
    ): "14 distinct distributed_c10d collective signatures share async_op promotion; exact signature.bind precedes rewriting",
    (
        "torch/distributed.py",
        "replace_mccl_onerank_avg.collective_onerank_avg",
    ): "3 distinct distributed_c10d reduction signatures (all_reduce/all_reduce_coalesced/reduce) share 1-rank AVG->SUM rewrite; exact signature.bind precedes rewriting",
    (
        "megatron/control_collectives.py",
        "_DistributedProxy.all_reduce",
    ): "native distributed namespace proxy; bind before control side effects",
    (
        "megatron/control_collectives.py",
        "_DistributedProxy.barrier",
    ): "native distributed namespace proxy; bind before control side effects",
    (
        "megatron/control_collectives.py",
        "_checkpoint_save.save_checkpoint",
    ): "checkpoint signatures vary across audited core releases; bind before groups",
    (
        "megatron/distributed.py",
        "_SubgroupsDistributedProxy.new_subgroups_by_enumeration",
    ): "transparent c10d namespace proxy with release-specific options",
    (
        "megatron/distributed.py",
        "_prepare_reduce_scatter_sum.initialize",
    ): "forward Core parallel initialization arguments after binding the original signature before first use",
    ("megatron/rope.py", "_warn_once"): "internal logging format arguments",
    (
        "transformers/image_numeric.py",
        "replace_preprocess.preprocess",
    ): "native BaseImageProcessor.preprocess takes images, *args and ImagesKwargs **kwargs",
    (
        "megatron_bridge/modelopt_optional.py",
        "_scoped_import.distillation_loss",
    ): "Bridge GPT loss_func_kd and Qwen3-VL create_kd_loss_function forward their native signatures",
    (
        "megatron_bridge/modelopt_optional.py",
        "_LazyModule.__getattr__.optional",
    ): "optional ModelOpt probes forward release-specific arguments",
    (
        "megatron_bridge/modelopt_optional.py",
        "_LazyModule.__getattr__.required",
    ): "ModelOpt feature calls resolve lazily and preserve explicit missing-dependency errors",
    (
        "megatron_bridge/modelopt_optional.py",
        "_DistillationType.__call__",
    ): "ModelOpt DistillationModel constructor resolves lazily",
    (
        "torch/ue8m0.py",
        "_replace_to.to",
    ): "native Tensor.to dtype/device/other-Tensor overloads; only synchronous dtype-only UE8M0 adapts, all other calls retain native parsing",
    (
        "torch/ue8m0.py",
        "replace_join.join",
    ): "native cat/stack accept axis alias, duplicate-argument and named-dimension overloads; only validated UE8M0 byte joins normalize arguments, other calls preserve native parsing",
    (
        "torch/ue8m0.py",
        "_wrap_ue8m0_zeros.zeros",
    ): "native torch.zeros accepts variadic *size or size= tuple plus keyword options; only validated MUSA UE8M0 allocations swap dtype to uint8 and view back",
    (
        "torch/ops.py",
        "replace_bucketize_mixed_int.bucketize",
    ): "native torch.bucketize exposes Tensor(input, boundaries) and Number(self, boundaries) overloads; only validated MUSA mixed int32/int64 pairs promote int32 to int64, preserving native parsing for all other calls",
    (
        "torch/ops.py",
        "_EmptyMeanBuiltin.__call__",
    ): "picklable callable adapter preserving native torch.mean overload resolution",
    (
        "torch/ops.py",
        "_make_empty_musa_mean.mean",
    ): "native torch.mean/Tensor.mean expose scalar/dim/keepdim/dtype/out overloads; only validated empty MUSA floating/complex reductions route to torch.sum/0, preserving native overload parsing for all other calls",
    (
        "torch/double.py",
        "_DoubleBuiltin.__call__",
    ): "generic builtin adapter shared by overloaded torch operations",
    (
        "torch/double.py",
        "_make_reduction.call",
    ): "native torch function/method reduction overload resolution",
    (
        "torch/double.py",
        "_make_where.call",
    ): "native scalar/tensor/unary where overload resolution",
    (
        "torch/ops.py",
        "_make_double_multinomial.multinomial",
    ): "shared native function/method adapter with different out/input contracts",
    (
        "torch/ops.py",
        "replace_index_put_capture._CaptureSafeIndexPutPacket.__call__",
    ): "upstream OpOverloadPacket.__call__ is the audited generic packet pass-through (self, /, *args, **kwargs); the proxy redeclares it verbatim so the aten packet protocol survives while only deterministic-capture calls divert",
    (
        "transformer_engine/legacy_utils.py",
        "_install_safe_te_utils_module.musa_assert_dim_for_fp8_exec",
    ): "upstream FP8 utility takes arbitrary tensors",
    (
        "transformers/hub_kernels.py",
        "replace_fla_cpu_fallback.factory.decorate_cpu.cpu_forward",
    ): "generic dispatch decorator for two GDN functions and generated Func.forward",
    (
        "transformers/hub_kernels.py",
        "replace_fla_cpu_fallback.factory.decorate_cpu.cpu_function",
    ): "generic dispatch decorator for two GDN functions and generated Func.forward",
    (
        "transformers/qwen35.py",
        "replace_small_head_reference.factory.decorate_qwen.dispatch",
    ): "kernels 0.16.2 generates Func.forward(self, *args, **kwargs); retain its signature metadata and validate or delegate through the captured callable",
    (
        "transformers/qwen35.py",
        "replace_small_head_reference.factory.decorate_qwen.dispatch_function",
    ): "HF 5.16.1 Hub fallback decorator generates wrapped(*args, **kwargs); preserve the captured reference signature and original invalid-call behavior",
    (
        "transformers/local_flash_attention.py",
        "_run_mate",
    ): "internal helper forwarding verified flash provider options",
    (
        "transformers/mimo_flash_attention.py",
        "replace_wide_value_head.forward",
    ): "HF 5.16.1 flash_attention_forward declares kwargs; fixed parameters/defaults are covered by CONTRACTS",
    (
        "transformers/model_initialization.py",
        "replace_log_arange_scope.initialize",
    ): "five initializers and Jamba constructor share one scope; exact bind first",
    (
        "transformers/model_shapes.py",
        "replace_qwen4_eager_masked_rows.forward",
    ): "upstream declares kwargs",
    (
        "transformers/model_shapes.py",
        "replace_eomt_sdpa_mask_dtype.forward",
    ): "upstream declares kwargs",
    (
        "transformers/model_shapes.py",
        "replace_bark_flash_cache_layout.CacheView.update",
    ): "upstream forward kwargs and transparent polymorphic Cache.update view",
    (
        "transformers/model_shapes.py",
        "replace_bark_flash_cache_layout.forward",
    ): "upstream forward kwargs and transparent polymorphic Cache.update view",
    (
        "transformers/model_shapes.py",
        "replace_moshi_eager_missing_mask.forward",
    ): "upstream declares kwargs",
    (
        "transformers/model_shapes.py",
        "replace_keypoint_matching_max_layout.matching",
    ): "LightGlue function/SuperGlue method share one scope; exact bind first",
    (
        "transformers/zero_init.py",
        "replace_nested_zero_config.from_config",
    ): "upstream _from_config declares kwargs",
    (
        "transformers/zero_init.py",
        "replace_detector_child_initializer.is_kind",
    ): "internal isinstance helper accepts class-name alternatives",
    (
        "torch/triton.py",
        "replace_fla_fp32_dot_launch.run",
    ): "upstream run has variadic kernel args and required grid/warmup keywords",
    (
        "torch/sort.py",
        "_sort_via_uint8.sort_method",
    ): "native sorting overloads with a positional-only Tensor receiver",
    (
        "torch/sort.py",
        "_argsort_via_uint8.argsort_method",
    ): "native sorting overloads with a positional-only Tensor receiver",
}


def test_no_unreviewed_variadic_patch_interfaces():
    root = Path(__file__).parents[1] / "src/training_musa_adaptor/patches"
    found = set()

    class Visitor(ast.NodeVisitor):
        def __init__(self, path):
            self.path = path
            self.stack = []

        def visit_ClassDef(self, node):
            self.stack.append(node.name)
            self.generic_visit(node)
            self.stack.pop()

        def visit_FunctionDef(self, node):
            self.stack.append(node.name)
            if node.args.vararg or node.args.kwarg:
                found.add((str(self.path.relative_to(root)), ".".join(self.stack)))
            self.generic_visit(node)
            self.stack.pop()

        visit_AsyncFunctionDef = visit_FunctionDef

    for path in root.rglob("*.py"):
        Visitor(path).visit(ast.parse(path.read_text()))
    assert found == set(AUDITED_VARIADIC)


def test_jit_lookup_keeps_fn_keyword():
    from training_musa_adaptor.patches.torch import double as torch_double

    seen = []

    def original(fn):
        seen.append(fn)
        return "aten::test"

    wrapped = torch_double.replace_jit_builtin_lookup(original)
    function = lambda: None
    assert wrapped(fn=function) == "aten::test"
    assert seen == [function]
    assert inspect.signature(wrapped, follow_wrapped=False) == inspect.signature(
        original
    )
