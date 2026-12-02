"""Qwen3-VL model-side replacements for Megatron-Bridge 0.4.2.

Ported from the MUSA Bridge 0.4.1 line (``dev-v0.4.1``); each function names the
upstream symbol it replaces or wraps and the source commit it came from.
"""

from __future__ import annotations

import functools
import sys
from contextlib import nullcontext
from typing import TYPE_CHECKING

from ..._engine import AttrPatch
from ..._engine.compat import source_digest_matches

if TYPE_CHECKING:  # annotations only; runtime imports stay inside functions
    import torch
    from megatron.core import InferenceParams
    from megatron.core.packed_seq_params import PackedSeqParams

BLOCK = "megatron.bridge.models.qwen_vl.modelling_qwen3_vl.transformer_block"
ATTENTION = "megatron.bridge.models.qwen_vl.modelling_qwen3_vl.attention"
MODEL = "megatron.bridge.models.qwen_vl.modelling_qwen3_vl.model"

#: sha256 of the reviewed 0.4.2 bodies (see ``_upstream.source_digest``).
MODEL_FORWARD_SHA = "61038e3b46513c13cc4800edcd0eae77c331ea026ea865818e0542cfda6f79a3"
#: sha256 of the reviewed Megatron-Bridge 0.6.2 Qwen3VLModel.forward.
MODEL_FORWARD_062_SHA = (
    "99899aa9e18209780c9ce0c8433baf37fef996de2d263444fe803d2c8477bdb9"
)
CHECKPOINTED_FORWARD_SHA = (
    "16baadf59d3911c4fa03bceda92637ea0afa3dc48dff129468a4df1a0298f2f5"
)


# ---------------------------------------------------------------------------
# Qwen3VLVisionTransformerBlock._checkpointed_forward  (0460e4a9)
# ---------------------------------------------------------------------------
def vision_checkpointed_forward(
    self,
    hidden_states,
    attention_mask,
    context,
    context_mask,
    rotary_pos_emb,
    attention_bias,
    packed_seq_params,
    use_inner_fp8_context: bool,
):
    """Upstream body with the last uniform recompute chunk clipped to the layer count.

    Upstream builds ``custom(layer_idx, layer_idx + recompute_num_layers)`` for
    every chunk, so a layer count that is not a multiple of
    ``recompute_num_layers`` (27 vision layers with 2, 4, ...) indexes past the
    last layer. Only the chunk end changes; everything else is upstream.
    """
    up = module(BLOCK)
    tensor_parallel = up.tensor_parallel
    get_fp8_context = up.get_fp8_context

    def custom(start: int, end: int):
        def custom_forward(
            hidden_states, attention_mask, context, context_mask, rotary_pos_emb
        ):
            deepstack_feature_lists = []
            for index in range(start, end):
                layer = self._get_layer(index)
                inner_fp8_context = (
                    get_fp8_context(self.config, layer.layer_number - 1)
                    if use_inner_fp8_context
                    else nullcontext()
                )
                with inner_fp8_context:
                    hidden_states, context = layer(
                        hidden_states=hidden_states,
                        attention_mask=attention_mask,
                        context=context,
                        context_mask=context_mask,
                        rotary_pos_emb=rotary_pos_emb,
                        attention_bias=attention_bias,
                        inference_context=None,
                        packed_seq_params=packed_seq_params,
                    )

                    l_no = layer.layer_number - 1
                    if l_no in self.deepstack_visual_indexes:
                        deepstack_idx = self.deepstack_visual_indexes.index(l_no)
                        deepstack_feature = self.deepstack_merger_list[deepstack_idx](
                            hidden_states
                        )
                        deepstack_feature_lists.append(deepstack_feature)
            return hidden_states, deepstack_feature_lists, context

        return custom_forward

    def checkpoint_handler(forward_func):
        """Determines whether to use the `te_checkpoint` or `tensor_parallel.checkpoint`"""
        if self.config.fp8:
            return up.te_checkpoint(
                forward_func,
                self.config.distribute_saved_activations,
                tensor_parallel.random.get_cuda_rng_tracker,
                self.tp_group,
                hidden_states,
                attention_mask,
                context,
                context_mask,
                rotary_pos_emb,
            )
        else:
            return tensor_parallel.checkpoint(
                forward_func,
                self.config.distribute_saved_activations,
                hidden_states,
                attention_mask,
                context,
                context_mask,
                rotary_pos_emb,
            )

    deepstack_feature_lists = []
    if self.config.recompute_method == "uniform":
        layer_idx = 0

        while layer_idx < self.num_layers_per_pipeline_rank:
            hidden_states, layer_deepstack_feature_lists, context = checkpoint_handler(
                custom(
                    layer_idx,
                    min(
                        layer_idx + self.config.recompute_num_layers,
                        self.num_layers_per_pipeline_rank,
                    ),
                )
            )

            layer_idx += self.config.recompute_num_layers
            deepstack_feature_lists.extend(layer_deepstack_feature_lists)

    elif self.config.recompute_method == "block":
        recompute_skip_num_layers = 0
        for layer_idx in range(self.num_layers_per_pipeline_rank):
            if self.config.fp8 and not hidden_states.requires_grad:
                recompute_skip_num_layers += 1
            if (
                layer_idx >= recompute_skip_num_layers
                and layer_idx
                < self.config.recompute_num_layers + recompute_skip_num_layers
            ):
                (
                    hidden_states,
                    layer_deepstack_feature_lists,
                    context,
                ) = checkpoint_handler(custom(layer_idx, layer_idx + 1))
            else:
                hidden_states, layer_deepstack_feature_lists, context = custom(
                    layer_idx, layer_idx + 1
                )(
                    hidden_states,
                    attention_mask,
                    context,
                    context_mask,
                    rotary_pos_emb,
                )
            deepstack_feature_lists.extend(layer_deepstack_feature_lists)
    else:
        raise ValueError("Invalid activation recompute method.")

    return hidden_states, deepstack_feature_lists


# ---------------------------------------------------------------------------
# Qwen3VLTransformerBlock._deepstack_process  (16017891, 0460e4a9)
# ---------------------------------------------------------------------------
def wrap_deepstack_process(original):
    """Accept flat ``[S*B]`` integer indices besides upstream's ``[B, S]`` bool mask.

    Upstream transposes the whole ``[S, B, H]`` hidden state to ``[B, S, H]``,
    copies it contiguous, gathers the vision rows with a bool mask (a
    device-synchronising ``nonzero``), then scatters them back and transposes
    again -- per deepstack layer. With precomputed flat indices into the
    ``[S, B]`` layout one out-of-place ``index_add`` does the same sum. Bool
    masks keep the upstream path unchanged.
    """

    import torch

    @functools.wraps(original)
    def _deepstack_process(self, hidden_states, visual_pos_masks, visual_embeds):
        if visual_pos_masks.dtype == torch.bool:
            return original(self, hidden_states, visual_pos_masks, visual_embeds)
        # Out of place: the input may be saved for backward by the previous layer.
        shape = hidden_states.shape
        flat = hidden_states.reshape(-1, hidden_states.size(-1))
        return torch.index_add(
            flat, 0, visual_pos_masks, visual_embeds.to(flat.dtype)
        ).reshape(shape)

    _deepstack_process._training_musa_adaptor_index_add = True
    return _deepstack_process


def _deepstack_takes_indices(model) -> bool:
    """Whether model's language decoder runs this package's _deepstack_process.

    Only that wrapper accepts flat integer indices; upstream indexes the batch
    dimension with them. Forwards hand integer indices to deepstack only when
    it is installed, so disabling the deepstack id keeps upstream bool masks.
    """
    decoder = getattr(getattr(model, "language_model", None), "decoder", None)
    method = getattr(type(decoder), "_deepstack_process", None)
    return getattr(method, "_training_musa_adaptor_index_add", False) is True


# ---------------------------------------------------------------------------
# Qwen3VLSelfAttention.forward  (de97f060)
# ---------------------------------------------------------------------------
def wrap_attention_forward(original):
    """Honour an explicit padding mask on the BSHD/SBHD (non-THD) path.

    The language layer spec builds attention with ``AttnMaskType.causal``, and
    Transformer Engine ignores ``attention_mask`` for a causal-only mask type,
    so a left-padded batch (VERL) lets pad tokens take part in attention. When a
    mask is supplied without ``packed_seq_params``, run this call with
    ``padding_causal`` and TE's mask convention (True = masked, ``[B, 1, 1, S]``).
    A 2D mask is a keep-mask (nonzero = valid token); a 4D mask is passed as is.
    Bridge's own step passes no mask by default, which keeps upstream behaviour.
    """
    from megatron.core.transformer.enums import AttnMaskType

    @functools.wraps(original)
    def forward(
        self,
        hidden_states,
        attention_mask,
        key_value_states=None,
        inference_context=None,
        rotary_pos_emb=None,
        rotary_pos_cos=None,
        rotary_pos_sin=None,
        attention_bias=None,
        packed_seq_params=None,
        sequence_len_offset=None,
        *,
        inference_params=None,
        rotary_pos_cos_sin=None,
    ):
        kwargs = dict(
            key_value_states=key_value_states,
            inference_context=inference_context,
            rotary_pos_emb=rotary_pos_emb,
            rotary_pos_cos=rotary_pos_cos,
            rotary_pos_sin=rotary_pos_sin,
            attention_bias=attention_bias,
            packed_seq_params=packed_seq_params,
            sequence_len_offset=sequence_len_offset,
            inference_params=inference_params,
            rotary_pos_cos_sin=rotary_pos_cos_sin,
        )
        if (
            attention_mask is None
            or packed_seq_params is not None
            or inference_context is not None
            or inference_params is not None
            or self.attn_mask_type != AttnMaskType.causal
        ):
            return original(self, hidden_states, attention_mask, **kwargs)

        if attention_mask.dim() == 2:
            attention_mask = ~attention_mask.bool()[:, None, None, :]
        # _adjust_key_value_for_inference returns self.attn_mask_type when there
        # is no inference context; switch it for this call only.
        previous = self.attn_mask_type
        self.attn_mask_type = AttnMaskType.padding_causal
        try:
            return original(self, hidden_states, attention_mask, **kwargs)
        finally:
            self.attn_mask_type = previous

    return forward


# ---------------------------------------------------------------------------
# Vision-token index helpers  (f5cd96a9; utils.py on the 0.4.1 line)
# ---------------------------------------------------------------------------
def _validate_vision_token_positions(vision_token_positions: torch.Tensor) -> None:
    import torch

    if vision_token_positions.dim() != 2 or vision_token_positions.size(1) != 2:
        raise ValueError(
            "vision_token_positions must have shape [num_vision_tokens, 2], "
            f"got {tuple(vision_token_positions.shape)}"
        )
    if vision_token_positions.dtype != torch.long:
        raise TypeError(
            f"vision_token_positions must be torch.long, got {vision_token_positions.dtype}"
        )


def vision_positions_to_sbh_indices(
    vision_token_positions: torch.Tensor,
    batch_size: int,
) -> torch.Tensor:
    """Convert row-major ``(batch, sequence)`` positions to flat SBH indices.

    The position rows must keep the batch-major order produced by ``nonzero`` so
    they stay aligned with the rows returned by the vision encoder.
    """
    import torch

    _validate_vision_token_positions(vision_token_positions)
    batch_indices = vision_token_positions[:, 0]
    sequence_indices = vision_token_positions[:, 1]
    return torch.add(batch_indices, sequence_indices, alpha=batch_size).contiguous()


def vision_positions_to_bsh_indices(
    vision_token_positions: torch.Tensor,
    sequence_length: int,
) -> torch.Tensor:
    """Convert row-major ``(batch, sequence)`` positions to flat BSH indices."""
    import torch

    _validate_vision_token_positions(vision_token_positions)
    batch_indices = vision_token_positions[:, 0]
    sequence_indices = vision_token_positions[:, 1]
    return torch.add(
        sequence_indices, batch_indices, alpha=sequence_length
    ).contiguous()


def replace_vision_embeddings(
    combined_embeddings: torch.Tensor,
    vision_embeddings: torch.Tensor,
    sbh_indices: torch.Tensor,
) -> torch.Tensor:
    """Out-of-place vision embedding replacement for an ``[S, B, H]`` tensor."""
    import torch

    if combined_embeddings.dim() != 3:
        raise ValueError(
            f"combined_embeddings must be 3D [S, B, H], got {combined_embeddings.shape}"
        )
    if vision_embeddings.dim() != 2:
        raise ValueError(
            f"vision_embeddings must be 2D [N, H], got {vision_embeddings.shape}"
        )
    if combined_embeddings.size(-1) != vision_embeddings.size(-1):
        raise ValueError(
            "combined_embeddings and vision_embeddings hidden sizes differ: "
            f"{combined_embeddings.size(-1)} != {vision_embeddings.size(-1)}"
        )
    if sbh_indices.dim() != 1:
        raise ValueError(f"sbh_indices must be 1D, got {sbh_indices.shape}")
    if sbh_indices.numel() != vision_embeddings.size(0):
        raise ValueError(
            "vision position count must match vision embedding rows: "
            f"{sbh_indices.numel()} != {vision_embeddings.size(0)}"
        )

    hidden_size = combined_embeddings.size(-1)
    flat_embeddings = combined_embeddings.reshape(-1, hidden_size)
    return torch.index_copy(flat_embeddings, 0, sbh_indices, vision_embeddings).view_as(
        combined_embeddings
    )


def vision_positions_to_packed_indices(
    vision_token_positions: torch.Tensor,
    attention_mask: torch.Tensor,
    alignment: int,
) -> torch.Tensor:
    """Map BSH vision coordinates to CP=1 packed-THD flat indices.

    ``preprocess_packed_seqs`` compacts valid tokens batch by batch and pads each
    sequence to ``alignment``. Vision positions are expected to select valid
    tokens, as they originate from multimodal placeholders in ``input_ids``.
    """
    import torch

    if attention_mask.dim() != 2:
        raise ValueError(
            f"attention_mask must be 2D [B, S], got {attention_mask.shape}"
        )
    if alignment <= 0:
        raise ValueError(f"alignment must be positive, got {alignment}")

    _validate_vision_token_positions(vision_token_positions)
    batch_indices = vision_token_positions[:, 0]
    sequence_indices = vision_token_positions[:, 1]

    valid_mask = attention_mask.to(dtype=torch.long)
    sequence_lengths = valid_mask.sum(dim=-1)
    padded_lengths = ((sequence_lengths + alignment - 1) // alignment) * alignment
    batch_offsets = torch.cat(
        [
            torch.zeros(1, dtype=torch.long, device=attention_mask.device),
            padded_lengths.cumsum(dim=0)[:-1],
        ]
    )
    token_offsets = valid_mask.cumsum(dim=-1) - 1
    packed_indices = (
        batch_offsets[batch_indices] + token_offsets[batch_indices, sequence_indices]
    )
    return packed_indices.contiguous()


# ---------------------------------------------------------------------------
# Qwen3VLModel.forward  (16017891, f5cd96a9, 2e28b9c6, 5aa53d0e)
# ---------------------------------------------------------------------------
def qwen3_vl_forward(
    self,
    input_ids: torch.Tensor,
    position_ids: torch.Tensor = None,  # can set at dataset
    attention_mask: torch.Tensor = None,
    labels: torch.Tensor = None,
    loss_mask: torch.Tensor = None,
    inference_params: InferenceParams = None,
    packed_seq_params: PackedSeqParams = None,
    extra_block_kwargs: dict = None,
    pixel_values: torch.Tensor = None,
    pixel_values_videos: torch.Tensor = None,
    image_grid_thw: torch.Tensor = None,
    video_grid_thw: torch.Tensor = None,
    # can set at dataset
    image_input_mask: torch.Tensor = None,
    video_input_mask: torch.Tensor = None,
    cp_img_num: list[int] = None,
    images_padded: list[bool] = None,
    inference_context: object | None = None,
    runtime_gather_output: bool | None = None,
    mm_token_type_ids: torch.Tensor = None,
    *,
    vision_token_positions: torch.Tensor = None,
    **kwargs,
) -> torch.Tensor:
    """Forward function of the Qwen3VL model.
    # there is a workaround for supporting sequence packing with context parallelism
    # cp split with sequence packing will make model lose vision token information, so we need to keep
    # the original input_ids and pack them after vision embedding is calculated,
    # cooporate with verl's models/mcore/model_forward.py
    # pack the combined_embeddings to thd here, we check if packed_seq_params is None to determine if we need to pack the combined_embeddings to thd
    # this function needs the position_ids and attention_mask in BSHD format, no matter use packed_seq or not

    Args:
        image_data (torch.Tensor): input image of shape [total_thw_size, n_features].
        input_ids (torch.Tensor): input text ids [batch, text_seq_len].
        position_ids (torch.Tensor): input text position ids [batch, text_seq_len].
        attention_mask (torch.Tensor): attention mask for the language model [batch, 1, combined_seq_len,
            combined_seq_len].
        labels (torch.Tensor): Optional target text labels [batch, combined_seq_len].
        vision_token_positions (torch.Tensor): Optional CPU-precomputed ``(batch, sequence)`` coordinates
            of vision placeholder tokens, in batch-major order.
        inference_params (InferenceParams): Inference-time parameters including KV cache.
        mm_token_type_ids (torch.Tensor): Token type IDs from transformers >= 5.3.0 processors.
            Not used by Qwen3VL (which computes its own rope positions).

    Returns:
        output (torch.Tensor): Loss of shape [b, s] if labels are provided, otherwise logits of shape
            [b, s, vocab_size].
    """
    import torch

    del (
        inference_context,
        runtime_gather_output,
        mm_token_type_ids,
    )  # Unused, kept for API compatibility
    up = module(MODEL)
    assert inference_params is None, "not support inference"

    vision_grid_thw = None
    vision_data = None
    vision_mask = None
    deepstack_feature_lists = None

    # Keep only MRoPE ids built for exactly this batch ([3, B, S], e.g. by the
    # task encoder); anything else (the 2D text ids HF collate and the step
    # emit) is recomputed below with get_rope_index, as upstream always does.
    if position_ids is not None and (
        position_ids.dim() != 3
        or tuple(position_ids.shape[1:]) != tuple(input_ids.shape)
    ):
        position_ids = None

    torch.cuda.nvtx.range_push("Qwen3VLModel.forward.pre_process")

    cp_rank = self.pg_collection.cp.rank()
    cp_size = self.pg_collection.cp.size()
    # Slime supplies THD tokens already sliced for CP while retaining global
    # cu_seqlens in PackedSeqParams. Avoid applying Qwen's CP preprocessing a
    # second time in that case.
    inputs_already_cp_packed = False
    if packed_seq_params is not None:
        cu_seqlens = packed_seq_params.cu_seqlens_q_padded
        if cu_seqlens is None:
            cu_seqlens = packed_seq_params.cu_seqlens_q
        # A THD input is represented as [1, T] (the batch dimension is
        # deliberately one); a VLM input coming from VERL is temporarily
        # restored to [B, S] so that vision tokens can be merged.  The
        # token-count check alone is ambiguous when all samples happen to
        # have the same padded length, and can incorrectly skip the
        # BSHD -> THD repack below.  Require the THD batch invariant before
        # treating the input as already CP-packed.
        inputs_already_cp_packed = (
            input_ids.ndim >= 2
            and input_ids.shape[0] == 1
            and input_ids.numel() * cp_size == int(cu_seqlens[-1])
        )

    # input_ids to pass to the language model for MTP (Multi-Token Prediction).
    # MTP's _get_embeddings rolls input_ids to generate future-token embeddings,
    # so it must be a real tensor. For packed sequences we use the THD-format
    # input_ids_thd (updated below); for regular sequences we use input_ids as-is.
    lm_input_ids = input_ids

    if self.pre_process:
        # can up.reorganize_inputs at dataset
        vision_data, vision_grid_thw, vision_mask = up.reorganize_inputs(
            input_ids=input_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            image_input_mask=image_input_mask,
            video_input_mask=video_input_mask,
            image_token_id=self.image_token_id,
            video_token_id=self.video_token_id,
            square_merge_size=self.square_merge_size,
        )

        vision_embeds = None
        if vision_grid_thw is not None and vision_grid_thw.shape[0] > 0:
            if cp_size > 1 and self.config.vision_dp_when_cp:
                if cp_img_num is None:
                    assert images_padded is None
                    (
                        vision_data,
                        vision_grid_thw,
                        cp_img_num,
                        images_padded,
                    ) = up.qwen3vl_cp_split(
                        cp_size,
                        vision_data,
                        vision_grid_thw,
                    )
                (
                    vision_data,
                    vision_grid_thw,
                    seqlen_on_cp_ranks,
                ) = up.get_vision_cp_data(
                    vision_data,
                    vision_grid_thw,
                    self.square_merge_size,
                    cp_img_num,
                    images_padded,
                    cp_rank,
                    cp_size,
                )
                vision_grid_thw = up.collapse_thw(vision_grid_thw)
            if vision_data.shape[0] > 0:
                vision_embeds, deepstack_feature_lists = self.vision_model(
                    hidden_states=vision_data,
                    grid_thw=vision_grid_thw,
                )
            else:
                vision_embeds = torch.zeros(
                    (0, self.language_model.config.hidden_size),
                    device=vision_data.device,
                    dtype=torch.bfloat16,
                )
                deepstack_feature_lists = []
                for _ in self.vision_model.config.deepstack_visual_indexes:
                    deepstack_feature_lists.append(
                        torch.zeros(
                            (0, self.language_model.config.hidden_size),
                            device=vision_data.device,
                            dtype=torch.bfloat16,
                        )
                    )
            if cp_size > 1 and self.config.vision_dp_when_cp:
                vision_embeds = up.AllGatherVisionEmbeddings.apply(
                    vision_embeds,
                    seqlen_on_cp_ranks,
                    cp_group=self.pg_collection.cp,
                )
                for i in range(len(deepstack_feature_lists)):
                    deepstack_feature_lists[i] = up.AllGatherVisionEmbeddings.apply(
                        deepstack_feature_lists[i],
                        seqlen_on_cp_ranks,
                        cp_group=self.pg_collection.cp,
                    )

        combined_embeddings = self.language_model.embedding(
            input_ids=input_ids,
            position_ids=None,  # NOTE: disable
        )  # [text_seq_len, b, h_language]

        if vision_embeds is not None:
            if vision_token_positions is None:
                if vision_mask is None:
                    raise ValueError(
                        "vision mask is required when vision embeddings are present"
                    )
                vision_token_positions = torch.stack(
                    vision_mask.nonzero(as_tuple=True), dim=-1
                )
            vision_token_positions = vision_token_positions.to(
                device=combined_embeddings.device, dtype=torch.long, non_blocking=True
            ).contiguous()
            vision_sbh_indices = vision_positions_to_sbh_indices(
                vision_token_positions,
                batch_size=combined_embeddings.size(1),
            )
            combined_embeddings = replace_vision_embeddings(
                combined_embeddings,
                vision_embeds,
                vision_sbh_indices,
            )
        else:
            # Preserve the previous viewless embedding behavior when there is
            # no out-of-place index_copy to materialize a fresh tensor.
            combined_embeddings = combined_embeddings.clone()

        if (
            combined_embeddings is not None
            and cp_size > 1
            and packed_seq_params is None
        ):
            combined_embeddings = up.split_data_cp_rank(
                combined_embeddings, cp_size, 0, cp_rank
            )
        if packed_seq_params is not None and not inputs_already_cp_packed:
            if attention_mask is None:
                attention_mask = torch.ones_like(
                    input_ids, dtype=torch.int32, device=input_ids.device
                )
            input_ids_thd, _ = up.preprocess_packed_seqs(
                input_ids,
                attention_mask,
                pre_process=True,
                pg_collection=self.pg_collection,
            )
            lm_input_ids = input_ids_thd
            _, _, vision_mask_thd = up.reorganize_inputs(
                input_ids=input_ids_thd,
                pixel_values=pixel_values,
                pixel_values_videos=pixel_values_videos,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                image_input_mask=image_input_mask,
                video_input_mask=video_input_mask,
                image_token_id=self.image_token_id,
                video_token_id=self.video_token_id,
                square_merge_size=self.square_merge_size,
            )

            packed_vision_indices = None
            if deepstack_feature_lists:
                if cp_size == 1:
                    # Packing preserves the batch-major order of vision rows,
                    # so the deepstack tensors need no scatter/gather roundtrip.
                    if not self.config.sequence_parallel:
                        packed_vision_indices = vision_positions_to_packed_indices(
                            vision_token_positions,
                            attention_mask,
                            alignment=self.pg_collection.tp.size(),
                        )
                else:
                    # CP packing reorders/selects tokens. Keep the established
                    # transformation with explicit outer scatter/gather indices;
                    # up.preprocess_packed_seqs remains the compatibility fallback.
                    vision_thd_indices = (
                        vision_mask_thd.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
                    )
                    packed_vision_indices = vision_thd_indices
                    vision_bsh_indices = vision_positions_to_bsh_indices(
                        vision_token_positions,
                        sequence_length=combined_embeddings.size(0),
                    )
                    tmp_base = combined_embeddings.new_zeros(
                        (
                            combined_embeddings.size(1),
                            combined_embeddings.size(0),
                            combined_embeddings.size(2),
                        )
                    )
                    new_deepstack_feature_lists = []
                    for deepstack_visual_embed in deepstack_feature_lists:
                        tmp_embeddings = torch.index_copy(
                            tmp_base.view(-1, tmp_base.size(-1)),
                            0,
                            vision_bsh_indices,
                            deepstack_visual_embed,
                        ).view_as(tmp_base)
                        tmp_embeddings_thd = up.preprocess_packed_seqs(
                            tmp_embeddings,
                            attention_mask,
                            pre_process=True,
                            pg_collection=self.pg_collection,
                        )[0]
                        new_deepstack_feature_lists.append(
                            tmp_embeddings_thd.view(-1, tmp_embeddings_thd.size(-1))
                            .index_select(0, vision_thd_indices)
                            .contiguous()
                        )
                    deepstack_feature_lists = new_deepstack_feature_lists

            if packed_vision_indices is not None and not self.config.sequence_parallel:
                vision_mask = packed_vision_indices
            else:
                vision_mask = vision_mask_thd
            combined_embeddings_thd = (
                up.preprocess_packed_seqs(
                    combined_embeddings.transpose(0, 1).contiguous(),
                    attention_mask,
                    pre_process=True,
                    pg_collection=self.pg_collection,
                )[0]
                .transpose(0, 1)
                .contiguous()
            )
            combined_embeddings = combined_embeddings_thd

        if (
            packed_seq_params is None
            and cp_size == 1
            and not self.config.sequence_parallel
            and deepstack_feature_lists
        ):
            vision_mask = vision_sbh_indices

        if self.config.sequence_parallel:
            combined_embeddings = (
                up.tensor_parallel.scatter_to_sequence_parallel_region(
                    combined_embeddings
                )
            )
            combined_embeddings = combined_embeddings.contiguous()

    else:
        combined_embeddings = None
        # On non-pre_process PP stages (e.g. the last stage where MTP runs),
        # convert lm_input_ids to THD format so it matches position_ids.
        if packed_seq_params is not None:
            if attention_mask is None:
                attention_mask = torch.ones_like(
                    input_ids, dtype=torch.int32, device=input_ids.device
                )
            lm_input_ids, _ = up.preprocess_packed_seqs(
                input_ids,
                attention_mask,
                pre_process=True,
                pg_collection=self.pg_collection,
            )

    visual_pos_masks = vision_mask
    deepstack_visual_embeds = deepstack_feature_lists
    if self.config.sequence_parallel or cp_size > 1:
        if packed_seq_params is None:  # BSHD
            visual_pos_masks, deepstack_visual_embeds = up.split_deepstack_embs(
                visual_pos_masks,
                deepstack_visual_embeds,
                tp_size=self.pg_collection.tp.size(),
                tp_rank=self.pg_collection.tp.rank(),
                cp_size=cp_size,
                cp_rank=self.pg_collection.cp.rank(),
                sequence_parallel=self.config.sequence_parallel,
            )
        elif self.config.sequence_parallel:  # THD and SP
            visual_pos_masks, deepstack_visual_embeds = up.split_deepstack_embs(
                visual_pos_masks,
                deepstack_visual_embeds,
                tp_size=self.pg_collection.tp.size(),
                tp_rank=self.pg_collection.tp.rank(),
                cp_size=1,
                cp_rank=0,
                sequence_parallel=self.config.sequence_parallel,
            )

    if (
        visual_pos_masks is not None
        and deepstack_visual_embeds
        and visual_pos_masks.dtype == torch.bool
    ):
        if visual_pos_masks.dim() != 2:
            raise ValueError(
                f"visual_pos_masks must be 2D, got shape {tuple(visual_pos_masks.shape)}"
            )
        # Transformer hidden states are [S, B, H], while the mask is [B, S].
        # Precompute [S*B] indices once to avoid repeated bool-mask nonzero/index in deepstack injection.
        batch_indices, seq_indices = visual_pos_masks.nonzero(as_tuple=True)
        visual_pos_masks = (
            seq_indices * visual_pos_masks.size(0) + batch_indices
        ).contiguous()

    if position_ids is None:
        # BSHD
        # Megatron uses 4D bool masks ([B|1,1,S,S], True=masked); HF uses 2D keep masks ([B,S], 1=keep)
        # For simplicity, we set hf_attention_mask to None.
        hf_attention_mask = None
        position_ids, _ = up.get_rope_index(
            self.config.spatial_merge_size,
            self.image_token_id,
            self.video_token_id,
            self.vision_start_token_id,
            input_ids,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            attention_mask=hf_attention_mask,
        )  #  [3*b*s]

    if packed_seq_params is not None:
        if not inputs_already_cp_packed:
            if position_ids.ndim == 2:
                position_ids = position_ids.unsqueeze(0).expand(
                    3, position_ids.shape[0], -1
                )
            # convert position_ids to THD format
            position_ids = (
                up.preprocess_packed_seqs(
                    position_ids.permute(1, 2, 0),
                    attention_mask,
                    pre_process=True,
                    pg_collection=self.pg_collection,
                )[0]
                .permute(2, 0, 1)
                .contiguous()
            )
            attention_mask = None
        # Packed inputs are already CP-local, whether Qwen packed them here
        # or Slime supplied them that way. Do not CP-slice RoPE a second time.
        self.language_model.rotary_pos_emb.is_thd_format = True
    else:
        self.language_model.rotary_pos_emb.is_thd_format = False

    torch.cuda.nvtx.range_pop()
    torch.cuda.nvtx.range_push("Qwen3VLModel.forward.language_model")

    output = self.language_model(
        input_ids=lm_input_ids,
        position_ids=position_ids,  # None in encoder
        attention_mask=attention_mask,  # None in encoder
        decoder_input=combined_embeddings,  # only not None in the first decoder PP stage
        labels=labels,  # only not None in the last decoder PP stage
        loss_mask=loss_mask,  # Added for THD training compatibility
        inference_params=inference_params,  # currently always None
        packed_seq_params=packed_seq_params,  # currently always None
        visual_pos_masks=visual_pos_masks,
        deepstack_visual_embeds=deepstack_visual_embeds,
        **(extra_block_kwargs or {}),
        **kwargs,
    )
    torch.cuda.nvtx.range_pop()

    return output


#: forward_step passes vision_token_positions only to this forward.
qwen3_vl_forward._training_musa_adaptor_vision_token_positions = True


# ---------------------------------------------------------------------------
# Qwen3VLModel.forward on Megatron-Bridge 0.6.2
# ---------------------------------------------------------------------------
# The upstream 0.6.2 body (it keeps explicit [3, B, S] MRoPE ids and detects
# pre-sharded CP THD inputs natively) with only the MUSA host-sync changes of
# the 0.4.2 port: vision rows placed by index, deepstack rows of the packed
# BSHD path gathered by index, and flat deepstack indices instead of bool masks
# (only while the deepstack wrapper is installed). Upstream module globals are
# read from the Bridge module at call time.
def qwen3_vl_forward_062(
    self,
    input_ids: torch.Tensor | None,
    position_ids: torch.Tensor = None,  # can set at dataset
    attention_mask: torch.Tensor = None,
    labels: torch.Tensor = None,
    loss_mask: torch.Tensor = None,
    inference_params: InferenceParams = None,
    packed_seq_params: PackedSeqParams = None,
    extra_block_kwargs: dict = None,
    pixel_values: torch.Tensor = None,
    pixel_values_videos: torch.Tensor = None,
    image_grid_thw: torch.Tensor = None,
    video_grid_thw: torch.Tensor = None,
    # can set at dataset
    image_input_mask: torch.Tensor = None,
    video_input_mask: torch.Tensor = None,
    cp_img_num: list[int] = None,
    images_padded: list[bool] = None,
    inference_context: object | None = None,
    runtime_gather_output: bool | None = None,
    mm_token_type_ids: torch.Tensor = None,
    *,
    vision_token_positions: torch.Tensor = None,
    **kwargs,
) -> torch.Tensor:
    """Forward function of the Qwen3VL model.
    # there is a workaround for supporting sequence packing with context parallelism
    # Packed batches already arrive in MCore THD layout from the collator. The
    # model only applies rank-local CP indices after merging vision embeddings.

    Args:
        image_data (torch.Tensor): input image of shape [total_thw_size, n_features].
        input_ids (torch.Tensor): input text ids [batch, text_seq_len].
        position_ids (torch.Tensor): Optional explicit Qwen MRoPE position ids [3, batch, text_seq_len].
            Ordinary 2D text position ids are ignored and MRoPE is computed from ``input_ids`` and visual grids.
            Inputs that are already sharded across context-parallel ranks must provide rank-local MRoPE IDs.
        attention_mask (torch.Tensor): attention mask for the language model [batch, 1, combined_seq_len,
            combined_seq_len].
        labels (torch.Tensor): Optional target text labels [batch, combined_seq_len].
        inference_params (InferenceParams): Inference-time parameters including KV cache.
        mm_token_type_ids (torch.Tensor): Token type IDs from transformers >= 5.3.0 processors.
            Not used by Qwen3VL.
        vision_token_positions (torch.Tensor): Optional CPU-precomputed ``(batch, sequence)``
            coordinates of the vision placeholder tokens of ``input_ids``, batch-major.

    Returns:
        torch.Tensor | tuple[torch.Tensor, torch.Tensor] | dict[str, torch.Tensor]: Language-model loss of shape
            [b, s] when labels are provided, otherwise logits of shape [b, s, vocab_size]. CP paths that slice
            the supervision mask return ``(output, loss_mask)``. Non-last distributed-training stages return
            ``{"language_module": output}``.
    """
    import torch

    del inference_context, mm_token_type_ids  # Unused, kept for API compatibility
    up = module(MODEL)
    assert inference_params is None, "not support inference"
    # Integer deepstack indices need this package's _deepstack_process wrapper; with it
    # disabled every mask stays a bool mask, exactly as upstream.
    deepstack_indices = _deepstack_takes_indices(self)
    vision_sbh_indices = None

    vision_grid_thw = None
    vision_data = None
    vision_mask = None
    vision_embeds = None
    deepstack_feature_lists = None

    if not up._is_mrope_position_ids(position_ids):
        position_ids = None

    torch.cuda.nvtx.range_push("Qwen3VLModel.forward.pre_process")

    cp_rank = self.pg_collection.cp.rank()
    cp_size = self.pg_collection.cp.size()
    legacy_packed_bshd = (
        packed_seq_params is not None
        and input_ids is not None
        and input_ids.dim() == 2
        and input_ids.size(0) > 1
    )
    packed_input_pre_sharded = up._is_packed_input_pre_sharded(
        input_ids,
        packed_seq_params,
        cp_size=cp_size,
    )
    if packed_input_pre_sharded and position_ids is None:
        raise ValueError(
            "Pre-sharded packed CP inputs require explicit rank-local 3D MRoPE position_ids."
        )
    packed_cp_index = (
        up.get_packed_seq_cp_partition_indices(
            packed_seq_params,
            total_tokens=input_ids.size(1),
            cp_size=cp_size,
            cp_rank=cp_rank,
            device=input_ids.device,
            cp_group=self.pg_collection.cp,
        )
        if packed_seq_params is not None
        and cp_size > 1
        and input_ids is not None
        and not legacy_packed_bshd
        and not packed_input_pre_sharded
        else None
    )

    # input_ids to pass to the language model for MTP (Multi-Token Prediction).
    # MTP's _get_embeddings rolls input_ids to generate future-token embeddings,
    # so it must be a real tensor. Packed input IDs already use THD layout and
    # are indexed below only when CP is enabled.
    lm_input_ids = input_ids
    full_sequence_length = input_ids.size(1) if input_ids is not None else None
    if self.language_model is not None:
        self.language_model.rotary_pos_emb.is_thd_format = False

    if self.pre_process:
        # can reorganize_inputs at dataset
        vision_data, vision_grid_thw, vision_mask = up.reorganize_inputs(
            input_ids=input_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            image_input_mask=image_input_mask,
            video_input_mask=video_input_mask,
            image_token_id=self.image_token_id,
            video_token_id=self.video_token_id,
            square_merge_size=self.square_merge_size,
        )

        vision_embeds = None

        if vision_grid_thw is not None and vision_grid_thw.shape[0] > 0:
            if cp_size > 1 and self.config.vision_dp_when_cp:
                if cp_img_num is None:
                    assert images_padded is None
                    (
                        vision_data,
                        vision_grid_thw,
                        cp_img_num,
                        images_padded,
                    ) = up.qwen3vl_cp_split(
                        cp_size,
                        vision_data,
                        vision_grid_thw,
                    )
                (
                    vision_data,
                    vision_grid_thw,
                    seqlen_on_cp_ranks,
                ) = up.get_vision_cp_data(
                    vision_data,
                    vision_grid_thw,
                    self.square_merge_size,
                    cp_img_num,
                    images_padded,
                    cp_rank,
                    cp_size,
                )
                vision_grid_thw = up.collapse_thw(vision_grid_thw)
            if vision_data.shape[0] > 0:
                if self.use_dist_train:
                    if self.vision_model is not None:
                        vision_data, vision_grid_thw = up.get_dist_train_vision_dp_data(
                            vision_data,
                            vision_grid_thw,
                            num_chunks=self.vision_to_llm_dp_ratio,
                            dp_rank=self.pg_collection.dp.rank(),
                        )
                        vision_embeds, deepstack_feature_lists = self.vision_model(
                            hidden_states=vision_data,
                            grid_thw=vision_grid_thw,
                        )
                        output_vision_module = up.pack_dist_train_vision_module_output(
                            vision_embeds,
                            deepstack_feature_lists,
                        )
                        torch.cuda.nvtx.range_pop()
                        return output_vision_module
                    else:
                        vision_embeds = self.vision_embeds
                        deepstack_feature_lists = self.deepstack_feature_lists
                else:
                    vision_embeds, deepstack_feature_lists = self.vision_model(
                        hidden_states=vision_data,
                        grid_thw=vision_grid_thw,
                    )
            else:
                vision_embeds = torch.zeros(
                    (0, self.config.hidden_size),
                    device=vision_data.device,
                    dtype=self.config.params_dtype,
                )
                deepstack_feature_lists = []
                for _ in self.vision_transformer_config.deepstack_visual_indexes:
                    deepstack_feature_lists.append(
                        torch.zeros(
                            (0, self.language_model.config.hidden_size),
                            device=vision_data.device,
                            dtype=self.config.params_dtype,
                        )
                    )
            if cp_size > 1 and self.config.vision_dp_when_cp:
                up.ensure_requires_grad_for_cp_collective(
                    (vision_embeds, *deepstack_feature_lists)
                )
                vision_embeds = up.AllGatherVisionEmbeddings.apply(
                    vision_embeds,
                    seqlen_on_cp_ranks,
                    self.pg_collection.cp,
                )
                for i in range(len(deepstack_feature_lists)):
                    deepstack_feature_lists[i] = up.AllGatherVisionEmbeddings.apply(
                        deepstack_feature_lists[i],
                        seqlen_on_cp_ranks,
                        self.pg_collection.cp,
                    )

        combined_embeddings = self.language_model.embedding(
            input_ids=input_ids,
            position_ids=None,  # NOTE: disable
        )  # [text_seq_len, b, h_language]

        if vision_embeds is not None:
            if packed_input_pre_sharded:
                if vision_mask is None:
                    raise ValueError(
                        "Pre-sharded packed CP vision inputs require a rank-local vision mask."
                    )
                vision_embed_indices = up._get_cp_local_vision_embed_indices(
                    vision_mask,
                    packed_seq_params,
                    vision_embed_count=vision_embeds.size(0),
                    cp_group=self.pg_collection.cp,
                    embed_device=vision_embeds.device,
                )
                vision_embeds = vision_embeds.index_select(0, vision_embed_indices)
                if deepstack_feature_lists is not None:
                    deepstack_feature_lists = [
                        deepstack_embeds.index_select(0, vision_embed_indices)
                        for deepstack_embeds in deepstack_feature_lists
                    ]
            # MUSA: place the vision rows by index (one out-of-place index_copy) instead of
            # transposing twice and bool-mask assigning (a device-synchronising nonzero).
            # Dataset coordinates describe the full input_ids, so pre-sharded inputs use
            # their rank-local mask instead.
            if vision_token_positions is None or packed_input_pre_sharded:
                if vision_mask is None:
                    raise ValueError(
                        "vision mask is required when vision embeddings are present"
                    )
                vision_token_positions = torch.stack(
                    vision_mask.nonzero(as_tuple=True), dim=-1
                )
            vision_token_positions = vision_token_positions.to(
                device=combined_embeddings.device, dtype=torch.long, non_blocking=True
            ).contiguous()
            vision_sbh_indices = vision_positions_to_sbh_indices(
                vision_token_positions, batch_size=combined_embeddings.size(1)
            )
            combined_embeddings = replace_vision_embeddings(
                combined_embeddings, vision_embeds, vision_sbh_indices
            )
        else:
            combined_embeddings = combined_embeddings.clone()

        if packed_seq_params is not None:
            if legacy_packed_bshd:
                if attention_mask is None:
                    attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
                lm_input_ids = up.preprocess_packed_seqs(
                    input_ids,
                    attention_mask,
                    pre_process=True,
                    pg_collection=self.pg_collection,
                )[0]
                _, _, vision_mask_thd = up.reorganize_inputs(
                    input_ids=lm_input_ids,
                    pixel_values=pixel_values,
                    pixel_values_videos=pixel_values_videos,
                    image_grid_thw=image_grid_thw,
                    video_grid_thw=video_grid_thw,
                    image_input_mask=image_input_mask,
                    video_input_mask=video_input_mask,
                    image_token_id=self.image_token_id,
                    video_token_id=self.video_token_id,
                    square_merge_size=self.square_merge_size,
                )

                packed_vision_indices = None
                if deepstack_feature_lists and vision_embeds is not None:
                    if cp_size == 1:
                        # Packing only drops padding, so the vision rows keep their
                        # order; only their flat positions change.
                        if deepstack_indices:
                            packed_vision_indices = vision_positions_to_packed_indices(
                                vision_token_positions,
                                attention_mask,
                                alignment=self.pg_collection.tp.size(),
                            )
                    else:
                        vision_thd_indices = (
                            vision_mask_thd.reshape(-1)
                            .nonzero(as_tuple=False)
                            .squeeze(-1)
                        )
                        packed_vision_indices = vision_thd_indices
                        vision_bsh_indices = vision_positions_to_bsh_indices(
                            vision_token_positions,
                            sequence_length=combined_embeddings.size(0),
                        )
                        tmp_base = combined_embeddings.new_zeros(
                            (
                                combined_embeddings.size(1),
                                combined_embeddings.size(0),
                                combined_embeddings.size(2),
                            )
                        )
                        new_deepstack_feature_lists = []
                        for deepstack_visual_embed in deepstack_feature_lists:
                            tmp_embeddings = torch.index_copy(
                                tmp_base.view(-1, tmp_base.size(-1)),
                                0,
                                vision_bsh_indices,
                                deepstack_visual_embed,
                            ).view_as(tmp_base)
                            tmp_embeddings_thd = up.preprocess_packed_seqs(
                                tmp_embeddings,
                                attention_mask,
                                pre_process=True,
                                pg_collection=self.pg_collection,
                            )[0]
                            new_deepstack_feature_lists.append(
                                tmp_embeddings_thd.view(-1, tmp_embeddings_thd.size(-1))
                                .index_select(0, vision_thd_indices)
                                .contiguous()
                            )
                        deepstack_feature_lists = new_deepstack_feature_lists

                if (
                    packed_vision_indices is not None
                    and deepstack_indices
                    and not self.config.sequence_parallel
                ):
                    vision_mask = packed_vision_indices
                else:
                    vision_mask = vision_mask_thd
                combined_embeddings = (
                    up.preprocess_packed_seqs(
                        combined_embeddings.transpose(0, 1).contiguous(),
                        attention_mask,
                        pre_process=True,
                        pg_collection=self.pg_collection,
                    )[0]
                    .transpose(0, 1)
                    .contiguous()
                )
            elif (
                cp_size > 1 and packed_cp_index is None and not packed_input_pre_sharded
            ):
                raise ValueError(
                    "Qwen3VLModel requires input_ids for packed CP slicing"
                )
            elif packed_cp_index is not None:
                lm_input_ids = up._select_sequence(
                    input_ids, packed_cp_index, seq_dim=1
                )
                vision_mask_local = up._select_sequence(
                    vision_mask, packed_cp_index, seq_dim=1
                )
                if deepstack_feature_lists is not None:
                    tmp_embeddings = torch.zeros_like(
                        combined_embeddings.transpose(0, 1)
                    )
                    new_deepstack_feature_lists = []
                    for deepstack_visual_embed in deepstack_feature_lists:
                        tmp_embeddings[vision_mask] = deepstack_visual_embed
                        tmp_embeddings_local = up._select_sequence(
                            tmp_embeddings, packed_cp_index, seq_dim=1
                        )
                        new_deepstack_feature_lists.append(
                            tmp_embeddings_local[vision_mask_local].contiguous()
                        )
                    deepstack_feature_lists = new_deepstack_feature_lists

                vision_mask = vision_mask_local
                combined_embeddings = up._select_sequence(
                    combined_embeddings, packed_cp_index, seq_dim=0
                )
        elif combined_embeddings is not None and cp_size > 1:
            combined_embeddings = up.split_data_cp_rank(
                combined_embeddings, cp_size, 0, cp_rank
            )

        if (
            packed_seq_params is None
            and cp_size == 1
            and not self.config.sequence_parallel
            and deepstack_feature_lists
            and deepstack_indices
            and vision_sbh_indices is not None
        ):
            vision_mask = vision_sbh_indices

        if self.config.sequence_parallel:
            combined_embeddings = (
                up.tensor_parallel.scatter_to_sequence_parallel_region(
                    combined_embeddings, group=self.pg_collection.tp
                )
            )
            combined_embeddings = combined_embeddings.contiguous()

    else:
        combined_embeddings = None
        if legacy_packed_bshd:
            if attention_mask is None:
                attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
            lm_input_ids = up.preprocess_packed_seqs(
                input_ids,
                attention_mask,
                pre_process=True,
                pg_collection=self.pg_collection,
            )[0]
        elif packed_cp_index is not None:
            lm_input_ids = up._select_sequence(input_ids, packed_cp_index, seq_dim=1)

    visual_pos_masks = vision_mask
    deepstack_visual_embeds = deepstack_feature_lists
    if self.config.sequence_parallel or cp_size > 1:
        if packed_seq_params is None:  # BSHD
            visual_pos_masks, deepstack_visual_embeds = up.split_deepstack_embs(
                visual_pos_masks,
                deepstack_visual_embeds,
                tp_size=self.pg_collection.tp.size(),
                tp_rank=self.pg_collection.tp.rank(),
                cp_size=cp_size,
                cp_rank=self.pg_collection.cp.rank(),
                sequence_parallel=self.config.sequence_parallel,
            )
        elif self.config.sequence_parallel:  # THD and SP
            visual_pos_masks, deepstack_visual_embeds = up.split_deepstack_embs(
                visual_pos_masks,
                deepstack_visual_embeds,
                tp_size=self.pg_collection.tp.size(),
                tp_rank=self.pg_collection.tp.rank(),
                cp_size=1,
                cp_rank=0,
                sequence_parallel=self.config.sequence_parallel,
            )

    if (
        deepstack_indices
        and visual_pos_masks is not None
        and deepstack_visual_embeds
        and visual_pos_masks.dtype == torch.bool
    ):
        if visual_pos_masks.dim() != 2:
            raise ValueError(
                f"visual_pos_masks must be 2D, got shape {tuple(visual_pos_masks.shape)}"
            )
        batch_indices, seq_indices = visual_pos_masks.nonzero(as_tuple=True)
        visual_pos_masks = (
            seq_indices * visual_pos_masks.size(0) + batch_indices
        ).contiguous()

    if position_ids is None:
        if input_ids is None:
            raise ValueError(
                "Qwen3VLModel requires input_ids when explicit 3D MRoPE position_ids are not provided"
            )
        # BSHD
        # Megatron uses 4D bool masks ([B|1,1,S,S], True=masked); HF uses 2D keep masks ([B,S], 1=keep)
        # For simplicity, we set hf_attention_mask to None.
        hf_attention_mask = None
        position_ids, _ = up.get_rope_index(
            self.config.spatial_merge_size,
            self.image_token_id,
            self.video_token_id,
            self.vision_start_token_id,
            input_ids,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            attention_mask=hf_attention_mask,
            packed_seq_params=None if legacy_packed_bshd else packed_seq_params,
        )  #  [3*b*s]
    if packed_seq_params is not None:
        if legacy_packed_bshd:
            position_ids = (
                up.preprocess_packed_seqs(
                    position_ids.permute(1, 2, 0),
                    attention_mask,
                    pre_process=True,
                    pg_collection=self.pg_collection,
                )[0]
                .permute(2, 0, 1)
                .contiguous()
            )
        elif packed_cp_index is not None:
            position_ids = up._select_sequence(position_ids, packed_cp_index, seq_dim=2)
        attention_mask = None
        if self.language_model is not None:
            self.language_model.rotary_pos_emb.is_thd_format = True
    elif cp_size > 1:
        lm_input_ids, _ = up._split_if_full_sequence(
            lm_input_ids,
            cp_size=cp_size,
            seq_dim=1,
            cp_rank=cp_rank,
            full_sequence_length=full_sequence_length,
        )
        position_ids, position_ids_were_split = up._split_if_full_sequence(
            position_ids,
            cp_size=cp_size,
            seq_dim=2,
            cp_rank=cp_rank,
            full_sequence_length=full_sequence_length,
        )
        if position_ids_were_split and self.language_model is not None:
            self.language_model.rotary_pos_emb.is_thd_format = True

    torch.cuda.nvtx.range_pop()
    torch.cuda.nvtx.range_push("Qwen3VLModel.forward.language_model")

    return_sliced_loss_mask = False
    if packed_seq_params is not None:
        if packed_cp_index is not None:
            labels = up._select_sequence(labels, packed_cp_index, seq_dim=1)
            if loss_mask is not None:
                loss_mask = up._select_sequence(loss_mask, packed_cp_index, seq_dim=1)
                return_sliced_loss_mask = True
    elif cp_size > 1:
        labels, _ = up._split_if_full_sequence(
            labels,
            cp_size=cp_size,
            seq_dim=1,
            cp_rank=cp_rank,
            full_sequence_length=full_sequence_length,
        )
        if loss_mask is not None:
            loss_mask, return_sliced_loss_mask = up._split_if_full_sequence(
                loss_mask,
                cp_size=cp_size,
                seq_dim=1,
                cp_rank=cp_rank,
                full_sequence_length=full_sequence_length,
            )

    output = self.language_model(
        input_ids=lm_input_ids,
        position_ids=position_ids,  # None in encoder
        attention_mask=attention_mask,  # None in encoder
        decoder_input=combined_embeddings,  # only not None in the first decoder PP stage
        labels=labels,  # only not None in the last decoder PP stage
        loss_mask=loss_mask,  # Added for THD training compatibility
        inference_params=inference_params,  # currently always None
        packed_seq_params=packed_seq_params,
        runtime_gather_output=runtime_gather_output,
        visual_pos_masks=visual_pos_masks,
        deepstack_visual_embeds=deepstack_visual_embeds,
        **(extra_block_kwargs or {}),
        **kwargs,
    )
    torch.cuda.nvtx.range_pop()
    if self.use_dist_train:
        if not up.is_pp_last_stage(self.pg_collection.pp):
            # Upstream 0.6.2 annotates ``-> torch.Tensor`` and returns this
            # stage dict on non-last PP stages all the same (its forward
            # docstring documents Tensor/tuple/dict shapes); keep the target
            # annotation and silence the known upstream mismatch.
            return {"language_module": output}  # type: ignore[return-value]
    if return_sliced_loss_mask:
        return output, loss_mask  # type: ignore[return-value]
    return output


qwen3_vl_forward_062._training_musa_adaptor_vision_token_positions = True


def module(name: str):
    """An already-imported upstream module, looked up at call time so later
    rebinding of its globals is honoured exactly as the original body would."""
    return sys.modules[name]


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

_BRIDGE_042_VARIANT_GATES = ("megatron-bridge >=0.4.2,<0.4.3",)
#: deepstack index-add wrapper: the upstream _deepstack_process body is
#: digest-verified identical across Megatron-Bridge 0.4.2-0.7.1; <0.8 is a
#: conservative re-check bound (no 0.8 tag exists upstream at audit time).
_BRIDGE_STABLE_GATES = ("megatron-bridge >=0.4.2,<0.8",)
_BLOCK = BLOCK
_ATTENTION = ATTENTION
_MODEL = MODEL
_MODEL_FORWARD_ID = "megatron.bridge.qwen3-vl.model.forward.index-injection"
_QWEN35_NOTE = (
    " Qwen3.5-VL builds the same Qwen3VLModel (qwen35_vl_provider), so it is covered "
    "too; that path is not validated in this environment (transformers 4.57)."
)


def _vision_checkpointed_forward(current):
    patch_id = "megatron.bridge.qwen3-vl.vision-recompute.bounded-chunks"
    if not source_digest_matches(current, CHECKPOINTED_FORWARD_SHA, patch_id):
        return None
    return vision_checkpointed_forward


def _deepstack_process(current):
    return wrap_deepstack_process(current)


def _attention_forward(current):
    return wrap_attention_forward(current)


def _model_forward(current):
    if not source_digest_matches(current, MODEL_FORWARD_SHA, _MODEL_FORWARD_ID):
        return None
    return qwen3_vl_forward


_MODEL_FORWARD_062_ID = _MODEL_FORWARD_ID + ".bridge062"
#: 062 model.forward digest matches upstream 0.6.0/0.6.2 and drifts at 0.7.0.
_BRIDGE_062_VARIANT_GATES = ("megatron-bridge >=0.6.2,<0.7",)


def _model_forward_062(current):
    if not source_digest_matches(current, MODEL_FORWARD_062_SHA, _MODEL_FORWARD_062_ID):
        return None
    return qwen3_vl_forward_062


PATCHES = (
    AttrPatch(
        id="megatron.bridge.qwen3-vl.vision-recompute.bounded-chunks",
        target=f"{_BLOCK}:Qwen3VLVisionTransformerBlock._checkpointed_forward",
        replace=_vision_checkpointed_forward,
        version_gates=_BRIDGE_042_VARIANT_GATES,
        rationale=(
            "With recompute_method=uniform the vision block checkpoints chunks "
            "custom(i, i + recompute_num_layers) without clipping the end, so a "
            "vision depth that is not a multiple of recompute_num_layers (27 "
            "layers with 2 or 4) indexes past the last layer and raises. "
            "Device independent; found on the MUSA 0.4.1 line (0460e4a9)."
        ),
        strategy=(
            "Rewrite of the single method: identical to 0.4.2 except the chunk "
            "end is min(i + recompute_num_layers, num_layers). Upstream globals "
            "(te_checkpoint, get_fp8_context, tensor_parallel) are read from the "
            "Bridge module at call time. Declines when the upstream body digest "
            "differs from the reviewed 0.4.2 source."
        ),
        upstream=(
            "Megatron-Bridge 0.4.2 models/qwen_vl/modelling_qwen3_vl/"
            "transformer_block.py:Qwen3VLVisionTransformerBlock._checkpointed_forward"
        ),
        remove_when=(
            "Remove when upstream clips the uniform recompute chunk and a 27-layer "
            "vision block with recompute_num_layers=2 runs with this id disabled."
        ),
    ),
    AttrPatch(
        id="megatron.bridge.qwen3-vl.deepstack.index-add",
        target=f"{_BLOCK}:Qwen3VLTransformerBlock._deepstack_process",
        replace=_deepstack_process,
        version_gates=_BRIDGE_STABLE_GATES,
        rationale=(
            "Upstream adds deepstack vision features by transposing the whole "
            "[S, B, H] hidden state, gathering rows with a bool mask (a "
            "device-synchronising nonzero) and scattering them back, once per "
            "deepstack layer. The ported Qwen3VLModel.forward precomputes flat "
            "[S*B] indices instead (16017891, 0460e4a9)."
        ),
        strategy=(
            "Wrapper: integer index tensors take one out-of-place torch.index_add "
            "on the flattened [S*B, H] view, preserving autograd of the input; "
            "bool masks call the upstream method unchanged."
        ),
        upstream=(
            "Megatron-Bridge 0.4.2/0.6.2 models/qwen_vl/modelling_qwen3_vl/"
            "transformer_block.py:Qwen3VLTransformerBlock._deepstack_process (identical)"
        ),
        remove_when=(
            "Remove together with megatron.bridge.qwen3-vl.model.forward.index-injection "
            "once upstream accepts precomputed vision indices."
        ),
    ),
    AttrPatch(
        id="megatron.bridge.qwen3-vl.attention.padding-mask",
        target=f"{_ATTENTION}:Qwen3VLSelfAttention.forward",
        replace=_attention_forward,
        # Upstream 0.7.0 fixes this via _qwen_attention_mask_for_core_attention,
        # so the gate stops before the fixed release line (removal candidate).
        version_gates=("megatron-bridge >=0.4.2,<0.7",),
        rationale=(
            "The language layer spec builds self-attention with AttnMaskType.causal "
            "and Transformer Engine ignores attention_mask for a causal-only mask, "
            "so on the padded BSHD path (VERL left padding) pad tokens take part "
            "in attention. Found on the MUSA 0.4.1 line (de97f060); not device "
            "specific."
        ),
        strategy=(
            "Wrapper: only when a mask is supplied without packed_seq_params or "
            "an inference context and the layer is causal, convert a 2D keep "
            "mask to TE's [B, 1, 1, S] masked-True form and run this call with "
            "padding_causal, restoring attn_mask_type afterwards. Bridge's own "
            "step passes no mask by default, so its path is unchanged."
        ),
        upstream=(
            "Megatron-Bridge 0.4.2/0.6.2 models/qwen_vl/modelling_qwen3_vl/attention.py:"
            "Qwen3VLSelfAttention.forward (same signature; 0.6.2 adds a local-spec "
            "causal fallback that this wrapper does not touch); Megatron-Core 0.19 attention.py:"
            "_adjust_key_value_for_inference"
        ),
        remove_when=(
            "Remove when upstream selects padding_causal for padded BSHD inputs and "
            "a left-padded batch matches the unpadded logits with this id disabled."
        ),
    ),
    AttrPatch(
        id=_MODEL_FORWARD_ID,
        target=f"{_MODEL}:Qwen3VLModel.forward",
        replace=_model_forward,
        version_gates=_BRIDGE_042_VARIANT_GATES,
        rationale=(
            "Qwen3VLModel.forward injects vision embeddings by transposing the "
            "combined embeddings and bool-mask assigning, gathers deepstack features "
            "for THD packing through zero-filled scatter/gather round trips, always "
            "discards dataset position ids, and re-packs THD inputs that are already "
            "CP-local (Slime/VERL). MUSA 0.4.1 line: 16017891, f5cd96a9, 2e28b9c6, "
            "5aa53d0e." + _QWEN35_NOTE
        ),
        strategy=(
            "The 0.4.1-line body: vision rows placed by one out-of-place index_copy from "
            "(b, s) coordinates (vision_token_positions or the mask's nonzero), flat "
            "[S*B] or packed indices handed to deepstack (see deepstack.index-add), "
            "THD inputs of batch 1 whose token count times cp equals cu_seqlens[-1] "
            "treated as pre-sharded. Deviation from that line: only [3, B, S] ids "
            "matching input_ids are kept, anything else is recomputed with "
            "get_rope_index, so HF-collate 2D ids never replace MRoPE. Declines on "
            "digest drift."
        ),
        upstream="Megatron-Bridge 0.4.2 models/qwen_vl/modelling_qwen3_vl/model.py:Qwen3VLModel.forward",
        remove_when=(
            "Remove when upstream places vision embeddings by index and accepts "
            "dataset MRoPE ids; re-run the forward/backward parity test with this "
            "id disabled first."
        ),
    ),
    AttrPatch(
        id=_MODEL_FORWARD_062_ID,
        target=f"{_MODEL}:Qwen3VLModel.forward",
        replace=_model_forward_062,
        version_gates=_BRIDGE_062_VARIANT_GATES,
        rationale=(
            "Megatron-Bridge 0.6.2 Qwen3VLModel.forward still injects vision embeddings "
            "by transposing the combined embeddings and bool-mask assigning (a "
            "device-synchronising nonzero), regathers deepstack features of packed "
            "BSHD batches through zero-filled scatter/gather round trips, and hands "
            "bool masks to every deepstack layer. It now keeps explicit 3D MRoPE ids "
            "and detects pre-sharded CP THD inputs itself." + _QWEN35_NOTE
        ),
        strategy=(
            "The 0.6.2 body with the host-sync changes of the 0.4.2 port only: one "
            "out-of-place index_copy places vision rows from (b, s) coordinates "
            "(vision_token_positions, or the mask's nonzero; pre-sharded inputs always "
            "use their rank-local mask); packed BSHD deepstack rows keep their order "
            "at CP 1 and are moved by index at CP > 1; deepstack gets flat [S*B] or "
            "packed indices only while the deepstack.index-add wrapper is installed, "
            "else the upstream bool masks. Paths new in 0.6.2 (dist-train vision, "
            "packed CP partition indices, pre-sharded THD) otherwise run upstream. "
            "Declines when the upstream body digest differs from the reviewed 0.6.2 source."
        ),
        upstream="Megatron-Bridge 0.6.2 models/qwen_vl/modelling_qwen3_vl/model.py:Qwen3VLModel.forward",
        remove_when=(
            "Remove when upstream places vision embeddings and deepstack features by "
            "index; re-run the forward/backward parity test with this id disabled first."
        ),
    ),
)
