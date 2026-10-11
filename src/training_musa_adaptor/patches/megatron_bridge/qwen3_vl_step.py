"""Qwen3-VL training step replacements for Megatron-Bridge 0.4.2 (16017891, 0b0e7f78, f5cd96a9).

- ``get_batch_from_iterator``: pixel tensors are moved to the device only on
  the first pipeline stage, the only one running the vision encoder. Later
  stages still receive the small ``*_grid_thw`` tensors, which they need to
  compute MRoPE position ids. (The 0.4.1 line dropped all visual inputs on
  later stages, which left those stages with text-only positions whenever the
  batch carried no precomputed 3D position ids.)
- ``pack_or_pad_batch_sequences``: packed-sequence metadata is built only when
  packing is on, and without the ``max().item()`` host sync.
- ``forward_step``: no defensive ``tokens.clone()``, the batch ``position_ids``
  reach the model (which keeps only 3D MRoPE ids, see
  ``qwen3_vl_model.qwen3_vl_forward``), and precomputed
  ``vision_token_positions`` are forwarded when the model accepts them.
"""

from __future__ import annotations

import math
import sys

from ..._engine import AttrPatch
from ..._engine.compat import source_digest_matches

STEP = "megatron.bridge.models.qwen_vl.qwen3_vl_step"
MODEL = "megatron.bridge.models.qwen_vl.modelling_qwen3_vl.model"

#: sha256 of the reviewed Megatron-Bridge 0.4.2 bodies.
GET_BATCH_FROM_ITERATOR_SHA = (
    "967eba1b6795408d34544d0eeb3813b815c9ff4bcead28cdad5a030c1c707e38"
)
PACK_OR_PAD_SHA = "8ecec36221e1fcdcec95720610375d4e99ac4c7bdfb7939752ca7dc1cfa3efe0"
FORWARD_STEP_SHA = "60bf9e9f29372bf17137e9fb977aee0678a109a7fd9289d0fdc75ec3656b76ee"

#: Visual-input fields later pipeline stages still need (MRoPE position ids).
_GRID_FIELDS = ("image_grid_thw", "video_grid_thw")


def get_batch_from_iterator(
    data_iterator,
    use_mtp: bool = False,
    skip_getting_attention_mask_from_dataset: bool = True,
    *,
    is_first_pp_stage: bool,
    is_last_pp_stage: bool,
):
    """Upstream body; later PP stages keep only the grid metadata of ``visual_inputs``."""
    batch = next(data_iterator)

    required_device_keys = set()
    required_host_keys = set()

    if not skip_getting_attention_mask_from_dataset:
        required_device_keys.add("attention_mask")

    # Instead of raw tensors, expect a single 'visual_inputs' object in batch
    required_device_keys.add("visual_inputs")

    if "cu_seqlens" in batch:
        required_device_keys.add("cu_seqlens")
        required_host_keys.add("cu_seqlens_argmin")
        required_host_keys.add("max_seqlen")

    required_device_keys.update(("tokens", "input_ids", "position_ids"))
    if is_last_pp_stage:
        required_device_keys.update(("labels", "loss_mask"))

    _batch_required_keys = {}
    for key, val in batch.items():
        if key in required_device_keys:
            if key == "visual_inputs":
                if val is None:
                    _batch_required_keys[key] = None
                else:
                    _batch_required_keys[key] = val
                    # Pixel tensors feed the vision encoder on the first stage only;
                    # every stage needs the grids for MRoPE position ids.
                    for k, v in val.__dict__.items():
                        if (
                            v is not None
                            and not is_first_pp_stage
                            and k not in _GRID_FIELDS
                        ):
                            v = None
                        _batch_required_keys[key].__dict__[k] = (
                            v.cuda(non_blocking=True) if v is not None else None
                        )
            else:
                _batch_required_keys[key] = (
                    val.cuda(non_blocking=True) if val is not None else None
                )
        elif key in required_host_keys:
            _batch_required_keys[key] = val.cpu() if val is not None else None
        else:
            _batch_required_keys[key] = None

    return _batch_required_keys


def pack_or_pad_batch_sequences(
    tokens,
    labels,
    loss_mask,
    attention_mask,
    position_ids,
    this_pg_collection,
    use_fp8_padding: bool = False,
    force_to_pad_to_seq_len: bool = False,
    seq_length: int = None,
    *,
    build_packed_seq_params: bool = True,
):
    """Upstream padding; packed params only on request, ``max_seqlen`` from the host length.

    Every sequence is padded to ``target_len``, so upstream's separate padded
    ``cu_seqlens`` equals the unpadded one and ``max(seqlens) == target_len``.
    """
    import torch

    up = module(STEP)
    batch_size, cur_len = tokens.shape

    tp_size = this_pg_collection.tp.size()
    cp_size = this_pg_collection.cp.size()
    divisible_by = tp_size * cp_size * 2 if cp_size > 1 else tp_size
    divisible_by = math.lcm(divisible_by, 16) if use_fp8_padding else divisible_by

    # build bshd sequences with tiny padding to be compatible with qwen3vl model
    target_len = math.ceil(cur_len / divisible_by) * divisible_by
    if force_to_pad_to_seq_len:
        target_len = seq_length
    tokens = up.pad_or_truncate_2d_to_len(
        tokens, target_len=target_len, max_cap=target_len, pad_value=0
    )
    labels = up.pad_or_truncate_2d_to_len(
        labels, target_len=target_len, max_cap=target_len, pad_value=-100
    )
    loss_mask = up.pad_or_truncate_2d_to_len(
        loss_mask, target_len=target_len, max_cap=target_len, pad_value=0
    )
    attention_mask = up.pad_or_truncate_attn_to_len(
        attention_mask, target_len=target_len, max_cap=target_len
    )
    position_ids = up.pad_or_truncate_pos_to_len(
        position_ids, target_len=target_len, max_cap=target_len
    )

    if not build_packed_seq_params:
        return tokens, labels, loss_mask, attention_mask, position_ids, None

    device = tokens.device
    seqlens_in_batch = torch.full(
        (batch_size,), target_len, dtype=torch.int32, device=device
    )
    cu_seqlens = torch.zeros(batch_size + 1, dtype=torch.int32, device=device)
    cu_seqlens[1:] = torch.cumsum(seqlens_in_batch, dim=0)

    packed_seq_params = up.PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu_seqlens,
        max_seqlen_q=target_len,
        cu_seqlens_kv=cu_seqlens,
        max_seqlen_kv=target_len,
        cu_seqlens_q_padded=cu_seqlens,
        cu_seqlens_kv_padded=cu_seqlens,
    )

    return tokens, labels, loss_mask, attention_mask, position_ids, packed_seq_params


def _model_accepts_vision_token_positions() -> bool:
    """Only the patched Qwen3VLModel.forward takes ``vision_token_positions``.

    Upstream forwards unknown keyword arguments into the language model, so
    passing the tensor to an unpatched model (its patch disabled) would fail.
    """
    model_module = sys.modules.get(MODEL)
    forward = getattr(getattr(model_module, "Qwen3VLModel", None), "forward", None)
    return bool(
        getattr(forward, "_training_musa_adaptor_vision_token_positions", False)
    )


def forward_step(state, data_iterator, model, return_schedule_plan: bool = False):
    """Upstream forward step without the token clone, with batch position ids and vision indices."""
    import torch

    up = module(STEP)
    timers = state.timers
    straggler_timer = state.straggler_timer

    this_pg_collection = up.get_pg_collection(model)
    is_first = up.is_pp_first_stage(this_pg_collection.pp)
    is_last = up.is_pp_last_stage(this_pg_collection.pp)

    config = up.get_model_config(model)
    use_mtp = (getattr(config, "mtp_num_layers", None) or 0) > 0

    timers("batch-generator", log_level=2).start()
    with straggler_timer(bdata=True):
        (
            tokens,
            labels,
            loss_mask,
            attention_mask,
            position_ids,
            multi_modal_inputs,
        ) = up.get_batch(
            data_iterator,
            state.cfg,
            use_mtp,
            is_first_pp_stage=is_first,
            is_last_pp_stage=is_last,
        )
    timers("batch-generator").stop()

    # To be compatible with qwen3vl, we move the sequence padding and packing to forward_step function.
    # Qwen3VL model need the original input and do cp and sp split in model.forward.
    pack_sequences_in_batch = getattr(
        state.cfg.dataset, "pack_sequences_in_batch", False
    )

    (
        tokens,
        labels,
        loss_mask,
        attention_mask,
        position_ids,
        packed_seq_params,
    ) = up.pack_or_pad_batch_sequences(
        tokens,
        labels,
        loss_mask,
        attention_mask,
        position_ids,
        this_pg_collection,
        use_fp8_padding=True,
        force_to_pad_to_seq_len=this_pg_collection.pp.size() > 1
        or this_pg_collection.ep.size() > 1,
        seq_length=config.seq_length,
        build_packed_seq_params=pack_sequences_in_batch,
    )
    forward_args = {
        "input_ids": tokens,
        "labels": labels,
        "loss_mask": loss_mask,
        "attention_mask": attention_mask,
        # The model receives the unsplit ids below; only 2D ids have the
        # [B, S] layout the CP split expects (3D MRoPE ids are [3, B, S]).
        "position_ids": (
            position_ids if position_ids is None or position_ids.dim() == 2 else None
        ),
    }

    # The CP split returns new tensors and the model never writes input_ids,
    # so the original tokens need no defensive copy.
    original_tokens = tokens
    forward_args = up.get_batch_on_this_cp_rank(
        forward_args, cp_group=this_pg_collection.cp
    )
    forward_args["packed_seq_params"] = None
    forward_args["input_ids"] = original_tokens
    # The model keeps 3D MRoPE ids (task encoder) and recomputes anything else.
    forward_args["position_ids"] = position_ids
    if pack_sequences_in_batch:
        if forward_args["labels"] is not None:
            # When using pp, labels could be None
            forward_args["labels"] = forward_args["labels"].reshape(1, -1)
        attention_mask = torch.ones(
            original_tokens.shape[0],
            original_tokens.shape[1],
            dtype=torch.bool,
            device=original_tokens.device,
        )
        forward_args["attention_mask"] = attention_mask
        if forward_args["loss_mask"] is not None:
            forward_args["loss_mask"] = forward_args["loss_mask"].reshape(1, -1)
        # qwen3vl need the original input_ids and position_ids
        # use split attention mask for calculate loss
        forward_args["packed_seq_params"] = packed_seq_params

    # use cp split loss mask for calculate loss
    loss_mask = forward_args["loss_mask"]
    # follow the design of verl, we put the multi-modal inputs in the forward args
    if "pixel_values" in multi_modal_inputs:
        forward_args["pixel_values"] = multi_modal_inputs["pixel_values"]
    if "image_grid_thw" in multi_modal_inputs:
        forward_args["image_grid_thw"] = multi_modal_inputs["image_grid_thw"]
    if "pixel_values_videos" in multi_modal_inputs:
        forward_args["pixel_values_videos"] = multi_modal_inputs["pixel_values_videos"]
    if "video_grid_thw" in multi_modal_inputs:
        forward_args["video_grid_thw"] = multi_modal_inputs["video_grid_thw"]
    if (
        "vision_token_positions" in multi_modal_inputs
        and _model_accepts_vision_token_positions()
    ):
        forward_args["vision_token_positions"] = multi_modal_inputs[
            "vision_token_positions"
        ]

    check_for_nan_in_loss = state.cfg.rerun_state_machine.check_for_nan_in_loss
    check_for_spiky_loss = state.cfg.rerun_state_machine.check_for_spiky_loss
    with straggler_timer:
        if return_schedule_plan:
            assert (
                config.overlap_moe_expert_parallel_comm
            ), "overlap_moe_expert_parallel_comm must be enabled to return the schedule plan"
            schedule_plan = model.build_schedule_plan(
                tokens, position_ids, attention_mask, labels=labels, loss_mask=loss_mask
            )
            loss_function = up._create_loss_function(
                loss_mask, check_for_nan_in_loss, check_for_spiky_loss
            )
            return schedule_plan, loss_function
        else:
            output_tensor = model(**forward_args)

    loss_function = up._create_loss_function(
        loss_mask, check_for_nan_in_loss, check_for_spiky_loss
    )

    return output_tensor, loss_function


def module(name: str):
    """An already-imported upstream module, looked up at call time so later
    rebinding of its globals is honoured exactly as the original body would."""
    return sys.modules[name]


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

_BRIDGE_GATE = ("megatron-bridge >=0.4.2,<0.4.3",)
_STEP = STEP
_STEP_UPSTREAM = "Megatron-Bridge 0.4.2 models/qwen_vl/qwen3_vl_step.py:"
_GET_BATCH_ID = "megatron.bridge.qwen3-vl.step.get-batch.first-stage-pixels"
_PACK_ID = "megatron.bridge.qwen3-vl.step.pack-or-pad.no-host-sync"
_FORWARD_STEP_ID = "megatron.bridge.qwen3-vl.step.forward-step.batch-positions"


def _step_function(name: str, sha: str, patch_id: str):
    """``sha`` names the module constant holding the reviewed digest."""

    def replace(current):
        if not source_digest_matches(current, globals()[sha], patch_id):
            return None
        return globals()[name]

    return replace


PATCHES = (
    AttrPatch(
        id=_GET_BATCH_ID,
        target=f"{_STEP}:get_batch_from_iterator",
        replace=_step_function(
            "get_batch_from_iterator", "GET_BATCH_FROM_ITERATOR_SHA", _GET_BATCH_ID
        ),
        version_gates=_BRIDGE_GATE,
        rationale=(
            "Every pipeline stage copies all visual_inputs tensors, including the "
            "pixel batch, to the device although only the first stage runs the "
            "vision encoder (16017891). Later stages still need image/video_grid_thw "
            "to compute MRoPE position ids; the 0.4.1 change dropped those too."
        ),
        strategy=(
            "The 0.4.2 body, except that on non-first stages visual_inputs keeps only "
            "the *_grid_thw fields (moved to the device) and the other tensor fields "
            "are set to None. First-stage behaviour is unchanged. Declines when the "
            "upstream body digest differs from the reviewed 0.4.2 source."
        ),
        upstream=_STEP_UPSTREAM + "get_batch_from_iterator",
        remove_when=(
            "Remove when upstream skips pixel transfers on later stages and a PP>1 "
            "Qwen3-VL step matches this patch's loss with the id disabled."
        ),
    ),
    AttrPatch(
        id=_PACK_ID,
        target=f"{_STEP}:pack_or_pad_batch_sequences",
        replace=_step_function(
            "pack_or_pad_batch_sequences", "PACK_OR_PAD_SHA", _PACK_ID
        ),
        version_gates=_BRIDGE_GATE,
        rationale=(
            "Packed-sequence metadata is built every step even when packing is off and "
            "then discarded, and max_seqlen comes from seqlens.max().item(), a host "
            "sync, although every sequence is padded to the host-known target length "
            "(16017891, 0b0e7f78)."
        ),
        strategy=(
            "The 0.4.2 body plus a build_packed_seq_params=True keyword: False returns "
            "None for the params. max_seqlen is target_len, and the padded cu_seqlens "
            "reuse the unpadded tensor, which upstream builds with identical values. "
            "Declines when the upstream body digest differs from the reviewed source."
        ),
        upstream=_STEP_UPSTREAM + "pack_or_pad_batch_sequences",
        remove_when=(
            "Remove when upstream builds the params only for packing without a host "
            "sync and the step tests pass with this id disabled."
        ),
    ),
    AttrPatch(
        id=_FORWARD_STEP_ID,
        target=f"{_STEP}:forward_step",
        replace=_step_function("forward_step", "FORWARD_STEP_SHA", _FORWARD_STEP_ID),
        requires=(_PACK_ID,),
        version_gates=_BRIDGE_GATE,
        rationale=(
            "The step clones the whole token batch on every call, always drops the "
            "batch position_ids so the model recomputes MRoPE with get_rope_index, and "
            "builds packed-sequence params that BSHD runs discard (16017891, f5cd96a9)."
        ),
        strategy=(
            "The 0.4.2 body without the clone (the CP split returns new tensors and "
            "the model never writes input_ids), passing the unsplit position_ids to the "
            "model, which keeps only 3D MRoPE ids and recomputes 2D ones, requesting "
            "packed params only when packing, and forwarding vision_token_positions "
            "only when Qwen3VLModel.forward carries this package's marker. 3D ids are "
            "kept out of the CP split, whose [B, S] layout they do not have. Requires "
            "the pack-or-pad patch for its extra keyword."
        ),
        upstream=_STEP_UPSTREAM + "forward_step",
        remove_when=(
            "Remove when upstream forwards dataset MRoPE ids and vision indices and the "
            "Qwen3-VL training smoke matches with this id disabled."
        ),
    ),
)
