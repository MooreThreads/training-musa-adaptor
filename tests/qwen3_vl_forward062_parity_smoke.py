"""Worker: Qwen3VLModel.forward on Megatron-Bridge 0.6.2, patched vs upstream.

Run once with the adaptor's 0.6.2 forward/deepstack patches and once with them
disabled (TRAINING_MUSA_ADAPTOR_DISABLE); each run saves the loss and every
parameter gradient for the same seeded model and inputs. Started by
``test_megatron_bridge_062.py::test_forward_062_matches_upstream_on_device``.

usage: python qwen3_vl_forward062_parity_smoke.py <case> <out.pt>
  case: bshd | bshd_positions | packed
"""

from __future__ import annotations

import datetime
import os
import sys

import training_musa_adaptor as tma

tma.install()

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import torch.nn.functional as F  # noqa: E402


def main(case: str, out: str) -> None:
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.model import Qwen3VLModel
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.transformer_config import (
        Qwen3VLTransformerConfig,
    )
    from megatron.core import parallel_state
    from megatron.core.models.gpt.gpt_layer_specs import (
        get_gpt_layer_with_transformer_engine_spec,
    )
    from megatron.core.packed_seq_params import PackedSeqParams
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from transformers import Qwen3VLConfig

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29731")
    torch.cuda.set_device(0)
    dist.init_process_group(
        "nccl", world_size=1, rank=0, timeout=datetime.timedelta(minutes=10)
    )
    parallel_state.initialize_model_parallel(1, 1)
    model_parallel_cuda_manual_seed(123)
    torch.manual_seed(0)

    hf = Qwen3VLConfig()
    text, vision = hf.text_config, hf.vision_config
    for k, v in dict(
        hidden_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=512,
        num_hidden_layers=2,
    ).items():
        setattr(text, k, v)
    for k, v in dict(
        depth=2,
        hidden_size=64,
        intermediate_size=128,
        num_heads=4,
        out_hidden_size=256,
        deepstack_visual_indexes=[0, 1],
    ).items():
        setattr(vision, k, v)
    rope = getattr(text, "rope_parameters", None) or getattr(text, "rope_scaling", {})
    language = Qwen3VLTransformerConfig(
        num_layers=2,
        hidden_size=256,
        num_attention_heads=4,
        num_query_groups=2,
        kv_channels=64,
        ffn_hidden_size=512,
        vocab_size=text.vocab_size,
        language_max_sequence_length=text.max_position_embeddings,
        patch_size=vision.patch_size,
        temporal_patch_size=vision.temporal_patch_size,
        in_channels=vision.in_channels,
        spatial_merge_size=vision.spatial_merge_size,
        out_hidden_size=256,
        rotary_base=rope.get("rope_theta", 5000000.0),
        rotary_percent=1.0,
        mrope_section=[8, 12, 12],
        hf_text_config=text,
        normalization="RMSNorm",
        activation_func=F.silu,
        gated_linear_unit=True,
        add_bias_linear=False,
        add_qkv_bias=True,
        layernorm_epsilon=text.rms_norm_eps,
        bf16=False,
        use_cpu_initialization=True,
        hidden_dropout=0.0,
        attention_dropout=0.0,
    )
    model = Qwen3VLModel(
        vision_transformer_config=vision,
        language_transformer_config=language,
        language_transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(),
        parallel_output=True,
        pre_process=True,
        post_process=True,
        add_encoder=True,
        add_decoder=True,
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
    ).cuda()

    # Two images (2x4 and 4x4 merged-token grids) in row 0, one in row 1.
    merge = vision.spatial_merge_size
    grids = torch.tensor([[1, 4, 8], [1, 8, 8], [1, 4, 4]])
    patch_dim = vision.in_channels * vision.temporal_patch_size * vision.patch_size**2
    pixels = torch.randn(int(grids.prod(-1).sum()), patch_dim)

    def block(grid):
        n = int(grid.prod()) // merge**2
        return (
            [hf.vision_start_token_id]
            + [hf.image_token_id] * n
            + [hf.vision_end_token_id]
        )

    rows = [
        [5, 6] + block(grids[0]) + [7] + block(grids[1]) + [8, 9],
        [10] + block(grids[2]) + [11, 12, 13],
    ]
    seq = max(len(r) for r in rows) + 3
    input_ids = torch.zeros(len(rows), seq, dtype=torch.long)
    attention_mask = torch.zeros(len(rows), seq, dtype=torch.bool)
    for i, r in enumerate(rows):
        input_ids[i, : len(r)] = torch.tensor(r)
        attention_mask[i, : len(r)] = True
    labels = torch.randint(0, 1000, input_ids.shape)
    loss_mask = attention_mask.float()

    kwargs = dict(
        input_ids=input_ids.cuda(),
        labels=labels.cuda(),
        loss_mask=loss_mask.cuda(),
        pixel_values=pixels.cuda(),
        image_grid_thw=grids.cuda(),
    )
    if case == "bshd_positions":
        image = input_ids == hf.image_token_id
        kwargs["vision_token_positions"] = image.nonzero().to(torch.long)
    elif case == "packed":
        lengths = attention_mask.sum(-1).to(torch.int32)
        cu = torch.zeros(len(rows) + 1, dtype=torch.int32)
        cu[1:] = lengths.cumsum(0)
        kwargs["attention_mask"] = attention_mask.cuda()
        kwargs["packed_seq_params"] = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=cu.cuda(),
            cu_seqlens_kv=cu.cuda(),
            cu_seqlens_q_padded=cu.cuda(),
            cu_seqlens_kv_padded=cu.cuda(),
            max_seqlen_q=int(lengths.max()),
            max_seqlen_kv=int(lengths.max()),
        )
        # tp=1: packing only drops the padding, so THD targets are the valid tokens
        kwargs["labels"] = labels[attention_mask].reshape(1, -1).cuda()
        kwargs["loss_mask"] = loss_mask[attention_mask].reshape(1, -1).cuda()
    elif case != "bshd":
        raise SystemExit(f"unknown case {case}")

    output = model(**kwargs)
    if isinstance(output, tuple):
        output, used_mask = output
    else:
        used_mask = kwargs["loss_mask"]
    loss = (output.float() * used_mask.reshape(output.shape)).sum() / used_mask.sum()
    loss.backward()

    report = {r["id"]: r["status"] for r in tma.report()["patches"]}
    torch.save(
        {
            "loss": loss.detach().cpu(),
            "grads": {
                n: p.grad.detach().cpu()
                for n, p in model.named_parameters()
                if p.grad is not None
            },
            "forward062": report.get(
                "megatron.bridge.qwen3-vl.model.forward.index-injection.bridge062"
            ),
            "deepstack": report.get("megatron.bridge.qwen3-vl.deepstack.index-add"),
        },
        out,
    )
    parallel_state.destroy_model_parallel()
    dist.destroy_process_group()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
