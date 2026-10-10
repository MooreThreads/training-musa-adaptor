"""Two-rank read-only BN conversion with outer gather ownership."""

import importlib
import os

import torch
import torch_musa  # noqa: F401

import training_musa_adaptor as tma

tma.install()
import deepspeed  # noqa: E402


def main():
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    assert world == 2
    torch.musa.set_device(int(os.environ["LOCAL_RANK"]))
    deepspeed.init_distributed(dist_backend="mccl")
    config = {
        "train_batch_size": world,
        "train_micro_batch_size_per_gpu": 1,
        "zero_optimization": {"stage": 3, "offload_param": {"device": "cpu"}},
        "fp16": {"enabled": False},
        "bf16": {"enabled": False},
    }
    for name in (
        "d_fine",
        "deformable_detr",
        "pp_doclayout_v3",
        "rt_detr",
        "rt_detr_v2",
    ):
        convert = importlib.import_module(
            f"transformers.models.{name}.modeling_{name}"
        ).replace_batch_norm
        for outer in (False, True):
            with deepspeed.zero.Init(config_dict_or_path=config, dtype=torch.float32):
                root = torch.nn.Sequential(
                    torch.nn.Sequential(torch.nn.BatchNorm2d(3)),
                    torch.nn.Linear(3, 3),
                )
            bn = root[0][0]
            weight, bias = bn.weight, bn.bias
            with deepspeed.zero.GatheredParameters([weight, bias], modifier_rank=0):
                if rank == 0:
                    with torch.no_grad():
                        weight.copy_(
                            torch.tensor([0.5, 1.5, 2.5], device=weight.device)
                        )
                        bias.copy_(torch.tensor([-1.0, 0.0, 1.0], device=bias.device))
            bn.running_mean.copy_(
                torch.tensor([0.1, 0.2, 0.3], device=bn.running_mean.device)
            )
            bn.running_var.copy_(
                torch.tensor([1.0, 2.0, 3.0], device=bn.running_var.device)
            )
            assert weight.numel() == bias.numel() == root[1].weight.numel() == 0
            if outer:
                with deepspeed.zero.GatheredParameters([weight], modifier_rank=None):
                    convert(root)
                    assert weight.numel() == 3 and bias.numel() == 0
                    assert root[1].weight.numel() == 0
            else:
                convert(root)
            assert weight.numel() == bias.numel() == root[1].weight.numel() == 0
            frozen = root[0][0]
            assert not isinstance(frozen, torch.nn.BatchNorm2d)
            assert not list(frozen.parameters())
            for key, expected in {
                "weight": [0.5, 1.5, 2.5],
                "bias": [-1.0, 0.0, 1.0],
                "running_mean": [0.1, 0.2, 0.3],
                "running_var": [1.0, 2.0, 3.0],
            }.items():
                torch.testing.assert_close(
                    getattr(frozen, key).cpu(), torch.tensor(expected), rtol=0, atol=0
                )
            x = torch.arange(24, dtype=torch.float32).reshape(2, 3, 2, 2) / 10
            reference = torch.nn.functional.batch_norm(
                x,
                torch.tensor([0.1, 0.2, 0.3]),
                torch.tensor([1.0, 2.0, 3.0]),
                torch.tensor([0.5, 1.5, 2.5]),
                torch.tensor([-1.0, 0.0, 1.0]),
                training=False,
                eps=1e-5,
            )
            with torch.no_grad():
                actual = frozen.to("musa")(x.to("musa"))
            torch.testing.assert_close(actual.cpu(), reference, rtol=1e-6, atol=1e-6)
            from_rank0 = actual.clone()
            torch.distributed.broadcast(from_rank0, src=0)
            torch.testing.assert_close(actual, from_rank0, rtol=0, atol=0)
            print(
                f"PASS rank={rank} model={name} outer={outer}: buffers, forward, repartition",
                flush=True,
            )
    # Parent initializers read selected Linear children after partitioning.
    for name, prefix in (
        ("d_fine", "DFine"),
        ("deformable_detr", "DeformableDetr"),
        ("pp_doclayout_v3", "PPDocLayoutV3"),
        ("rt_detr", "RTDetr"),
        ("rt_detr_v2", "RTDetrV2"),
    ):
        module = importlib.import_module(f"transformers.models.{name}.modeling_{name}")
        cfg = getattr(module, prefix + "Config")(
            d_model=8,
            decoder_attention_heads=2,
            num_feature_levels=2,
            decoder_n_points=2,
            disable_custom_kernels=True,
        )
        if name == "rt_detr_v2":
            cfg.decoder_n_levels = 2
        owner = getattr(module, prefix + "PreTrainedModel")(cfg)
        cls = getattr(module, prefix + "MultiscaleDeformableAttention")
        for outer in (False, True):
            with deepspeed.zero.Init(config_dict_or_path=config, dtype=torch.float32):
                attention = (
                    cls(cfg) if name in ("d_fine", "rt_detr_v2") else cls(cfg, 2, 2)
                )
            if name == "rt_detr_v2":
                attention.n_points_scale.zero_()
            params = list(attention.parameters())
            assert all(p.numel() == 0 for p in params)
            if outer:
                # Caller owns this write-capable context and broadcasts on exit.
                with deepspeed.zero.GatheredParameters(
                    [attention.sampling_offsets.bias], modifier_rank=0
                ):
                    owner._init_weights(attention)
                    assert attention.sampling_offsets.bias.numel() == 16
            else:
                owner._init_weights(attention)
            assert all(p.numel() == 0 for p in params)
            with deepspeed.zero.GatheredParameters(params, modifier_rank=None):
                assert torch.count_nonzero(attention.sampling_offsets.weight) == 0
                assert torch.count_nonzero(attention.attention_weights.weight) == 0
                assert torch.count_nonzero(attention.attention_weights.bias) == 0
                # For two heads, rays are +x and -x, with radii 1,2 at each level.
                expected = torch.tensor(
                    [
                        1.0,
                        0.0,
                        2.0,
                        0.0,
                        1.0,
                        0.0,
                        2.0,
                        0.0,
                        -1.0,
                        0.0,
                        -2.0,
                        0.0,
                        -1.0,
                        0.0,
                        -2.0,
                        0.0,
                    ]
                )
                torch.testing.assert_close(
                    attention.sampling_offsets.bias.cpu(), expected, atol=1e-6, rtol=0
                )
                for p in params:
                    reference = p.detach().clone()
                    torch.distributed.broadcast(reference, src=0)
                    torch.testing.assert_close(p, reference, rtol=0, atol=0)
                if name != "d_fine":
                    assert torch.count_nonzero(attention.value_proj.weight) > 0
                    assert torch.count_nonzero(attention.output_proj.weight) > 0
                    assert torch.count_nonzero(attention.value_proj.bias) == 0
                    assert torch.count_nonzero(attention.output_proj.bias) == 0
            assert all(p.numel() == 0 for p in params)
            if name == "rt_detr_v2":
                torch.testing.assert_close(
                    attention.n_points_scale.cpu(),
                    torch.full((4,), 0.5),
                    rtol=0,
                    atol=0,
                )
            print(
                f"PASS rank={rank} model={name} outer={outer}: grids, projections, repartition",
                flush=True,
            )
    torch.distributed.barrier()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
