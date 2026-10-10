"""Two-rank FalconMamba block/state/parent and norm-buffer contracts."""

import math
import os
from types import MethodType

import torch
import torch_musa  # noqa: F401

import training_musa_adaptor as tma

tma.install()
import deepspeed  # noqa: E402
from transformers import FalconMambaConfig  # noqa: E402
from transformers.models.falcon_mamba.modeling_falcon_mamba import (  # noqa: E402
    FalconMambaBlock,
    FalconMambaMixer,
    FalconMambaPreTrainedModel,
)


def check_state(mixer, config):
    expected = torch.tensor([[math.log(i) for i in range(1, 5)]]).expand(16, 4)
    torch.testing.assert_close(
        mixer.A_log.detach().cpu(), expected, atol=1e-6, rtol=1e-6
    )
    torch.testing.assert_close(mixer.D.detach().cpu(), torch.ones(16), atol=0, rtol=0)
    dt = torch.nn.functional.softplus(mixer.dt_proj.bias.detach().cpu().double())
    assert (dt >= config.time_step_floor - 1e-7).all()
    assert (dt <= config.time_step_max + 1e-7).all()
    bound = config.time_step_rank**-0.5 * config.time_step_scale
    if config.time_step_init_scheme == "constant":
        torch.testing.assert_close(
            mixer.dt_proj.weight,
            torch.full_like(mixer.dt_proj.weight, bound),
            rtol=0,
            atol=0,
        )
    else:
        assert (mixer.dt_proj.weight.abs() <= bound).all()


def main():
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    assert world == 2
    torch.musa.set_device(int(os.environ["LOCAL_RANK"]))
    deepspeed.init_distributed(dist_backend="mccl")
    ds = {
        "train_batch_size": world,
        "train_micro_batch_size_per_gpu": 1,
        "zero_optimization": {"stage": 3, "offload_param": {"device": "cpu"}},
    }
    state_original = FalconMambaMixer.init_falcon_mamba_weights.__wrapped__
    parent_original = FalconMambaPreTrainedModel._init_weights.__wrapped__
    for scheme in ("constant", "random"):
        for rescale in (False, True):
            cfg = FalconMambaConfig(
                hidden_size=8,
                state_size=4,
                expand=2,
                time_step_rank=2,
                num_hidden_layers=3,
                use_bias=True,
                conv_kernel=4,
                time_step_init_scheme=scheme,
                time_step_scale=0.7,
                time_step_min=0.01,
                time_step_max=0.05,
                time_step_floor=0.02,
                rescale_prenorm_residual=rescale,
                use_mambapy=False,
            )
            owner = FalconMambaPreTrainedModel(cfg)
            # The real model's block explicitly defers state initialization.
            with deepspeed.zero.Init(config_dict_or_path=ds, dtype=torch.float32):
                block = FalconMambaBlock(cfg, 0)
            owner._initialize_weights(block.mixer)
            with deepspeed.zero.GatheredParameters(
                list(block.mixer.parameters()), modifier_rank=None
            ):
                check_state(block.mixer, cfg)
            for outer in (False, True):
                reference = FalconMambaMixer(cfg, 0, initialize_mixer_weights=False).to(
                    "musa"
                )
                reference.init_falcon_mamba_weights = MethodType(
                    state_original, reference
                )
                with deepspeed.zero.Init(config_dict_or_path=ds, dtype=torch.float32):
                    actual = FalconMambaMixer(cfg, 0, initialize_mixer_weights=False)
                params = list(actual.parameters())
                identities = [id(p) for p in params]
                actual.A_log._no_weight_decay = True
                actual.D._no_weight_decay = True
                with torch.no_grad():
                    for p in reference.parameters():
                        p.fill_(0.25)
                with deepspeed.zero.GatheredParameters(params, modifier_rank=0):
                    with torch.no_grad():
                        for p in params:
                            p.fill_(0.25)
                for target in (reference, actual):
                    for name in ("dt_layernorm", "b_layernorm", "c_layernorm"):
                        getattr(target, name).weight.zero_()
                torch.manual_seed(31)
                torch.musa.manual_seed(32)
                parent_original(owner, reference)
                cpu_rng, musa_rng = (
                    torch.get_rng_state().clone(),
                    torch.musa.get_rng_state().clone(),
                )
                torch.manual_seed(31)
                torch.musa.manual_seed(32)
                if outer:
                    with deepspeed.zero.GatheredParameters(
                        [actual.A_log, actual.dt_proj.bias, actual.out_proj.weight],
                        modifier_rank=0,
                    ):
                        owner._init_weights(actual)
                        assert actual.dt_proj.bias.numel() == 16
                else:
                    owner._init_weights(actual)
                torch.testing.assert_close(
                    torch.get_rng_state(), cpu_rng, rtol=0, atol=0
                )
                torch.testing.assert_close(
                    torch.musa.get_rng_state(), musa_rng, rtol=0, atol=0
                )
                for name in ("dt_layernorm", "b_layernorm", "c_layernorm"):
                    value = getattr(actual, name).weight
                    torch.testing.assert_close(
                        value, torch.ones_like(value), rtol=0, atol=0
                    )
                    assert not value.requires_grad and not hasattr(value, "ds_id")
                    assert name + ".weight" not in actual.state_dict()
                assert all(p.numel() == 0 for p in params)
                assert [id(p) for p in actual.parameters()] == identities
                assert actual.A_log._no_weight_decay and actual.D._no_weight_decay
                with deepspeed.zero.GatheredParameters(params, modifier_rank=None):
                    check_state(actual, cfg)
                    for p, ref in zip(
                        actual.parameters(), reference.parameters(), strict=True
                    ):
                        torch.testing.assert_close(p, ref, rtol=0, atol=0)
                        copied = p.detach().clone()
                        torch.distributed.broadcast(copied, src=0)
                        torch.testing.assert_close(p, copied, rtol=0, atol=0)
                    limit = 1 / math.sqrt(16) / (math.sqrt(3) if rescale else 1)
                    assert (actual.out_proj.weight.abs() <= limit + 1e-7).all()
                    torch.testing.assert_close(
                        actual.conv1d.bias,
                        torch.zeros_like(actual.conv1d.bias),
                        rtol=0,
                        atol=0,
                    )
                # Existing HF initialized flags must remain effective in the state method.
                core = [
                    actual.A_log,
                    actual.D,
                    actual.dt_proj.weight,
                    actual.dt_proj.bias,
                ]
                for p in core:
                    p._is_hf_initialized = True
                with deepspeed.zero.GatheredParameters(core, modifier_rank=None):
                    saved = [p.detach().clone() for p in core]
                actual.init_falcon_mamba_weights()
                with deepspeed.zero.GatheredParameters(core, modifier_rank=None):
                    for p, saved_value in zip(core, saved, strict=True):
                        torch.testing.assert_close(p, saved_value, rtol=0, atol=0)
                        assert p._is_hf_initialized
                assert all(p.numel() == 0 for p in params)
                print(
                    f"PASS rank={rank} scheme={scheme} rescale={rescale} outer={outer}: constructor, values, RNG, flags, repartition",
                    flush=True,
                )
    torch.distributed.barrier()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
