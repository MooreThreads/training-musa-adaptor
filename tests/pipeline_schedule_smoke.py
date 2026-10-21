"""Real non-interleaved pipeline warmup, 1F1B and drain with analytic gradients."""

import os
from datetime import timedelta

import torch
import torch.distributed as dist
from megatron.core import parallel_state
from megatron.core.enums import ModelType
from megatron.core.pipeline_parallel.schedules import (
    forward_backward_pipelining_without_interleaving,
)
from megatron.core.transformer.transformer_config import TransformerConfig

import training_musa_adaptor as adaptor


class Stage(torch.nn.Module):
    model_type = ModelType.encoder_or_decoder

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.weight = torch.nn.Parameter(torch.tensor(2.0, device="musa"))
        self.input_tensor = None

    def set_input_tensor(self, tensors):
        self.input_tensor = tensors[0]

    def forward(self, value):
        return self.weight * value


def forward_step(iterator, model):
    microbatch = next(iterator)
    value = (
        torch.ones((microbatch % 3 + 1, 1, 4), device="musa")
        if parallel_state.is_pipeline_first_stage()
        else model.input_tensor
    )
    output = model(value)
    return output, lambda result: (result.sum(), {"loss": result.detach().sum()})


def main():
    torch.musa.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("mccl", timeout=timedelta(seconds=120))
    world_size = dist.get_world_size()
    assert world_size in (2, 8)
    parallel_state.initialize_model_parallel(pipeline_model_parallel_size=world_size)
    config = TransformerConfig(
        num_layers=world_size,
        hidden_size=4,
        num_attention_heads=1,
        ffn_hidden_size=8,
        pipeline_model_parallel_size=world_size,
        pipeline_dtype=torch.float32,
        variable_seq_lengths=True,
        moe_token_dispatcher_type="alltoall",
        batch_p2p_comm=True,
        overlap_p2p_comm=False,
        deallocate_pipeline_outputs=False,
    )
    model = Stage(config)
    forward_backward_pipelining_without_interleaving(
        forward_step_func=forward_step,
        data_iterator=iter(range(12)),
        model=model,
        num_microbatches=12,
        seq_length=3,
        micro_batch_size=1,
    )
    # Twelve inputs have 4*(1+2+3)*4 = 96 elements, and loss is averaged
    # across twelve microbatches. Each local scalar has derivative 2**(PP-1).
    expected = 8.0 * 2 ** (world_size - 1)
    torch.testing.assert_close(
        model.weight.grad.cpu(), torch.tensor(expected), atol=0.002, rtol=0
    )
    torch.optim.SGD(model.parameters(), lr=0.001).step()
    torch.testing.assert_close(
        model.weight.cpu(), torch.tensor(2.0 - expected * 0.001), atol=1e-6, rtol=0
    )
    assert adaptor.is_applied("megatron.pipeline.host-shape-exchange")
    print(
        "PASS pipeline gradients and update",
        dist.get_rank(),
        world_size,
        expected,
        flush=True,
    )
    parallel_state.destroy_model_parallel()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
