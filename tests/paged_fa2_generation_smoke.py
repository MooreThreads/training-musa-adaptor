"""Small local model: paged graph generation versus ordinary FA2 generation."""

import json
import time

import torch
import torch_musa  # noqa: F401
from transformers import ContinuousBatchingConfig, LlamaConfig, LlamaForCausalLM

if not torch.musa.is_available():
    raise SystemExit(77)
torch.manual_seed(207)
config = LlamaConfig(
    vocab_size=64,
    hidden_size=128,
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=2,
    num_key_value_heads=1,
    head_dim=64,
    pad_token_id=0,
    bos_token_id=1,
    eos_token_id=None,
)
model = LlamaForCausalLM(config).half().to("musa").eval()
model.set_attn_implementation("flash_attention_2")
model.generation_config.do_sample = False
model.generation_config.max_new_tokens = 6
prefix = [1] + list(range(4, 23))
prompts = [prefix + [24, 25, 26, 27], prefix + [29, 30], prefix + [24, 25, 26, 27]]
expected = []
with torch.no_grad():
    for tokens in prompts:
        ids = torch.tensor([tokens], device="musa")
        expected.append(
            model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=6)[
                0, len(tokens) :
            ].tolist()
        )


def collect(manager, ids):
    outputs = {}
    deadline = time.monotonic() + 60
    while len(outputs) != len(ids) and time.monotonic() < deadline:
        result = manager.get_result(timeout=1)
        if result is not None and result.is_finished():
            outputs[result.request_id] = result.generated_tokens
        elif not manager.is_running():
            break
    return [outputs[key] for key in ids]


for sharing in (False, True):
    cb = ContinuousBatchingConfig(
        block_size=16,
        num_blocks=32,
        max_batch_tokens=16,
        max_requests_per_batch=4,
        max_blocks_per_request=0,
        use_cuda_graph=True,
        use_async_batching=False,
        q_padding_interval_size=8,
        kv_padding_interval_size=16,
        allow_block_sharing=sharing,
    )
    outputs = {}
    with model.continuous_batching_context_manager(
        continuous_batching_config=cb, block=True, timeout=30
    ) as manager:
        ids = manager.add_requests(inputs=prompts, max_new_tokens=6)
        assert collect(manager, ids) == expected
        cache = manager.batch_processor.cache
        before = cache._total_prefix_length
        repeated = manager.add_requests(inputs=[prompts[0]], max_new_tokens=6)
        assert collect(manager, repeated) == [expected[0]]
        prefix_hits = cache._total_prefix_length - before
        assert prefix_hits >= 16 if sharing else prefix_hits == 0
    print(
        json.dumps(
            dict(
                sharing=sharing,
                status="passed",
                requests=len(ids) + 1,
                reused_prefix_tokens=prefix_hits,
            )
        ),
        flush=True,
    )
