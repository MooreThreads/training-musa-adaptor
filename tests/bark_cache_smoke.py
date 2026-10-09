"""Canonical cache storage and gradients independent of any attention kernel."""

import json

import torch
import torch_musa  # noqa: F401
from transformers import LlamaConfig
from transformers.cache_utils import DynamicCache, StaticCache

from training_musa_adaptor.patches.transformers.model_shapes import (
    replace_bark_flash_cache_layout,
)

if not torch.musa.is_available():
    raise SystemExit(77)
torch.ones(1, device="musa")


def flash_forward(
    self,
    hidden_states,
    attention_mask=None,
    past_key_values=None,
    use_cache=False,
    output_attentions=False,
    **kwargs,
):
    assert kwargs["marker"] is sentinel
    key = hidden_states.reshape(1, -1, 2, 4) * 2
    value = hidden_states.reshape(1, -1, 2, 4) * 3
    return past_key_values.update(key, value, 0)


sentinel = object()
wrapped = replace_bark_flash_cache_layout(flash_forward)
for dtype in (torch.float32, torch.float16, torch.bfloat16):
    cache = DynamicCache()
    pieces, outputs = [], []
    for count in (3, 1, 2):
        x = (
            torch.arange(count * 8, device="musa", dtype=dtype)
            .reshape(1, count, 8)
            .requires_grad_()
        )
        pieces.append(x)
        key, value = wrapped(None, x, past_key_values=cache, marker=sentinel)
        reference = torch.cat(
            [p.detach().cpu().double() for p in pieces], dim=1
        ).reshape(1, -1, 2, 4)
        torch.testing.assert_close(key.cpu(), (reference * 2).to(dtype), rtol=0, atol=0)
        torch.testing.assert_close(
            value.cpu(), (reference * 3).to(dtype), rtol=0, atol=0
        )
        torch.testing.assert_close(
            cache.layers[0].keys.cpu(),
            (reference * 2).transpose(1, 2).to(dtype),
            rtol=0,
            atol=0,
        )
        assert cache.get_seq_length() == sum(p.shape[1] for p in pieces)
        outputs.append(key.sum() + value.sum())
    sum(outputs).backward()
    # Each token contributes 2+3 on every call from its insertion onward.
    for p, uses in zip(pieces, (3, 2, 1), strict=True):
        torch.testing.assert_close(p.grad, torch.full_like(p, 5 * uses), rtol=0, atol=0)
    # Cache reordering still acts on batch/head/sequence in the original object.
    cache.reorder_cache(torch.tensor([0, 0], device="musa"))
    assert cache.layers[0].keys.shape == (2, 2, 6, 4)
    print(json.dumps(dict(dtype=str(dtype), status="passed")), flush=True)

static = StaticCache(
    LlamaConfig(
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2, hidden_size=8
    ),
    max_cache_len=6,
)
with torch.no_grad():
    for count in (3, 1, 2):
        key, value = wrapped(
            None,
            torch.ones(1, count, 8, device="musa"),
            past_key_values=static,
            marker=sentinel,
        )
        assert key.shape == value.shape == (1, 6, 2, 4)
    assert static.get_seq_length() == 6
    torch.testing.assert_close(
        static.layers[0].keys,
        torch.full((1, 2, 6, 4), 2.0, device="musa"),
        rtol=0,
        atol=0,
    )
print("STATIC: original eager cache capacity and sequence length preserved", flush=True)
