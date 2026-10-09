"""Real model buffers versus FP32 initialization then cast, plus consumer gradients."""

import copy
import json

import torch
import torch_musa  # noqa: F401
from transformers import initialization as init
from transformers.models.gemma3n.modeling_gemma3n import (
    Gemma3nAudioConfig,
    Gemma3nAudioConformerFeedForward,
    Gemma3nPreTrainedModel,
)
from transformers.models.reformer.modeling_reformer import (
    LocalSelfAttention,
    LSHSelfAttention,
    ReformerConfig,
    ReformerPreTrainedModel,
)

from training_musa_adaptor.patches.transformers.model_initialization import (
    replace_half_constant_buffers,
)

if not torch.musa.is_available():
    raise SystemExit(77)
torch.ones(1, device="musa")  # Initialize vendor autograd before CPU backward.
audio = Gemma3nAudioConfig(hidden_size=8)
reformer = ReformerConfig(hidden_size=8, num_attention_heads=2, attention_head_size=4)
cases = [
    (
        Gemma3nPreTrainedModel(audio),
        Gemma3nAudioConformerFeedForward(audio),
        ("gradient_clipping",),
    ),
    (
        ReformerPreTrainedModel(reformer),
        LocalSelfAttention(reformer),
        ("mask_value_float32",),
    ),
    (
        ReformerPreTrainedModel(reformer),
        LSHSelfAttention(reformer),
        ("self_mask_value_float32", "mask_value_float32"),
    ),
]
for owner, module, names in cases:
    original = type(owner)._init_weights
    original(owner, module)
    reference = copy.deepcopy(module).half()
    actual = copy.deepcopy(module).half().to("musa")
    identities = {n: id(getattr(actual, n)) for n in names}
    for name in names:
        getattr(actual, name).zero_()
    state = torch.musa.get_rng_state()
    wrapped = replace_half_constant_buffers(original, names=names)
    with init.guard_torch_init_functions():
        wrapped(owner, actual)
    assert torch.equal(state, torch.musa.get_rng_state())
    for name in names:
        value = getattr(actual, name)
        torch.testing.assert_close(
            value.cpu(), getattr(reference, name), rtol=0, atol=0
        )
        assert value.dtype == torch.float16 and id(value) == identities[name]
        assert name not in actual.state_dict()
    # Loaded buffers remain protected in the same HF initialization context.
    saved = {name: getattr(actual, name).clone() for name in names}
    for name in names:
        value = getattr(actual, name)
        value.fill_(17)
        value._is_hf_initialized = True
    with init.guard_torch_init_functions():
        wrapped(owner, actual)
    for name in names:
        value = getattr(actual, name)
        assert value.item() == 17
        del value._is_hf_initialized
        value.copy_(saved[name])
    host = torch.tensor(
        [0.0, -2.0, 0.0, 1.0, 4.0], dtype=torch.float64, requires_grad=True
    )
    device = host.detach().half().to("musa").requires_grad_()
    if names == ("gradient_clipping",):
        # The cast reference, not a manually selected finite clamp threshold.
        limit = reference.gradient_clipping.double()
        expected = torch.clamp(host, -limit, limit)
        result = torch.clamp(
            device, -actual.gradient_clipping, actual.gradient_clipping
        )
    else:
        # Reformer selects its separate finite mask for half attention scores.
        keep = torch.tensor([True, False, True, False, False])
        expected = torch.where(
            keep, host, reference.mask_value_float16.double()
        ).softmax(-1)
        result = torch.where(
            keep.to("musa"), device, actual.mask_value_float16.half()
        ).softmax(-1)
    weights = torch.arange(1, 6, dtype=torch.float64)
    (expected * weights).sum().backward()
    (result * weights.half().to("musa")).sum().backward()
    torch.testing.assert_close(result.cpu(), expected.half())
    torch.testing.assert_close(device.grad.cpu(), host.grad.half())
    print(json.dumps(dict(module=type(module).__name__, status="passed")), flush=True)
