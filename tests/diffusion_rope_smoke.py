"""Linear-only constant correction in a mixed linear/proportional RoPE module."""

import copy
import inspect
import json
import warnings
from unittest.mock import patch

import torch
import torch_musa  # noqa: F401
from transformers import modeling_rope_utils as rope
from transformers.models.diffusion_gemma.modeling_diffusion_gemma import (
    DiffusionGemmaTextConfig,
    DiffusionGemmaTextRotaryEmbedding,
)

if not torch.musa.is_available():
    raise SystemExit(77)
Owner = DiffusionGemmaTextRotaryEmbedding
config = DiffusionGemmaTextConfig(
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=256,
    global_head_dim=512,
    layer_types=["sliding_attention", "full_attention"],
    max_position_embeddings=128,
    rope_parameters={
        "sliding_attention": {
            "rope_type": "linear",
            "factor": 10.0,
            "rope_theta": 10000.0,
        },
        "full_attention": {
            "rope_type": "proportional",
            "partial_rotary_factor": 0.25,
            "rope_theta": 1000000.0,
        },
    },
)
before_config = copy.deepcopy(config.to_dict())
raw = inspect.unwrap(Owner.__init__)
baseline = Owner.__new__(Owner)
raw(baseline, config, device="musa")
reference = Owner(config, device="cpu")
registered = {}


def observe(module, name, value):
    if type(module) is Owner and name.startswith("sliding_attention"):
        registered[name] = (id(value), value.data_ptr())


handle = torch.nn.modules.module.register_module_buffer_registration_hook(observe)
state = torch.musa.get_rng_state()
try:
    actual = Owner(config, device="musa")
finally:
    handle.remove()
assert torch.equal(state, torch.musa.get_rng_state())
assert config.to_dict() == before_config
for name, value in actual.named_buffers():
    assert value.device.type == "musa" and value.dtype == torch.float32
    assert name in actual._non_persistent_buffers_set
    if name.startswith("sliding_attention"):
        assert (id(value), value.data_ptr()) == registered[name]
        torch.testing.assert_close(
            value.cpu(), getattr(reference, name), rtol=0, atol=0
        )
    else:
        torch.testing.assert_close(value, getattr(baseline, name), rtol=0, atol=0)
tf32 = torch.backends.mudnn.allow_tf32
torch.backends.mudnn.allow_tf32 = True
positions = torch.tensor([[0, 1, 7, 19, 127, 191]], device="musa")
cos, sin = actual(
    torch.ones(1, device="musa"), positions, layer_type="sliding_attention"
)
freq = reference.sliding_attention_inv_freq.double()
angles = positions.cpu().double().unsqueeze(-1) * freq
angles = torch.cat((angles, angles), dim=-1)
torch.testing.assert_close(cos.cpu(), angles.cos().float())
torch.testing.assert_close(sin.cpu(), angles.sin().float())
assert torch.backends.mudnn.allow_tf32 is True
torch.backends.mudnn.allow_tf32 = tf32
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    with torch.device("meta"):
        meta = Owner(config)
assert not any("`device` is deprecated" in str(w.message) for w in caught)
assert all(value.device.type == "meta" for value in meta.buffers())
# Registry owners and subclasses keep their own constructor behavior.
canonical = rope.ROPE_INIT_FUNCTIONS["linear"]
called = []


def custom(config, device=None, **kwargs):
    called.append(torch.device(device).type)
    return canonical(config, device=device, **kwargs)


with patch.dict(rope.ROPE_INIT_FUNCTIONS, {"linear": custom}):
    custom_model = Owner(config, device="musa")
assert called == ["musa"]
torch.testing.assert_close(
    custom_model.sliding_attention_inv_freq,
    baseline.sliding_attention_inv_freq,
    rtol=0,
    atol=0,
)


class Child(Owner):
    pass


child = Child(config, device="musa")
torch.testing.assert_close(
    child.sliding_attention_inv_freq,
    baseline.sliding_attention_inv_freq,
    rtol=0,
    atol=0,
)
indexed = Owner(config, device=0)
torch.testing.assert_close(
    indexed.sliding_attention_inv_freq,
    actual.sliding_attention_inv_freq,
    rtol=0,
    atol=0,
)
with patch.object(torch.musa, "is_current_stream_capturing", return_value=True):
    try:
        Owner(config, device="musa")
    except RuntimeError as exc:
        assert "before graph capture" in str(exc)
    else:
        raise AssertionError("CPU constants were constructed during capture")
print(
    json.dumps(
        dict(
            status="passed",
            cpu_constants_exact=True,
            proportional_unchanged=True,
            buffer_identity=True,
            meta_preserved=True,
            trig_reference=True,
        )
    ),
    flush=True,
)
