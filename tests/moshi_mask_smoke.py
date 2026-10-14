"""Moshi eager masks versus independent explicit CPU masks and causal isolation."""

import copy
import inspect
import json

import torch
import torch_musa  # noqa: F401
from transformers import MoshiConfig, MoshiModel

if not torch.musa.is_available():
    raise SystemExit(77)
torch.ones(1, device="musa")
torch.backends.mudnn.allow_tf32 = False
torch.manual_seed(208)
config = MoshiConfig(
    vocab_size=32,
    hidden_size=16,
    num_hidden_layers=2,
    num_attention_heads=2,
    num_key_value_heads=2,
    ffn_dim=32,
    num_codebooks=2,
    rms_norm_eps=0.001,
    attention_dropout=0.0,
    attn_implementation="eager",
)
# The wrapper is excluded from 5.18.0 on, where upstream builds the mask itself.
upstream_builds_the_mask_always = (
    "if attention_mask is not None:" not in inspect.getsource(MoshiModel.forward)
)
model = MoshiModel(config).eval().to("musa")
reference = copy.deepcopy(model).cpu().double()
x = torch.randn(1, 6, 16, device="musa", requires_grad=True)
host = x.detach().cpu().double().requires_grad_()
pos = torch.tensor([[0, 1, 2, 0, 1, 2]], device="musa")
segment = torch.tensor([0, 0, 0, 1, 1, 1])
allowed = (segment[:, None] == segment[None, :]) & (
    torch.arange(6)[:, None] >= torch.arange(6)[None, :]
)
mask = torch.zeros(1, 1, 6, 6, dtype=torch.float64).masked_fill(
    ~allowed, torch.finfo(torch.float64).min
)
actual = model(inputs_embeds=x, position_ids=pos, use_cache=False).last_hidden_state
expected = reference(
    inputs_embeds=host, position_ids=pos.cpu(), attention_mask=mask, use_cache=False
).last_hidden_state
weights = torch.linspace(-0.5, 0.5, actual.numel(), device="musa").reshape_as(actual)
(actual * weights).sum().backward()
(expected * weights.cpu().double()).sum().backward()
torch.testing.assert_close(actual.cpu(), expected.float())
torch.testing.assert_close(x.grad.cpu(), host.grad.float())
for (name, param), (_, ref) in zip(
    model.named_parameters(), reference.named_parameters(), strict=True
):
    if ref.grad is None:
        assert param.grad is None, name
    else:
        torch.testing.assert_close(param.grad.cpu(), ref.grad.float(), msg=name)
with torch.no_grad():
    unmasked = reference(
        inputs_embeds=host.detach(), position_ids=pos.cpu(), use_cache=False
    ).last_hidden_state
    missing_mask_delta = (unmasked - expected.detach()).abs().max().item()
    # Upstream skipped mask creation when attention_mask was None through
    # 5.17.0 -- the CPU counterexample this repair targets. 5.18.0 calls
    # create_causal_mask unconditionally, so the same call must already match.
    if upstream_builds_the_mask_always:
        assert missing_mask_delta < 1e-6, missing_mask_delta
    else:
        assert missing_mask_delta > 0.001, missing_mask_delta
    changed = x.detach().clone()
    changed[:, 3:] += 4
    isolated = model(
        inputs_embeds=changed, position_ids=pos, use_cache=False
    ).last_hidden_state
    torch.testing.assert_close(isolated[:, :3], actual.detach()[:, :3], rtol=0, atol=0)
    changed = x.detach().clone()
    changed[:, 2] += 4
    causal = model(
        inputs_embeds=changed, position_ids=pos, use_cache=False
    ).last_hidden_state
    torch.testing.assert_close(causal[:, :2], actual.detach()[:, :2], rtol=0, atol=0)
    full = model(inputs_embeds=x.detach(), use_cache=False).last_hidden_state
    first = model(inputs_embeds=x.detach()[:, :3], use_cache=True)
    second = model(
        inputs_embeds=x.detach()[:, 3:],
        past_key_values=first.past_key_values,
        use_cache=True,
    )
    torch.testing.assert_close(second.last_hidden_state, full[:, 3:])
    assert second.past_key_values.get_seq_length() == 6
print(
    json.dumps(
        dict(
            status="passed",
            cpu_double_gradients=True,
            packed_isolation=True,
            future_isolation=True,
            cached_decode=True,
        )
    ),
    flush=True,
)
