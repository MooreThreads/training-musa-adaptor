"""Preserve the native sampler across actual torchada extension activation."""

import os
import sys

import torch
import torch_musa  # noqa: F401

if not torch.musa.is_available():
    raise SystemExit(77)

assert "torchada" not in sys.modules


def sample(dtype, replacement, explicit, api):
    torch.manual_seed(711)
    probability = torch.tensor([[0, 1, 2, 3, 4, 5, 0]], device="musa", dtype=dtype)
    generator = torch.Generator(device="musa").manual_seed(93) if explicit else None
    state_owner = generator if explicit else torch.musa
    state = state_owner.get_state() if explicit else state_owner.get_rng_state()
    kwargs = dict(replacement=replacement, generator=generator)
    if api == "tensor":
        result = probability.multinomial(4, **kwargs)
    elif api == "out":
        output = torch.empty(1, 4, device="musa", dtype=torch.long)
        result = torch.multinomial(probability, 4, out=output, **kwargs)
        assert result is output
    else:
        result = torch.multinomial(probability, 4, **kwargs)
    after = state_owner.get_state() if explicit else state_owner.get_rng_state()
    assert not torch.equal(state, after)
    assert not ((result == 0) | (result == 6)).any()
    if not replacement:
        assert result.unique().numel() == 4
    # State restoration continues the same stream, not merely the same seed.
    saved = after.clone()
    expected = torch.multinomial(probability, 4, **kwargs)
    if explicit:
        generator.set_state(saved)
    else:
        torch.musa.set_rng_state(saved)
    resumed = torch.multinomial(probability, 4, **kwargs)
    assert torch.equal(expected, resumed)
    return result.cpu(), after.cpu()


cases = [
    (dtype, replacement, explicit, api)
    for dtype in (torch.float32, torch.float16, torch.bfloat16, torch.float64)
    for replacement in (False, True)
    for explicit in (False, True)
    for api in ("function", "tensor", "out")
]
baseline = [sample(*case) for case in cases]

# This real import activates the compatibility backend and loads the C++ ops.
import transformers  # noqa: E402,F401
from torchada import _cpp_ops  # noqa: E402

assert _cpp_ops.get_module() is not None
assert "TORCHADA_DISABLE_OP_OVERRIDE_multinomial" not in os.environ
for case, expected in zip(cases, baseline, strict=True):
    actual = sample(*case)
    assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True)), case
print(
    "SAMPLING: 36 native and 12 repaired-double cases retain samples and RNG states after torchada load; state restore passed",
    flush=True,
)
