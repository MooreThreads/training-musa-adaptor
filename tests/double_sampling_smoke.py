"""Exact-double exponential-race reference and fresh-process RNG restore."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch_musa  # noqa: F401

if not torch.musa.is_available():
    raise SystemExit(77)


def resume(path):
    import transformers  # noqa: F401

    payload = torch.load(path, weights_only=True)
    generator = torch.Generator(device="musa")
    generator.set_state(payload["state"])
    result = torch.multinomial(
        payload["probability"].to("musa"), 3, generator=generator
    )
    assert torch.equal(result.cpu(), payload["expected"])
    assert torch.equal(generator.get_state(), payload["after"])
    print("RESUME: fresh-process samples and generator state exact", flush=True)


def check():
    probability = torch.tensor(
        [
            [0.0, 0.125, 0.12500000001, 0.75, 1e-30, 0.5],
            [0.5, 0.0, 0.25, 0.125, 0.0625, 0.12500000001],
        ],
        dtype=torch.float64,
        device="musa",
    )
    generator = torch.Generator(device="musa").manual_seed(931)
    state = generator.get_state().clone()
    noise = torch.empty_like(probability).exponential_(generator=generator)
    after = generator.get_state().clone()
    # NumPy ranking is independent of the repair's CPU torch.topk.
    score = probability.cpu().numpy() / noise.cpu().numpy()
    expected = torch.from_numpy(np.argsort(-score, axis=-1)[:, :3].copy())
    for api in ("function", "tensor", "out"):
        generator.set_state(state)
        if api == "function":
            result = torch.multinomial(probability, 3, generator=generator)
        elif api == "tensor":
            result = probability.multinomial(3, generator=generator)
        else:
            out = torch.empty(probability.shape[0], 3, device="musa", dtype=torch.long)
            result = torch.multinomial(probability, 3, generator=generator, out=out)
            assert result is out
        assert torch.equal(result.cpu(), expected)
        assert torch.equal(generator.get_state(), after)
    # Replacement uses an independent NumPy CDF with device uniform draws.
    generator.set_state(state)
    uniform = torch.rand(
        (probability.shape[0], 4096),
        device="musa",
        dtype=torch.float64,
        generator=generator,
    )
    cdf_after = generator.get_state().clone()
    p = probability.cpu().numpy()
    cdf = np.cumsum(p / p.sum(axis=-1, keepdims=True), axis=-1)
    cdf_expected = torch.from_numpy(
        np.stack(
            [
                np.searchsorted(row, draws, side="right")
                for row, draws in zip(cdf, uniform.cpu().numpy(), strict=True)
            ]
        )
    )
    generator.set_state(state)
    sampled = torch.multinomial(
        probability, 4096, replacement=True, generator=generator
    )
    assert torch.equal(sampled.cpu(), cdf_expected)
    assert torch.equal(generator.get_state(), cdf_after)
    generator.set_state(state)
    one = torch.multinomial(probability, 1, generator=generator)
    assert torch.equal(one.cpu(), expected[:, :1])
    for bad in (
        torch.zeros_like(probability),
        probability.clone().fill_(float("nan")),
        probability.clone().fill_(-1),
    ):
        before = generator.get_state().clone()
        try:
            torch.multinomial(bad, 3, generator=generator)
        except RuntimeError:
            pass
        else:
            raise AssertionError("invalid probability accepted")
        assert torch.equal(before, generator.get_state())
    from unittest.mock import patch

    before = generator.get_state().clone()
    with patch.object(torch.musa, "is_current_stream_capturing", return_value=True):
        try:
            torch.multinomial(probability, 3, generator=generator)
        except RuntimeError as exc:
            assert "eager" in str(exc)
        else:
            raise AssertionError("capture used host selection")
    assert torch.equal(before, generator.get_state())
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "rng.pt"
        torch.save(
            dict(
                probability=probability.cpu(),
                state=state,
                expected=expected,
                after=after,
            ),
            path,
        )
        child = subprocess.run(
            [sys.executable, __file__, "--resume", str(path)],
            env=os.environ.copy(),
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert child.returncode == 0, child.stdout + child.stderr
        print(child.stdout, end="")
    print(
        "DOUBLE: exact rank, 3 APIs, invalid-input RNG and checkpoint passed",
        flush=True,
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        resume(sys.argv[2])
    else:
        check()
