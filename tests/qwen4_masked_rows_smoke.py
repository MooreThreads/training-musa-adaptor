"""MUSA masked-row output/gradient reference and unchanged dropout RNG."""

import inspect
import json
from types import SimpleNamespace

import torch
import torch_musa  # noqa: F401

from training_musa_adaptor.patches.transformers.model_shapes import (
    replace_qwen4_eager_masked_rows,
)


def reference(query, key, value, mask, scaling):
    # Select valid rows explicitly rather than sanitizing the softmax input.
    # Keep matmuls batched: per-row low-precision matvec backward adds a
    # rounding boundary for each row, unlike the original batched GEMM.
    groups = query.shape[1] // key.shape[1]
    keys = key.repeat_interleave(groups, dim=1)
    values = value.repeat_interleave(groups, dim=1)
    scores = query @ keys.transpose(-1, -2) * scaling + mask
    blocked = torch.isneginf(mask).all(-1).expand(scores.shape[:-1]).flatten()
    rows = []
    for row, excluded in zip(scores.flatten(0, -2), blocked, strict=True):
        if bool(excluded):
            rows.append(torch.zeros_like(row))
        else:
            rows.append(row.softmax(-1, dtype=torch.float32).to(query.dtype))
    probabilities = torch.stack(rows).reshape(scores.shape)
    return (probabilities @ values).transpose(1, 2).contiguous(), probabilities


def main():
    if not torch.musa.is_available():
        raise SystemExit(77)
    from transformers.models.qwen4_exp.modeling_qwen4_exp import eager_attention_forward

    original = inspect.unwrap(eager_attention_forward)
    wrapped = replace_qwen4_eager_masked_rows(original)
    torch.backends.mudnn.allow_tf32 = False
    torch.manual_seed(815)
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        cpu = [
            torch.randn(shape, device="cpu", dtype=dtype).requires_grad_()
            for shape in ((2, 4, 3, 4), (2, 2, 5, 4), (2, 2, 5, 4))
        ]
        musa = [x.detach().to("musa").requires_grad_() for x in cpu]
        mask = torch.zeros(2, 1, 3, 5, device="cpu", dtype=dtype)
        mask[0, :, 0, :] = -torch.inf
        mask[1, :, 1, 3:] = -torch.inf
        mask[1, :, 2, :] = torch.finfo(dtype).min  # finite minima are not rewritten
        owner = SimpleNamespace(num_key_value_groups=2, training=False)
        expected = reference(*cpu, mask, 0.5)
        actual = wrapped(owner, *musa, mask.to("musa"), scaling=0.5)
        for a, b in zip(actual, expected, strict=True):
            torch.testing.assert_close(a.cpu(), b)
        assert torch.count_nonzero(actual[0][0, 0]) == 0
        assert torch.count_nonzero(actual[1][0, :, 0]) == 0
        for result in (actual, expected):
            (result[0].square().sum() + result[1].square().sum()).backward()
        for label, a, b in zip(("query", "key", "value"), musa, cpu, strict=True):
            torch.testing.assert_close(
                a.grad.cpu(),
                b.grad,
                msg=lambda message, dtype=dtype, label=label: f"{dtype} {label}: {message}",
            )
        assert torch.count_nonzero(musa[0].grad[0, :, 0]) == 0
        all_blocked = torch.full_like(mask, -torch.inf).to("musa")
        zero_out, zero_weights = wrapped(owner, *musa, all_blocked, scaling=0.5)
        assert (
            torch.count_nonzero(zero_out) == 0
            and torch.count_nonzero(zero_weights) == 0
        )
        zero_grads = torch.autograd.grad(zero_out.sum() + zero_weights.sum(), musa)
        assert all(torch.count_nonzero(grad) == 0 for grad in zero_grads)
        # No-mask path stays bitwise equal to the original native operation.
        direct = original(owner, *musa, None, scaling=0.5)
        delegated = wrapped(owner, *musa, None, scaling=0.5)
        for a, b in zip(direct, delegated, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    # Dropout uses the same native call, shape, dtype and RNG advancement.
    q, k, v = [x.detach().float().to("musa") for x in cpu]
    mask = mask.float().to("musa")
    owner.training = True
    rng = torch.musa.get_rng_state()
    actual_out, actual_weights = wrapped(
        owner, q, k, v, mask, scaling=0.5, dropout=0.25
    )
    after = torch.musa.get_rng_state()
    _, weights = reference(q.cpu(), k.cpu(), v.cpu(), mask.cpu(), 0.5)
    torch.musa.set_rng_state(rng)
    expected_weights = torch.nn.functional.dropout(
        weights.to("musa"), p=0.25, training=True
    )
    assert torch.equal(torch.musa.get_rng_state(), after)
    torch.testing.assert_close(actual_weights, expected_weights)
    expected_out = (
        (expected_weights @ v.repeat_interleave(2, dim=1)).transpose(1, 2).contiguous()
    )
    torch.testing.assert_close(actual_out, expected_out)
    # A nonfinite value in an unblocked query remains visible.
    q[1, 0, 0, 0] = torch.nan
    owner.training = False
    invalid, _ = wrapped(owner, q, k, v, mask, scaling=0.5)
    assert torch.isnan(invalid[1, 0, 0]).any()
    print(
        json.dumps(
            {
                "status": "passed",
                "dtypes": ["float32", "float16", "bfloat16"],
                "device": torch.musa.get_device_name(0),
            }
        )
    )


if __name__ == "__main__":
    main()
