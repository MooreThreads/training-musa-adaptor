"""Independent sink attention reference for dense/packed BF16 MUSA training."""

import json
from unittest.mock import Mock

import torch

import training_musa_adaptor as tma


def reference(q, k, v, sink, causal, window):
    # Inputs use [tokens, heads, width]; independent CPU double attention.
    k = k.repeat_interleave(q.shape[1] // k.shape[1], dim=1)
    v = v.repeat_interleave(q.shape[1] // v.shape[1], dim=1)
    scores = (
        q.transpose(0, 1) @ k.transpose(0, 1).transpose(-2, -1) / q.shape[-1] ** 0.5
    )
    row = torch.arange(q.shape[0])[:, None] + k.shape[0] - q.shape[0]
    col = torch.arange(k.shape[0])[None, :]
    allowed = torch.ones_like(row + col, dtype=torch.bool)
    if causal:
        allowed &= col <= row
    if window[0] >= 0:
        allowed &= col >= row - window[0]
    if window[1] >= 0:
        allowed &= col <= row + window[1]
    scores = scores.masked_fill(~allowed, -float("inf"))
    scores = torch.cat([scores, sink[:, None, None].expand(-1, q.shape[0], 1)], dim=-1)
    return (scores.softmax(-1)[..., :-1] @ v.transpose(0, 1)).transpose(0, 1)


def check_bf16(actual, reference):
    # A full FP64 dot/softmax differs from native BF16 kernels near zero.
    # Bound max error by one BF16 epsilon at the reference tensor's scale;
    # additionally verify native forward is bitwise unchanged below.
    error = (actual.detach().cpu().double() - reference.detach()).abs().max()
    bound = torch.finfo(torch.bfloat16).eps * reference.detach().abs().max()
    assert error <= bound, (error.item(), bound.item())
    return error.item()


def main():
    tma.install()
    from mate import flash_attn_varlen_func

    torch.manual_seed(821)
    torch.backends.mudnn.allow_tf32 = False
    cases = []
    for packed, groups, window, sink_only in [
        (False, 1, (-1, -1), False),
        (True, 2, (-1, -1), False),
        (False, 1, (2, 0), False),
        (False, 1, (-1, -1), True),
        (True, 1, (-1, -1), True),
    ]:
        lengths = [3, 4] if packed else [4, 4]
        total = sum(lengths)
        shape = (total, 4, 64) if packed else (2, 4, 4, 64)
        kv_shape = (*shape[:-2], 4 // groups, 64)
        cpu = [
            torch.randn(s).to(torch.bfloat16).double()
            for s in (shape, kv_shape, kv_shape)
        ]
        cpu.append(torch.tensor([0.2, -0.4, 1.0, -1.0], dtype=torch.bfloat16).double())
        cpu = [x.requires_grad_() for x in cpu]
        musa = [
            x.detach()
            .to("musa", dtype=torch.bfloat16)
            .requires_grad_(not sink_only or i == 3)
            for i, x in enumerate(cpu)
        ]
        expected_parts = []
        cursor = 0
        for batch, length in enumerate(lengths):
            parts = [
                x[cursor : cursor + length] if packed else x[batch] for x in cpu[:3]
            ]
            expected_parts.append(reference(*parts, cpu[3], True, window))
            cursor += length
        expected = torch.cat(expected_parts) if packed else torch.stack(expected_parts)
        options = dict(causal=True, window_size=window, learnable_sink=musa[3])
        if packed:
            cu = torch.tensor([0, 3, 7], device="musa", dtype=torch.int32)
            options.update(
                cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=4, max_seqlen_k=4
            )
        state = torch.musa.get_rng_state().clone()
        actual = flash_attn_varlen_func(*musa[:3], **options)
        assert torch.equal(state, torch.musa.get_rng_state())
        with torch.no_grad():
            native = flash_attn_varlen_func.__wrapped__(*musa[:3], **options)
        assert torch.equal(actual, native)
        forward_error = check_bf16(actual, expected)
        # sum() supplies a zero-stride gradient, also testing native bwd layout.
        expected.sum().backward()
        actual.sum().backward()
        for i, (got, ref) in enumerate(zip(musa, cpu, strict=True)):
            if sink_only and i < 3:
                assert got.grad is None
                continue
            assert got.grad is not None
            check_bf16(got.grad, ref.grad)
        cases.append(
            dict(
                packed=packed,
                groups=groups,
                window=window,
                sink_only=sink_only,
                sink_gradient=musa[3].grad.cpu().float().tolist(),
                forward_error=forward_error,
            )
        )
    from training_musa_adaptor.patches.mate import replace_sink_gradient

    original = Mock(return_value=object())
    guarded = replace_sink_gradient(original)
    for extra in (
        dict(return_softmax_lse=True),
        dict(cp_world_size=2),
        dict(softcap=0.5),
    ):
        assert (
            guarded(*musa[:3], learnable_sink=musa[3], **extra) is original.return_value
        )
    assert original.call_count == 3
    print(
        json.dumps(dict(status="passed", cases=cases, delegation_cases=3)), flush=True
    )


if __name__ == "__main__":
    main()
