"""Independent values/gradients for wider-V HF FlashAttention inputs."""

import json
from types import SimpleNamespace

import torch

import training_musa_adaptor as tma


def check(actual, expected):
    error = (actual.detach().cpu().double() - expected.detach()).abs().max()
    bound = torch.finfo(actual.dtype).eps * expected.detach().abs().max() * 2
    assert error <= bound, (error.item(), bound.item())
    return error.item()


def main():
    tma.install()
    from transformers.integrations.flash_attention import flash_attention_forward

    torch.manual_seed(54)
    torch.backends.mudnn.allow_tf32 = False
    rows = []
    for qwidth, vwidth, scale, window, use_sink in [
        (8, 16, None, None, False),
        (8, 32, 0.37, 3, True),
        (192, 128, None, 3, True),
    ]:
        refs = [
            torch.randn(2, 4, 7, qwidth),
            torch.randn(2, 2, 7, qwidth),
            torch.randn(2, 2, 7, vwidth),
        ]
        if use_sink:
            refs.append(torch.randn(4))
        refs = [x.to(torch.bfloat16).double().requires_grad_() for x in refs]
        xs = [
            x.detach().to("musa", dtype=torch.bfloat16).requires_grad_() for x in refs
        ]
        module = SimpleNamespace(
            config=SimpleNamespace(_attn_implementation="flash_attention_3"),
            is_causal=True,
            layer_idx=0,
        )
        state = torch.musa.get_rng_state().clone()
        actual, weights = flash_attention_forward(
            module,
            *xs[:3],
            None,
            scaling=scale,
            sliding_window=window,
            s_aux=xs[3] if use_sink else None,
        )
        assert weights is None
        assert actual.shape == (2, 7, 4, vwidth)
        assert torch.equal(state, torch.musa.get_rng_state())
        q, k, v = refs[:3]
        k = k.repeat_interleave(2, 1)
        v = v.repeat_interleave(2, 1)
        scores = q @ k.transpose(-2, -1) * (qwidth**-0.5 if scale is None else scale)
        row = torch.arange(7)[:, None]
        col = torch.arange(7)[None, :]
        mask = col <= row
        if window is not None:
            mask &= col > row - window
        scores = scores.masked_fill(~mask, -float("inf"))
        if use_sink:
            scores = torch.cat(
                [scores, refs[3].view(1, 4, 1, 1).expand(2, 4, 7, 1)], -1
            )
        probability = scores.softmax(-1)
        if use_sink:
            probability = probability[..., :-1]
        expected = (probability @ v).transpose(1, 2)
        error = check(actual, expected)
        gradient = torch.randn_like(expected).to(torch.bfloat16).double()
        got = torch.autograd.grad(actual, xs, gradient.to("musa", dtype=torch.bfloat16))
        reference = torch.autograd.grad(expected, refs, gradient)
        grad_errors = [check(a, b) for a, b in zip(got, reference, strict=True)]
        rows.append(
            dict(
                qwidth=qwidth,
                vwidth=vwidth,
                scale=scale,
                window=window,
                sink=use_sink,
                forward_error=error,
                gradient_errors=grad_errors,
            )
        )
    print(json.dumps(dict(status="passed", cases=rows)), flush=True)


if __name__ == "__main__":
    main()
