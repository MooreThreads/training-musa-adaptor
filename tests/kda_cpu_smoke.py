"""Run explicitly: python tests/kda_cpu_smoke.py (real HF/FLA CPU dispatch)."""

import json

import torch

import training_musa_adaptor as tma


def reference(q, k, v, g, beta, initial):
    q, k, v, g, beta = [x.double() for x in (q, k, v, g, beta)]
    q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6)
    k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    q = q * q.size(-1) ** -0.5
    state = initial.double()
    outputs = []
    for i in range(q.size(1)):
        state = state * g[:, i].exp().unsqueeze(-1)
        correction = v[:, i] - (state * k[:, i].unsqueeze(-1)).sum(-2)
        correction = correction * beta[:, i].unsqueeze(-1)
        state = state + k[:, i].unsqueeze(-1) * correction.unsqueeze(-2)
        outputs.append((state * q[:, i].unsqueeze(-1)).sum(-2))
    return torch.stack(outputs, 1), state


def main():
    tma.install()
    from transformers.models.glm5_next.modeling_glm5_next import (
        chunk_kimi_delta_attention,
        recurrent_kimi_delta_attention,
    )

    rows = []
    for function in (chunk_kimi_delta_attention, recurrent_kimi_delta_attention):
        for length in (1, 7, 65):
            torch.manual_seed(321)
            shape = (2, length, 2, 8)
            data = [torch.randn(shape) * 0.1 for _ in range(3)]
            data += [-torch.rand(shape) * 0.05, torch.rand(shape[:-1])]
            data += [torch.randn(2, 2, 8, 8) * 0.01]
            actual_inputs = [x.clone().requires_grad_() for x in data]
            ref_inputs = [x.double().requires_grad_() for x in data]
            q, k, v, g, beta, initial = actual_inputs
            actual = function(
                q,
                k,
                v,
                g=g,
                beta=beta,
                initial_state=initial,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )
            expected = reference(*ref_inputs)
            for out, ref in zip(actual, expected, strict=True):
                torch.testing.assert_close(out.double(), ref, atol=3e-6, rtol=3e-5)
            probes = [torch.randn_like(out) for out in actual]
            loss = sum(
                (out * probe).sum() for out, probe in zip(actual, probes, strict=True)
            )
            ref_loss = sum(
                (out * probe.double()).sum()
                for out, probe in zip(expected, probes, strict=True)
            )
            grads = torch.autograd.grad(loss, actual_inputs)
            ref_grads = torch.autograd.grad(ref_loss, ref_inputs)
            for grad, ref in zip(grads, ref_grads, strict=True):
                torch.testing.assert_close(grad.double(), ref, atol=1e-5, rtol=2e-4)
            rows.append(
                {
                    "function": (
                        function.__name__
                        if hasattr(function, "__name__")
                        else function.kernel_layer_name
                    ),
                    "length": length,
                    "max_output_error": (actual[0].double() - expected[0])
                    .abs()
                    .max()
                    .item(),
                    "max_gradient_error": max(
                        (a.double() - b).abs().max().item()
                        for a, b in zip(grads, ref_grads, strict=True)
                    ),
                }
            )
    # Real accelerator calls must still reach the installed FLA implementation.
    from fla.ops.kda import chunk_kda, fused_recurrent_kda

    for wrapped, native in (
        (chunk_kimi_delta_attention, chunk_kda),
        (recurrent_kimi_delta_attention, fused_recurrent_kda),
    ):
        tensors = [x.detach().to("musa") for x in data]
        q, k, v, g, beta, state = tensors
        options = dict(
            g=g,
            beta=beta,
            initial_state=state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        actual = wrapped(q, k, v, **options)
        expected = native(q, k, v, **options)
        for out, ref in zip(actual, expected, strict=True):
            torch.testing.assert_close(out, ref, rtol=0, atol=0)
        rows.append(
            {
                "device": "musa",
                "function": native.__name__,
                "native_output_and_state_exact": True,
            }
        )
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
