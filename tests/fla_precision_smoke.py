"""Real fp32 chunk/recurrent gradients and cache policy on the audited MUSA stack."""

import json

import torch
import torch_musa  # noqa: F401

import training_musa_adaptor as adaptor


def main():
    if not torch.musa.is_available():
        raise SystemExit(77)
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from transformers.models.qwen4_exp.modeling_qwen4_exp import (
        torch_recurrent_gated_delta_rule,
    )

    torch.backends.mudnn.allow_tf32 = False
    torch.manual_seed(836)
    rows = []
    for length in (7, 65):
        shape = (1, length, 2, 16)
        q, k, v = [torch.randn(shape, device="cpu") * 0.2 for _ in range(3)]
        g = -torch.rand(shape[:-1], device="cpu") * 0.3
        beta = torch.rand(shape[:-1], device="cpu")
        h0 = torch.randn(1, 2, 16, 16, device="cpu") * 0.1
        cpu = [x.detach().requires_grad_() for x in (q, k, v, g, beta, h0)]
        musa = [x.detach().to("musa").requires_grad_() for x in cpu]
        expected = torch_recurrent_gated_delta_rule(
            *cpu[:3],
            g=cpu[3],
            beta=cpu[4],
            initial_state=cpu[5],
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        actual = chunk_gated_delta_rule(
            *musa[:3],
            g=musa[3],
            beta=musa[4],
            initial_state=musa[5],
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            chunk_size=64,
        )
        for a, b in zip(actual, expected, strict=True):
            torch.testing.assert_close(a.cpu(), b, rtol=1e-5, atol=1e-6)
        for result in (actual, expected):
            (result[0].square().sum() + result[1].square().sum()).backward()
        for name, a, b in zip(
            ("q", "k", "v", "g", "beta", "state"), musa, cpu, strict=True
        ):
            torch.testing.assert_close(
                a.grad.cpu(),
                b.grad,
                rtol=1e-4,
                atol=1e-5,
                msg=lambda msg, name=name: f"{name}: {msg}",
            )
        rows.append(
            {
                "length": length,
                "output_max_abs": float((actual[0].cpu() - expected[0]).abs().max()),
                "gradient_max_abs": max(
                    float((a.grad.cpu() - b.grad).abs().max())
                    for a, b in zip(musa, cpu, strict=True)
                ),
            }
        )
        # Return to native precision, then back: the IEEE cache entry must not
        # be contaminated by the native TF32 specialization.
        with torch.no_grad():
            torch.backends.mudnn.allow_tf32 = True
            chunk_gated_delta_rule(
                *musa[:3],
                g=musa[3],
                beta=musa[4],
                initial_state=musa[5],
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )
            torch.backends.mudnn.allow_tf32 = False
            restored = chunk_gated_delta_rule(
                *musa[:3],
                g=musa[3],
                beta=musa[4],
                initial_state=musa[5],
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )
        for a, b in zip(restored, actual, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    records = {row["id"]: row["status"] for row in adaptor.report()["patches"]}
    # Exactly one precision variant applies on any audited stack: the applied
    # id tracks the torch_musa release line (base 2.7.1 / torch29 / torch213).
    assert (
        sum(
            records[patch_id] == "applied"
            for patch_id in (
                "triton.fla.fp32-chunk-ieee",
                "triton.fla.fp32-chunk-ieee.torch29",
                "triton.fla.fp32-chunk-ieee.torch213",
            )
        )
        == 1
    )
    print(
        json.dumps(
            {
                "status": "passed",
                "device": torch.musa.get_device_name(0),
                "cases": rows,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
