"""Explicit MUSA KDA precision, state, gradient and specialization regression."""

import json

import torch
from kda_cpu_smoke import reference

import training_musa_adaptor as adaptor


def main():
    adaptor.install()
    from fla.ops.kda import chunk_kda

    torch.backends.mudnn.allow_tf32 = False
    rows = []
    for length in (7, 65):
        torch.manual_seed(917)
        shape = (1, length, 2, 16)
        data = [torch.randn(shape) * 0.2 for _ in range(3)]
        data += [-torch.rand(shape) * 0.1, torch.rand(shape[:-1])]
        data += [torch.randn(1, 2, 16, 16) * 0.1]
        cpu = [x.double().requires_grad_() for x in data]
        musa = [x.to("musa").requires_grad_() for x in data]
        expected = reference(*cpu)

        def run(values):
            return chunk_kda(
                *values[:3],
                g=values[3],
                beta=values[4],
                initial_state=values[5],
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )

        actual = run(musa)
        for out, ref in zip(actual, expected, strict=True):
            torch.testing.assert_close(out.cpu().double(), ref, atol=1e-6, rtol=1e-5)
        probes = [torch.randn_like(out, device="cpu") for out in actual]
        loss = sum(
            (out * probe.to("musa")).sum()
            for out, probe in zip(actual, probes, strict=True)
        )
        ref_loss = sum(
            (out * probe.double()).sum()
            for out, probe in zip(expected, probes, strict=True)
        )
        grads = torch.autograd.grad(loss, musa)
        ref_grads = torch.autograd.grad(ref_loss, cpu)
        for name, grad, ref in zip(
            ("q", "k", "v", "g", "beta", "initial"), grads, ref_grads, strict=True
        ):
            torch.testing.assert_close(
                grad.cpu().double(),
                ref,
                atol=1e-5,
                rtol=1e-4,
                msg=lambda msg, name=name: f"{name}: {msg}",
            )
        with torch.no_grad():
            torch.backends.mudnn.allow_tf32 = True
            native = run(musa)
            torch.backends.mudnn.allow_tf32 = False
            restored = run(musa)
        for out, ref in zip(restored, actual, strict=True):
            torch.testing.assert_close(out, ref, atol=0, rtol=0)
        rows.append(
            dict(
                length=length,
                output_error=(actual[0].cpu().double() - expected[0])
                .abs()
                .max()
                .item(),
                state_error=(actual[1].cpu().double() - expected[1]).abs().max().item(),
                gradient_error=max(
                    (g.cpu().double() - r).abs().max().item()
                    for g, r in zip(grads, ref_grads, strict=True)
                ),
                native_output_error=(native[0].cpu().double() - expected[0])
                .abs()
                .max()
                .item(),
                precision_cache_restored=True,
            )
        )
        print(json.dumps(rows[-1]), flush=True)
    records = {row["id"]: row["status"] for row in adaptor.report()["patches"]}
    assert records["triton.fla.fp32-chunk-ieee"] == "applied"
    print(json.dumps({"status": "passed", "cases": rows}, indent=2))


if __name__ == "__main__":
    main()
