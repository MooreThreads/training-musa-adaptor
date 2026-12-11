"""Real MUSA Apex bridge, independent update reference and checkpoint continuation."""

import argparse
import json
from pathlib import Path

import torch
import torch_musa  # noqa: F401

import training_musa_adaptor as adaptor


def build(mode, correction):
    from deepspeed.ops.adam import FusedAdam

    parameters = [
        torch.nn.Parameter(torch.linspace(-0.5, 0.75, 33, device="musa", dtype=dtype))
        for dtype in (torch.float32, torch.float16, torch.bfloat16)
    ]
    optimizer = FusedAdam(
        [{"params": [p], "lr": (i + 1) / 64} for i, p in enumerate(parameters)],
        betas=(0.875, 0.96875),
        eps=1 / 1024,
        weight_decay=1 / 16,
        adam_w_mode=bool(mode),
        bias_correction=bool(correction),
    )
    return parameters, optimizer


def gradients(parameters, step):
    return [
        (
            torch.arange(p.numel(), device="cpu", dtype=torch.float32) / 1024
            + (step + 1) / 512
        ).to(p.dtype)
        for p in parameters
    ]


def reference_step(reference, grads, step, mode, correction):
    beta1, beta2 = 0.875, 0.96875
    c1 = (
        torch.tensor(1 - beta1**step, dtype=torch.float32, device="cpu")
        if correction
        else 1
    )
    c2 = (
        torch.tensor(1 - beta2**step, dtype=torch.float32, device="cpu")
        if correction
        else 1
    )
    result = []
    for i, ((p, m, v), gradient) in enumerate(zip(reference, grads, strict=True)):
        g = gradient.float() + (p.float() / 16 if mode == 0 else 0)
        next_m = beta1 * m.float() + (1 - beta1) * g
        next_v = beta2 * v.float() + (1 - beta2) * g.square()
        update = (next_m / c1) / ((next_v / c2).sqrt() + 1 / 1024)
        if mode:
            update = update + p.float() / 16
        result.append(
            (
                (p.float() - (i + 1) / 64 * update).to(p.dtype),
                next_m.to(p.dtype),
                next_v.to(p.dtype),
            )
        )
    return result


def state_values(parameters, optimizer):
    return [
        {
            "p": p.detach().cpu().tolist(),
            "m": optimizer.state[p]["exp_avg"].cpu().tolist(),
            "v": optimizer.state[p]["exp_avg_sq"].cpu().tolist(),
            "step": optimizer.state[p]["step"],
        }
        for p in parameters
    ]


def check_rejections_and_kernel_failure():
    import amp_C

    kernel = amp_C.multi_tensor_adam
    failure = RuntimeError("injected MUSA kernel failure")
    calls = []

    def fail(*args):
        calls.append(args)
        raise failure

    amp_C.multi_tensor_adam = fail
    try:
        parameters, optimizer = build(1, 1)
        p = parameters[0]
        grad = torch.ones_like(p)
        m, v = torch.zeros_like(p), torch.zeros_like(p)
        flag = torch.zeros(1, device=p.device, dtype=torch.int32)
        values = [[grad], [p], [m], [v]]
        hyperparameters = (0.01, 0.9, 0.99, 1e-6, 1, 1, 1, 0.03)
        for invalid in (
            [[], [], [], []],
            [[grad], [p], [], [v]],
            [[grad], [p], [m.double()], [v]],
            [[grad[::2]], [p[::2]], [m[::2]], [v[::2]]],
        ):
            try:
                optimizer.multi_tensor_adam(65536, flag, invalid, *hyperparameters)
            except ValueError:
                pass
            else:
                raise AssertionError("invalid layout reached the kernel")
            assert not calls
        before = p.detach().clone()
        try:
            optimizer.multi_tensor_adam(65536, flag, values, *hyperparameters)
        except RuntimeError as caught:
            assert caught is failure
        else:
            raise AssertionError("native kernel failure was hidden")
        assert len(calls) == 1
        torch.testing.assert_close(p, before, rtol=0, atol=0)
        # Plain torch_musa form: DeepSpeed's CPU accelerator resolution
        # places the dummy overflow flag on CPU; the wrapper must move it
        # next to the tensors instead of rejecting the step, and must leave
        # the caller's flag tensor untouched.
        cpu_flag = torch.zeros(1, dtype=torch.int32)
        try:
            optimizer.multi_tensor_adam(65536, cpu_flag, values, *hyperparameters)
        except RuntimeError as caught:
            assert caught is failure
        else:
            raise AssertionError("cpu-flag call was silently dropped")
        assert len(calls) == 2
        assert cpu_flag.device.type == "cpu"
    finally:
        amp_C.multi_tensor_adam = kernel


def main():
    adaptor.install()
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("full", "resume", "contracts"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    if not torch.musa.is_available():
        raise SystemExit(77)
    args.directory.mkdir(parents=True, exist_ok=True)
    if args.phase == "contracts":
        check_rejections_and_kernel_failure()
        print(json.dumps({"phase": args.phase, "status": "passed"}))
        return
    outputs = {}
    for mode in (0, 1):
        for correction in (0, 1):
            name = f"mode-{mode}-correction-{correction}"
            parameters, optimizer = build(mode, correction)
            pointers = [p.data_ptr() for p in parameters]
            reference = [
                (
                    p.detach().cpu(),
                    torch.zeros_like(p, device="cpu"),
                    torch.zeros_like(p, device="cpu"),
                )
                for p in parameters
            ]
            if args.phase == "resume":
                checkpoint = torch.load(
                    args.directory / f"{name}.pt",
                    map_location="musa",
                    weights_only=True,
                )
                with torch.no_grad():
                    for p, saved in zip(
                        parameters, checkpoint["parameters"], strict=True
                    ):
                        p.copy_(saved)
                optimizer.load_state_dict(checkpoint["optimizer"])
                reference = [
                    (
                        p.detach().cpu(),
                        optimizer.state[p]["exp_avg"].cpu(),
                        optimizer.state[p]["exp_avg_sq"].cpu(),
                    )
                    for p in parameters
                ]
            start = 2 if args.phase == "resume" else 0
            for step in range(start, 5):
                grads = gradients(parameters, step)
                for p, g in zip(parameters, grads, strict=True):
                    p.grad = g.to(p.device)
                token = object()
                calls = []

                def closure(calls=calls, token=token):
                    assert torch.is_grad_enabled()
                    calls.append(True)
                    return token

                assert optimizer.step(closure) is token
                assert calls == [True]
                reference = reference_step(reference, grads, step + 1, mode, correction)
                for p, (pr, mr, vr) in zip(parameters, reference, strict=True):
                    state = optimizer.state[p]
                    assert type(state["step"]) is int and state["step"] == step + 1
                    assert (
                        state["exp_avg"].dtype == p.dtype
                        and state["exp_avg_sq"].dtype == p.dtype
                    )
                    torch.testing.assert_close(p.cpu(), pr)
                    torch.testing.assert_close(state["exp_avg"].cpu(), mr)
                    torch.testing.assert_close(state["exp_avg_sq"].cpu(), vr)
                assert [p.data_ptr() for p in parameters] == pointers
                optimizer.zero_grad()
                assert all(p.grad is None for p in parameters)
                if args.phase == "full" and step == 1:
                    torch.save(
                        {
                            "parameters": [p.detach() for p in parameters],
                            "optimizer": optimizer.state_dict(),
                        },
                        args.directory / f"{name}.pt",
                    )
            outputs[name] = state_values(parameters, optimizer)
    if args.phase == "resume":
        assert outputs == json.loads((args.directory / "full.json").read_text())
    (args.directory / f"{args.phase}.json").write_text(
        json.dumps(outputs, indent=2) + "\n"
    )
    records = {p["id"]: p["status"] for p in adaptor.report()["patches"]}
    assert records["deepspeed.fused-adam.local-musa-apex"] == "applied"
    assert records["deepspeed.fused-adam.local-musa-apex.cpu-op-builder"] == "applied"
    print(
        json.dumps(
            {
                "phase": args.phase,
                "status": "passed",
                "device": torch.musa.get_device_name(0),
            }
        )
    )


if __name__ == "__main__":
    main()
