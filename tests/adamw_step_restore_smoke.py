"""Counter validation before vendor dispatch and legacy restore under MUSA defaults."""

import copy
from unittest.mock import patch as mock_patch

import torch
from adamw_default_device_smoke import musa_default


def main():
    import torch_musa.optim.fused_adamw as module
    from torch_musa.optim import FusedAdamW

    import training_musa_adaptor as adaptor

    assert adaptor.is_applied("torch-musa.optim.fused-adamw.cpu-step")
    assert adaptor.is_applied("torch-musa.optim.fused-adamw.cpu-step-restore")
    assert adaptor.is_applied("torch-musa.optim.fused-adamw.cpu-step-load")
    parameter = torch.nn.Parameter(torch.ones(3, device="musa"))
    parameter.grad = torch.ones_like(parameter)
    template = FusedAdamW([parameter])
    template._init_group(template.param_groups[0], *[[] for _ in range(6)])
    saved = copy.deepcopy(template.state_dict())
    bad_counters = {
        "double": lambda: torch.zeros((), device="cpu", dtype=torch.float64),
        "empty": lambda: torch.empty(0, device="cpu"),
        "multiple": lambda: torch.zeros(2, device="cpu"),
        "sparse": lambda: torch.zeros(1, device="cpu").to_sparse(),
        "meta": lambda: torch.zeros((), device="meta"),
    }
    for name, create in bad_counters.items():
        optimizer = FusedAdamW([parameter])
        state = copy.deepcopy(saved)
        state["state"][0]["step"] = create()
        if name == "double":
            # Non-fused checkpoints retain dtype in the vendor loading policy.
            state["param_groups"][0]["fused"] = False
        optimizer.load_state_dict(state)
        step = optimizer.state[parameter]["step"]
        before = parameter.detach().clone()
        moments = [
            optimizer.state[parameter][key].clone() for key in ("exp_avg", "exp_avg_sq")
        ]
        with (
            mock_patch.object(
                module,
                "_fused_adamw",
                side_effect=AssertionError("invalid counter reached kernel"),
            ) as scalar_call,
            mock_patch.object(
                module,
                "_fused_adamw_tensor_lr",
                side_effect=AssertionError("invalid counter reached tensor-lr kernel"),
            ) as tensor_call,
        ):
            try:
                optimizer.step()
            except RuntimeError as error:
                assert "single CPU float32 strided tensor" in str(error)
            else:
                raise AssertionError(f"accepted unsafe {name} counter")
            scalar_call.assert_not_called()
            tensor_call.assert_not_called()
        assert optimizer.state[parameter]["step"] is step
        torch.testing.assert_close(parameter, before, atol=0, rtol=0)
        for key, value in zip(("exp_avg", "exp_avg_sq"), moments, strict=True):
            torch.testing.assert_close(
                optimizer.state[parameter][key], value, atol=0, rtol=0
            )
        print("PASS rejected before kernel", name, flush=True)

    class Child(FusedAdamW):
        pass

    for kind in ("context", "global"):
        original_default = torch.get_default_device()
        p = torch.nn.Parameter(torch.arange(1, 5, device="musa", dtype=torch.float32))
        first = Child([p], lr=0.01, weight_decay=0.1)
        for number in range(2):
            p.grad = torch.full_like(p, (number + 1) / 8)
            first.step()
        state = copy.deepcopy(first.state_dict())
        state["state"][0]["step"] = int(state["state"][0]["step"].item())
        resumed_p = torch.nn.Parameter(p.detach().clone())
        resumed = Child([resumed_p], lr=0.01, weight_decay=0.1)
        hooks = []
        resumed.register_load_state_dict_pre_hook(
            lambda opt, state, hooks=hooks: hooks.append("pre")
        )
        resumed.register_load_state_dict_post_hook(
            lambda opt, hooks=hooks: hooks.append("post")
        )
        with musa_default(kind):
            resumed.load_state_dict(state)
            assert hooks == ["pre", "post"]
            assert torch.zeros(()).device.type == "musa"
            assert resumed.state[resumed_p]["step"].device.type == "cpu"
            for number in range(2, 4):
                p.grad = torch.full_like(p, (number + 1) / 8)
                resumed_p.grad = p.grad.clone()
                first.step()
                resumed.step()
                torch.testing.assert_close(resumed_p, p, atol=0, rtol=0)
                for key, value in first.state[p].items():
                    torch.testing.assert_close(
                        resumed.state[resumed_p][key], value, atol=0, rtol=0
                    )
        assert torch.get_default_device() == original_default
        print("PASS legacy integer restore, subclass, hooks, updates", kind, flush=True)


if __name__ == "__main__":
    main()
