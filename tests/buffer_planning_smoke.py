"""Real planner/dispatch accounting for nested float and bool buffers."""

import json

import torch

import training_musa_adaptor as adaptor


class Block(torch.nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.proj = torch.nn.Linear(8, 8, bias=False)
        self.register_buffer("state", torch.ones(1024, dtype=dtype), persistent=False)

    def forward(self, x):
        return self.proj(x) + self.state.float().mean()


class Model(torch.nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.block = Block(dtype)
        self.all_tied_weights_keys = {}

    def forward(self, x):
        return self.block(x)


def main():
    adaptor.install()
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        raise SystemExit(77)
    from accelerate import dispatch_model
    from accelerate.utils.modeling import dtype_byte_size, infer_auto_device_map
    from transformers.integrations.accelerate import infer_auto_device_map as hf_plan

    assert dtype_byte_size(torch.bool) == 1
    records = []
    for planner in (hf_plan, infer_auto_device_map):
        for dtype in (torch.float32, torch.bool):
            for no_split in ([], ["Block"]):
                model = Model(dtype).eval()
                x = torch.ones(1, 8)
                expected = model(x).detach()
                identities = {n: id(t) for n, t in model.named_buffers()}
                state = torch.get_rng_state()
                mapping = planner(
                    model,
                    max_memory={0: 512, "cpu": 100000},
                    no_split_module_classes=no_split,
                )
                assert identities == {n: id(t) for n, t in model.named_buffers()}
                assert torch.equal(state, torch.get_rng_state())
                loaded = dispatch_model(model, device_map=mapping)
                device = "musa:0" if any(v == 0 for v in mapping.values()) else "cpu"
                actual = loaded(x.to(device)).detach().cpu()
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
                used = sum(
                    t.numel() * t.element_size()
                    for t in list(loaded.parameters()) + list(loaded.buffers())
                    if t.device.type == "musa"
                )
                assert used <= 512
                records.append(
                    {
                        "planner": planner.__module__,
                        "dtype": str(dtype),
                        "no_split": no_split,
                        "gpu_bytes": used,
                    }
                )
            try:
                planner(
                    Model(dtype),
                    max_memory={0: 128, "cpu": 128},
                    no_split_module_classes=[],
                )
            except ValueError as error:
                assert "Non-persistent buffer" in str(error)
            else:
                raise AssertionError("infeasible nonpersistent buffer accepted")
    print(
        json.dumps(
            {"cases": len(records), "budget_and_forward": True, "records": records}
        )
    )


if __name__ == "__main__":
    main()
