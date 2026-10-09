"""Independent weight/reserve accounting for a real BFS planner."""

import inspect
import json

import torch
import torch_musa  # noqa: F401
from transformers.integrations import accelerate as hf

if not torch.musa.is_available():
    raise SystemExit(77)


class Toy(torch.nn.Module):
    def __init__(self, tied=False):
        super().__init__()
        self.large = torch.nn.Linear(32, 32)
        self.middle = torch.nn.Linear(24, 24)
        self.small = torch.nn.Linear(4, 4)
        self.register_buffer("marker", torch.ones(1, dtype=torch.int64))
        self.all_tied_weights_keys = {}
        self._no_split_modules = {"Linear"}
        if tied:
            self.alias = torch.nn.Linear(4, 4)
            self.alias.weight = self.small.weight
            self.alias.bias = self.small.bias
            self.all_tied_weights_keys = {
                "alias.weight": "small.weight",
                "alias.bias": "small.bias",
            }


def placement(name, mapping):
    parent = max(
        (
            key
            for key in mapping
            if key == "" or name == key or name.startswith(key + ".")
        ),
        key=len,
    )
    return mapping[parent]


for tied in (False, True):
    for cpu_budget in (20000, 6000):
        model = Toy(tied)
        budgets = {0: 6000, "cpu": cpu_budget}
        identities = [(n, id(p), p.data_ptr()) for n, p in model.named_parameters()]
        raw = inspect.unwrap(hf._get_device_map)
        baseline = raw(
            model, device_map="auto", max_memory=dict(budgets), hf_quantizer=None
        )
        assert all(d in ("cpu", "disk") for d in baseline.values())
        actual = hf._get_device_map(
            model, device_map="auto", max_memory=budgets, hf_quantizer=None
        )
        assert 0 in actual.values()
        resident = {0: 0, "cpu": 0, "disk": 0}
        for name, value in list(model.named_parameters()) + list(model.named_buffers()):
            resident[placement(name, actual)] += value.numel() * value.element_size()
        layer_bytes = []
        for name, module in model.named_children():
            devices = {
                placement(name + "." + p, actual) for p, _ in module.named_parameters()
            }
            assert len(devices) == 1  # no-split and tied aliases remain atomic
            size = sum(p.numel() * p.element_size() for p in module.parameters())
            layer_bytes.append((next(iter(devices)), size))
        reserve_gpu = max(
            (size for device, size in layer_bytes if device != 0), default=0
        )
        reserve_cpu = max(
            (size for device, size in layer_bytes if device == "disk"), default=0
        )
        # offload_buffers=False: conservatively count the small buffer on GPU too.
        assert 0 < resident[0] and resident[0] + reserve_gpu + 8 <= budgets[0]
        assert resident["cpu"] + reserve_cpu <= budgets["cpu"]
        if tied:
            assert placement("small.weight", actual) == placement(
                "alias.weight", actual
            )
        assert identities == [
            (n, id(p), p.data_ptr()) for n, p in model.named_parameters()
        ]
        assert all(p.device.type == "cpu" for p in model.parameters())
        assert budgets == {0: 6000, "cpu": cpu_budget}
        print(
            json.dumps(
                dict(
                    tied=tied,
                    budget=budgets,
                    mapping=actual,
                    resident=resident,
                    reserve_gpu=reserve_gpu,
                    reserve_cpu=reserve_cpu,
                    status="passed",
                )
            ),
            flush=True,
        )

# An absent class changes no actual no-split constraint. Verify the balancing
# reserve independently: 80 + 24 parameter bytes, two leaves, mean 52.
small = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(2, 2))
small._no_split_modules = {"AbsentBlock"}
budget = {0: 1000, 1: 1000, "cpu": 2000}
identities = [(id(p), p.data_ptr()) for p in small.parameters()]
assert hf.get_balanced_memory(
    small, max_memory=budget, no_split_module_classes=small._no_split_modules
) == {
    0: 117,
    1: 1000,
    "cpu": 2000,
}  # 104 // 2 + int(1.25 * 52)
assert hf.get_balanced_memory(
    small, max_memory=budget, no_split_module_classes={"AbsentBlock", "Linear"}
) == {
    0: 152,
    1: 1000,
    "cpu": 2000,
}  # 104 // 2 + int(1.25 * 80)
assert hf.get_balanced_memory(
    small, max_memory=budget, no_split_module_classes={"AbsentBlock"}, low_zero=True
) == {0: 0, 1: 1000, "cpu": 2000}
assert budget == {0: 1000, 1: 1000, "cpu": 2000}
assert small._no_split_modules == {"AbsentBlock"}
assert identities == [(id(p), p.data_ptr()) for p in small.parameters()]
print(
    "BALANCE: absent/present blocks, reserve, low-zero and original budgets verified",
    flush=True,
)


class AtomicBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = torch.nn.Linear(32, 32)


class ConstrainedToy(torch.nn.Module):
    def __init__(self, boolean_buffer=False):
        super().__init__()
        self.small = torch.nn.Linear(4, 4)
        self.all_tied_weights_keys = {}
        if boolean_buffer:
            self.register_buffer("mask", torch.ones(1024, dtype=torch.bool))
            self._no_split_modules = {"Linear"}
        else:
            self.block = AtomicBlock()
            self._no_split_modules = {"AtomicBlock"}


for boolean_buffer, limit in ((False, 3000), (True, 600)):
    constrained = ConstrainedToy(boolean_buffer)
    memory = {0: limit, "cpu": limit}
    state = [
        (name, id(t), t.data_ptr())
        for name, t in constrained.state_dict(keep_vars=True).items()
    ]
    native = inspect.unwrap(hf._get_device_map)(
        constrained, device_map="auto", max_memory=dict(memory), hf_quantizer=None
    )
    assert native == {"": "disk"}
    assert (
        hf._get_device_map(
            constrained, device_map="auto", max_memory=memory, hf_quantizer=None
        )
        == native
    )
    assert memory == {0: limit, "cpu": limit}
    assert state == [
        (name, id(t), t.data_ptr())
        for name, t in constrained.state_dict(keep_vars=True).items()
    ]
    if boolean_buffer:
        assert (
            constrained.mask.numel() * constrained.mask.element_size() == 1024 > limit
        )
    else:
        assert (
            sum(t.numel() * t.element_size() for t in constrained.block.parameters())
            == 4224
            > limit
        )
print(
    "BUDGET REJECTION: oversized atomic block and byte-sized bool buffer remain all-disk",
    flush=True,
)
