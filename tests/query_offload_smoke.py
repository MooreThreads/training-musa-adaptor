"""Real child hooks restore only query data and offload it after every read."""

import copy
import tempfile

import torch
import torch_musa  # noqa: F401
from accelerate import cpu_offload, disk_offload

from training_musa_adaptor.patches.transformers.query_offload import (
    replace_eomt_query_read,
)


class QueryModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.query = torch.nn.Embedding(3, 4)

    def forward(
        self,
        pixel_values,
        mask_labels=None,
        class_labels=None,
        patch_offsets=None,
        **kwargs,
    ):
        # Include both source expressions: first frame expand and propagated
        # frame's additive query. Each access must use the current meta weight.
        first = (
            self.query.weight[None, :, :]
            .expand(pixel_values.shape[0], -1, -1)
            .to(pixel_values.device)
        )
        second = self.query.weight[None, :, :].to(pixel_values.device)
        return first + second + pixel_values


def check(dtype):
    torch.manual_seed(191)
    base = QueryModel().to(dtype=dtype)
    cpu_input = torch.randn(2, 3, 4, dtype=dtype, requires_grad=True)
    expected = base(cpu_input)
    expected.sum().backward()
    for offload in ("none", "cpu", "disk"):
        model = copy.deepcopy(base)
        model.zero_grad()
        model.forward = replace_eomt_query_read(QueryModel.forward).__get__(model)
        value = cpu_input.detach().to("musa").requires_grad_()
        with tempfile.TemporaryDirectory() as directory:
            if offload == "none":
                model.to("musa")
            elif offload == "cpu":
                cpu_offload(model, execution_device=torch.device("musa:0"))
            else:
                disk_offload(model, directory, execution_device=torch.device("musa:0"))
            if offload != "none":
                assert model.query.weight.device.type == "meta"
            seen = []
            model.query.register_forward_hook(
                lambda m, a, out, seen=seen: seen.append(out.device.type)
            )
            for _ in range(3):
                if offload == "none":
                    actual = model(value)
                else:
                    with torch.no_grad():
                        actual = model(value)
                torch.testing.assert_close(actual.cpu(), expected.detach())
                if offload != "none":
                    assert model.query.weight.device.type == "meta"
            if offload == "none":
                actual.sum().backward()
                torch.testing.assert_close(value.grad.cpu(), cpu_input.grad)
                torch.testing.assert_close(
                    model.query.weight.grad.cpu(), base.query.weight.grad
                )
                assert not seen
            else:
                assert seen == ["musa"] * 6, seen
            print(
                dtype,
                offload,
                "values, repeated access, hook count and placement PASS",
                flush=True,
            )
    # Reproduce the unchanged upstream failure independently of the patch.
    raw = copy.deepcopy(base)
    cpu_offload(raw, execution_device=torch.device("musa:0"))
    try:
        raw(cpu_input.detach().to("musa"))
    except NotImplementedError as error:
        assert "meta tensor" in str(error)
    else:
        raise AssertionError("unpatched direct weight access unexpectedly succeeded")
    print("native direct-read failure reproduced", flush=True)


if __name__ == "__main__":
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        check(dtype)
