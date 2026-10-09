"""Real-device weighted interpolation against independent CPU FP64 bags."""

import copy
import json
from types import SimpleNamespace

import torch
import torch.nn.functional as F
import torch_musa  # noqa: F401

from training_musa_adaptor.patches.transformers.model_shapes import (
    replace_kimi_position_embedding_bag,
)

if not torch.musa.is_available():
    raise SystemExit(77)


def bags(self, hidden_states, grid_thw, **kwargs):
    return F.embedding_bag(
        grid_thw, self.table, per_sample_weights=self.weights, mode="sum"
    )


def numerical(dtype, neighbors, strided):
    torch.manual_seed(273)
    host_table = torch.randn(13, 7).to(dtype).double().requires_grad_()
    host_weights = torch.randn(9, neighbors).to(dtype).double().requires_grad_()
    indices = torch.randint(13, (9, neighbors))  # repeated neighbors/negative weights
    device_values = []
    for host in (host_table, host_weights):
        value = host.detach().to(device="musa", dtype=dtype)
        if strided:
            value = value.T.contiguous().T
        device_values.append(value.requires_grad_())
    table, weights = device_values
    wrapped = replace_kimi_position_embedding_bag(bags)
    actual = wrapped(
        SimpleNamespace(table=table, weights=weights), table, indices.to("musa")
    )
    expected = F.embedding_bag(
        indices, host_table, per_sample_weights=host_weights, mode="sum"
    )
    torch.testing.assert_close(actual.cpu(), expected.to(dtype))
    grad = torch.randn_like(actual)
    actual.backward(grad)
    expected.backward(grad.cpu().double())
    for device, host in zip(device_values, (host_table, host_weights), strict=True):
        torch.testing.assert_close(device.grad.cpu(), host.grad.to(dtype))
    print(
        json.dumps(
            dict(
                dtype=str(dtype), neighbors=neighbors, strided=strided, status="passed"
            )
        ),
        flush=True,
    )


def module_contract(dtype):
    from transformers.models.kimi_k25.modeling_kimi_k25 import (
        Kimi_K25VisionPositionEmbeddings,
    )

    torch.manual_seed(194)
    cfg = SimpleNamespace(
        hidden_size=8, pos_emb_time=4, pos_emb_height=4, pos_emb_width=4
    )
    cpu = Kimi_K25VisionPositionEmbeddings(cfg).to(dtype)
    with torch.no_grad():
        cpu.position_embeddings.normal_()
    device = copy.deepcopy(cpu).to("musa")
    grid = torch.tensor([[1, 4, 4], [2, 2, 3]])
    host = torch.randn(28, 8).to(dtype).requires_grad_()
    value = host.detach().to("musa").requires_grad_()
    wrapped = replace_kimi_position_embedding_bag(
        Kimi_K25VisionPositionEmbeddings.forward
    )
    actual = wrapped(device, value, grid.to("musa"))
    # CPU half embedding_bag rounds repeated-index gradient accumulation.
    # Use its independent double kernel on the same quantized operands; retain
    # the half output boundary and the original temporal/addition operations.
    from torch.overrides import TorchFunctionMode

    class DoubleBagReference(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if func is F.embedding_bag:
                kw = dict(
                    kwargs, per_sample_weights=kwargs["per_sample_weights"].double()
                )
                return func(args[0], args[1].double(), **kw).to(args[1].dtype)
            return func(*args, **kwargs)

    with DoubleBagReference():
        expected = cpu(host, grid)
    torch.testing.assert_close(actual.cpu(), expected)
    grad = torch.randn_like(actual)
    actual.backward(grad)
    expected.backward(grad.cpu())
    torch.testing.assert_close(value.grad.cpu(), host.grad)
    torch.testing.assert_close(
        device.position_embeddings.grad.cpu(), cpu.position_embeddings.grad
    )
    print(
        "MODULE", dtype, "image/video position outputs and gradients passed", flush=True
    )


if __name__ == "__main__":
    for dtype in (torch.float16, torch.bfloat16):
        for neighbors in (4, 16):
            for strided in (False, True):
                numerical(dtype, neighbors, strided)
        module_contract(dtype)
