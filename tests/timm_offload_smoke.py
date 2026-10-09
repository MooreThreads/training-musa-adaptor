"""Real Timm dispatch lifecycle and unchanged offload parameter placement."""

import json

import torch
import torch_musa  # noqa: F401
from accelerate import dispatch_model
from accelerate.hooks import remove_hook_from_module
from transformers import TimmWrapperConfig, TimmWrapperForImageClassification
from transformers.modeling_utils import ModuleUtilsMixin

if not torch.musa.is_available():
    raise SystemExit(77)
torch.manual_seed(73)
model = TimmWrapperForImageClassification(
    TimmWrapperConfig(architecture="resnet18", num_labels=3)
).eval()
assert model.device.type == "cpu"
model.to("musa")
pixels = torch.randn(2, 3, 32, 32, device="musa")
with torch.no_grad():
    expected = model(pixels).logits
model.cpu()
placement = {
    f"timm_model.{name}": ("cpu" if name == "conv1" else 0)
    for name, _ in model.timm_model.named_children()
}
dispatch_model(model, device_map=placement)
assert next(model.parameters()).device.type == "meta"
assert ModuleUtilsMixin.device.fget(model).type == "meta"
assert model.device == pixels.device
assert model.hf_device_map == placement
for _ in range(2):
    with torch.no_grad():
        actual = model(pixels).logits
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert model.timm_model.conv1.weight.device.type == "meta"
    assert model.hf_device_map == placement
remove_hook_from_module(model, recurse=True)
assert not hasattr(model, "_hf_hook")
assert not any(p.is_meta for p in model.parameters())
assert model.device == next(model.parameters()).device
model.to("musa")
with torch.no_grad():
    torch.testing.assert_close(model(pixels).logits, expected, rtol=0, atol=0)
model.to("meta")
assert model.device.type == "meta"
print(
    json.dumps(
        dict(
            status="passed",
            architecture="resnet18",
            repeated_forward=True,
            unhooked_meta_preserved=True,
        )
    ),
    flush=True,
)
