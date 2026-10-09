"""One physical safetensors weight serves two real tied disk modules."""

import hashlib
import json
import tempfile
from pathlib import Path

import torch
import torch_musa  # noqa: F401
from safetensors.torch import save_file
from transformers.integrations import accelerate as hf

if not torch.musa.is_available():
    raise SystemExit(77)


class TiedModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gain = torch.nn.Parameter(torch.tensor(2.0))
        self.embed = torch.nn.Embedding(4, 3)
        self.head = torch.nn.Linear(3, 4, bias=False)
        self.head.weight = self.embed.weight
        self.all_tied_weights_keys = {"head.weight": "embed.weight"}
        self._skip_keys_device_placement = None
        with torch.no_grad():
            self.embed.weight.copy_(torch.arange(12).reshape(4, 3) / 8)

    def forward(self, tokens):
        return self.head(self.embed(tokens) * self.gain)


model = TiedModel().to("musa").eval()
tokens = torch.tensor([[0, 3], [2, 1]], device="musa")
with torch.no_grad():
    expected = model(tokens)
model.cpu()
model.head.weight = model.embed.weight
with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "canonical.safetensors"
    save_file({"embed.weight": model.embed.weight.detach()}, path)
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    index = {
        "embed.weight": {
            "safetensors_file": str(path),
            "weight_name": "embed.weight",
            "dtype": "float32",
        }
    }
    mapping = {"gain": 0, "embed": "disk", "head": "disk"}
    hf.accelerate_dispatch(model, None, mapping, folder, index, False)
    assert list(index) == ["embed.weight"]
    assert model.hf_device_map == mapping
    assert model.embed.weight.is_meta and model.head.weight.is_meta
    for _ in range(2):
        with torch.no_grad():
            actual = model(tokens)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert model.embed.weight.is_meta and model.head.weight.is_meta
    # Both prefixed loaders find the same canonical file/tensor via the new alias.
    head_loader = model.head._hf_hook.weights_map.dataset
    assert head_loader.index["head.weight"] == head_loader.index["embed.weight"]
    assert head_loader.index["head.weight"]["weight_name"] == "embed.weight"
    assert list(Path(folder).glob("*.safetensors")) == [path]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
print(
    json.dumps(
        dict(status="passed", one_physical_weight=True, repeated_output_equal=True)
    ),
    flush=True,
)
