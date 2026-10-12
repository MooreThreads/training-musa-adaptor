"""Real FP8 .dat aliases and disk-offloaded expert execution."""

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import accelerate.utils as utils
import accelerate.utils.modeling as modeling
import accelerate.utils.offload as io
import torch

import training_musa_adaptor as adaptor


def main():
    adaptor.install()
    assert utils.offload_weight is io.offload_weight
    assert modeling.offload_weight is io.offload_weight
    assert utils.load_offloaded_weight is io.load_offloaded_weight
    assert modeling.load_offloaded_weight is io.load_offloaded_weight
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        raise SystemExit(77)
    from accelerate import disk_offload
    from transformers.integrations import finegrained_fp8 as fg

    records = []
    with tempfile.TemporaryDirectory(
        prefix="tma-fp8-dat-", dir="/dev/shm"
    ) as directory:
        root = Path(directory)
        for name in (
            "float8_e4m3fn",
            "float8_e5m2",
            "float8_e4m3fnuz",
            "float8_e5m2fnuz",
            "float8_e8m0fnu",
        ):
            payload = torch.arange(256, dtype=torch.int16).to(torch.uint8).to("musa")
            value = payload.view(getattr(torch, name))
            index = utils.offload_weight(value, name, root, index={})
            restored = modeling.load_offloaded_weight(
                root / (name + ".dat"), index[name]
            )
            assert torch.equal(restored.view(torch.uint8), payload.cpu())
            records.append(name)
        config = SimpleNamespace(
            hidden_size=64,
            intermediate_size=64,
            num_experts=3,
            hidden_act="relu",
            _experts_implementation="batched_mm",
        )
        cls = fg.use_experts_implementation(
            experts_class=fg.FP8Experts,
            experts_interface=fg.ALL_FP8_EXPERTS_FUNCTIONS,
            has_gate=True,
        )
        model = cls(config, block_size=(32, 32), has_gate=True).to("musa")
        torch.manual_seed(731)
        for name, param in model.named_parameters():
            value = (
                torch.rand(param.shape) * 0.1
                if "scale" in name
                else torch.randn(param.shape) * 0.2
            )
            param.data.copy_(value.to(param.dtype).to("musa"))
            param.requires_grad_(False)
        x = torch.randn(4, 64, device="musa", dtype=torch.bfloat16)
        ids = torch.tensor([[0, 1], [2, 3], [1, 1], [3, 3]], device="musa")
        routing = torch.rand(4, 2, device="musa", dtype=torch.bfloat16)
        with torch.no_grad():
            expected = model(x, ids, routing)
        disk_dir = root / "expert"
        disk_offload(
            model, offload_dir=disk_dir, execution_device=torch.device("musa:0")
        )
        assert all(p.device.type == "meta" for p in model.parameters())
        index = json.loads((disk_dir / "index.json").read_text())
        assert index["gate_up_proj"]["dtype"] == "float8_e4m3fn"
        assert index["down_proj"]["dtype"] == "float8_e4m3fn"
        assert all((disk_dir / (key + ".dat")).is_file() for key in index)
        for mode in ("batched_mm", "grouped_mm"):
            config._experts_implementation = mode
            with torch.no_grad():
                actual = model(x, ids, routing)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            assert all(p.device.type == "meta" for p in model.parameters())
        print(
            json.dumps(
                {
                    "formats": records,
                    "all_payload_bits": True,
                    "late_aliases": True,
                    "dat_expert_modes": 2,
                    "meta_after_execution": True,
                    "output_exact": True,
                }
            )
        )


if __name__ == "__main__":
    main()
