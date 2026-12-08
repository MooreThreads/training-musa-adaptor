"""Single-device save/reload plus real mixed-device dispatch without map fabrication."""

import argparse
import json
import tempfile
from pathlib import Path

import torch
import torch_musa  # noqa: F401

import training_musa_adaptor as adaptor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--expected-patch", default="transformers.loading.single-device-map-metadata"
    )
    args = parser.parse_args()
    from transformers import BertConfig, BertModel

    if not torch.musa.is_available():
        raise SystemExit(77)
    torch.manual_seed(491)
    torch.backends.mudnn.allow_tf32 = False
    config = BertConfig(
        vocab_size=31,
        hidden_size=16,
        num_attention_heads=2,
        intermediate_size=24,
        num_hidden_layers=2,
    )
    config._attn_implementation = "eager"
    model = BertModel(config).eval()
    ids = torch.tensor([[1, 2, 3]], device="cpu")
    with torch.no_grad():
        expected = model(ids).last_hidden_state
    checks = []
    with tempfile.TemporaryDirectory() as directory:
        model.save_pretrained(directory)
        for mapping in ({"": "cpu"}, {"": "musa:0"}, {"": 0}, "auto"):
            kwargs = {"max_memory": {"cpu": 1000000}} if mapping == "auto" else {}
            loaded = BertModel.from_pretrained(
                directory, device_map=mapping, **kwargs
            ).eval()
            assert loaded.hf_device_map == (
                {"": "cpu"} if mapping == "auto" else mapping
            )
            assert not any(hasattr(module, "_hf_hook") for module in loaded.modules())
            target = "cpu" if mapping == "auto" or mapping == {"": "cpu"} else "musa:0"
            assert all(str(p.device) == target for p in loaded.parameters())
            with torch.no_grad():
                actual = loaded(ids.to(target)).last_hidden_state.cpu()
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
            copy = Path(directory) / f"copy-{len(checks)}"
            loaded.save_pretrained(copy)
            reloaded, info = BertModel.from_pretrained(
                copy,
                device_map={"": "cpu"},
                attn_implementation="eager",
                output_loading_info=True,
            )
            assert reloaded.hf_device_map == {"": "cpu"}
            assert not info["missing_keys"] and not info["unexpected_keys"]
            with torch.no_grad():
                torch.testing.assert_close(
                    reloaded(ids).last_hidden_state, expected, rtol=0, atol=0
                )
            checks.append(str(mapping))
        mapping = {
            "embeddings": 0,
            "encoder.layer.0": "cpu",
            "encoder.layer.1": 0,
            "pooler": 0,
        }
        mixed = BertModel.from_pretrained(directory, device_map=mapping).eval()
        assert mixed.hf_device_map == mapping
        assert any(hasattr(module, "_hf_hook") for module in mixed.modules())
        with torch.no_grad():
            torch.testing.assert_close(
                mixed(ids.to("musa:0")).last_hidden_state.cpu(),
                expected,
                rtol=1e-5,
                atol=1e-6,
            )
        assert all(p.device.type == "meta" for p in mixed.encoder.layer[0].parameters())
        checks.append("actual CPU/MUSA dispatch")
    states = {row["id"]: row["status"] for row in adaptor.report()["patches"]}
    assert states[args.expected_patch] == "applied"
    print(
        json.dumps(
            {
                "status": "passed",
                "checks": checks,
                "device": torch.musa.get_device_name(0),
            }
        )
    )


if __name__ == "__main__":
    main()
