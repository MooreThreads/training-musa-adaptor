"""Local on-load FP8 quantization and fresh-process checkpoint recovery."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

import training_musa_adaptor as adaptor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reload")
    parser.add_argument("--architecture", choices=("qwen3", "minimax"), default="qwen3")
    parser.add_argument("--scale-fmt", choices=("float", "ue8m0"), default="float")
    parser.add_argument(
        "--device-map",
        choices=("musa", "auto", "cuda", "index", "split"),
        default="musa",
    )
    parser.add_argument("--offload", choices=("cpu", "disk"))
    args = parser.parse_args()
    device_map = {
        "musa": {"": "musa:0"},
        "auto": "auto",
        "cuda": {"": "cuda:0"},
        "index": {"": 0},
        "split": {
            "model.embed_tokens": "musa:0",
            "model.layers.0": "musa:0",
            "model.layers.1": "musa:1",
            "model.norm": "musa:1",
            "lm_head": "musa:1",
        },
    }[args.device_map]
    adaptor.install()
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        raise SystemExit(77)
    if args.device_map == "split" and torch.musa.device_count() < 2:
        raise SystemExit(77)
    num_layers = 2 if args.device_map == "split" else 1
    from transformers import (
        FineGrainedFP8Config,
        MiniMaxM2Config,
        MiniMaxM2ForCausalLM,
        Qwen3MoeConfig,
        Qwen3MoeForCausalLM,
    )

    config_class, model_class = (
        (MiniMaxM2Config, MiniMaxM2ForCausalLM)
        if args.architecture == "minimax"
        else (Qwen3MoeConfig, Qwen3MoeForCausalLM)
    )
    from transformers.integrations.finegrained_fp8 import FP8Experts, FP8Linear

    ids = torch.tensor([[3, 5, 7, 9], [4, 6, 8, 10]], device="musa")

    def load(path, mode):
        target_map = device_map
        options = {}
        if args.offload:
            target_map = {
                "model.embed_tokens": "musa:0",
                "model.layers.0": args.offload,
                "model.norm": "musa:0",
                "lm_head": "musa:0",
            }
            if args.offload == "disk":
                options["offload_folder"] = Path(path).parent / ("offload-" + mode)
        return model_class.from_pretrained(
            path,
            dtype=torch.bfloat16,
            device_map=target_map,
            experts_implementation=mode,
            local_files_only=True,
            **options,
        ).eval()

    def run(model):
        with torch.no_grad():
            logits = model(ids, use_cache=False).logits
            tokens = model.generate(
                ids,
                max_new_tokens=3,
                do_sample=False,
                pad_token_id=0,
                eos_token_id=None,
            )
        return logits, tokens

    def stored_offload_tensor(model, name):
        from accelerate.utils.offload import OffloadedWeightsLoader, PrefixedDataset

        parts = name.split(".")
        for length in range(len(parts) - 1, -1, -1):
            prefix = ".".join(parts[:length])
            module = model.get_submodule(prefix) if prefix else model
            hook = getattr(module, "_hf_hook", None)
            hooks = list(getattr(hook, "hooks", (hook,)))
            for item in hooks:
                weights = getattr(item, "weights_map", None)
                relative = ".".join(parts[length:])
                if (
                    getattr(item, "offload", False)
                    and weights is not None
                    and relative in weights
                ):
                    if args.offload == "disk":
                        dataset, key = weights, relative
                        while isinstance(dataset, PrefixedDataset):
                            key = dataset.prefix + key
                            dataset = dataset.dataset
                        assert isinstance(dataset, OffloadedWeightsLoader)
                        assert key not in dataset.state_dict, "disk load used CPU cache"
                        info = dataset.index[key]
                        storage = info.get("safetensors_file")
                        if storage is None:
                            storage = Path(dataset.save_folder) / (key + ".dat")
                        assert Path(storage).is_file()
                    return weights[relative]
        raise AssertionError(f"No offload storage found for {name}")

    if args.reload:
        root = Path(args.reload)
        expected = torch.load(root / "expected.pt", weights_only=True)
        meta_counts = {}
        for mode in ("batched_mm", "grouped_mm"):
            model = load(root / "quantized", mode)
            assert (
                sum(p.dtype == torch.float8_e4m3fn for p in model.parameters())
                == 6 * num_layers
            )
            if args.device_map == "split":
                assert {str(p.device) for p in model.parameters()} == {
                    "musa:0",
                    "musa:1",
                }
            logits, tokens = run(model)
            torch.testing.assert_close(logits.cpu(), expected["logits"], rtol=0, atol=0)
            assert torch.equal(tokens.cpu(), expected["tokens"])
            actual = model.state_dict()
            assert actual.keys() == expected["state"].keys()
            meta_keys = [
                key for key, value in actual.items() if value.device.type == "meta"
            ]
            meta_counts[mode] = len(meta_keys)
            if args.offload:
                assert model.hf_device_map["model.layers.0"] == args.offload
                assert meta_keys, "offload did not release device parameters"
            else:
                assert not meta_keys
            for key, value in actual.items():
                if value.device.type == "meta":
                    value = stored_offload_tensor(model, key)
                    if args.offload == "cpu":
                        assert value.device.type == "cpu"

                saved = expected["state"][key]
                assert str(value.dtype) == saved["dtype"]
                assert tuple(value.shape) == saved["shape"]
                assert torch.equal(
                    value.detach().cpu().contiguous().view(-1).view(torch.uint8),
                    saved["bytes"],
                ), key
        print(
            json.dumps(
                {
                    "offload": args.offload,
                    "meta_parameter_counts": meta_counts,
                    "fresh_process": True,
                    "modes": 2,
                    "state_bytes_exact": True,
                    "logits_exact": True,
                    "generation_exact": True,
                }
            )
        )
        return

    torch.manual_seed(901)
    expert_options = (
        {
            "num_local_experts": 4,
            "max_position_embeddings": 128,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": 0,
        }
        if args.architecture == "minimax"
        else {"num_experts": 4, "moe_intermediate_size": 64}
    )
    config = config_class(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=64,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=16,
        num_experts_per_tok=2,
        hidden_act="silu",
        attn_implementation="eager",
        experts_implementation="batched_mm",
        **expert_options,
    )
    with tempfile.TemporaryDirectory(
        prefix="tma-fp8-checkpoint-", dir="/dev/shm"
    ) as temp:
        root = Path(temp)
        source, saved = root / "source", root / "quantized"
        original = model_class(config).to(dtype=torch.bfloat16).eval()
        original.save_pretrained(source)
        quant = FineGrainedFP8Config(
            weight_block_size=(32, 32),
            modules_to_not_convert=["lm_head"],
            scale_fmt=args.scale_fmt,
        )
        model = model_class.from_pretrained(
            source,
            quantization_config=quant,
            dtype=torch.bfloat16,
            device_map=device_map,
            experts_implementation="batched_mm",
            local_files_only=True,
        ).eval()
        counts = {
            "linear": sum(isinstance(m, FP8Linear) for m in model.modules()),
            "expert": sum(isinstance(m, FP8Experts) for m in model.modules()),
            "fp8_weights": sum(
                p.dtype == torch.float8_e4m3fn for p in model.parameters()
            ),
        }
        assert counts == {
            "linear": 4 * num_layers,
            "expert": num_layers,
            "fp8_weights": 6 * num_layers,
        }
        assert not quant.dequantize
        assert any("experts" in key for key in model.config.base_model_tp_plan)
        logits, tokens = run(model)
        assert torch.isfinite(logits).all()
        model.save_pretrained(saved)
        torch.save(
            {
                "logits": logits.cpu(),
                "tokens": tokens.cpu(),
                "state": {
                    k: {
                        "dtype": str(v.dtype),
                        "shape": tuple(v.shape),
                        "bytes": v.detach()
                        .cpu()
                        .contiguous()
                        .view(-1)
                        .view(torch.uint8),
                    }
                    for k, v in model.state_dict().items()
                },
            },
            root / "expected.pt",
        )
        child_arguments = ["--offload", args.offload] if args.offload else []
        result = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--reload",
                str(root),
                "--device-map",
                args.device_map,
                "--architecture",
                args.architecture,
                "--scale-fmt",
                args.scale_fmt,
                *child_arguments,
            ],
            env=os.environ.copy(),
            capture_output=True,
            text=True,
            timeout=240,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert '"state_bytes_exact": true' in result.stdout
        child_result = next(
            json.loads(line)
            for line in reversed(result.stdout.splitlines())
            if line.startswith('{"offload":')
        )

        print(
            json.dumps(
                {
                    "status": "passed",
                    "architecture": args.architecture,
                    "scale_fmt": args.scale_fmt,
                    "counts": counts,
                    "offload": args.offload,
                    "meta_parameter_counts": child_result["meta_parameter_counts"],
                    "device_map": args.device_map,
                    "fresh_process_modes": 2,
                    "state_bytes_exact": True,
                    "generation_exact": True,
                }
            )
        )


if __name__ == "__main__":
    main()
