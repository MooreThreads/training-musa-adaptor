"""Native and adapted sampler checks for reported versus actual MUSA defaults."""

import argparse
import json
import os

parser = argparse.ArgumentParser()
parser.add_argument(
    "mode", choices=("native", "torch", "accelerate", "both", "vendor_hook")
)
args = parser.parse_args()
os.environ["TRAINING_MUSA_ADAPTOR_AUTOLOAD"] = "0"

import torch

if not hasattr(torch, "musa") or not torch.musa.is_available():
    raise SystemExit(77)
if args.mode == "vendor_hook":
    # Reproduce the vendor's getter-only override without importing unrelated
    # Transformer Engine state. This is the review-reported import boundary.
    import ast
    import importlib.util

    # Locate the installed package source without executing it. The entry
    # installs the module-level getter helper defined beside it in the
    # 2.13.0+2f2df9fb fork layout, so both definitions must be extracted.
    source = importlib.util.find_spec("transformer_engine").origin
    namespace = {"torch": torch}
    wanted = {"patch_after_import_torch", "_get_available_device_type"}
    functions = [
        node
        for node in ast.parse(open(source).read()).body
        if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    exec(
        compile(ast.Module(body=functions, type_ignores=[]), source, "exec"),
        namespace,
    )
    namespace["patch_after_import_torch"]()
if args.mode != "native":
    import training_musa_adaptor as tma

    names = {
        "torch": "torch.random-sampler.musa-cpu-generator",
        "accelerate": "accelerate",
        "both": "accelerate,torch.random-sampler.musa-cpu-generator",
        "vendor_hook": "accelerate",
    }
    os.environ["TRAINING_MUSA_ADAPTOR_ONLY"] = names[args.mode]
    tma.install()

from accelerate.data_loader import SeedableRandomSampler

native_getter = torch.get_default_device
records = []
for factory in ("cpu", "musa"):
    for replacement in (False, True):
        sampler = SeedableRandomSampler(
            range(17), data_seed=1234, replacement=replacement
        )
        for epoch in (0, 1):
            sampler.set_epoch(epoch)
            torch.set_default_device(factory)
            # This is the audited TE getter override, without importing unrelated
            # TE patches. It reports MUSA even while factories are still on CPU.
            torch.get_default_device = (
                (lambda: torch.device("musa")) if factory == "cpu" else native_getter
            )
            expected_error = args.mode == "native" and factory == "cpu"
            try:
                actual = list(sampler)
            except RuntimeError as exc:
                if not expected_error:
                    raise
                assert (
                    "generator" in str(exc) and "cpu" in str(exc) and "musa" in str(exc)
                )
                records.append(
                    {
                        "factory": factory,
                        "epoch": epoch,
                        "replacement": replacement,
                        "expected_error": str(exc),
                    }
                )
                continue
            finally:
                torch.get_default_device = native_getter
                torch.set_default_device("cpu")
            assert (
                not expected_error
            ), "the native CPU-factory rejection no longer reproduces"
            generator = torch.Generator(device=factory).manual_seed(1234 + epoch)
            if replacement:
                expected = torch.randint(
                    17, (32,), generator=generator, device=factory
                ).tolist()[:17]
            else:
                expected = torch.randperm(
                    17, generator=generator, device=factory
                ).tolist()
            assert actual == expected
            assert sampler.generator.device.type == factory
            assert sampler.epoch == epoch + 1
            records.append(
                {
                    "factory": factory,
                    "epoch": epoch,
                    "replacement": replacement,
                    "generator": str(sampler.generator.device),
                    "reference_match": True,
                }
            )
print(json.dumps({"mode": args.mode, "status": "PASS", "cases": records}), flush=True)
