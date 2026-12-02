"""MUSA cache correctness, hit/miss and Qwen RoPE composition."""

import copy
import importlib
import inspect
from unittest.mock import patch as mock_patch

import torch
import torch_musa  # noqa: F401
from torch.overrides import TorchFunctionMode

from training_musa_adaptor._engine import Engine
from training_musa_adaptor._engine.compat import check_version_gate
from training_musa_adaptor.patches.transformers import qwen_vision_shape_cache as patch
from training_musa_adaptor.patches.transformers import vision_rope


class GridReads(TorchFunctionMode):
    def __init__(self):
        super().__init__()
        self.cpu_reads = 0
        self.device_lists = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if args and isinstance(args[0], torch.Tensor):
            tensor = args[0]
            if (
                tensor.device.type == "musa"
                and tensor.ndim == 2
                and tensor.shape[1] == 3
            ):
                if func is torch.Tensor.cpu:
                    self.cpu_reads += 1
                if func is torch.Tensor.tolist:
                    self.device_lists += 1
        return func(*args, **(kwargs or {}))


def tensors(output):
    result = [output.last_hidden_state, output.pooler_output]
    if getattr(output, "deepstack_features", None) is not None:
        result.extend(output.deepstack_features)
    return result


def check(module_name, class_name, combined):
    module = importlib.import_module(
        f"transformers.models.{module_name}.modeling_{module_name}"
    )
    config_module = importlib.import_module(
        f"transformers.models.{module_name}.configuration_{module_name}"
    )
    cls = getattr(module, class_name)
    config_cls = getattr(config_module, class_name.replace("Model", "Config"))
    config = config_cls(
        depth=1,
        hidden_size=64,
        intermediate_size=128,
        num_heads=4,
        patch_size=2,
        temporal_patch_size=2,
        out_hidden_size=64,
        num_position_embeddings=64,
        deepstack_visual_indexes=[0],
    )
    config._attn_implementation = "eager"
    model = cls(config).to(device="musa", dtype=torch.bfloat16)
    native = cls.forward
    helper_names = (
        "get_vision_interpolation_indices_and_weights",
        "get_vision_position_ids",
        "get_vision_attention_seqlens",
    )
    native_helpers = [getattr(module, name) for name in helper_names]
    engine = Engine()
    engine.register(
        tuple(
            item
            for item in (vision_rope.PATCHES if combined else ()) + patch.PATCHES
            if item.target.startswith(module.__name__ + ":")
        )
    )
    grids = [
        torch.tensor(value, device="musa")
        for value in (
            [[1, 4, 4], [2, 2, 2]],
            [[1, 4, 4], [2, 2, 2]],
            [[2, 4, 4]],
            [[4, 4, 4]],
        )
    ]
    pixel_sets = [
        torch.randn(int(g.prod(-1).sum()), 24, device="musa", dtype=torch.bfloat16)
        for g in grids
    ]
    references = []
    for pixels, grid in zip(pixel_sets, grids, strict=True):
        reference = copy.deepcopy(model)
        x = pixels.clone().requires_grad_()
        output = tensors(reference(x, grid))
        sum(value.float().square().mean() for value in output).backward()
        references.append(
            (output, x.grad, {name: p.grad for name, p in reference.named_parameters()})
        )
    build = patch._Cache.put
    attach = patch._Cache.attach
    try:
        with (
            mock_patch.object(
                patch._Cache, "put", autospec=True, side_effect=build
            ) as builds,
            mock_patch.object(
                patch._Cache, "attach", autospec=True, side_effect=attach
            ) as attachments,
        ):
            engine.install()
            rows = engine.report()["patches"]
            # Mechanically derived from each row's own version gates with the
            # engine's evaluator: a patch whose gates
            # all match the installed stack must apply; an out-of-range patch
            # must be skipped with the exact gate detail (e.g.
            # shape-cache.rotary beyond the audited <5.17 window, or the
            # vision-rope family above 5.16.1). No row's outcome is left
            # unexplained, and nothing is treated as applied that is not.
            for row in rows:
                verdicts = [check_version_gate(gate) for gate in row["version_gates"]]
                blocked = [detail for is_blocked, detail in verdicts if is_blocked]
                assert row["status"] == ("skipped" if blocked else "applied"), row
                if blocked:
                    assert row["detail"] == f"version gate: {blocked[0]}", row
            # The rotary companion is the only caller of _Cache.attach, so the
            # attachment counts asserted below follow from whether it applied.
            rotary_installed = any(
                row["id"].endswith(".rotary") and row["status"] == "applied"
                for row in rows
            )
            assert inspect.signature(
                cls.forward, follow_wrapped=False
            ) == inspect.signature(native, follow_wrapped=False)
            for index, (pixels, grid, expected) in enumerate(
                zip(pixel_sets, grids, references, strict=True)
            ):
                model.zero_grad(set_to_none=True)
                x = pixels.clone().requires_grad_()
                with GridReads() as reads:
                    actual = tensors(model(x, grid))
                assert reads.cpu_reads == 1 and reads.device_lists == 0, vars(reads)
                sum(value.float().square().mean() for value in actual).backward()
                for got, wanted in zip(actual, expected[0], strict=True):
                    torch.testing.assert_close(got, wanted, atol=0.03, rtol=0.03)
                torch.testing.assert_close(x.grad, expected[1], atol=0.03, rtol=0.03)
                for name, parameter in model.named_parameters():
                    wanted = expected[2][name]
                    assert (parameter.grad is None) == (wanted is None), name
                    if wanted is not None:
                        torch.testing.assert_close(
                            parameter.grad, wanted, atol=0.03, rtol=0.03, msg=name
                        )
                assert builds.call_count == (1 if index < 2 else index)
                assert attachments.call_count == (
                    (1 if index < 2 else index) if rotary_installed else 0
                )
            # Explicit partial kwargs are delegated unchanged, even None.
            with GridReads() as reads:
                delegated = tensors(model(pixel_sets[0], grids[0], position_ids=None))
            assert reads.cpu_reads == 0 and reads.device_lists > 0
            for got, wanted in zip(delegated, references[0][0], strict=True):
                torch.testing.assert_close(got, wanted, atol=0.03, rtol=0.03)
            assert builds.call_count == 3
            assert attachments.call_count == (3 if rotary_installed else 0)
            # Updating values in the same grid object must not reuse stale metadata.
            grids[0].copy_(torch.tensor([[2, 2, 4], [1, 2, 4]], device="musa"))
            tensors(model(pixel_sets[0], grids[0]))
            assert builds.call_count == 4
            assert attachments.call_count == (4 if rotary_installed else 0)
            for arguments in ((), (pixel_sets[0],), (pixel_sets[0], grids[0], 1)):
                try:
                    model(*arguments)
                except TypeError:
                    pass
                else:
                    raise AssertionError("invalid call was accepted")
    finally:
        engine.uninstall()
    assert cls.forward is native
    assert [getattr(module, name) for name in helper_names] == native_helpers
    print(f"CACHE_PASS {module_name} combined={combined}", flush=True)


def benchmark():
    import json
    import statistics
    import time

    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

    config = Qwen3VLVisionConfig(
        depth=0,
        hidden_size=32,
        intermediate_size=64,
        num_heads=4,
        patch_size=2,
        temporal_patch_size=2,
        out_hidden_size=32,
        num_position_embeddings=64,
        deepstack_visual_indexes=[],
    )
    config._attn_implementation = "eager"
    model = Qwen3VLVisionModel(config).to(device="musa", dtype=torch.bfloat16)
    original = type(model).forward
    replacement = patch.replace_vision_forward(original)
    assert replacement is not None
    for shape in ([[1, 14, 14]], [[2, 14, 14]], [[1, 14, 14], [2, 28, 28]]):
        grid = torch.tensor(shape, device="musa")
        pixels = torch.randn(
            sum(t * h * w for t, h, w in shape), 24, device="musa", dtype=torch.bfloat16
        )
        with torch.no_grad():
            expected = tensors(original(model, pixels, grid))
            actual = tensors(replacement(model, pixels, grid))
            for got, wanted in zip(actual, expected, strict=True):
                torch.testing.assert_close(got, wanted, atol=0.03, rtol=0.03)
            for name, forward in (("upstream", original), ("cache", replacement)):
                for _ in range(5):
                    forward(model, pixels, grid)
                torch.musa.synchronize()
                torch.musa.reset_peak_memory_stats()
                times = []
                for _ in range(30):
                    start = time.perf_counter()
                    forward(model, pixels, grid)
                    torch.musa.synchronize()
                    times.append((time.perf_counter() - start) * 1000)
                print(
                    json.dumps(
                        {
                            "path": name,
                            "grid": shape,
                            "dtype": "bf16",
                            "depth": 0,
                            "warmup": 5,
                            "repeats": 30,
                            "forward_ms_median": statistics.median(times),
                            "peak_allocated_bytes": torch.musa.max_memory_allocated(),
                        }
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(20261029)
    if args.benchmark:
        benchmark()
    else:
        for combined in (False, True):
            for module_name, class_name, _ in patch._TARGETS:
                check(module_name, class_name, combined)
        print("VISION_CACHE_PASS", flush=True)
