"""Real MUSA patch projection contracts; run in an isolated process."""

import copy
import importlib
import inspect
from contextlib import nullcontext
from unittest.mock import patch as mock_patch

import torch
import torch_musa  # noqa: F401

from training_musa_adaptor.patches.transformers import qwen_vl_patch_embed as patch


def check_projection(module_name, class_name):
    module = importlib.import_module(
        f"transformers.models.{module_name}.modeling_{module_name}"
    )
    config_module = importlib.import_module(
        f"transformers.models.{module_name}.configuration_{module_name}"
    )
    config_class = getattr(config_module, class_name.replace("PatchEmbed", "Config"))
    cls = getattr(module, class_name)
    config = config_class(hidden_size=16, patch_size=2, temporal_patch_size=2)
    original = cls.forward
    replacement = patch.replace_patch_embed_forward(original)
    assert replacement is not None
    assert inspect.signature(replacement, follow_wrapped=False) == inspect.signature(
        original, follow_wrapped=False
    )
    reference = cls(config).to(device="musa", dtype=torch.float32)
    candidate = copy.deepcopy(reference)
    calls = []

    def before(mod, inputs):
        calls.append("pre")
        return (inputs[0] * 0.5,)

    def after(mod, inputs, output):
        calls.append("post")
        return output + 0.125

    def backward(mod, grad_input, grad_output):
        calls.append("backward")

    for model in (reference, candidate):
        model.proj.register_forward_pre_hook(before)
        model.proj.register_forward_hook(after)
        model.proj.register_full_backward_hook(backward)
    x = torch.randn(8, 24, device="musa", requires_grad=True)
    y = original(reference, x)
    y.square().sum().backward()
    expected_calls = calls.copy()
    calls.clear()
    z = x.detach().clone().requires_grad_()
    actual = replacement(candidate, z)
    actual.square().sum().backward()
    assert calls == expected_calls == ["pre", "post", "backward"], calls
    torch.testing.assert_close(actual, y, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(z.grad, x.grad, atol=1e-5, rtol=1e-5)
    for expected, got in zip(
        reference.parameters(), candidate.parameters(), strict=True
    ):
        torch.testing.assert_close(got.grad, expected.grad, atol=1e-5, rtol=1e-5)
    print(f"HOOKS_PASS {module_name}", flush=True)

    # Independent CPU fp64 convolution reference, including all gradients.
    # Inputs and parameters are rounded to the tested dtype before promotion.
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        for count, temporal, bias, autocast in (
            (1, 1, True, False),
            (8, 2, False, False),
            (8, 2, True, True),
        ):
            config = config_class(
                hidden_size=16, patch_size=2, temporal_patch_size=temporal
            )
            model = cls(config).to(device="musa", dtype=dtype)
            if not bias:
                model.proj.bias = None
            x = torch.randn(count, 3 * temporal * 4, device="musa", dtype=dtype)
            x.requires_grad_()
            effective_dtype = torch.bfloat16 if autocast else dtype
            cpu = copy.deepcopy(model).cpu().to(effective_dtype).double()
            cpu_x = x.detach().cpu().to(effective_dtype).double().requires_grad_()
            expected = original(cpu, cpu_x)
            upstream_grad = torch.randn_like(expected).to(effective_dtype).double()
            expected.backward(upstream_grad)
            with mock_patch(
                "torch.nn.functional.linear", wraps=torch.nn.functional.linear
            ) as linear:
                optimized = patch.replace_patch_embed_forward(original)
                ctx = (
                    torch.autocast("musa", dtype=torch.bfloat16)
                    if autocast
                    else nullcontext()
                )
                with ctx:
                    got = optimized(model, x)
                got.backward(upstream_grad.to(device="musa", dtype=got.dtype))
                assert linear.call_count == 1
            assert got.dtype == effective_dtype
            # Bounds scale with the output dtype; no tf32 comparison is mixed
            # into fp32 tolerances. Reduction size is at most eight patches.
            tol = {
                torch.float32: (2e-5, 2e-5),
                torch.float16: (3e-3, 3e-3),
                torch.bfloat16: (3e-2, 3e-2),
            }[effective_dtype]
            pairs = [(got, expected), (x.grad, cpu_x.grad)]
            pairs.extend(
                (p.grad, q.grad)
                for p, q in zip(model.parameters(), cpu.parameters(), strict=True)
            )
            for actual_value, expected_value in pairs:
                torch.testing.assert_close(
                    actual_value.detach().cpu().double(),
                    expected_value,
                    rtol=tol[0],
                    atol=tol[1],
                )
    print(f"NUMERICS_PASS {module_name}", flush=True)

    # A pre-hook can change the convolution window. Recheck the actual call,
    # not just the input observed before Module.__call__ ran its hooks.
    model = cls(config_class(hidden_size=16, patch_size=2, temporal_patch_size=2)).to(
        "musa"
    )
    x = torch.randn(8, 24, device="musa")
    with mock_patch(
        "torch.nn.functional.linear", wraps=torch.nn.functional.linear
    ) as linear:
        optimized = patch.replace_patch_embed_forward(original)
        strided = torch.randn(8, 48, device="musa")[:, ::2]
        torch.testing.assert_close(optimized(model, strided), original(model, strided))
        assert linear.call_count == 0
        handle = model.proj.register_forward_pre_hook(
            lambda mod, args: (torch.cat((args[0], args[0]), dim=2),)
        )
        torch.testing.assert_close(optimized(model, x), original(model, x))
        assert linear.call_count == 0
        handle.remove()
        torch.backends.mudnn.allow_tf32 = True
        try:
            torch.testing.assert_close(optimized(model, x), original(model, x))
            assert linear.call_count == 0
        finally:
            torch.backends.mudnn.allow_tf32 = False
    print(f"FALLBACK_PASS {module_name}", flush=True)

    # A GEMM error must propagate without a second Conv3d execution.
    failure = RuntimeError("intentional linear failure")
    with mock_patch("torch.nn.functional.linear", side_effect=failure) as linear:
        optimized = patch.replace_patch_embed_forward(original)
        try:
            optimized(model, x)
        except RuntimeError as exc:
            assert exc is failure
        else:
            raise AssertionError("GEMM failure was swallowed")
        assert linear.call_count == 1


def check_vision_model(module_name, class_name):
    from training_musa_adaptor._engine import Engine

    module = importlib.import_module(
        f"transformers.models.{module_name}.modeling_{module_name}"
    )
    config_module = importlib.import_module(
        f"transformers.models.{module_name}.configuration_{module_name}"
    )
    cls = getattr(module, class_name.replace("PatchEmbed", "Model"))
    config_cls = getattr(config_module, class_name.replace("PatchEmbed", "Config"))
    config = config_cls(
        depth=2,
        hidden_size=32,
        intermediate_size=64,
        num_heads=4,
        patch_size=2,
        temporal_patch_size=2,
        out_hidden_size=32,
        num_position_embeddings=64,
        deepstack_visual_indexes=[0],
    )
    config._attn_implementation = "eager"
    reference = cls(config).to(device="musa", dtype=torch.bfloat16)
    candidate = copy.deepcopy(reference)
    grid = torch.tensor([[1, 4, 4], [2, 2, 2]], device="musa")
    x = torch.randn(24, 24, device="musa", dtype=torch.bfloat16, requires_grad=True)
    z = x.detach().clone().requires_grad_()

    def forward_and_update(model, pixels):
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        result = model(pixels, grid_thw=grid)
        tensors = [result.last_hidden_state, result.pooler_output]
        if getattr(result, "deepstack_features", None) is not None:
            tensors.extend(result.deepstack_features)
        sum(value.float().square().mean() for value in tensors).backward()
        optimizer.step()
        return tensors

    expected = forward_and_update(reference, x)
    engine = Engine()
    engine.register(patch.PATCHES)
    original = getattr(module, class_name).forward
    try:
        engine.install()
        assert all(row["status"] == "applied" for row in engine.report()["patches"])
        installed = getattr(module, class_name).forward
        assert installed is not original
        engine.install()
        assert getattr(module, class_name).forward is installed
        actual = forward_and_update(candidate, z)
    finally:
        engine.uninstall()
    assert getattr(module, class_name).forward is original
    pairs = list(zip(actual, expected, strict=True)) + [(z.grad, x.grad)]
    for (name, got), (expected_name, wanted) in zip(
        candidate.named_parameters(), reference.named_parameters(), strict=True
    ):
        assert name == expected_name
        assert (got.grad is None) == (wanted.grad is None), name
        if got.grad is not None:
            pairs.append((got.grad, wanted.grad))
        pairs.append((got, wanted))
    for got, wanted in pairs:
        torch.testing.assert_close(got, wanted, atol=3e-2, rtol=3e-2)
    restored = cls(config).to(device="musa", dtype=torch.bfloat16)
    restored.load_state_dict(candidate.state_dict(), strict=True)
    for name, value in restored.state_dict().items():
        torch.testing.assert_close(value, candidate.state_dict()[name], rtol=0, atol=0)
    print(f"VISION_MODEL_PASS {module_name}", flush=True)


def benchmark():
    import json
    import statistics
    import time

    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionPatchEmbed

    config = Qwen3VLVisionConfig(
        hidden_size=1024,
        patch_size=16,
        temporal_patch_size=2,
    )
    model = Qwen3VLVisionPatchEmbed(config).to(device="musa", dtype=torch.bfloat16)
    original = type(model).forward
    optimized = patch.replace_patch_embed_forward(original)
    x = torch.randn(256, 1536, device="musa", dtype=torch.bfloat16, requires_grad=True)
    grad = torch.randn(256, 1024, device="musa", dtype=torch.bfloat16)
    for name, forward in (("conv3d", original), ("gemm", optimized)):

        def step(forward=forward):
            model.zero_grad(set_to_none=True)
            x.grad = None
            torch.musa.synchronize()
            start = time.perf_counter()
            y = forward(model, x)
            torch.musa.synchronize()
            middle = time.perf_counter()
            y.backward(grad)
            torch.musa.synchronize()
            end = time.perf_counter()
            return ((middle - start) * 1000, (end - middle) * 1000)

        for _ in range(5):
            step()
        model.zero_grad(set_to_none=True)
        x.grad = None
        torch.musa.reset_peak_memory_stats()
        times = [step() for _ in range(20)]
        print(
            json.dumps(
                {
                    "benchmark": name,
                    "shape": [256, 1536, 1024],
                    "dtype": "bf16",
                    "warmup": 5,
                    "repeats": 20,
                    "forward_ms_median": statistics.median(t[0] for t in times),
                    "backward_ms_median": statistics.median(t[1] for t in times),
                    "total_ms_median": statistics.median(sum(t) for t in times),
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
    # Compare full fp32 arithmetic. Default MUSA Conv3d allows TF32 whereas
    # GEMM does not; mismatched policies are a separate fallback case.
    torch.backends.mudnn.allow_tf32 = False
    torch.backends.musa.matmul.allow_tf32 = False
    if args.benchmark:
        benchmark()
    else:
        for module_name, class_name, _ in patch._TARGETS:
            check_projection(module_name, class_name)
        for module_name, class_name, _ in patch._TARGETS:
            check_vision_model(module_name, class_name)
        print("PATCH_EMBED_PASS", flush=True)
