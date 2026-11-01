"""Real mcore-bridge GDN spec: original kernels plus compiled tensor helpers."""

import argparse
import importlib
import json
import os
import statistics
import tempfile
import time
from datetime import timedelta
from unittest.mock import patch as mock_patch

import torch
import torch.distributed as dist

import training_musa_adaptor as tma

tma.install()

from mcore_bridge.model import get_model_meta  # noqa: E402
from mcore_bridge.model.modules.gated_delta_net import GatedDeltaNet  # noqa: E402
from megatron.core import parallel_state  # noqa: E402
from megatron.core.process_groups_config import ProcessGroupCollection  # noqa: E402
from megatron.core.tensor_parallel.random import (  # noqa: E402
    model_parallel_cuda_manual_seed,
)
from megatron.core.transformer.spec_utils import build_module  # noqa: E402
from qwen35_mcore_attention_smoke import make_config, relative  # noqa: E402

from training_musa_adaptor._engine import Engine  # noqa: E402
from training_musa_adaptor.patches.mcore_bridge import (  # noqa: E402
    qwen35_gdn_compile as patch,
)

# This worker compares eager and compiled methods by taking ownership through
# a local Engine.  The production patch is now default-registered, so unwrap
# only that target before the worker captures its eager reference.  Other
# default patches (notably the Transformer Engine MUSA binding) stay active.
if tma.is_applied("mcore_bridge.qwen35.gdn.compile-helpers"):
    eager_forward = getattr(GatedDeltaNet.forward, "__wrapped__", None)
    if eager_forward is not None:
        GatedDeltaNet.forward = eager_forward


def run(benchmark=False, tp=1, autocast=False, native_control=False):
    def invoke(function, *args, **kwargs):
        if not autocast:
            return function(*args, **kwargs)
        with torch.autocast("musa", dtype=torch.bfloat16):
            return function(*args, **kwargs)

    config = make_config(2, False, tp, False)
    loader = get_model_meta(config.mcore_model_type).loader(config)
    spec = loader.get_transformer_layer_spec().layer_specs[0].submodules.self_attention
    reference = build_module(
        spec,
        config=config,
        layer_number=1,
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
    ).to("musa")
    candidate = build_module(
        spec,
        config=config,
        layer_number=1,
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
    ).to("musa")
    for model in (reference, candidate):
        # Match the bridge build_model postprocessing of the GDN output norm.
        model.out_norm.zero_centered_gamma = False
        with torch.no_grad():
            model.out_norm.weight.fill_(1.0)
    candidate.load_state_dict(reference.state_dict(), strict=True)
    original = type(candidate).forward
    native_norm = type(candidate)._apply_gated_norm
    kernel_module = importlib.import_module(type(candidate).__module__)
    native_kernel = kernel_module.chunk_gated_delta_rule
    print(
        "NORM_ALREADY_COMPILED",
        hasattr(native_norm, "_torchdynamo_orig_callable"),
        flush=True,
    )
    assert hasattr(native_norm, "_torchdynamo_orig_callable")
    engine = Engine()
    engine.register(patch.PATCHES)
    try:
        for length in (64, 65, 128):
            x = torch.randn(
                length,
                1,
                config.hidden_size,
                device="musa",
                dtype=torch.bfloat16,
                requires_grad=True,
            )
            z = x.detach().clone().requires_grad_()
            reference.zero_grad(set_to_none=True)
            candidate.zero_grad(set_to_none=True)
            expected, bias = invoke(original, reference, x, None)
            assert bias is None
            upstream = torch.randn_like(expected)
            expected.backward(upstream)
            if not native_control:
                engine.install()
                assert (
                    engine.report()["patches"][0]["status"] == "applied"
                ), engine.report()
            with mock_patch.object(
                patch, "make_helpers", wraps=patch.make_helpers
            ) as factory:
                begin = time.perf_counter()
                actual, bias = invoke(candidate, z, None)
                if autocast:
                    for model in (reference, candidate):
                        for linear in (model.in_proj, model.out_proj):
                            assert linear.activation_dtype == torch.bfloat16
                actual.backward(upstream)
                torch.musa.synchronize()
                first = time.perf_counter() - begin
                assert factory.call_count == (0 if native_control else 1)
                errors = {
                    "output": relative(actual, expected),
                    "input": relative(z.grad, x.grad),
                }
                for (name, p), (other, q) in zip(
                    candidate.named_parameters(),
                    reference.named_parameters(),
                    strict=True,
                ):
                    assert name == other and p.grad is not None and q.grad is not None
                    try:
                        errors[name] = relative(p.grad, q.grad)
                    except AssertionError as exc:
                        raise AssertionError(f"{name} gradient: {exc}") from exc
                for model in (candidate, reference):
                    torch.optim.SGD(model.parameters(), lr=0.001).step()
                errors["updated_parameters"] = max(
                    relative(p, q)
                    for p, q in zip(
                        candidate.parameters(), reference.parameters(), strict=True
                    )
                )
                calls = []
                hook = candidate.out_norm.register_forward_hook(
                    lambda m, a, o, calls=calls: calls.append(True)
                )
                candidate.zero_grad(set_to_none=True)
                reference.zero_grad(set_to_none=True)
                repeated, _ = invoke(candidate, z, None)
                repeated_ref, _ = invoke(original, reference, x, None)
                errors["updated_output"] = relative(repeated, repeated_ref)
                repeated.float().sum().backward()
                repeated_ref.float().sum().backward()
                errors["updated_gradients"] = max(
                    relative(p.grad, q.grad)
                    for p, q in zip(
                        candidate.parameters(), reference.parameters(), strict=True
                    )
                )
                hook.remove()
                assert calls == [True] and factory.call_count == (
                    0 if native_control else 1
                )
                assert type(candidate)._apply_gated_norm is native_norm
                assert kernel_module.chunk_gated_delta_rule is native_kernel
                for model in (candidate, reference):
                    torch.optim.SGD(model.parameters(), lr=0.001).step()
                # Native checkpoint recomputation must still run the external
                # kernel outside the helper compile graph.
                for reentrant in (False, True):
                    candidate.zero_grad(set_to_none=True)
                    reference.zero_grad(set_to_none=True)
                    x.grad = z.grad = None
                    replay = invoke(
                        torch.utils.checkpoint.checkpoint,
                        candidate,
                        z,
                        None,
                        use_reentrant=reentrant,
                    )[0]
                    replay_ref = invoke(
                        torch.utils.checkpoint.checkpoint,
                        lambda value, reference=reference: original(
                            reference, value, None
                        )[0],
                        x,
                        use_reentrant=reentrant,
                    )
                    replay.backward(upstream)
                    replay_ref.backward(upstream)
                    prefix = "checkpoint_reentrant" if reentrant else "checkpoint"
                    errors[prefix + "_output"] = relative(replay, replay_ref)
                    errors[prefix + "_input"] = relative(z.grad, x.grad)
                    errors[prefix + "_gradients"] = max(
                        relative(p.grad, q.grad)
                        for p, q in zip(
                            candidate.parameters(), reference.parameters(), strict=True
                        )
                    )
            engine.uninstall()
            assert type(candidate).forward is original
            print(
                json.dumps(
                    {
                        "event": "MCORE_GDN_COMPILE_PASS",
                        "rank": dist.get_rank(),
                        "tp": tp,
                        "autocast": autocast,
                        "native_control": native_control,
                        "length": length,
                        "first_seconds": first,
                        "errors": errors,
                    }
                ),
                flush=True,
            )
        if benchmark:
            x = torch.randn(
                128,
                1,
                config.hidden_size,
                device="musa",
                dtype=torch.bfloat16,
                requires_grad=True,
            )
            upstream = torch.randn_like(x)
            engine.install()
            forwards = {
                "eager_regions": original,
                "compiled_regions": type(candidate).forward,
            }

            def step(forward):
                candidate.zero_grad(set_to_none=True)
                x.grad = None
                torch.musa.synchronize()
                begin = time.perf_counter()
                # Both paths use this same model/input and all child module
                # hooks. Only the outer GDN Module.__call__ is excluded equally.
                out, _ = invoke(forward, candidate, x, None)
                torch.musa.synchronize()
                mid = time.perf_counter()
                out.backward(upstream)
                torch.musa.synchronize()
                end = time.perf_counter()
                return (mid - begin) * 1000, (end - mid) * 1000

            for forward in forwards.values():
                for _ in range(5):
                    step(forward)
            timings = {label: [] for label in forwards}
            blocks = {label: [] for label in forwards}
            peaks = {label: [] for label in forwards}
            for block in range(10):
                labels = list(forwards)
                if block % 2:
                    labels.reverse()
                for label in labels:
                    torch.musa.reset_peak_memory_stats()
                    times = [step(forwards[label]) for _ in range(10)]
                    timings[label].extend(times)
                    blocks[label].append(statistics.median(sum(t) for t in times))
                    peaks[label].append(torch.musa.max_memory_allocated())
            for label, times in timings.items():
                print(
                    json.dumps(
                        {
                            "benchmark": label,
                            "forward_ms": statistics.median(t[0] for t in times),
                            "backward_ms": statistics.median(t[1] for t in times),
                            "total_ms": statistics.median(sum(t) for t in times),
                            "peak_allocated_bytes": max(peaks[label]),
                            "warmup": 5,
                            "alternating_blocks": 10,
                            "samples": len(times),
                            "block_total_ms": blocks[label],
                        }
                    ),
                    flush=True,
                )
    finally:
        engine.uninstall()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--autocast", action="store_true")
    parser.add_argument("--native-control", action="store_true")
    args = parser.parse_args()
    if args.native_control and args.benchmark:
        parser.error("--native-control is a correctness control, not a benchmark")
    tp = int(os.environ.get("WORLD_SIZE", 1))
    torch.musa.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    with tempfile.TemporaryDirectory() as root:
        rendezvous = (
            {}
            if "RANK" in os.environ
            else {
                "init_method": f"file://{root}/rdzv",
                "rank": 0,
                "world_size": 1,
            }
        )
        dist.init_process_group(
            "mccl",
            **rendezvous,
            timeout=timedelta(seconds=180),
        )
        try:
            parallel_state.initialize_model_parallel(tensor_model_parallel_size=tp)
            model_parallel_cuda_manual_seed(20261030)
            run(args.benchmark, tp, args.autocast, args.native_control)
        finally:
            parallel_state.destroy_model_parallel()
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
