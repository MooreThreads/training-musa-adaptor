"""Full tiny bridge Qwen3.5 dense/MoE language models with selective GDN compile."""

import argparse
import json
import tempfile
from datetime import timedelta
from types import MethodType
from unittest.mock import patch as mock_patch

import torch
import torch.distributed as dist

import training_musa_adaptor as tma

tma.install()

from mcore_bridge.model import get_model_meta  # noqa: E402
from mcore_bridge.model.modules.gated_delta_net import GatedDeltaNet  # noqa: E402
from megatron.core import parallel_state  # noqa: E402
from megatron.core.tensor_parallel.random import (  # noqa: E402
    model_parallel_cuda_manual_seed,
)
from qwen35_mcore_attention_smoke import make_config, relative  # noqa: E402

from training_musa_adaptor._engine import Engine  # noqa: E402
from training_musa_adaptor.patches.mcore_bridge import (  # noqa: E402
    qwen35_gdn_compile as patch,
)


def compare_gradients(candidate, reference):
    errors = {}
    for (name, p), (other, q) in zip(
        candidate.named_parameters(), reference.named_parameters(), strict=True
    ):
        assert name == other and (p.grad is None) == (q.grad is None), name
        if p.grad is not None:
            try:
                errors[name] = relative(p.grad, q.grad)
            except AssertionError as exc:
                raise AssertionError(f"{name}: {exc}") from exc
    assert errors
    return max(errors.values())


def run(
    moe,
    seed=20261030,
    master_optimizer=False,
    native_control=False,
    use_default=False,
):
    torch.manual_seed(seed)
    model_parallel_cuda_manual_seed(seed)
    config = make_config(2, False, 1, moe)
    loader = get_model_meta(config.mcore_model_type).loader(config)
    reference = loader.build_model().to("musa")
    candidate = loader.build_model().to("musa")
    candidate.load_state_dict(reference.state_dict(), strict=True)
    original = GatedDeltaNet.forward
    if use_default:
        eager_forward = getattr(original, "__wrapped__", None)
        if eager_forward is None:
            raise RuntimeError("default GDN patch did not retain an eager forward")
        original = eager_forward
    elif (
        tma.is_applied("mcore_bridge.qwen35.gdn.compile-helpers")
        and getattr(original, "__wrapped__", None) is not None
    ):
        eager_forward = getattr(original, "__wrapped__", None)
        if eager_forward is None:
            raise RuntimeError("default GDN patch did not retain an eager forward")
        GatedDeltaNet.forward = eager_forward
        original = eager_forward
    # Test-only reference binding: keep only this model's GDN eager while
    # leaving every projection, norm, attention, expert and loss path identical.
    for module in reference.modules():
        if type(module) is GatedDeltaNet:
            module.forward = MethodType(original, module)
    if native_control:
        for module in candidate.modules():
            if type(module) is GatedDeltaNet:
                module.forward = MethodType(original, module)
    optimizers = [
        torch.optim.AdamW(model.parameters(), lr=0.001, foreach=False)
        for model in (reference, candidate)
    ]
    if master_optimizer:
        from megatron.core.optimizer.optimizer import Float16OptimizerWithFloat16Params
        from megatron.core.optimizer.optimizer_config import OptimizerConfig

        optimizer_config = OptimizerConfig(bf16=True, lr=0.001, clip_grad=0.0)
        optimizers = [
            Float16OptimizerWithFloat16Params(opt, optimizer_config, None, None)
            for opt in optimizers
        ]
    engine = None
    if not use_default:
        engine = Engine()
        engine.register(patch.PATCHES)
    try:
        if use_default:
            assert tma.is_applied("mcore_bridge.qwen35.gdn.compile-helpers")
        else:
            assert engine is not None
            engine.install()
            assert engine.report()["patches"][0]["status"] == "applied"
        with mock_patch.object(
            patch, "make_helpers", wraps=patch.make_helpers
        ) as factory:
            for step in range(2):
                torch.manual_seed(seed + step)
                tokens = torch.randint(0, 128, (1, 128), device="musa")
                position = torch.arange(128, device="musa").unsqueeze(0)
                labels = torch.roll(tokens, -1, 1)
                for optimizer in optimizers:
                    optimizer.zero_grad(set_to_none=True)
                expected = reference(tokens, position, labels=labels).float().mean()
                expected.backward()
                actual = candidate(tokens, position, labels=labels).float().mean()
                actual.backward()
                assert factory.call_count == (
                    0 if native_control else 1
                ), "full TransformerLayer must reach the compiled region"
                loss_error = relative(actual, expected)
                grad_error = compare_gradients(candidate, reference)
                for optimizer in optimizers:
                    optimizer.step()
                update_errors = {}
                for (name, p), (other, q) in zip(
                    candidate.named_parameters(),
                    reference.named_parameters(),
                    strict=True,
                ):
                    assert name == other
                    try:
                        update_errors[name] = relative(p, q)
                    except AssertionError as exc:
                        print(
                            "UPDATE_DIAGNOSTIC",
                            name,
                            "actual_norm",
                            p.float().norm().item(),
                            "reference_norm",
                            q.float().norm().item(),
                            "max_abs_diff",
                            (p.float() - q.float()).abs().max().item(),
                            "gradient_max_diff",
                            (
                                (p.grad.float() - q.grad.float()).abs().max().item()
                                if p.grad is not None and q.grad is not None
                                else None
                            ),
                            flush=True,
                        )
                        raise AssertionError(f"{name} update: {exc}") from exc
                update_error = max(update_errors.values())
                print(
                    json.dumps(
                        {
                            "event": "FULL_GDN_MODEL_PASS",
                            "moe": moe,
                            "master_optimizer": master_optimizer,
                            "native_control": native_control,
                            "step": step + 1,
                            "loss": actual.item(),
                            "loss_error": loss_error,
                            "max_grad_error": grad_error,
                            "max_update_error": update_error,
                            "compile_bundles": factory.call_count,
                        }
                    ),
                    flush=True,
                )
    finally:
        if engine is not None:
            engine.uninstall()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--master-optimizer", action="store_true")
    parser.add_argument("--native-control", action="store_true")
    parser.add_argument("--default", action="store_true")
    parser.add_argument("--moe-only", action="store_true")
    args = parser.parse_args()
    torch.musa.set_device(0)
    with tempfile.TemporaryDirectory() as root:
        dist.init_process_group(
            "mccl",
            init_method=f"file://{root}/rdzv",
            rank=0,
            world_size=1,
            timeout=timedelta(seconds=180),
        )
        try:
            parallel_state.initialize_model_parallel()
            models = (True,) if args.moe_only else (False, True)
            if args.default and not args.moe_only:
                models = (False,)
            for moe in models:
                run(
                    moe,
                    master_optimizer=args.master_optimizer,
                    native_control=args.native_control,
                    use_default=args.default,
                )
        finally:
            parallel_state.destroy_model_parallel()
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
