"""HF dense/MoE GDN: compiled regions versus the same eager kernel path."""

import copy
import importlib
import json
import tempfile
import time
from pathlib import Path
from unittest.mock import patch as mock_patch

# The development patches are intentionally not in the default registry until
# end-to-end performance acceptance. The local Engine explicitly registers them.
import torch  # noqa: E402

import training_musa_adaptor as tma  # noqa: E402

tma.install()

from training_musa_adaptor._engine import Engine  # noqa: E402
from training_musa_adaptor.patches.transformers import (  # noqa: E402
    qwen35_gdn_compile as patch,
)


def relative(got, expected):
    got, expected = (t.detach().float().cpu() for t in (got, expected))
    assert torch.isfinite(got).all() and torch.isfinite(expected).all()
    error = (got - expected).norm() / expected.norm().clamp_min(1e-8)
    assert error.item() < 0.025, error.item()
    return error.item()


def run(model_name, prefix):
    torch.manual_seed(20261030)
    module = importlib.import_module(
        f"transformers.models.{model_name}.modeling_{model_name}"
    )
    configs = importlib.import_module(
        f"transformers.models.{model_name}.configuration_{model_name}"
    )
    config = getattr(configs, prefix + "TextConfig")(
        hidden_size=128,
        num_hidden_layers=1,
        layer_types=["linear_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
    )
    cls = getattr(module, prefix + "GatedDeltaNet")
    baseline = cls.forward
    engine = Engine()
    engine.register(
        tuple(p for p in patch.PATCHES if p.target.startswith(module.__name__ + ":"))
    )
    for length in (64, 65, 128):
        # The 0.025 assertions measure fused-versus-native agreement for one
        # training cycle at this length, so both models are re-created here.
        # Reusing them across lengths compounded the tiny per-step update
        # difference into weight drift: that quantity grows with every step,
        # and under the tilelang recurrent route (active once
        # torch-musa-op-extension is installed) it crossed the threshold even
        # though the per-cycle agreement stays under it on both audited
        # routes. Decomposition and route evidence from the 2026-11-12 route
        # record; conclusions live in docs/PATCH_LEDGER.md.
        torch.manual_seed(20261030)
        reference = cls(config, 0).to(device="musa", dtype=torch.bfloat16)
        candidate = copy.deepcopy(reference)
        torch.manual_seed(20261030 + length)
        x = torch.randn(
            1, length, 128, device="musa", dtype=torch.bfloat16, requires_grad=True
        )
        z = x.detach().clone().requires_grad_()
        reference.zero_grad(set_to_none=True)
        candidate.zero_grad(set_to_none=True)
        expected = reference(x)
        upstream = torch.randn_like(expected)
        expected.backward(upstream)
        torch.musa.synchronize()
        with mock_patch.object(
            patch, "make_helpers", wraps=patch.make_helpers
        ) as helpers:
            with tempfile.TemporaryDirectory() as directory:
                config = Path(directory) / "patches.toml"
                config.write_text(
                    "[patches]\nonly = [{}]\n".format(
                        ", ".join(
                            f'"{p.id}"'
                            for p in patch.PATCHES
                            if p.target.startswith(module.__name__ + ":")
                        )
                    )
                )
                engine.install(config_path=str(config))
            assert all(
                row["status"] == "applied" for row in engine.report()["patches"]
            ), engine.report()
            begin = time.perf_counter()
            actual = candidate(z)
            actual.backward(upstream)
            torch.musa.synchronize()
            cold = time.perf_counter() - begin
            assert helpers.call_count == 1
            errors = {
                "output": relative(actual, expected),
                "input_grad": relative(z.grad, x.grad),
            }
            for (name, param), (other, wanted) in zip(
                candidate.named_parameters(), reference.named_parameters(), strict=True
            ):
                assert (
                    name == other and param.grad is not None and wanted.grad is not None
                )
                errors[name] = relative(param.grad, wanted.grad)
            for model in (candidate, reference):
                torch.optim.SGD(model.parameters(), lr=0.001).step()
            errors["updated_parameters"] = max(
                relative(p, q)
                for p, q in zip(
                    candidate.parameters(), reference.parameters(), strict=True
                )
            )
            # Retain module hook semantics: norm's public module call still runs.
            calls = []
            handle = candidate.norm.register_forward_hook(
                lambda m, a, o, calls=calls: calls.append(True)
            )
            candidate.zero_grad(set_to_none=True)
            reference.zero_grad(set_to_none=True)
            second = candidate(z.detach().clone().requires_grad_())
            second_expected = baseline(reference, x.detach().clone().requires_grad_())
            errors["second_output"] = relative(second, second_expected)
            second.float().sum().backward()
            second_expected.float().sum().backward()
            errors["second_gradients"] = max(
                relative(p.grad, q.grad)
                for p, q in zip(
                    candidate.parameters(), reference.parameters(), strict=True
                )
            )
            assert calls == [True] and helpers.call_count == 1
            handle.remove()
            for model in (candidate, reference):
                torch.optim.SGD(model.parameters(), lr=0.001).step()
            errors["second_update"] = max(
                relative(p, q)
                for p, q in zip(
                    candidate.parameters(), reference.parameters(), strict=True
                )
            )
            assert patch._ACTIVE.get() is None
            engine.uninstall()
        assert cls.forward is baseline
        print(
            json.dumps(
                {
                    "event": "GDN_COMPILE_PASS",
                    "model": model_name,
                    "length": length,
                    "cold_seconds": cold,
                    "errors": errors,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    for model, prefix, _ in patch._MODELS:
        run(model, prefix)
