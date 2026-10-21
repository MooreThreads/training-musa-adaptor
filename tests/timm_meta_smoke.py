"""EVA meta allocation and scalar planning, including custom layer isolation."""

import inspect

import torch
import torch_musa  # noqa: F401
from timm.models.eva import Eva

from training_musa_adaptor.patches.transformers.timm_meta import (
    replace_eva_drop_path_plan,
)


def main():
    original = inspect.unwrap(Eva.__init__)
    wrapped = replace_eva_drop_path_plan(original)
    assert inspect.signature(wrapped, follow_wrapped=False) == inspect.signature(
        original
    )
    for depth in (0, 1, 5):
        for rate in (0.0, 0.3):
            kwargs = dict(
                img_size=16,
                patch_size=8,
                embed_dim=16,
                depth=depth,
                num_heads=2,
                drop_path_rate=rate,
            )
            with torch.device("cpu"):
                cpu = Eva.__new__(Eva)
                original(cpu, **kwargs)
            with torch.device("meta"):
                meta = Eva.__new__(Eva)
                wrapped(meta, **kwargs)
                assert torch.empty(1).device.type == "meta"
            assert all(p.device.type == "meta" for p in meta.parameters())
            assert all(p.device.type == "meta" for p in meta.buffers())
            assert {n: p.shape for n, p in cpu.named_parameters()} == {
                n: p.shape for n, p in meta.named_parameters()
            }
            for a, b in zip(cpu.modules(), meta.modules(), strict=True):
                if hasattr(a, "drop_prob"):
                    assert a.drop_prob == b.drop_prob
            print("meta plan", depth, rate, "PASS", flush=True)
    seen = []

    class CustomNorm(torch.nn.LayerNorm):
        def __init__(self, size):
            seen.append(torch.linspace(0, 0.2, 2).device.type)
            super().__init__(size)

    with torch.device("meta"):
        model = Eva.__new__(Eva)
        wrapped(
            model,
            img_size=16,
            patch_size=8,
            embed_dim=16,
            depth=2,
            num_heads=2,
            norm_layer=CustomNorm,
        )
    assert seen and set(seen) == {"meta"}, seen
    assert torch.linspace(0, 1, 2).device.type == "cpu"
    try:
        with torch.device("meta"):
            wrapped(Eva.__new__(Eva), depth=-1)
    except RuntimeError as error:
        assert "steps" in str(error)
    else:
        raise AssertionError("negative depth must keep native linspace failure")
    print(
        "signature, custom layer isolation, native error and context restoration PASS",
        flush=True,
    )


if __name__ == "__main__":
    main()
