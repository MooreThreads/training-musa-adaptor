"""Restore old timm fixed-grid buffers after meta/to_empty on CPU and MUSA."""

import torch
import torch_musa  # noqa: F401
from timm.layers.pos_embed_sincos import RotaryEmbeddingCat

from training_musa_adaptor.patches.transformers.timm_meta import (
    replace_timm_rotary_buffer_init,
)


def main():
    sentinel = object()
    seen = []

    def original(self, module):
        seen.append(module)
        return sentinel

    initialize = replace_timm_rotary_buffer_init(original)
    options = dict(
        dim=16,
        feat_shape=(2, 3),
        ref_feat_shape=(4, 6),
        grid_offset=0.5,
        grid_indexing="ij",
        temperature=27,
        in_pixels=False,
    )
    cases = 0
    for device in ("cpu", "musa"):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            with torch.device(device):
                reference = RotaryEmbeddingCat(**options).to(dtype=dtype)
            with torch.device("meta"):
                model = RotaryEmbeddingCat(**options).to(dtype=dtype)
            assert initialize(None, model) is sentinel
            assert model.pos_embed.device.type == "meta"
            model.to_empty(device=device)
            buffer = model.pos_embed
            buffer.fill_(float("nan"))
            assert initialize(None, model) is sentinel
            assert model.pos_embed is buffer
            torch.testing.assert_close(buffer, reference.pos_embed, rtol=0, atol=0)
            assert "pos_embed" in model._non_persistent_buffers_set
            assert "pos_embed" not in model.state_dict()
            # A second initialization must be deterministic and keep aliases.
            initialize(None, model)
            torch.testing.assert_close(buffer, reference.pos_embed, rtol=0, atol=0)
            cases += 1

    class CustomRotary(RotaryEmbeddingCat):
        pass

    for model in (
        RotaryEmbeddingCat(16, feat_shape=(2, 3), in_pixels=True),
        RotaryEmbeddingCat(16, feat_shape=None, in_pixels=False),
        CustomRotary(**options),
    ):
        buffer = next(model.buffers())
        buffer.fill_(float("nan"))
        initialize(None, model)
        assert torch.isnan(buffer).all()
    assert len(seen) == 21
    print(
        f"{cases} dtype/device restoration cases plus unsupported-path controls passed",
        flush=True,
    )


if __name__ == "__main__":
    main()
