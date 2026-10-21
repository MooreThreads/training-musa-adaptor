"""RoPE device/dtype/autocast and dynamic update values with CPU FP64 oracle."""

import torch


def main():
    from transformers import DiffusionGemmaTextConfig
    from transformers.models.diffusion_gemma.modeling_diffusion_gemma import (
        DiffusionGemmaTextRotaryEmbedding,
    )

    import training_musa_adaptor as adaptor

    assert adaptor.is_applied(
        "transformers.diffusion-gemma.rope.fp32-outer-product.torch29"
    )
    for mode in ("default", "linear", "dynamic"):
        parameters = {"rope_type": mode, "rope_theta": 10000.0}
        if mode != "default":
            parameters["factor"] = 2.0
        cfg = DiffusionGemmaTextConfig(
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=16,
            global_head_dim=16,
            max_position_embeddings=16,
            layer_types=["sliding_attention", "full_attention"],
            rope_parameters={
                key: dict(parameters) for key in ("sliding_attention", "full_attention")
            },
        )
        model = DiffusionGemmaTextRotaryEmbedding(cfg).to("musa")
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for length in (5, 33, 4):
                x = torch.ones(
                    2, length, 32, device="musa", dtype=dtype, requires_grad=True
                )
                positions = torch.arange(length, device="musa").expand(2, -1)
                for layer in model.layer_types:
                    with torch.autocast("musa", dtype=torch.bfloat16):
                        actual = model(x, positions, layer)
                    if mode == "dynamic":
                        cached = getattr(model, f"{layer}_max_seq_len_cached", 16)
                        assert int(cached) == (length if length > 16 else 16)
                        if length < 16:
                            torch.testing.assert_close(
                                getattr(model, f"{layer}_inv_freq"),
                                getattr(model, f"{layer}_original_inv_freq"),
                                rtol=0,
                                atol=0,
                            )
                    inv = getattr(model, f"{layer}_inv_freq").detach().cpu().double()
                    scale = getattr(model, f"{layer}_attention_scaling")
                    phases = positions.cpu().double()[..., None] * inv
                    phases = torch.cat((phases, phases), dim=-1)
                    expected = (
                        (phases.cos() * scale).to(dtype),
                        (phases.sin() * scale).to(dtype),
                    )
                    for value, reference in zip(actual, expected, strict=True):
                        assert value.dtype == dtype and value.device.type == "musa"
                        assert not value.requires_grad
                        torch.testing.assert_close(value.cpu(), reference)
        print(
            f"PASS {mode}: two layer types, three dtypes, grow/reset lengths and autocast",
            flush=True,
        )


if __name__ == "__main__":
    main()
