"""Real multi-frame VideoMT query reads under CPU and disk offload."""

import copy
import tempfile

import torch
import torch_musa  # noqa: F401
from accelerate import cpu_offload, disk_offload
from transformers import VideomtConfig, VideomtForUniversalSegmentation


def main():
    import training_musa_adaptor as adaptor

    torch.manual_seed(192)
    torch.backends.mudnn.allow_tf32 = False
    config = VideomtConfig(
        image_size=16,
        patch_size=4,
        hidden_size=8,
        num_attention_heads=2,
        num_hidden_layers=2,
        num_queries=3,
        num_register_tokens=1,
        num_labels=2,
        num_blocks=1,
        rope_parameters={"rope_theta": 100.0},
    )
    config._attn_implementation = "eager"
    base = VideomtForUniversalSegmentation(config).eval()
    pixels = torch.randn(2, 3, 3, 16, 16, device="musa")
    reference = copy.deepcopy(base).to("musa")
    with torch.no_grad():
        expected = reference(pixel_values_videos=pixels)
    for kind in ("cpu", "disk"):
        model = copy.deepcopy(base)
        with tempfile.TemporaryDirectory() as directory:
            if kind == "cpu":
                cpu_offload(
                    model, execution_device=torch.device("musa:0"), offload_buffers=True
                )
            else:
                disk_offload(
                    model,
                    directory,
                    execution_device=torch.device("musa:0"),
                    offload_buffers=True,
                )
            seen = []
            model.query.register_forward_hook(
                lambda m, a, out, seen=seen: seen.append(out.device.type)
            )
            for _ in range(2):
                with torch.no_grad():
                    actual = model(pixel_values_videos=pixels)
                for name in (
                    "masks_queries_logits",
                    "class_queries_logits",
                    "last_hidden_state",
                ):
                    torch.testing.assert_close(
                        getattr(actual, name), getattr(expected, name)
                    )
                assert model.query.weight.device.type == "meta"
            assert seen == ["musa"] * 6, seen
            print(
                kind,
                "3-frame VideoMT repeated output and query hook/offload PASS",
                flush=True,
            )
    assert adaptor.is_applied("transformers.videomt.query.offload-access")


if __name__ == "__main__":
    main()
