"""Native image normalization parity for integer and float parameters."""

import json

import numpy as np
import torch

import training_musa_adaptor as adaptor


def main():
    adaptor.install()
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        raise SystemExit(77)
    from huggingface_hub.errors import StrictDataclassFieldValidationError
    from transformers import ViTImageProcessor

    processor = ViTImageProcessor(size={"height": 16, "width": 16})
    image = np.arange(16 * 16 * 3, dtype=np.int32).astype(np.uint8).reshape(16, 16, 3)
    cases = 0
    for device in ("cpu", "musa:0"):
        for mean, std in ((0, 1), ([0, 1, 2], [1, 2, 3]), ((0, 1, 2), (1, 2, 3))):
            fm = (
                float(mean) if type(mean) is int else type(mean)(float(x) for x in mean)
            )
            fs = float(std) if type(std) is int else type(std)(float(x) for x in std)
            actual = processor(
                image,
                image_mean=mean,
                image_std=std,
                device=device,
                return_tensors="pt",
            )["pixel_values"]
            expected = processor(
                image, image_mean=fm, image_std=fs, device=device, return_tensors="pt"
            )["pixel_values"]
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            assert str(actual.device) == device
            cases += 1
    for value in (True, [0, False, 1], [0, "bad", 1]):
        try:
            processor(image, image_mean=value, return_tensors="pt")
        except StrictDataclassFieldValidationError:
            pass
        else:
            raise AssertionError("invalid normalization input accepted")
    print(json.dumps({"exact_cases": cases, "invalid_rejected": True}))


if __name__ == "__main__":
    main()
