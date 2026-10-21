"""CPU PNG/JPEG decoding at HF aliases for the codec-less vendor vision build."""

from __future__ import annotations

import functools
import io
from pathlib import Path
from typing import Any

from ..._engine import AttrPatch


def _missing_codecs() -> frozenset[str]:
    import torch
    from PIL import features
    from torchvision._internally_replaced_utils import _get_extension_path

    jpeg_version = getattr(torch.ops.image, "_jpeg_version", None)
    if jpeg_version is None:
        return frozenset()
    try:
        binary = Path(_get_extension_path("image")).read_bytes()
    except (OSError, ImportError):
        return frozenset()  # Build evidence unavailable; keep native behavior.
    missing = set()
    if (
        b"decode_png: torchvision not compiled with libPNG support" in binary
        and features.check("zlib")
    ):
        missing.add("PNG")
    if (
        b"decode_jpeg: torchvision not compiled with libjpeg support" in binary
        and jpeg_version() == -1
        and features.check("jpg")
    ):
        missing.add("JPEG")
    return frozenset(missing)


def _pixels(raw: bytes, mode: str, exif: bool):
    import numpy as np
    from PIL import Image

    # Verify PNG chunk checksums, then reopen for decoding. No I/O is repeated.
    with Image.open(io.BytesIO(raw)) as check:
        if check.format == "PNG":
            check.verify()
    with Image.open(io.BytesIO(raw)) as image:
        orientation = image.getexif().get(274, 1) if exif else 1
        png16 = image.format == "PNG" and len(raw) >= 33 and raw[24] == 16
        if png16 and raw[25] in (2, 4, 6):
            # Pillow downcasts 16-bit color PNG. OpenCV is optional and loaded
            # only for this branch; never substitute a lossy 8-bit image.
            import cv2

            decoded = cv2.imdecode(
                np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_UNCHANGED
            )
            if decoded is None or decoded.dtype != np.uint16 or decoded.ndim != 3:
                raise RuntimeError(
                    "16-bit color PNG could not be decoded without precision loss"
                )
            if raw[25] == 4:
                if decoded.shape[2] != 4:
                    raise RuntimeError("Unexpected grayscale-alpha PNG layout")
                array = decoded[..., (0, 3)]
                if mode == "RGB":
                    array = np.repeat(array[..., :1], 3, axis=2)
            else:
                channels = (2, 1, 0, 3) if raw[25] == 6 else (2, 1, 0)
                array = decoded[..., channels]
                if mode == "RGB":
                    array = array[..., :3]
        elif png16:
            array = np.array(image, dtype=np.uint16, copy=True)
            if mode == "RGB":
                array = np.repeat(array[..., None], 3, axis=2)
        else:
            original_mode = image.mode
            array = np.array(
                image.convert("RGB") if mode == "RGB" else image, copy=True
            )
            if mode == "UNCHANGED" and original_mode == "1":
                array = array.astype(np.uint8) * 255
            if (
                image.format == "JPEG"
                and mode == "UNCHANGED"
                and original_mode == "CMYK"
            ):
                # libjpeg's unchanged CMYK is inverted relative to Pillow.
                array = 255 - array
        if orientation == 2:
            array = np.flip(array, 1)
        elif orientation == 3:
            array = np.flip(array, (0, 1))
        elif orientation == 4:
            array = np.flip(array, 0)
        elif orientation == 5:
            array = np.swapaxes(array, 0, 1)
        elif orientation == 6:
            array = np.rot90(array, -1, axes=(0, 1))
        elif orientation == 7:
            array = np.flip(np.swapaxes(array, 0, 1), (0, 1))
        elif orientation == 8:
            array = np.rot90(array, 1, axes=(0, 1))
        if array.ndim == 2:
            array = array[..., None]
        return np.ascontiguousarray(array)


def _native_alias(original: Any, module: Any, name: str) -> bool:
    return (
        original is getattr(module, name)
        and getattr(original, "__globals__", None) is vars(module)
        and getattr(getattr(original, "__code__", None), "co_filename", None)
        == module.__file__
    )


def _decoder(original: Any) -> Any:
    import torch
    from PIL import ImageFile
    from torchvision.io import image as tv_image

    if not _native_alias(original, tv_image, "decode_image"):
        return None
    missing = _missing_codecs()
    if not missing:
        return None
    ImageReadMode = tv_image.ImageReadMode

    @functools.wraps(original)
    def decode_image(input, mode=ImageReadMode.UNCHANGED, apply_exif_orientation=False):
        if torch.jit.is_scripting() or torch.jit.is_tracing():
            return original(input, mode, apply_exif_orientation)
        encoded = (
            input if isinstance(input, torch.Tensor) else tv_image.read_file(str(input))
        )
        if (
            type(encoded) is not torch.Tensor
            or encoded.device.type != "cpu"
            or encoded.layout != torch.strided
            or encoded.is_nested
            or encoded.dtype != torch.uint8
            or encoded.ndim != 1
            or encoded.numel() == 0
            or not encoded.is_contiguous()
            or type(apply_exif_orientation) is not bool
            or ImageFile.LOAD_TRUNCATED_IMAGES
        ):
            return original(encoded, mode, apply_exif_orientation)
        resolved = ImageReadMode[mode.upper()] if isinstance(mode, str) else mode
        if (
            resolved is not ImageReadMode.RGB
            and resolved is not ImageReadMode.UNCHANGED
        ):
            return original(encoded, mode, apply_exif_orientation)
        raw = encoded.numpy().tobytes()
        codec = (
            "PNG"
            if raw.startswith(b"\x89PNG\r\n\x1a\n")
            else "JPEG"
            if raw.startswith(b"\xff\xd8\xff")
            else None
        )
        if codec not in missing:
            return original(encoded, mode, apply_exif_orientation)
        array = _pixels(raw, resolved.name, apply_exif_orientation)
        return torch.from_numpy(array).permute(2, 0, 1)

    return decode_image


def replace_decode_image(original: Any) -> Any:
    return _decoder(original)


def replace_annotation_read(original: Any) -> Any:
    from torchvision.io import image as tv_image

    if not _native_alias(original, tv_image, "read_image"):
        return None
    decode = _decoder(tv_image.decode_image)
    if decode is None:
        return None
    ImageReadMode = tv_image.ImageReadMode

    @functools.wraps(original)
    def read_image(path, mode=ImageReadMode.UNCHANGED, apply_exif_orientation=False):
        return decode(tv_image.read_file(path), mode, apply_exif_orientation)

    return read_image


_GATES = (
    "transformers>=5.16.1,<5.20",
    "torchvision==0.22.1+6b25dcc",
    "torch>=2.9.0,<2.9.1",
    "torch_musa>=2.9.0,<2.9.1",
)
PATCHES = (
    AttrPatch(
        id="transformers.images.cpu-codec-fallback",
        target="transformers.image_utils:decode_image",
        replace=replace_decode_image,
        version_gates=_GATES,
        rationale="This vendor torchvision extension was built without PNG/JPEG codecs; HF encoded-image inputs therefore fail before preprocessing.",
        strategy="At the HF alias only, preselect missing codecs using extension build markers, native JPEG capability and Pillow features. Decode CPU RGB/UNCHANGED PNG/JPEG without changing URL/base64/path routing or default EXIF policy. Preserve uint16 color via optional OpenCV; delegate other formats/modes/invalid tensors and do not retry decoder failures.",
        upstream="torchvision 0.21/0.22 decode_image/read_image and vendor 6b25dcc C++ PNG/JPEG mode contracts audited; public torchvision entry points remain unchanged.",
        remove_when="The vendor wheel provides the native codecs and HF image/annotation inputs pass without the fallback.",
    ),
) + tuple(
    AttrPatch(
        id=f"transformers.{model}.annotations.cpu-codec-fallback",
        target=f"transformers.models.{model}.image_processing_{model}:read_image",
        replace=replace_annotation_read,
        version_gates=_GATES,
        rationale="Panoptic annotation PNG reads hit the same codec-less torchvision build outside the general HF image loader.",
        strategy="Bind only this annotation read alias to the same CPU decoder; keep native read_file, UNCHANGED palette IDs, alpha, bit depth, and all annotation processing/device placement unchanged.",
        upstream="HF DETR/ConditionalDETR/DeformableDETR read_image(annotation_path) aliases; same torchvision vendor build/source capability checks as the image loader.",
        remove_when="Native annotation decoding succeeds with the vendor wheel; retain independent ID/color and 16-bit regression coverage.",
    )
    for model in (
        "detr",
        "conditional_detr",
        "deformable_detr",
        "grounding_dino",
        "yolos",
    )
)
