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

    # Since torchvision 0.26 a failed image-extension load leaves the image
    # ops namespace empty, so image._jpeg_version can be absent even on a
    # build compiled without the codecs; the marker strings in image.so are
    # then the only build evidence.
    jpeg_version = getattr(torch.ops.image, "_jpeg_version", None)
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
        and (jpeg_version is None or jpeg_version() == -1)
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


def _read_file(path: Any) -> Any:
    import torch
    from torchvision.io import image as tv_image

    if getattr(torch.ops.image, "read_file", None) is not None:
        return tv_image.read_file(str(path))
    # The image extension did not load (torchvision 0.26+ vendor build), so
    # read_file's op is unavailable; keep its uint8 1-D byte-tensor contract
    # and its RuntimeError rejection for unreadable files.
    try:
        raw = Path(str(path)).read_bytes()
    except OSError as error:
        raise RuntimeError(f"read_file failed for {path!r}") from error
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8)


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
        encoded = input if isinstance(input, torch.Tensor) else _read_file(input)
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
            else "JPEG" if raw.startswith(b"\xff\xd8\xff") else None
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
        return decode(_read_file(path), mode, apply_exif_orientation)

    return read_image


# torchvision 0.22–0.28 audited against upstream tags v0.22.0–v0.29.2
# (io/image.py, extension.py, csrc decode_png/decode_jpeg.cpp): the
# decode_image/read_image/read_file signatures, ImageReadMode handling and the
# compiled marker strings are unchanged. 0.26+ reports a failed image-extension
# load by leaving the ops namespace empty; the probe and the read_file
# fallback handle that. The upper bound <0.29 is a conservative audited
# boundary, not a proven incompatibility: 0.29 deprecates the image codecs in
# favour of TorchCodec and pairs with torch 2.14, outside this stack.
_GATES = (
    "transformers>=5.16.1,<5.20",
    "torchvision >=0.22,<0.29",
)
PATCHES = (
    AttrPatch(
        id="transformers.images.cpu-codec-fallback",
        target="transformers.image_utils:decode_image",
        replace=replace_decode_image,
        version_gates=_GATES,
        rationale="This vendor torchvision extension was built without PNG/JPEG codecs; HF encoded-image inputs therefore fail before preprocessing.",
        strategy="At the HF alias only, preselect missing codecs using extension build markers, native JPEG capability and Pillow features. Decode CPU RGB/UNCHANGED PNG/JPEG without changing URL/base64/path routing or default EXIF policy. Preserve uint16 color via optional OpenCV; delegate other formats/modes/invalid tensors and do not retry decoder failures.",
        upstream="torchvision 0.21/0.22 decode_image/read_image and vendor 6b25dcc C++ PNG/JPEG mode contracts audited; public torchvision entry points remain unchanged. 0.23–0.28 audited (tags v0.22.0–v0.29.2: io/image.py, extension.py, csrc decode_png/decode_jpeg.cpp): signatures, enum and marker strings unchanged; 0.26+ signals a failed image-extension load via _assert_has_image_ops with an empty ops namespace, so the probe accepts binary markers when image._jpeg_version is absent and the wrapper falls back to a Python byte read when read_file's op is unavailable; 0.29 excluded (codecs deprecated for TorchCodec, extension renamed image_stable).",
        remove_when="The vendor wheel provides the native codecs and HF image/annotation inputs pass without the fallback.",
    ),
) + tuple(
    AttrPatch(
        id=f"transformers.{model}.annotations.cpu-codec-fallback",
        target=f"transformers.models.{model}.image_processing_{model}:read_image",
        replace=replace_annotation_read,
        version_gates=_GATES,
        rationale="Panoptic annotation PNG reads hit the same codec-less torchvision build outside the general HF image loader.",
        strategy="Bind only this annotation read alias to the same CPU decoder; keep read_file's uint8 byte-tensor contract (Python byte read when its op is unavailable), UNCHANGED palette IDs, alpha, bit depth, and all annotation processing/device placement unchanged.",
        upstream="HF DETR/ConditionalDETR/DeformableDETR read_image(annotation_path) aliases; same torchvision vendor build/source capability checks as the image loader. Transformers 5.17.0–5.19.0 keep the direct torchvision.io read_image import and the annotation_path call site (tag source check).",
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
