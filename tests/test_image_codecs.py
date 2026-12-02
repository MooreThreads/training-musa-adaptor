"""Independent encoded-image goldens for the codec-less torchvision fallback."""

import io
import struct
import zlib
from unittest.mock import Mock

import numpy as np
import pytest
import torch

# torchvision（CUDA 构建）先于 torch_musa 导入会破坏 torch_musa 随后的
# PrivateUse1 设备注册：之后 'musa' 张量会落到 CUDA dispatch key 上
# （aten::zero_ NotImplementedError）。全量收集时字母序更早的
# tests/test_cuda_graphs.py 已在收集期导入 torch_musa，本文件不改变全量行为；
# 这里先行导入 torch_musa 是让任意只含本文件的子集选择也保持该顺序。
# 纯库级最小复现；调查结论记录见 docs/PATCH_LEDGER.md。
try:
    import torch_musa  # noqa: F401
except ImportError:  # 无 MUSA 栈的环境：仅失去顺序保护，本文件测试均为 CPU 契约
    torch_musa = None

from PIL import Image, ImageOps  # noqa: E402
from torchvision.io import ImageReadMode  # noqa: E402
from torchvision.io import image as tv_image  # noqa: E402

from training_musa_adaptor.patches.transformers import (  # noqa: E402
    image_codecs as patch,
)


@pytest.fixture
def decoder(monkeypatch):
    monkeypatch.setattr(patch, "_missing_codecs", lambda: frozenset(("PNG", "JPEG")))
    return patch.replace_decode_image(tv_image.decode_image)


def tensor(raw):
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8)


def encoded(image, fmt="PNG", **kwargs):
    buffer = io.BytesIO()
    image.save(buffer, format=fmt, **kwargs)
    return buffer.getvalue()


def png16(array, color):
    def chunk(kind, data):
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data))
        )

    height, width = array.shape[:2]
    header = struct.pack(">IIBBBBB", width, height, 16, color, 0, 0, 0)
    rows = b"".join(b"\0" + np.asarray(row, dtype=">u2").tobytes() for row in array)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


@pytest.mark.parametrize(
    "mode,channels", [("L", 1), ("RGB", 3), ("RGBA", 4), ("LA", 2)]
)
def test_lossless_pixels_alpha_and_rgb(decoder, mode, channels):
    array = np.arange(3 * 5 * channels, dtype=np.uint8).reshape(3, 5, channels) * 3
    image = Image.frombytes(mode, (5, 3), array.tobytes())
    raw = tensor(encoded(image))
    result = decoder(raw)
    np.testing.assert_array_equal(result.permute(1, 2, 0).numpy(), array)
    rgb = decoder(raw, mode="RGB")
    np.testing.assert_array_equal(
        rgb.permute(1, 2, 0).numpy(), np.array(image.convert("RGB"))
    )
    assert result.device.type == "cpu" and result.dtype == torch.uint8


def test_palette_ids_and_colors(decoder):
    ids = np.array([[0, 1, 2], [2, 1, 0]], dtype=np.uint8)
    image = Image.frombytes("P", (3, 2), ids.tobytes())
    palette = [0] * 768
    palette[:9] = [10, 20, 30, 40, 50, 60, 70, 80, 90]
    image.putpalette(palette)
    image.info["transparency"] = 1
    raw = tensor(encoded(image, bits=8))
    np.testing.assert_array_equal(decoder(raw).numpy()[0], ids)
    expected = np.array(palette, dtype=np.uint8).reshape(256, 3)[ids]
    np.testing.assert_array_equal(
        decoder(raw, "RGB").permute(1, 2, 0).numpy(), expected
    )


@pytest.mark.parametrize("color,channels", [(0, 1), (2, 3), (4, 2), (6, 4)])
def test_16bit_precision_and_channels(decoder, color, channels):
    array = np.resize(
        np.array([0, 1, 255, 256, 32768, 65535], dtype=np.uint16), 2 * 3 * channels
    ).reshape(2, 3, channels)
    raw = tensor(png16(array, color))
    actual = decoder(raw)
    assert actual.dtype == torch.uint16
    np.testing.assert_array_equal(actual.permute(1, 2, 0).numpy(), array)
    expected = (
        np.repeat(array[..., :1], 3, axis=2) if color in (0, 4) else array[..., :3]
    )
    np.testing.assert_array_equal(
        decoder(raw, "RGB").permute(1, 2, 0).numpy(), expected
    )


@pytest.mark.parametrize("orientation", range(1, 9))
def test_exif_is_opt_in(decoder, orientation):
    image = Image.fromarray(np.arange(3 * 5 * 3, dtype=np.uint8).reshape(3, 5, 3))
    exif = Image.Exif()
    exif[274] = orientation
    raw = encoded(image, exif=exif)
    np.testing.assert_array_equal(
        decoder(tensor(raw), "RGB").permute(1, 2, 0).numpy(), np.array(image)
    )
    expected = ImageOps.exif_transpose(Image.open(io.BytesIO(raw)))
    np.testing.assert_array_equal(
        decoder(tensor(raw), "RGB", True).permute(1, 2, 0).numpy(), np.array(expected)
    )


def test_jpeg_against_independent_decoder(decoder):
    import cv2

    image = Image.fromarray(
        np.arange(17 * 19 * 3, dtype=np.uint16).reshape(17, 19, 3).astype(np.uint8)
    )
    raw = encoded(image, "JPEG", quality=95)
    expected = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_UNCHANGED)[
        ..., ::-1
    ]
    actual = decoder(tensor(raw), "RGB").permute(1, 2, 0).numpy()
    # torchvision's own libjpeg/Pillow test uses abs mean difference < 2.
    assert np.abs(actual.astype(float) - expected.astype(float)).mean() < 2


def test_cmyk_unchanged_uses_libjpeg_channel_convention(decoder):
    array = np.full((8, 8, 4), (17, 41, 99, 123), dtype=np.uint8)
    raw = encoded(Image.frombytes("CMYK", (8, 8), array.tobytes()), "JPEG", quality=100)
    np.testing.assert_array_equal(
        decoder(tensor(raw)).permute(1, 2, 0).numpy(), 255 - array
    )


def test_native_errors_and_other_formats_are_not_retried(decoder, tmp_path):
    with pytest.raises((OSError, SyntaxError)):
        decoder(tensor(b"\x89PNG\r\n\x1a\nnot a valid image"))
    with pytest.raises(RuntimeError):
        decoder(tmp_path / "missing.png")
    with pytest.raises(KeyError):
        decoder(tensor(encoded(Image.new("RGB", (2, 2)))), "BAD_MODE")
    for value in (
        torch.ones(5),
        torch.empty(0, dtype=torch.uint8),
        torch.ones(2, 2, dtype=torch.uint8),
    ):
        with pytest.raises(RuntimeError):
            decoder(value)
    raw = tensor(encoded(Image.new("RGB", (2, 2)), "GIF"))
    # The wrapper must not intercept GIF: both sides see whatever the native
    # build does with it — the decoded result when the extension and codecs
    # are present, the build's own error when the extension did not load.
    try:
        native = tv_image.decode_image(raw)
    except Exception as native_error:
        with pytest.raises(type(native_error)):
            decoder(raw)
    else:
        torch.testing.assert_close(decoder(raw), native)


def test_supported_build_and_foreign_decoder_are_preserved(monkeypatch):
    monkeypatch.setattr(patch, "_missing_codecs", lambda: frozenset())
    assert patch.replace_decode_image(tv_image.decode_image) is None
    assert patch.replace_decode_image(Mock()) is None
    assert patch.replace_annotation_read(Mock()) is None


def test_hf_url_base64_path_and_pil_exif_policies(decoder, monkeypatch, tmp_path):
    import base64
    from types import SimpleNamespace

    import httpx
    from transformers import image_utils

    monkeypatch.setattr(image_utils, "decode_image", decoder)
    image = Image.fromarray(np.arange(45, dtype=np.uint8).reshape(3, 5, 3))
    exif = Image.Exif()
    exif[274] = 6
    raw = encoded(image, exif=exif)
    fetch = Mock(return_value=SimpleNamespace(content=raw))
    monkeypatch.setattr(image_utils.httpx, "get", fetch)
    url = image_utils.load_image_as_tensor("https://example.invalid/p.png", timeout=7)
    fetch.assert_called_once_with(
        "https://example.invalid/p.png", timeout=7, follow_redirects=True
    )
    path = tmp_path / "image.png"
    path.write_bytes(raw)
    for source in (
        str(path),
        base64.b64encode(raw).decode(),
        "data:image/png;base64," + base64.b64encode(raw).decode(),
    ):
        torch.testing.assert_close(image_utils.load_image_as_tensor(source), url)
    np.testing.assert_array_equal(url.permute(1, 2, 0).numpy(), np.array(image))
    pil = Image.open(io.BytesIO(raw))
    expected = ImageOps.exif_transpose(pil).convert("RGB")
    np.testing.assert_array_equal(
        image_utils.load_image_as_tensor(pil).permute(1, 2, 0).numpy(),
        np.array(expected),
    )
    error = httpx.ReadTimeout("test timeout")
    fetch.side_effect = error
    with pytest.raises(httpx.ReadTimeout) as caught:
        image_utils.load_image_as_tensor("https://example.invalid/p.png", timeout=7)
    assert caught.value is error


def test_foreign_current_decoder_is_not_replaced(monkeypatch):
    foreign = lambda *args, **kwargs: None
    monkeypatch.setattr(tv_image, "decode_image", foreign)
    assert patch.replace_decode_image(foreign) is None


def test_build_probe_uses_compiled_flags_and_pillow_features(monkeypatch, tmp_path):
    import torchvision._internally_replaced_utils as helpers
    from PIL import features

    path = tmp_path / "image.so"
    path.write_bytes(
        b"decode_png: torchvision not compiled with libPNG support\0decode_jpeg: torchvision not compiled with libjpeg support"
    )
    monkeypatch.setattr(helpers, "_get_extension_path", lambda name: str(path))
    monkeypatch.setattr(torch.ops.image, "_jpeg_version", None, raising=False)
    monkeypatch.setattr(features, "check", lambda name: True)
    assert patch._missing_codecs() == frozenset(("PNG", "JPEG"))
    monkeypatch.setattr(torch.ops.image, "_jpeg_version", lambda: -1, raising=False)
    assert patch._missing_codecs() == frozenset(("PNG", "JPEG"))
    monkeypatch.setattr(torch.ops.image, "_jpeg_version", lambda: 62, raising=False)
    assert patch._missing_codecs() == frozenset(("PNG",))
    monkeypatch.setattr(features, "check", lambda name: False)
    assert patch._missing_codecs() == frozenset()
    monkeypatch.setattr(features, "check", lambda name: True)
    path.write_bytes(b"\x00" * 64)
    assert patch._missing_codecs() == frozenset()
    path.unlink()
    assert patch._missing_codecs() == frozenset()


@pytest.mark.parametrize("index", range(6))
@pytest.mark.parametrize(
    "package,version,allowed",
    [
        ("transformers", "5.16.0", False),
        ("transformers", "5.16.1", True),
        ("transformers", "5.19.9", True),
        ("transformers", "5.20.0", False),
        ("torchvision", "0.21.9", False),
        ("torchvision", "0.22.1", True),
        ("torchvision", "0.23.0", True),
        ("torchvision", "0.26.0", True),
        ("torchvision", "0.28.0", True),
        ("torchvision", "0.28.0.post1+5b6beda", True),
        ("torchvision", "0.29.0", False),
    ],
)
def test_codec_gates(
    engine, stub_module, monkeypatch, index, package, version, allowed
):
    from dataclasses import replace

    from training_musa_adaptor._engine import compat

    versions = {
        "transformers": "5.16.1",
        "torchvision": "0.22.1+6b25dcc",
        "torch": "2.9.0.post1",
        "torch-musa": "2.9.0.post1",
    }
    versions[package] = version
    monkeypatch.setattr(compat, "distribution_version", versions.get)
    before, after = object(), object()
    target = stub_module("codec_gate", decode=before)
    factory = Mock(return_value=after)
    engine.register(
        [replace(patch.PATCHES[index], target="codec_gate:decode", replace=factory)]
    )
    engine.install()
    record = engine.report()["patches"][0]
    if allowed:
        assert record["status"] == "applied" and target.decode is after
        factory.assert_called_once_with(before)
    else:
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        assert target.decode is before
        factory.assert_not_called()


def test_unsupported_modes_inputs_and_relaxed_policy_delegate(monkeypatch):
    from PIL import ImageFile

    native = Mock(return_value=object())
    monkeypatch.setattr(patch, "_native_alias", lambda *a: True)
    monkeypatch.setattr(patch, "_missing_codecs", lambda: frozenset(("PNG", "JPEG")))
    decode = patch.replace_decode_image(native)
    data = tensor(encoded(Image.new("RGB", (2, 2))))
    for value, mode in (
        (data, ImageReadMode.GRAY),
        (data, ImageReadMode.RGB_ALPHA),
        (data[::2], ImageReadMode.RGB),
        (torch.ones(3), ImageReadMode.RGB),
    ):
        assert decode(value, mode) is native.return_value
        native.assert_called_with(value, mode, False)
    monkeypatch.setattr(ImageFile, "LOAD_TRUNCATED_IMAGES", True)
    assert decode(data, ImageReadMode.RGB) is native.return_value
    native.assert_called_with(data, ImageReadMode.RGB, False)


def test_binary_png_expands_to_byte_values(decoder):
    pixels = np.array([[False, True, False], [True, False, True]])
    raw = tensor(encoded(Image.fromarray(pixels)))
    np.testing.assert_array_equal(
        decoder(raw).numpy()[0], pixels.astype(np.uint8) * 255
    )


def test_decode_stays_cpu_under_default_device_context(decoder):
    raw = tensor(encoded(Image.new("RGB", (2, 3), (10, 20, 30))))
    with torch.device("meta"):
        result = decoder(raw, "RGB")
    assert result.device.type == "cpu"
    np.testing.assert_array_equal(result[:, 0, 0].numpy(), [10, 20, 30])


def test_path_inputs_survive_unloaded_ops(decoder, monkeypatch, tmp_path):
    # torchvision 0.26+ leaves the image ops namespace empty when the
    # extension fails to load; path inputs must still reach the fallback
    # decoder, and unreadable paths keep the native RuntimeError rejection.
    monkeypatch.setattr(torch.ops.image, "read_file", None, raising=False)
    path = tmp_path / "image.png"
    path.write_bytes(encoded(Image.new("RGB", (2, 3), (10, 20, 30))))
    for source in (str(path), path):
        result = decoder(source)
        np.testing.assert_array_equal(result[:, 0, 0].numpy(), [10, 20, 30])
    with pytest.raises(RuntimeError):
        decoder(tmp_path / "missing.png")


def test_annotation_reader_survives_unloaded_ops(monkeypatch, tmp_path):
    monkeypatch.setattr(patch, "_missing_codecs", lambda: frozenset(("PNG", "JPEG")))
    monkeypatch.setattr(torch.ops.image, "read_file", None, raising=False)
    reader = patch.replace_annotation_read(tv_image.read_image)
    assert reader is not None
    path = tmp_path / "image.png"
    path.write_bytes(encoded(Image.new("RGB", (2, 3), (10, 20, 30))))
    result = reader(str(path))
    assert result.dtype == torch.uint8
    np.testing.assert_array_equal(result[:, 0, 0].numpy(), [10, 20, 30])
