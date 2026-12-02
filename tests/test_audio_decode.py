"""Video audio uses real lossless samples and preserves upstream backend choices."""

import base64
import importlib.util
import inspect
from fractions import Fraction
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from training_musa_adaptor.patches.transformers import audio_decode as patch


@pytest.fixture
def factory(monkeypatch, stub_module):
    resolve = Mock(side_effect=lambda audio, timeout=None: audio)
    identify = Mock(side_effect=lambda audio: audio.rsplit(".", 1)[-1])
    stub_module(
        "transformers",
        audio_utils=SimpleNamespace(
            _format_from_source=identify,
            _resolve_audio_source=resolve,
        ),
    )
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name: object() if name == "av" else None
    )
    original = Mock(return_value=object())
    return patch.replace_load_audio(original), original, resolve, identify


@pytest.mark.parametrize(
    "backend,audio",
    [
        ("librosa", "clip.mp4"),
        ("torchcodec", "clip.mp4"),
        ("torchaudio", "clip.mp4"),
        ("bad", "clip.mp4"),
        ("auto", "clip.wav"),
        ("auto", np.zeros(4)),
    ],
)
def test_other_backends_delegate_without_resolving(factory, backend, audio):
    wrapped, original, resolve, _ = factory
    assert wrapped(audio, 22050, 1.5, backend) is original.return_value
    original.assert_called_once_with(
        audio, sampling_rate=22050, timeout=1.5, backend=backend
    )
    resolve.assert_not_called()


def test_installed_torchcodec_owns_errors(monkeypatch, stub_module):
    stub_module("transformers", audio_utils=object())
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    assert patch.replace_load_audio(object()) is None


@pytest.mark.integration
@pytest.mark.parametrize("rate,channels", [(48000, 1), (16000, 2), (44100, 1)])
def test_real_lossless_audio_resampling(factory, tmp_path, rate, channels):
    av = pytest.importorskip("av")
    wrapped, original, resolve, identify = factory
    path = tmp_path / "signal.mkv"
    samples = np.full((rate // 10, channels), 8192, dtype=np.int16)
    if channels == 2:
        samples[:, 1] = -4096
    with av.open(str(path), "w") as container:
        stream = container.add_stream("pcm_s16le", rate=rate)
        stream.layout = "mono" if channels == 1 else "stereo"
        frame = av.AudioFrame.from_ndarray(
            samples.reshape(1, -1), format="s16", layout=stream.layout.name
        )
        frame.sample_rate = rate
        frame.pts = 0
        frame.time_base = Fraction(1, rate)
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    result = wrapped(str(path), timeout=1.25)
    expected = 0.25 if channels == 1 else (0.25 - 0.125) / np.sqrt(2)
    assert result.shape == (1600,) and result.dtype == np.float32
    np.testing.assert_allclose(result, expected, atol=2e-7, rtol=0)
    resolve.assert_called_once_with(str(path), timeout=1.25)
    original.assert_not_called()
    # The upstream resolver can return bytes for data URIs or HTTP responses.
    resolve.reset_mock()
    resolve.side_effect = None
    resolve.return_value = path.read_bytes()
    identify.return_value = "mkv"
    identify.side_effect = None
    uri = "data:video/mkv;base64," + base64.b64encode(path.read_bytes()).decode()
    np.testing.assert_array_equal(wrapped(uri), result)
    resolve.assert_called_once_with(uri, timeout=None)


@pytest.mark.integration
def test_decoder_failure_is_not_retried(factory, tmp_path):
    av = pytest.importorskip("av")
    wrapped, original, resolve, _ = factory
    path = tmp_path / "broken.mp4"
    path.write_bytes(b"not a media file")
    with pytest.raises(av.error.InvalidDataError):
        wrapped(str(path))
    resolve.assert_called_once()
    original.assert_not_called()


def test_actual_signature_and_invalid_rate_delegate(factory):
    wrapped, original, resolve, _ = factory
    params = list(inspect.signature(wrapped, follow_wrapped=False).parameters.values())
    assert [p.name for p in params] == ["audio", "sampling_rate", "timeout", "backend"]
    assert [p.default for p in params[1:]] == [16000, None, "auto"]
    assert all(p.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD for p in params)
    assert wrapped("clip.mp4", sampling_rate=0) is original.return_value
    resolve.assert_not_called()


@pytest.mark.parametrize(
    "package,version,applied",
    [
        ("transformers", "5.15.1", False),
        ("transformers", "5.17.0", True),
        ("transformers", "5.20.0", False),
        ("av", "17.0.0", False),
        # The av window is ">=17.1,<19.1" (installed av 19.0.2); boundaries
        # are probed just outside that
        # interval and in-window lines are probed for acceptance.
        ("av", "18.1.1", True),
        ("av", "19.0.2", True),
        ("av", "19.1.0", False),
    ],
)
def test_version_gate_boundaries(
    engine, stub_module, monkeypatch, package, version, applied
):
    from dataclasses import replace

    from training_musa_adaptor._engine import compat as _compat

    versions = {"transformers": "5.16.1", "av": "17.1.0", "torch-musa": "2.7.1"}
    versions[package] = version
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    original = object()
    replacement = object()
    target = stub_module("audio_gate_target", load=original)
    factory = Mock(return_value=replacement)
    engine.register(
        [replace(patch.PATCHES[0], target="audio_gate_target:load", replace=factory)]
    )
    engine.install()
    record = engine.report()["patches"][0]
    if applied:
        assert record["status"] == "applied"
        assert target.load is replacement
        factory.assert_called_once_with(original)
    else:
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        assert target.load is original
        factory.assert_not_called()


@pytest.mark.integration
def test_video_without_audio_is_not_silent_success(factory, tmp_path):
    av = pytest.importorskip("av")
    wrapped, original, _, _ = factory
    path = tmp_path / "silent.mp4"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=1)
        stream.width = stream.height = 16
        stream.pix_fmt = "yuv420p"
        frame = av.VideoFrame.from_ndarray(
            np.zeros((16, 16, 3), dtype=np.uint8), format="rgb24"
        )
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    with pytest.raises(RuntimeError, match="No audio stream"):
        wrapped(str(path))
    original.assert_not_called()


@pytest.mark.integration
def test_resampled_tone_preserves_phase_and_amplitude(factory, tmp_path):
    av = pytest.importorskip("av")
    wrapped, _, _, _ = factory
    path = tmp_path / "tone.mkv"
    source_rate, target_rate, frequency = 48000, 16000, 1000
    signal = np.rint(
        8192 * np.sin(2 * np.pi * frequency * np.arange(4800) / source_rate)
    ).astype(np.int16)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("pcm_s16le", rate=source_rate)
        stream.layout = "mono"
        frame = av.AudioFrame.from_ndarray(signal[None], format="s16", layout="mono")
        frame.sample_rate = source_rate
        frame.pts = 0
        frame.time_base = Fraction(1, source_rate)
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    actual = wrapped(str(path), sampling_rate=target_rate)
    expected = 0.25 * np.sin(2 * np.pi * frequency * np.arange(1600) / target_rate)
    assert actual.shape == expected.shape
    # Exclude finite resampler edge transients; use a three-PCM-step budget
    # for quantization and passband approximation, not a decoder self-reference.
    np.testing.assert_allclose(actual[32:-32], expected[32:-32], atol=3 / 32768, rtol=0)
