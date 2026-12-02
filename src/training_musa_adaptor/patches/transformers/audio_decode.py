"""Use installed PyAV for hinted video audio when TorchCodec is absent."""

from __future__ import annotations

import functools
from typing import Any, cast

from ..._engine import AttrPatch

# HF targets/callers match v5.16.1; public Torch operations and unchanged
# DeepSpeed partitioner re-audited on the 2.9.0.post1 image. <2.9.1 remains
# a conservative review boundary; see IMAGE_VERSION_GATE_AUDIT_2026-10-19.md.


_VIDEO_CONTAINERS = frozenset(("mp4", "m4v", "mov", "mkv", "webm", "avi"))


def replace_load_audio(original: Any) -> Any:
    from importlib.util import find_spec

    from transformers import audio_utils

    # An installed TorchCodec owns its capability/ABI errors, even if its
    # version cannot serve this input. Do not catch an execution error and retry.
    if find_spec("torchcodec") is not None or find_spec("av") is None:
        return None
    identify = audio_utils._format_from_source
    resolve = audio_utils._resolve_audio_source

    @functools.wraps(original)
    def load_audio(audio, sampling_rate=16000, timeout=None, backend="auto"):
        if (
            backend != "auto"
            or not isinstance(audio, str)
            or identify(audio) not in _VIDEO_CONTAINERS
            or (
                sampling_rate is not None
                and (type(sampling_rate) is not int or sampling_rate <= 0)
            )
        ):
            return original(
                audio, sampling_rate=sampling_rate, timeout=timeout, backend=backend
            )

        from io import BytesIO

        import av
        import numpy as np

        source = resolve(audio, timeout=timeout)
        with av.open(
            BytesIO(source) if isinstance(source, bytes) else source, mode="r"
        ) as container:
            stream = container.streams.best("audio")
            if stream is None:
                raise RuntimeError("No audio stream found in the video source")
            resampler = av.AudioResampler(
                format="fltp", layout="mono", rate=sampling_rate
            )
            chunks: list[np.ndarray[Any, Any]] = []
            for frame in container.decode(stream):
                chunks.extend(
                    out.to_ndarray()[0]
                    for out in resampler.resample(cast(av.AudioFrame, frame))
                )
            chunks.extend(out.to_ndarray()[0] for out in resampler.resample(None))
        if not chunks:
            raise RuntimeError("The audio stream contained no decoded samples")
        return np.concatenate(chunks)

    return load_audio


PATCHES = (
    AttrPatch(
        id="transformers.audio.video-pyav-auto",
        target="transformers.audio_utils:load_audio",
        replace=replace_load_audio,
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "av >=17.1,<19.1",
        ),
        rationale="With TorchCodec absent, HF auto selects librosa and rejects video audio before decoding despite an installed PyAV/FFmpeg stack.",
        strategy="Only for auto and a recognized video-container hint, resolve the source once using upstream timeout/URI handling, select FFmpeg's best audio stream, decode and resample to mono float32 including the resampler tail. Preserve explicit backend requests and installed TorchCodec ownership. Other inputs delegate; decoder errors propagate without retry.",
        upstream="HF audio_utils load_audio/format/resolve audited at 5.15.1, 5.16.1, 5.17.0, 5.18.0 and 5.19.0 (contract surface unchanged; 5.20.0 audio_utils identical to 5.19.0); PyAV open/best/decode/AudioResampler/resample/to_ndarray audited at 17.1.0, 18.0.0, 18.1.0, 18.1.1, 19.0.0, 19.0.1 and 19.0.2 (installed) from PyPI wheel sources with only additive changes to this contract; av <19.1 is a conservative audited boundary, not a proven break. Original runtime pinned to 5.16.1 with PyAV 17.1.0, source and analytic PCM evidence in the audio evidence record.",
        remove_when="Remove when upstream auto selection can use an installed video-audio decoder on this stack; verify mono/stereo resampling, URI/timeout/error behavior and both original Omni nodes without the patch.",
    ),
)
