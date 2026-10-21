"""Keep caller-owned audio dictionaries reusable across ASR pipeline calls."""

from __future__ import annotations

import functools
import inspect
from typing import Any

from ..._engine import AttrPatch

# HF targets/callers match v5.16.1; public Torch operations and unchanged
# DeepSpeed partitioner re-audited on the 2.9.0.post1 image. <2.9.1 remains
# a conservative review boundary; see IMAGE_VERSION_GATE_AUDIT_2026-10-19.md.


def replace_preprocess(original: Any) -> Any:
    if (
        not inspect.isgeneratorfunction(original)
        or inspect.unwrap(original) is not original
        or original.__module__ != "transformers.pipelines.automatic_speech_recognition"
        or original.__qualname__ != "AutomaticSpeechRecognitionPipeline.preprocess"
    ):
        return None

    @functools.wraps(original)
    def preprocess(self, inputs, chunk_length_s=0, stride_length_s=None):
        # Copy when iteration begins, as the original generator also delays
        # validation and decoding. Keep array/tensor and metadata identities.
        payload = inputs.copy() if type(inputs) is dict else inputs
        return (
            yield from original(
                self,
                payload,
                chunk_length_s=chunk_length_s,
                stride_length_s=stride_length_s,
            )
        )

    return preprocess


PATCHES = (
    AttrPatch(
        id="transformers.asr.preserve-input-dict",
        target="transformers.pipelines.automatic_speech_recognition:AutomaticSpeechRecognitionPipeline.preprocess",
        replace=replace_preprocess,
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "torch_musa >=2.7.1,<2.9.1,!=2.8.*",
        ),
        rationale="ASR preprocess pops audio, sampling_rate and stride from the caller's dictionary; reusing the same input fails before the second model invocation.",
        strategy="Shallow-copy only plain dictionaries at the original generator's iteration boundary, then yield from the captured native preprocess. Preserve audio/metadata references, laziness, arguments, generator return/close and original errors. Non-dict inputs, dictionary subclasses and preexisting custom preprocess implementations retain ownership.",
        upstream="HF5.15.1/5.16.1/5.17.0 ASR preprocess source/signature and dictionary pop sites audited; original assisted-generation input reuse and native feature-extractor contracts reproduced on HF5.16.1/MUSA2.7.1.",
        remove_when="Remove when native ASR preprocessing leaves caller dictionaries intact across repeated, partial and failing calls and matches the recorded native feature outputs without the wrapper.",
    ),
)
