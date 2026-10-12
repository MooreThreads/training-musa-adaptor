"""Native ASR feature extraction must preserve reusable dictionary inputs."""

import json

import numpy as np
import torch

import training_musa_adaptor as adaptor


def main():
    adaptor.install()
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        raise SystemExit(77)
    from transformers import (
        AutomaticSpeechRecognitionPipeline,
        Wav2Vec2Config,
        Wav2Vec2FeatureExtractor,
        Wav2Vec2ForCTC,
    )

    model = Wav2Vec2ForCTC(
        Wav2Vec2Config(
            vocab_size=8,
            hidden_size=8,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=16,
            conv_dim=(4,),
            conv_stride=(2,),
            conv_kernel=(3,),
            num_conv_pos_embeddings=8,
            num_conv_pos_embedding_groups=2,
        )
    )
    pipe = AutomaticSpeechRecognitionPipeline(
        model=model,
        feature_extractor=Wav2Vec2FeatureExtractor(),
        tokenizer=None,
        device="cpu",
    )
    original = AutomaticSpeechRecognitionPipeline.preprocess.__wrapped__
    audio = np.linspace(-1, 1, 320, dtype=np.float32)
    metadata = {"tag": "caller-owned"}
    cases = 0
    for key in ("raw", "array"):
        payload = {
            key: audio,
            "sampling_rate": 16000,
            "stride": (16, 16),
            "metadata": metadata,
            "path": "unused.wav",
        }
        keys = set(payload)
        before = audio.copy()
        for chunk in (0, 0.008):
            expected = list(
                original(
                    pipe, payload.copy(), chunk_length_s=chunk, stride_length_s=0.002
                )
            )
            for _ in range(2):
                actual = list(
                    pipe.preprocess(
                        payload, chunk_length_s=chunk, stride_length_s=0.002
                    )
                )
                assert len(actual) == len(expected)
                for a, b in zip(actual, expected, strict=True):
                    assert a.keys() == b.keys()
                    for name in a:
                        if isinstance(a[name], torch.Tensor):
                            torch.testing.assert_close(a[name], b[name], rtol=0, atol=0)
                        else:
                            assert a[name] == b[name]
                    assert a["metadata"] is metadata
                assert set(payload) == keys and payload[key] is audio
                assert np.array_equal(audio, before)
                cases += 1
        iterator = pipe.preprocess(payload, chunk_length_s=0.008, stride_length_s=0.002)
        next(iterator)
        iterator.close()
        assert set(payload) == keys
    invalid = {"array": audio, "stride": (1, 2)}
    try:
        next(pipe.preprocess(invalid))
    except ValueError as error:
        assert "sampling_rate" in str(error)
    else:
        raise AssertionError("invalid input accepted")
    assert set(invalid) == {"array", "stride"}
    print(
        json.dumps(
            {
                "native_preprocess_cases": cases,
                "caller_audio_unchanged": True,
                "partial_and_error_preserve_input": True,
            }
        )
    )


if __name__ == "__main__":
    main()
