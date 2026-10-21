"""Ordinary loading stays movable; explicit/offloaded pipelines retain guards."""

import tempfile
from pathlib import Path

import torch
import torch_musa  # noqa: F401
from transformers import (
    BertConfig,
    BertForSequenceClassification,
    BertTokenizer,
    pipeline,
)


def main():
    torch.manual_seed(43)
    config = BertConfig(
        vocab_size=8,
        hidden_size=16,
        num_attention_heads=2,
        intermediate_size=24,
        num_hidden_layers=2,
        num_labels=2,
    )
    config._attn_implementation = "eager"
    tokenizer = BertTokenizer(
        vocab={
            v: i
            for i, v in enumerate(
                ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world", "!"]
            )
        }
    )
    with tempfile.TemporaryDirectory() as directory:
        BertForSequenceClassification(config).eval().save_pretrained(directory)
        plain = BertForSequenceClassification.from_pretrained(directory).eval()
        assert not hasattr(plain, "hf_device_map")
        assert all(p.device.type == "cpu" for p in plain.parameters())
        runner = pipeline(
            "text-classification", model=plain, tokenizer=tokenizer, device="musa:0"
        )
        reference = runner("hello world")
        explicit = BertForSequenceClassification.from_pretrained(
            directory, device_map={"": "cpu"}
        )
        assert explicit.hf_device_map == {"": "cpu"}
        try:
            pipeline(
                "text-classification", model=explicit, tokenizer=tokenizer, device="cpu"
            )
        except ValueError as error:
            assert "accelerate" in str(error)
        else:
            raise AssertionError(
                "explicit map must retain native pipeline device conflict"
            )
        for offload in ("cpu", "disk"):
            mapping = {
                "bert.embeddings": 0,
                "bert.encoder.layer.0": offload,
                "bert.encoder.layer.1": 0,
                "bert.pooler": 0,
                "classifier": 0,
            }
            loaded = BertForSequenceClassification.from_pretrained(
                directory,
                device_map=mapping,
                offload_folder=str(Path(directory) / offload),
            ).eval()
            assert loaded.hf_device_map == mapping
            try:
                pipeline(
                    "text-classification", model=loaded, tokenizer=tokenizer, device=0
                )
            except ValueError as error:
                assert "accelerate" in str(error)
            else:
                raise AssertionError("offload model cannot be moved by Pipeline")
            try:
                loaded.to("musa:0")
            except RuntimeError as error:
                assert "offloaded" in str(error)
            else:
                raise AssertionError("Accelerate move protection missing")
            runner = pipeline("text-classification", model=loaded, tokenizer=tokenizer)
            for _ in range(2):
                actual = runner("hello world")
                assert actual[0]["label"] == reference[0]["label"]
                torch.testing.assert_close(
                    torch.tensor(actual[0]["score"]),
                    torch.tensor(reference[0]["score"]),
                )
                assert all(
                    p.device.type == "meta"
                    for p in loaded.bert.encoder.layer[0].parameters()
                )
    print(
        "ordinary CPU load -> MUSA pipeline; explicit map and CPU/disk offload guards PASS",
        flush=True,
    )


if __name__ == "__main__":
    main()
