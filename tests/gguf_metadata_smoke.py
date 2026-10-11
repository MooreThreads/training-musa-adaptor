"""Real version bounds and local GGUF tensor loading without model downloads."""

import json
import tempfile
from pathlib import Path

import numpy as np
import torch

import training_musa_adaptor as adaptor


def main():
    adaptor.install()
    from gguf import GGUFWriter
    from transformers import LlamaConfig, LlamaForCausalLM
    from transformers.modeling_gguf_pytorch_utils import load_gguf_checkpoint
    from transformers.utils.import_utils import _is_package_available, is_gguf_available

    assert _is_package_available("gguf", return_version=True) == (True, "0.19.0")
    assert is_gguf_available() and not is_gguf_available("999.0.0")
    values = np.arange(32, dtype=np.float32).reshape(4, 8) / 8
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "tiny.gguf"
        writer = GGUFWriter(str(path), "llama")
        writer.add_name("tiny-validation")
        writer.add_tokenizer_model("llama")
        writer.add_token_list(["<unk>", "<s>", "</s>", "a"])
        writer.add_embedding_length(8)
        writer.add_block_count(1)
        writer.add_feed_forward_length(16)
        writer.add_head_count(2)
        writer.add_head_count_kv(2)
        writer.add_context_length(32)
        writer.add_layer_norm_rms_eps(1e-5)
        writer.add_tensor("token_embd.weight", values)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        with torch.device("cpu"):
            model = LlamaForCausalLM(
                LlamaConfig(
                    vocab_size=4,
                    hidden_size=8,
                    intermediate_size=16,
                    num_hidden_layers=1,
                    num_attention_heads=2,
                    num_key_value_heads=2,
                )
            )
        loaded = load_gguf_checkpoint(
            str(path), return_tensors=True, model_to_load=model
        )
        assert loaded["config"]["hidden_size"] == 8
        torch.testing.assert_close(
            loaded["tensors"]["model.embed_tokens.weight"],
            torch.from_numpy(values),
            atol=0,
            rtol=0,
        )
    records = {r["id"]: r["status"] for r in adaptor.report()["patches"]}
    assert records["transformers.gguf.distribution-version"] == "applied"
    print(
        json.dumps(
            dict(
                status="passed",
                real_version="0.19.0",
                excessive_minimum_rejected=True,
                tensor_values_exact=True,
            )
        )
    )


if __name__ == "__main__":
    main()
