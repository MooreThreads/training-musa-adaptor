"""Real generation values and ownership across fresh static MUSA caches."""

import argparse
import copy

import torch
from transformers import (
    BartConfig,
    BartForConditionalGeneration,
    CompileConfig,
    LlamaConfig,
    LlamaForCausalLM,
)


def tensors(cache):
    if hasattr(cache, "self_attention_cache"):
        yield from tensors(cache.self_attention_cache)
        yield from tensors(cache.cross_attention_cache)
    else:
        for layer in cache.layers:
            for name in ("keys", "values", "cumulative_length"):
                value = getattr(layer, name, None)
                if isinstance(value, torch.Tensor):
                    yield value


def take_snapshot(value):
    if isinstance(value, torch.Tensor):
        return value.cpu().clone()
    if isinstance(value, tuple):
        return tuple(take_snapshot(item) for item in value)
    return value


def clone_cache(cache):
    # Streams are not pickleable; share only immutable handles in the sequential
    # reference, while deepcopy creates independent cache tensors and counters.
    children = (
        (cache.self_attention_cache, cache.cross_attention_cache)
        if hasattr(cache, "self_attention_cache")
        else (cache,)
    )
    memo = {}
    for child in children:
        stream = getattr(child, "prefetch_stream", None)
        if stream is not None:
            memo[id(stream)] = stream
    copied = copy.deepcopy(cache, memo=memo)
    for before, after in zip(tensors(cache), tensors(copied), strict=True):
        if before.numel():
            assert before.data_ptr() != after.data_ptr()
    return copied


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("llama", "bart"), default="llama")
    parser.add_argument("--offload", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(2026)
    if args.model == "llama":
        model = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=32,
                hidden_size=32,
                intermediate_size=48,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                pad_token_id=0,
                eos_token_id=None,
            )
        )
    else:
        model = BartForConditionalGeneration(
            BartConfig(
                vocab_size=32,
                d_model=32,
                encoder_layers=2,
                decoder_layers=2,
                encoder_attention_heads=4,
                decoder_attention_heads=4,
                encoder_ffn_dim=48,
                decoder_ffn_dim=48,
                pad_token_id=0,
                eos_token_id=None,
                forced_eos_token_id=None,
                decoder_start_token_id=1,
                dropout=0.0,
            )
        )
    model = model.eval().to("musa")
    model.set_attn_implementation("eager")
    ids = torch.tensor([[3, 4, 5, 6], [7, 8, 9, 10]], device="musa")
    config = CompileConfig(fullgraph=True, dynamic=False)
    config._compile_all_devices = True
    kwargs = dict(
        do_sample=False,
        # Reserve room for the explicit post-generation continuation below.
        max_cache_len=12,
        return_dict_in_generate=True,
        output_scores=True,
        output_logits=True,
        output_hidden_states=True,
        output_attentions=True,
        compile_config=config,
        cache_implementation="offloaded_static" if args.offload else "static",
    )
    torch.compiler.reset()
    previous = []
    previous_outputs = []
    with torch.no_grad():
        for index, length in enumerate((4, 2, 3)):
            inputs = (ids + index) % 32
            mask = torch.ones_like(inputs)
            with torch.compiler.set_stance("force_eager"):
                reference = model.generate(
                    input_ids=inputs,
                    attention_mask=mask,
                    max_new_tokens=length,
                    **kwargs,
                )
            actual = model.generate(
                input_ids=inputs, attention_mask=mask, max_new_tokens=length, **kwargs
            )
            # Offload uses non-blocking D2H. Host cache snapshots/deepcopy must
            # wait for those transfers, including work on the prefetch stream.
            # This is test observation only, never a production synchronization.
            torch.musa.synchronize()
            assert hasattr(model, "_compiled_call")
            torch.testing.assert_close(actual.sequences, reference.sequences)
            for key in actual.keys():
                if key == "past_key_values":
                    continue
                torch.testing.assert_close(
                    actual[key], reference[key], atol=1e-5, rtol=1e-5
                )
            for old, saved in previous:
                current = list(tensors(old))
                assert len(current) == len(saved)
                for tensor, snapshot in zip(current, saved, strict=True):
                    torch.testing.assert_close(tensor.cpu(), snapshot, atol=0, rtol=0)
                assert old is not actual.past_key_values
            for old_outputs, saved_outputs in previous_outputs:
                for key, saved in saved_outputs.items():
                    torch.testing.assert_close(
                        take_snapshot(old_outputs[key]), saved, atol=0, rtol=0
                    )
            previous_outputs.append(
                (
                    actual,
                    {
                        key: take_snapshot(actual[key])
                        for key in actual.keys()
                        if key != "past_key_values"
                    },
                )
            )
            previous.append(
                (
                    actual.past_key_values,
                    [t.cpu().clone() for t in tensors(actual.past_key_values)],
                )
            )
            if args.offload and args.model == "bart":
                assert all(
                    layer.keys.device.type == "cpu"
                    for layer in actual.past_key_values.cross_attention_cache.layers
                )
            if index == 0:
                assert (
                    int(actual.past_key_values.get_seq_length())
                    < actual.past_key_values.get_max_length()
                )
                first_token = actual.sequences[:, -1:]
                if args.model == "llama":
                    continuation = {
                        "input_ids": first_token,
                        "attention_mask": torch.ones_like(actual.sequences),
                    }
                else:
                    continuation = {
                        "input_ids": inputs,
                        "attention_mask": mask,
                        "decoder_input_ids": first_token,
                        "decoder_attention_mask": torch.ones_like(actual.sequences),
                    }
                expected_next = model(
                    **continuation, past_key_values=clone_cache(actual.past_key_values)
                ).logits.cpu()
            print(
                f"PASS {args.model} offload={args.offload} generation={index} new_tokens={length}",
                flush=True,
            )
        resumed = model(**continuation, past_key_values=previous[0][0]).logits.cpu()
        torch.testing.assert_close(resumed, expected_next, atol=1e-5, rtol=1e-5)
        print("PASS retained first cache continues with unchanged logits", flush=True)


if __name__ == "__main__":
    main()
