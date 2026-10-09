"""Paged FA2 graph replay with physical padding and changing device offsets."""

import json

import torch
import torch_musa  # noqa: F401
from transformers import modeling_flash_attention_utils as fa

if not torch.musa.is_available():
    raise SystemExit(77)
functions, _ = fa.lazy_import_flash_attention("paged|flash_attention_2")
flash_attn_varlen_func = functions[1]
assert functions[2] is None
assert (
    fa.lazy_import_paged_flash_attention("paged|flash_attention_2")[0]
    is flash_attn_varlen_func
)
torch.manual_seed(112)
for dtype in (torch.float16, torch.bfloat16):
    for width in (64, 128):
        q = torch.randn(8, 32, width, device="musa", dtype=dtype)
        k = torch.randn(12, 4, width, device="musa", dtype=dtype)
        v = torch.randn_like(k)
        cq = torch.tensor([0, 3, 8, 8], device="musa", dtype=torch.int32)
        ck = torch.tensor([0, 5, 12, 12], device="musa", dtype=torch.int32)

        def call(q=q, k=k, v=v, cq=cq, ck=ck):
            return flash_attn_varlen_func(
                q,
                k,
                v,
                cu_seqlens_q=cq,
                cu_seqlens_k=ck,
                max_seqlen_q=8,
                max_seqlen_k=1024,
                causal=True,
                softmax_scale=0.125,
            )

        with torch.no_grad():
            stream = torch.musa.Stream()
            stream.wait_stream(torch.musa.current_stream())
            with torch.musa.stream(stream):
                for _ in range(3):
                    call()
            torch.musa.current_stream().wait_stream(stream)
            torch.musa.synchronize()
            graph = torch.musa.MUSAGraph()
            print("WARMED", flush=True)
            with torch.musa.graph(graph):
                output = call()
            print("CAPTURED", flush=True)
            for qs, ks in [
                ([0, 3, 8, 8], [0, 5, 12, 12]),
                ([0, 3, 5, 5], [0, 5, 9, 9]),
                ([0, 0, 8, 8], [0, 0, 12, 12]),
            ]:
                cq.copy_(torch.tensor(qs, dtype=torch.int32))
                ck.copy_(torch.tensor(ks, dtype=torch.int32))
                q.copy_(torch.randn_like(q))
                v.copy_(torch.randn_like(v))
                expected = call()
                graph.replay()
                torch.musa.synchronize()
                torch.testing.assert_close(
                    output[: qs[-1]], expected[: qs[-1]], rtol=0, atol=0
                )
                print(
                    json.dumps(
                        dict(dtype=str(dtype), width=width, q=qs, k=ks, status="passed")
                    ),
                    flush=True,
                )
