"""Preserve grouped expert GEMM for misaligned BF16 views of flat parameters."""

import functools

from ..._engine import AttrPatch
from ..._engine.compat import has_positional_signature


def replace_grouped_mm(original):
    import torch

    if (
        not hasattr(torch, "musa")
        or hasattr(original, "__wrapped__")
        or not has_positional_signature(original, ("input", "weight", "offs"))
    ):
        return None
    plain = (torch.Tensor, torch.nn.Parameter)

    @functools.wraps(original)
    def grouped_mm(input, weight, offs):
        if (
            type(weight) in plain
            and weight.device.type == "musa"
            and type(input) in plain
            and type(offs) in plain
            and weight.device == input.device == offs.device
            and weight.dtype == input.dtype == torch.bfloat16
            and input.ndim == 2
            and weight.ndim == 3
            and input.layout == weight.layout == torch.strided
            and not torch.compiler.is_compiling()
        ):
            # ATen requires a 16-byte base address even for dense BF16 views.
            # clone preserves the dense transpose and its gradient edge. Check
            # pointer metadata only, never offsets values or device contents.
            if input.data_ptr() % 16 and input.is_contiguous():
                input = input.clone()
            if weight.data_ptr() % 16 and (
                weight.is_contiguous() or weight.transpose(1, 2).is_contiguous()
            ):
                weight = weight.clone()
        return original(input, weight, offs)

    return grouped_mm


PATCHES = (
    AttrPatch(
        id="transformers.moe.grouped-mm-alignment",
        target="transformers.integrations.moe:_grouped_mm",
        replace=replace_grouped_mm,
        version_gates=("transformers >=5.16,<5.20", "torch_musa >=2.13,<2.14"),
        rationale="ZeRO-2 flat parameter offsets can leave a dense Kimi expert weight below the 16-byte alignment required by the native grouped GEMM.",
        strategy="Realign only unaligned dense BF16 MUSA operands before calling the original grouped GEMM, preserving the native kernel, offsets, transpose layout and autograd edges.",
        upstream="Transformers 5.16.0 through 5.19.0 _grouped_mm and _grouped_linear; ATen GroupedMMUtils.h on the torch_musa 2.13 stack. See PATCH_LEDGER for release fingerprints.",
        remove_when="Native HF/MUSA grouped GEMM accepts the misaligned BF16 ZeRO views and matches forward, input and expert weight gradients.",
    ),
)
