"""Retain optional generation outputs beyond the next MUSA graph replay."""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch


def replace_compiled_call(original: Any) -> Any:
    if (
        getattr(original, "__module__", None) != "transformers.modeling_utils"
        or getattr(original, "__qualname__", None)
        != "PreTrainedModel.get_compiled_call"
        or "_compiled_call"
        not in getattr(getattr(original, "__code__", None), "co_names", ())
    ):
        return None
    import torch
    from transformers.utils import ModelOutput

    @functools.wraps(original)
    def get_compiled_call(self, compile_config):
        compiled = original(self, compile_config)
        if compiled is not getattr(self, "_compiled_call", None):
            return compiled
        if not callable(compiled):
            return compiled

        @functools.wraps(compiled)
        def call(*args, **kwargs):
            outputs = compiled(*args, **kwargs)
            if torch.is_grad_enabled() or not isinstance(outputs, ModelOutput):
                return outputs
            # Native compiled Module.__call__ accepts variadic model-specific
            # inputs. Copy only requested optional tensor outputs after graph
            # execution, never cache state or logits. Keep repeated aliases.
            copies = {}

            def clone(value):
                if type(value) is torch.Tensor and value.device.type == "musa":
                    key = id(value)
                    if key not in copies:
                        copies[key] = value.clone()
                    return copies[key]
                if type(value) is tuple:
                    items = tuple(clone(item) for item in value)
                    if all(a is b for a, b in zip(items, value, strict=True)):
                        return value
                    return items
                return value

            for name in (
                "attentions",
                "hidden_states",
                "decoder_attentions",
                "decoder_hidden_states",
                "cross_attentions",
            ):
                value = getattr(outputs, name, None)
                if value is not None:
                    copied = clone(value)
                    if copied is not value:
                        setattr(outputs, name, copied)
            return outputs

        return call

    return get_compiled_call


PATCHES = (
    AttrPatch(
        id="transformers.generation.musa-graph-output-lifetime",
        target="transformers.modeling_utils:PreTrainedModel.get_compiled_call",
        replace=replace_compiled_call,
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "torch >=2.9.0,<2.9.1",
            "torch_musa >=2.9.0,<2.9.1",
        ),
        rationale="HF generation copies logits but retains compiled attention/hidden tensors directly; MUSA graph replay can overwrite their storage before generation returns.",
        strategy="Wrap only the actual cached compiled callable; outside graph execution and under no-grad, clone plain MUSA optional attention/hidden outputs while preserving tuple structure and repeated tensor aliases. Leave logits, cache, CPU/subclasses, grad-enabled calls and native eager exceptions unchanged.",
        upstream="PreTrainedModel.get_compiled_call is AST-identical in HF v5.15.1 through v5.19.0. Current generation _sample appends attention/hidden outputs without copying, unlike logits. Current MUSA 08d66e7 graph output lifetime enforcement reproduced on local HF 5.16.1/Torch 2.9 vendor build.",
        remove_when="Remove when upstream generation retains independently readable optional outputs through subsequent graph replay, verified by value comparisons and retained-cache continuation rather than shape-only checks.",
    ),
)
