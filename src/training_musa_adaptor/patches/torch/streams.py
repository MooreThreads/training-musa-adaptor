"""Recognize the native MUSA default stream as a Dynamo stream value."""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch


def replace_traced_output(original: Any) -> Any:
    if (
        getattr(original, "__module__", None) != "torch._dynamo.variables.builder"
        or getattr(original, "__name__", None) != "handle_traced_output"
    ):
        return None
    names = getattr(getattr(original, "__code__", None), "co_names", ())
    if "StreamVariable" not in names or "default_stream" in names:
        return None
    import torch
    from torch._dynamo.utils import set_example_value
    from torch._dynamo.variables.ctx_manager import StreamVariable

    if not hasattr(torch, "musa") or torch.version.cuda is not None:
        return None
    native = torch.musa.default_stream
    if getattr(native, "__module__", None) != "torch_musa.core.stream":
        return None
    stream_type = torch.musa.Stream

    @functools.wraps(original)
    def handle_traced_output(
        example_value, tx, proxy, options, subclass_type, target_cls
    ):
        if (
            proxy.node.op == "call_function"
            and proxy.node.target is native
            and type(example_value) is stream_type
            and example_value.device.type == "musa"
        ):
            set_example_value(proxy.node, example_value)
            return StreamVariable(proxy, example_value, example_value.device, **options)
        return original(example_value, tx, proxy, options, subclass_type, target_cls)

    return handle_traced_output


PATCHES = (
    AttrPatch(
        id="torch.dynamo.musa-default-stream",
        target="torch._dynamo.variables.builder:handle_traced_output",
        replace=replace_traced_output,
        version_gates=("torch >=2.9.0,<2.9.1", "torch_musa >=2.9.0,<2.9.1"),
        rationale="The vendor registers default_stream as an in-graph function, but Dynamo only recognizes registered current_stream results as StreamVariable and rejects default_stream's non-Tensor return.",
        strategy="For the exact native MUSA default_stream FX call and plain MUSA Stream result, record the example and return native StreamVariable. Preserve the actual call, device argument, wait operations and all unrelated traced outputs.",
        upstream="Torch v2.7.1 and vendor 0fabc3ba handle_traced_output signatures and current_stream-only recognition audited; MUSA 08d66e7 core/stream.py and _dynamo/trace_rules.py audited. Runtime gate remains the local 2.9 line; source with explicit default_stream handling is declined.",
        remove_when="Remove when native Dynamo recognizes MUSA default streams with correct device-specific wait, context restoration and compiled execution semantics.",
    ),
)
