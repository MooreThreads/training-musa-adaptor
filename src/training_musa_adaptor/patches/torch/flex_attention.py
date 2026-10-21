"""Keep the FlexDecoding accumulator reshape at its padded tile width."""

from __future__ import annotations

from typing import Any, cast

from ..._engine import AttrPatch

_BROKEN = "acc = acc.reshape(G, BLOCK_M_PER_HQ, V_HEAD_DIM)"
_FIXED = "acc = acc.reshape(G, BLOCK_M_PER_HQ, V_HEAD_DIM_ROUNDED)"


def corrected_source(source: str) -> str | None:
    required = (
        "acc = tl.zeros([BLOCK_M, V_HEAD_DIM_ROUNDED], dtype=tl.float32)",
        "offs_vd = tl.arange(0, V_HEAD_DIM_ROUNDED)",
        "mask = (idx_m < Q_LEN) & (idx_d < V_HEAD_DIM)",
    )
    if source.count(_BROKEN) != 1 or any(part not in source for part in required):
        return None
    return source.replace(_BROKEN, _FIXED)


def replace_decode_template(original: Any) -> Any:
    import torch

    if not hasattr(torch, "musa") or torch.version.cuda is not None:
        return None
    from torch._inductor.codegen.common import jinja2_env
    from torch._inductor.kernel.flex import common, flex_decoding
    from torch._inductor.select_algorithm import TritonTemplate

    owner = flex_decoding.flex_decoding_template
    if (
        type(owner) is not TritonTemplate
        or owner.template is not original
        or TritonTemplate.all_templates.get("flex_decoding") is not owner
        or getattr(owner, "_cache_codegen_enabled_for_template", True)
    ):
        return None
    environment: Any = jinja2_env()
    if environment is None or getattr(original, "environment", None) is not environment:
        return None
    source = "".join(
        common.load_template(name) for name in ("flex_decode", "utilities", "common")
    )
    fixed = corrected_source(source)
    if fixed is None:
        return None
    # Use the existing environment directly. The constructor helper resets a
    # shared Jinja filter, which a replacement factory must not mutate.
    render = cast(Any, environment).from_string
    baseline = render(source)
    # Do not overwrite an already modified Jinja program. Replacing only this
    # attribute keeps the template owner, registry, grid and all aliases intact.
    root = getattr(original, "root_render_func", None)
    if (
        root is None
        or getattr(root, "__code__", None) != baseline.root_render_func.__code__
        or original.globals != baseline.globals
    ):
        return None
    return render(fixed)


PATCHES = (
    AttrPatch(
        id="torch.inductor.flex-attention.musa-value-tail",
        target="torch._inductor.kernel.flex.flex_decoding:flex_decoding_template.template",
        replace=replace_decode_template,
        version_gates=("torch >=2.9.0,<2.9.1", "torch_musa >=2.9.0,<2.9.1"),
        rationale="FlexDecoding allocates V_HEAD_DIM_ROUNDED accumulator columns but reshapes to V_HEAD_DIM, which fails for non-power-of-two value dimensions such as SeamlessM4T's 18-wide heads.",
        strategy="Replace only the verified native Jinja template's accumulator reshape with the rounded tile width; retain the existing logical-width store mask, scale, block-mask/score modifiers, forward/backward routing and template registry identity. Decline foreign or codegen-cache-enabled templates.",
        upstream="The same rounded allocation/logical reshape mismatch exists in Torch v2.7.1's inline flex_decoding source and vendor 0fabc3ba's kernel/flex/templates/flex_decode.py.jinja. The 2.9 template owner exposes .template and uses codegen caching=False; the new module layout limits this variant to the audited 2.9 line.",
        remove_when="Remove when the native decoding template reshapes with V_HEAD_DIM_ROUNDED and non-power-of-two forward/backward, GQA, mask/modifier and original SeamlessM4T regressions pass without this patch.",
    ),
)
