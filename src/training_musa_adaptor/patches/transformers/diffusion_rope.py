"""Traceable K=1 RoPE outer product for the audited MUSA 2.9 compiler."""

from __future__ import annotations

import ast
import functools
import inspect
import textwrap
from types import FunctionType
from typing import Any

from ..._engine import AttrPatch, compat

_MODEL = "transformers.models.diffusion_gemma.modeling_diffusion_gemma"


def _rebind(wrapper, before, after):
    if type(wrapper) is not FunctionType or not wrapper.__closure__:
        return None
    try:
        values = [cell.cell_contents for cell in wrapper.__closure__]
    except ValueError:
        return None
    if sum(value is before for value in values) != 1:
        return None
    after_closure = (lambda: after).__closure__
    assert after_closure is not None
    cell = after_closure[0]
    closure = tuple(
        cell if value is before else old
        for value, old in zip(values, wrapper.__closure__, strict=True)
    )
    replacement: Any = FunctionType(
        wrapper.__code__,
        wrapper.__globals__,
        wrapper.__name__,
        wrapper.__defaults__,
        closure,
    )
    replacement.__kwdefaults__ = wrapper.__kwdefaults__
    functools.update_wrapper(replacement, wrapper)
    replacement.__wrapped__ = after
    return replacement


def replace_rope(original: Any) -> Any:
    import torch

    dynamic = getattr(original, "__wrapped__", None)
    raw = getattr(dynamic, "__wrapped__", None)
    if (
        type(original) is not FunctionType
        or type(dynamic) is not FunctionType
        or type(raw) is not FunctionType
        or getattr(raw, "__wrapped__", None) is not None
        or raw.__closure__
        or original.__globals__.get("__name__") != "torch.utils._contextlib"
        or dynamic.__globals__.get("__name__") != "transformers.modeling_rope_utils"
        or raw.__globals__.get("__name__") != _MODEL
    ):
        return None
    try:
        lines, first_line = inspect.getsourcelines(raw)
    except (OSError, TypeError):
        return None
    tree = ast.parse(textwrap.dedent("".join(lines)))
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        return None
    definition = tree.body[0]
    if not compat.has_positional_signature(
        raw, ("self", "x", "position_ids", "layer_type")
    ):
        return None
    definition.decorator_list = []
    definition.returns = None
    for arg in definition.args.args:
        arg.annotation = None
    namespace: dict[str, Any] = {}
    exec(
        compile(tree, raw.__code__.co_filename, "exec", dont_inherit=True),
        raw.__globals__,
        namespace,
    )
    baseline = namespace[definition.name]
    if (
        raw.__defaults__ != baseline.__defaults__
        or raw.__kwdefaults__ != baseline.__kwdefaults__
    ):
        return None
    if any(
        getattr(raw.__code__, key) != getattr(baseline.__code__, key)
        for key in ("co_code", "co_consts", "co_names", "co_varnames")
    ):
        return None
    products = [
        node
        for node in ast.walk(definition)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult)
    ]
    if len(products) != 1:
        return None
    product = products[0]
    if not isinstance(product.left, ast.Name) or not isinstance(
        product.right, ast.Name
    ):
        return None
    # A dynamic RoPE provider may replace a plain buffer with a subclass after
    # the outer selection. Preserve that subclass's original matmul dispatch.
    predicate = ast.parse(
        f"type({product.left.id}) is torch.Tensor and "
        f"type({product.right.id}) is torch.Tensor and "
        f"{product.left.id}.dtype == torch.float32 and {product.right.id}.dtype == torch.float32 and "
        f"{product.left.id}.ndim >= 2 and {product.right.id}.ndim >= 2 and "
        f"{product.left.id}.shape[-1] == 1 and {product.right.id}.shape[-2] == 1",
        mode="eval",
    ).body

    class Rewrite(ast.NodeTransformer):
        def visit_BinOp(self, node):
            if node is product:
                return ast.copy_location(
                    ast.IfExp(
                        test=predicate,
                        body=ast.BinOp(left=node.left, op=ast.Mult(), right=node.right),
                        orelse=node,
                    ),
                    node,
                )
            return self.generic_visit(node)

    tree = Rewrite().visit(tree)
    ast.fix_missing_locations(tree)
    ast.increment_lineno(tree, first_line - 1)
    namespace = {}
    exec(
        compile(tree, raw.__code__.co_filename, "exec", dont_inherit=True),
        raw.__globals__,
        namespace,
    )
    rewritten = functools.update_wrapper(namespace[definition.name], raw)
    del rewritten.__wrapped__
    inner = _rebind(dynamic, raw, rewritten)
    wrapped = _rebind(original, dynamic, inner) if inner is not None else None
    owner = raw.__globals__.get("DiffusionGemmaTextRotaryEmbedding")
    if wrapped is None or owner is None:
        return None
    plain = (torch.Tensor, torch.nn.Parameter)

    @functools.wraps(original)
    def forward(self, x, position_ids, layer_type):
        if (
            type(self) is owner
            and type(x) in plain
            and type(position_ids) in plain
            and x.device.type == "musa"
            and position_ids.device == x.device
            and x.dtype in (torch.float32, torch.float16, torch.bfloat16)
            and position_ids.ndim == 2
            and type(layer_type) is str
            and type(getattr(self, f"{layer_type}_inv_freq", None)) is torch.Tensor
        ):
            return wrapped(self, x, position_ids, layer_type)
        return original(self, x, position_ids, layer_type)

    return forward


PATCHES = (
    AttrPatch(
        id="transformers.diffusion-gemma.rope.fp32-outer-product.torch29",
        target="transformers.models.diffusion_gemma.modeling_diffusion_gemma:DiffusionGemmaTextRotaryEmbedding.forward",
        replace=replace_rope,
        version_gates=(
            "transformers >=5.16.1,<5.19",
            "torch_musa >=2.9.0,<2.10.0",
        ),
        rationale="Inductor lowers the RoPE K=1 product to MM with a zero singleton leading stride; native MUSA rejects ldb=0. The older TorchFunctionMode repair exposes an unrelated TensorBase.float graph break.",
        strategy="Match the matmul in the loaded native RoPE method, replace its sole matmul with an equivalent broadcast multiply, and clone the existing no_grad/dynamic-RoPE closures without altering their state or globals. Select plain MUSA inputs only; preserve CPU, subclasses, unknown sources and invalid calls. No global matmul replacement or runtime kernel-error fallback.",
        upstream="HF v5.15.1-v5.17 share the forward body; v5.18 only changes MPS autocast selection and retains the same product contract. v5.19 replaces the outer product upstream, so the gate excludes it. Existing 2.7 patch remains unchanged; actual runtime coverage is HF5.16.1/Torch-MUSA2.9.0.post1.",
        remove_when="Remove when the native compiled RoPE product handles singleton zero strides and fullgraph static generation, dtype/autocast and dynamic frequency updates pass without this variant.",
    ),
)
