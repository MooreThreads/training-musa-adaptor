"""Carry Qwen ViT angles to torch.rope without reconstructing them from cos/sin.

ms-swift and mcore-bridge both use these HF vision towers. The audited HF
forward computes angles once, but only passes cos/sin to every block. Two
local expression edits retain those angles in the same per-forward tuple and
consume them at attention. Public cos/sin calls still use the original helper.
No model forward is copied, no global/tensor cache or framework hook is added.
"""

from __future__ import annotations

import ast
import functools
import inspect
import textwrap
from collections.abc import Callable
from types import FunctionType
from typing import Any, cast

from ..._engine import AttrPatch

# Version gates select the audited release line. This smaller structural probe
# rejects a different callable while accepting harmless vendor backports,
# docstring changes and patch releases within that line.


def _matches_contract(definition: ast.FunctionDef, positions: bool) -> bool:
    if positions:
        pairs = [
            node
            for node in ast.walk(definition)
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "position_embeddings"
                for target in node.targets
            )
            and isinstance(node.value, ast.Tuple)
            and len(node.value.elts) == 2
            and all(
                isinstance(item, ast.Call)
                and isinstance(item.func, ast.Attribute)
                and item.func.attr in ("cos", "sin")
                and isinstance(item.func.value, ast.Name)
                for item in node.value.elts
            )
        ]
        return len(pairs) == 1 and any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "cat"
            for node in ast.walk(definition)
        )
    calls = [
        node
        for node in ast.walk(definition)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "apply_rotary_pos_emb_vision"
    ]
    return (
        len(calls) == 1
        and len(calls[0].args) >= 4
        and all(
            isinstance(argument := calls[0].args[index], ast.Name)
            and argument.id == name
            for index, name in ((0, "query_states"), (1, "key_states"))
        )
    )


class _Positions(tuple):
    """An ordinary pair of cos/sin tensors, with call-local angle provenance."""

    angles: Any
    versions: tuple[int, int, int]

    def __new__(cls, cos, sin, angles):
        result = super().__new__(cls, (cos, sin))
        result.angles = angles
        result.versions = (cos._version, sin._version, angles._version)
        return result


def make_positions(angles):
    import torch

    cos, sin = angles.cos(), angles.sin()
    if (
        type(angles) is torch.Tensor
        and angles.device.type == "musa"
        and angles.dtype == torch.float32
        and not angles.requires_grad
        and not torch.is_inference(angles)
        and not torch.is_inference(cos)
        and not torch.compiler.is_compiling()
    ):
        return _Positions(cos, sin, angles)
    return cos, sin


def apply_rope(q, k, positions, original):
    import torch

    cos, sin = positions
    if type(positions) is _Positions:
        angles = positions.angles
        if (
            callable(getattr(torch, "rope", None))
            and type(q) is torch.Tensor
            and type(k) is torch.Tensor
            and q.device.type == "musa"
            and q.device == k.device == angles.device
            and q.ndim == k.ndim == 3
            and q.shape == k.shape
            and q.shape[-1] > 0
            and q.shape[-1] % 2 == 0
            and angles.shape == (q.shape[0], q.shape[-1])
            and q.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and k.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and not any(t.requires_grad for t in (cos, sin, angles))
            and positions.versions == (cos._version, sin._version, angles._version)
        ):
            # HF computes both products and their sum in FP32 even under
            # autocast. Keep that contract, and let native autograd handle q/k.
            q_out = torch.rope(q.float().unsqueeze(1), angles, False, False)
            k_out = torch.rope(k.float().unsqueeze(1), angles, False, False)
            return q_out.squeeze(1).to(q.dtype), k_out.squeeze(1).to(k.dtype)
    return original(q, k, cos, sin)


def _rebind(wrapper, before, after):
    """Keep HF's config/output decorators, including their existing state."""
    if (
        wrapper.__globals__.get("__name__")
        not in ("transformers.utils.generic", "transformers.utils.output_capturing")
        or not wrapper.__closure__
    ):
        return None
    values = [cell.cell_contents for cell in wrapper.__closure__]
    if sum(value is before for value in values) != 1:
        return None
    closure = (lambda: after).__closure__
    assert closure is not None
    cell = closure[0]
    result = FunctionType(
        wrapper.__code__,
        wrapper.__globals__,
        wrapper.__name__,
        wrapper.__defaults__,
        tuple(
            cell if value is before else old
            for value, old in zip(values, wrapper.__closure__, strict=True)
        ),
    )
    result.__kwdefaults__ = wrapper.__kwdefaults__
    functools.update_wrapper(result, wrapper)
    cast(Any, result).__wrapped__ = after
    return result


def _rewrite(original, positions):
    """Edit one audited expression; decline different code and decorators."""
    wrappers = []
    raw = original
    while type(raw) is FunctionType and hasattr(raw, "__wrapped__"):
        wrappers.append(raw)
        raw = raw.__wrapped__
    if type(raw) is not FunctionType or raw.__closure__:
        return None
    if raw.__module__ not in {p.target.split(":")[0] for p in PATCHES}:
        return None
    try:
        source_lines, source_start = inspect.getsourcelines(raw)
        source = textwrap.dedent("".join(source_lines))
    except (OSError, TypeError):
        return None
    tree = ast.parse(source)
    definition = tree.body[0]
    if not isinstance(definition, ast.FunctionDef):
        return None
    if not _matches_contract(definition, positions):
        return None
    definition.decorator_list = []
    # Preserve source provenance for tracebacks and subsequent scoped wrappers
    # that inspect this function's call contract (e.g. vision metadata cache).
    ast.increment_lineno(tree, source_start - 1)
    namespace: dict[str, Any] = {}
    exec(
        compile(tree, raw.__code__.co_filename, "exec", dont_inherit=True),
        raw.__globals__,
        namespace,
    )
    baseline = namespace[definition.name]
    if (raw.__defaults__, raw.__kwdefaults__) != (
        baseline.__defaults__,
        baseline.__kwdefaults__,
    ):
        return None
    if inspect.signature(raw, follow_wrapped=False) != inspect.signature(
        baseline, follow_wrapped=False
    ):
        return None
    if positions:
        matches: list[ast.AST] = [
            node
            for node in ast.walk(definition)
            if isinstance(node, ast.Tuple)
            and len(node.elts) == 2
            and all(
                isinstance(item, ast.Call)
                and isinstance(item.func, ast.Attribute)
                and item.func.attr in ("cos", "sin")
                and isinstance(item.func.value, ast.Name)
                for item in node.elts
            )
        ]
    else:
        matches = [
            node
            for node in ast.walk(definition)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "apply_rotary_pos_emb_vision"
        ]
    if len(matches) != 1:
        return None

    class Rewrite(ast.NodeTransformer):
        def visit(self, node):
            if node is matches[0]:
                if positions:
                    replacement = ast.parse(
                        "_tma_make_positions(emb)", mode="eval"
                    ).body
                else:
                    replacement = ast.parse(
                        "_tma_apply_rope(query_states, key_states, position_embeddings)",
                        mode="eval",
                    ).body
                return ast.copy_location(replacement, node)
            return super().visit(node)

    definition = Rewrite().visit(definition)
    # Bind the helper through a closure, keeping live upstream globals without
    # adding or temporarily replacing any name in the upstream module.
    helper_name = "_tma_make_positions" if positions else "_tma_apply_rope"
    outer = ast.parse(f"def bind({helper_name}):\n    pass").body[0]
    assert isinstance(outer, ast.FunctionDef)
    outer.body = [
        definition,
        ast.Return(value=ast.Name(id=definition.name, ctx=ast.Load())),
    ]
    tree.body = [outer]
    ast.fix_missing_locations(tree)
    compiled_namespace: dict[str, Any] = {}
    exec(
        compile(tree, raw.__code__.co_filename, "exec", dont_inherit=True),
        raw.__globals__,
        compiled_namespace,
    )
    helper: Callable[..., Any]
    if positions:
        helper = make_positions
    else:
        native_rope = raw.__globals__["apply_rotary_pos_emb_vision"]

        def apply_helper(q, k, pair):
            return apply_rope(q, k, pair, native_rope)

        helper = apply_helper

    result = compiled_namespace["bind"](helper)
    functools.update_wrapper(result, raw)
    # Keep the native wrapper chain length: __wrapped__ must expose the actual
    # rewritten argument declaration, not hide it behind the original body.
    del result.__wrapped__
    for wrapper in reversed(wrappers):
        result = _rebind(wrapper, raw, result)
        if result is None:
            return None
        raw = wrapper
    return result


def replace_attention(original: Any) -> Any:
    return _rewrite(original, positions=False)


def replace_positions(original: Any) -> Any:
    return _rewrite(original, positions=True)


PATCHES = tuple(
    patch
    for model, cls in (
        ("qwen3_vl", "Qwen3VL"),
        ("qwen3_vl_moe", "Qwen3VLMoe"),
        ("qwen3_5", "Qwen3_5"),
        ("qwen3_5_moe", "Qwen3_5Moe"),
    )
    for patch in (
        AttrPatch(
            id=f"transformers.{model}.vision-rope.musa-fused",
            target=f"transformers.models.{model}.modeling_{model}:{cls}VisionAttention.forward",
            replace=replace_attention,
            version_gates=("transformers >=5.16.0,<5.17",),
            rationale="ms-swift and mcore-bridge reuse HF ViT; per-layer vision RoPE launches separate FP32 rotate/multiply/add kernels.",
            strategy="Change only the audited RoPE expression to consume call-local angles with torch.rope in FP32. Ordinary cos/sin, mutated positions, frequency gradients, subclasses and non-MUSA calls retain native behavior; errors propagate.",
            upstream="HF v5.15.1/v5.16.0/v5.16.1/v5.17.0 Qwen3-VL and Qwen3.5 dense/MoE VisionAttention/Model audited; version gates plus structural callable probes checked. See VISION_ROPE_2026-10-29.md.",
            remove_when="Remove when native HF vision RoPE uses an equally fast fused implementation; compare outputs, gradients, checkpoint and ViT timings.",
        ),
        AttrPatch(
            id=f"transformers.{model}.vision-rope.angles",
            target=f"transformers.models.{model}.modeling_{model}:{cls}VisionModel.forward",
            replace=replace_positions,
            requires=(f"transformers.{model}.vision-rope.musa-fused",),
            version_gates=("transformers >=5.16.0,<5.17",),
            rationale="torch.rope needs raw angles, whereas HF passes only cos/sin to each ViT block.",
            strategy="Retain angles alongside the unchanged cos/sin pair for this forward and checkpoint recomputation only. Keep original decorators, signatures, output structure and all other operations. No inverse trig, tensor cache or device synchronization. Compile/inference-mode calls keep native tuples.",
            upstream="HF v5.16.0/v5.16.1 VisionModel.forward source verified; 5.15.1 matches but is outside acceptance scope; 5.17 changes forward. See VISION_ROPE_2026-10-29.md.",
            remove_when="Remove together with the vision-rope.musa-fused consumer when raw-angle transport is unnecessary.",
        ),
    )
)
