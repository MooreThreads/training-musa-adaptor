"""Keep Qwen's unfused dense MLP projection with Core's callable MLP spec."""

from __future__ import annotations

import ast
import functools
import inspect
import textwrap
from types import FunctionType
from typing import Any

from ..._engine import AttrPatch
from ..._engine.compat import distribution_version
from ...backends import musa_available

_OWNER = "mcore_bridge.model.gpts.qwen3_next"
_ASSIGNMENT = "layer_spec.submodules.mlp.submodules.linear_fc1 = TEColumnParallelLinear"


def _set_fc1(spec, projection):
    if type(spec) is functools.partial and not spec.args:
        owner = getattr(spec.func, "__self__", None)
        submodules = spec.keywords.get("submodules")
        if (
            submodules is not None
            and getattr(owner, "__module__", None) == "megatron.core.transformer.mlp"
            and getattr(owner, "__name__", None) == "MLP"
            and getattr(spec.func, "__name__", None) == "as_mlp_submodule"
            and type(submodules).__module__ == "megatron.core.transformer.mlp"
            and type(submodules).__name__ == "MLPSubmodules"
        ):
            submodules.linear_fc1 = projection
            return
    # Preserve ModuleSpec and unknown-object behavior, including native errors.
    spec.submodules.linear_fc1 = projection


def replace_layer_spec(original: Any) -> Any:
    if (
        type(original) is not FunctionType
        or original.__module__ != _OWNER
        or original.__closure__
        or not musa_available()
        or any(
            distribution_version(name) is None
            for name in ("mcore-bridge", "megatron-core")
        )
    ):
        return None
    parameters = tuple(
        inspect.signature(original, follow_wrapped=False).parameters.values()
    )
    if (
        len(parameters) != 2
        or tuple(p.name for p in parameters) != ("self", "vp_stage")
        or any(
            p.kind is not inspect.Parameter.POSITIONAL_OR_KEYWORD for p in parameters
        )
        or parameters[0].default is not inspect.Parameter.empty
        or parameters[1].default is not None
    ):
        return None
    try:
        lines, start = inspect.getsourcelines(original)
    except (OSError, TypeError):
        return None
    tree = ast.parse(textwrap.dedent("".join(lines)))
    definition = tree.body[0]
    if not isinstance(definition, ast.FunctionDef) or definition.decorator_list:
        return None
    expected = ast.dump(ast.parse(_ASSIGNMENT).body[0])
    matches = [node for node in ast.walk(definition) if ast.dump(node) == expected]
    if len(matches) != 1:
        return None
    ast.increment_lineno(tree, start - 1)

    # The only edit changes where this single assignment finds its submodules.
    # Every layer choice, config update, deepcopy and pipeline slice stays native.
    class Rewrite(ast.NodeTransformer):
        def visit_Assign(self, node):
            if node is matches[0]:
                replacement = ast.parse(
                    "_tma_set_dense_fc1(layer_spec.submodules.mlp, TEColumnParallelLinear)"
                ).body[0]
                return ast.copy_location(replacement, node)
            return self.generic_visit(node)

    definition = Rewrite().visit(definition)
    outer = ast.parse("def bind(_tma_set_dense_fc1):\n    pass").body[0]
    assert isinstance(outer, ast.FunctionDef)
    outer.body = [
        definition,
        ast.Return(value=ast.Name(id=definition.name, ctx=ast.Load())),
    ]
    tree.body = [outer]
    ast.fix_missing_locations(tree)
    namespace: dict[str, Any] = {}
    exec(
        compile(tree, original.__code__.co_filename, "exec", dont_inherit=True),
        original.__globals__,
        namespace,
    )
    replacement = namespace["bind"](_set_fc1)
    if inspect.signature(replacement, follow_wrapped=False) != inspect.signature(
        original, follow_wrapped=False
    ):
        return None
    functools.update_wrapper(replacement, original)
    return replacement


PATCHES = (
    AttrPatch(
        id="mcore_bridge.qwen35.dense-mlp-builder",
        target=f"{_OWNER}:Qwen3NextLoader.get_transformer_layer_spec",
        replace=replace_layer_spec,
        # Bridge v1.0.0..v1.6.5 (all 26 tags) retain this assignment. Core
        # 0.17rc0 returns ModuleSpec; 0.18 introduces partial(MLP.as_mlp_submodule).
        # v1.7.0/v1.7.1 rename the anchor to the private
        # _build_decoder_layer_specs and drop get_transformer_layer_spec
        # (defs 1->0, new hook 0->1), so the upper bound stops before 1.7:
        # a 1.7.x variant is a known unimplemented gap, not a conservative
        # bound. Core <0.20 stays at its audited line pending the core
        # family rounds.
        version_gates=("mcore-bridge >=1.0,<1.7", "megatron-core >=0.18,<0.20"),
        rationale="The HF GDN fallback loader assigns mlp.submodules.linear_fc1, but Core 0.18+ represents dense MLPs as callable partial builders; Qwen3.5 dense construction raises before attention.",
        strategy="On MUSA, replace exactly that assignment by a closure-bound helper addressing the audited partial's MLPSubmodules. Preserve its builder, kwargs, fc2/activation, all other layer-spec construction and old ModuleSpec errors. No upstream globals or installed sources are modified.",
        upstream="modelscope/mcore-bridge v1.0.0..v1.6.5 Qwen3NextLoader.get_transformer_layer_spec; NVIDIA Megatron-Core 0.17rc0/0.18/0.19 gpt_layer_specs and TransformerLayer MlpBuilder consumer. See QWEN_MLP_BUILDER_2026-10-29.md.",
        remove_when="Remove when the bridge updates the callable MLP builder directly and the disabled-patch HF fallback dense/MoE construction, gradients and recomputation pass.",
    ),
)
