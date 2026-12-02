"""Set an omitted gradient-view option at Trainer's DDP-handler constructor.

Accelerate's to_kwargs cannot distinguish explicit False from default False.
Keep it unchanged and inject only at the audited Trainer construction call.
"""

from __future__ import annotations

import ast
import functools
import inspect
import textwrap
from types import FunctionType
from typing import Any

from ..._engine import AttrPatch
from ..._engine.compat import distribution_version


def _musa_full_ddp(trainer) -> bool:
    import torch

    args = trainer.args
    model = trainer.model
    if model is None or not isinstance(model, torch.nn.Module):
        return False
    if getattr(getattr(args, "parallel_mode", None), "value", None) != "distributed":
        return False
    if getattr(args, "world_size", 1) <= 1:
        return False
    if any(
        getattr(trainer, key, False)
        for key in ("is_deepspeed_enabled", "is_fsdp_enabled", "is_model_parallel")
    ):
        return False
    if any(
        getattr(args, key, None)
        for key in ("fsdp", "deepspeed", "deepspeed_plugin", "parallelism_config")
    ):
        return False
    if getattr(model, "tp_size", 1) not in (None, 1):
        return False
    # This runs once while building Accelerator, never per training step.
    # Mixed/sharded/offloaded parameters and adapter-only training stay native.
    parameters = tuple(model.parameters())
    return bool(parameters) and all(
        type(parameter) is torch.nn.Parameter
        and parameter.requires_grad
        and parameter.device.type == "musa"
        and parameter.device == parameters[0].device
        for parameter in parameters
    )


def make_handler(trainer, constructor, options, caller_options):
    if (
        "gradient_as_bucket_view" not in options
        and "kwargs_handlers" not in caller_options
        and not any(
            caller_options.get(key) is not None
            for key in ("fsdp_plugin", "deepspeed_plugin", "parallelism_config")
        )
        and _musa_full_ddp(trainer)
    ):
        options = {**options, "gradient_as_bucket_view": True}
    return constructor(**options)


def replace_build_accelerator_args(original: Any) -> Any:
    if (
        type(original) is not FunctionType
        or original.__module__ != "transformers.trainer"
        or original.__closure__
        or any(
            distribution_version(name) is None
            for name in ("transformers", "accelerate", "torch-musa")
        )
    ):
        return None
    parameters = tuple(
        inspect.signature(original, follow_wrapped=False).parameters.values()
    )
    if [(p.name, p.kind) for p in parameters] != [
        ("self", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        ("kwargs", inspect.Parameter.VAR_KEYWORD),
    ]:
        return None
    try:
        lines, start = inspect.getsourcelines(original)
    except (OSError, TypeError):
        return None
    tree = ast.parse(textwrap.dedent("".join(lines)))
    definition = tree.body[0]
    if not isinstance(definition, ast.FunctionDef) or definition.decorator_list:
        return None
    wanted = ast.parse("DistributedDataParallelKwargs(**ddp_kwargs)", mode="eval").body
    calls = [
        node
        for node in ast.walk(definition)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "DistributedDataParallelKwargs"
    ]
    if len(calls) != 1 or ast.dump(calls[0]) != ast.dump(wanted):
        return None
    ast.increment_lineno(tree, start - 1)

    class Rewrite(ast.NodeTransformer):
        def visit_Call(self, node):
            if node is calls[0]:
                replacement = ast.parse(
                    "_tma_ddp_handler(self, DistributedDataParallelKwargs, ddp_kwargs, kwargs)",
                    mode="eval",
                ).body
                return ast.copy_location(replacement, node)
            return self.generic_visit(node)

    definition = Rewrite().visit(definition)
    outer = ast.parse("def bind(_tma_ddp_handler):\n    pass").body[0]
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
    replacement = namespace["bind"](make_handler)
    if inspect.signature(replacement, follow_wrapped=False) != inspect.signature(
        original, follow_wrapped=False
    ):
        return None
    return functools.update_wrapper(replacement, original)


PATCHES = (
    AttrPatch(
        id="accelerate.ddp.gradient-as-bucket-view.musa",
        target="transformers.trainer:Trainer._build_accelerator_args",
        replace=replace_build_accelerator_args,
        # The constructor call appears in HF v5.3.0 (absent v5.2.0). All published 5.3–5.17
        # patch tags were inspected. Later release-line acceptance is pending.
        # Accelerate >=1.1 matches HF's minimum dependency, not introduction of
        # the gradient view option. DistributedDataParallelKwargs (with
        # to_kwargs and gradient_as_bucket_view) is class-identical in wheels
        # 1.12.0-1.14.0 and the installed distributions (RECORD hashes matched
        # at 1.15.0; the v1.15.0 -> v1.16.0 delta is a
        # docstring-only Tip-block removal, and the installed 1.16.0
        # distribution matches the v1.16.0 tag symbol). <1.17 is a conservative
        # review boundary (v1.16.0 is the latest upstream tag; no 1.17 release
        # line has been audited).
        version_gates=(
            "transformers >=5.3,<5.18",
            "accelerate >=1.1,<1.17",
        ),
        rationale="HF Trainer constructs Accelerate's DDP kwargs without gradient_as_bucket_view; bucket-backed gradients can avoid duplicate storage for full-parameter MUSA DDP.",
        strategy="Rewrite only the default DDP-handler constructor call, adding gradient_as_bucket_view=True when omitted and all trainable plain parameters reside on one MUSA device in ordinary multi-rank DDP. Preserve explicit False, custom handler inputs and all original control flow; CPU/CUDA, sharded, frozen, FSDP/DeepSpeed/TP and direct Accelerate calls remain upstream. Errors propagate without retry.",
        upstream="HF Trainer._build_accelerator_args, create_accelerator_and_postprocess and Accelerate DistributedDataParallelKwargs.to_kwargs/prepare_model. See ACCELERATE_DDP_BUCKET_VIEW_2026-10-30.md for fixed-version audit and validation limits.",
        remove_when="Remove when HF/Accelerate expose an equivalent safe default or controlled full-training tests no longer demonstrate a memory benefit.",
    ),
)
