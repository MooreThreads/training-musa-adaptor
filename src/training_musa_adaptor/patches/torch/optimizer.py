"""Audited AdamW counter allocation, restoration and host-pointer validation."""

from __future__ import annotations

import ast
import functools
import inspect
import linecache
import textwrap
from types import FunctionType
from typing import Any

from ..._engine import AttrPatch, compat


def _module_imports(original):
    """Module-scope import statements of the module defining ``original``."""
    source = "".join(
        linecache.getlines(original.__code__.co_filename, original.__globals__)
    )
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    imports: list[ast.Import | ast.ImportFrom] = []
    pending: list[ast.AST] = list(tree.body)
    while pending:
        node = pending.pop()
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            imports.append(node)
        elif not isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            pending.extend(ast.iter_child_nodes(node))
    return imports


def _compile_method(tree, original):
    definition = tree.body[0]
    # Python 3.12 compiles ``name.attr(...)`` as a plain attribute load, not a
    # method call, when ``name`` is bound by a module-level import. Declare the
    # defining module's imports in a dead branch so the comparison compile sees
    # the same bindings without executing any import.
    imports = _module_imports(original)
    # A class scope generates the __class__ cell used by native zero-arg super.
    # Rebind that cell to the original owner, never the temporary compiler owner.
    body: list[ast.stmt] = [
        ast.ClassDef(
            name="_StepOwner",
            bases=[],
            keywords=[],
            body=[definition],
            decorator_list=[],
        )
    ]
    if imports:
        body.insert(0, ast.If(test=ast.Constant(False), body=imports, orelse=[]))
    module = ast.Module(body=body, type_ignores=[])
    ast.fix_missing_locations(module)
    namespace: dict[str, Any] = {}
    exec(
        compile(module, original.__code__.co_filename, "exec", dont_inherit=True),
        original.__globals__,
        namespace,
    )
    observed = vars(namespace["_StepOwner"])[definition.name]
    if observed.__code__.co_freevars != original.__code__.co_freevars:
        return None
    function = FunctionType(
        observed.__code__,
        original.__globals__,
        original.__name__,
        observed.__defaults__,
        original.__closure__,
    )
    function.__kwdefaults__ = observed.__kwdefaults__
    return function


def _replace_step_allocation(original, constructor, validate_steps):
    if type(original) is not FunctionType:
        return None
    if original.__closure__:
        if original.__code__.co_freevars != ("__class__",):
            return None
        try:
            if not isinstance(original.__closure__[0].cell_contents, type):
                return None
        except ValueError:
            return None
    try:
        lines, first_line = inspect.getsourcelines(original)
    except (OSError, TypeError):
        return None
    tree = ast.parse(textwrap.dedent("".join(lines)))
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        return None
    definition = tree.body[0]
    names = (
        (
            "self",
            "group",
            "params_with_grad",
            "grads",
            "exp_avgs",
            "exp_avg_sqs",
            "max_exp_avg_sqs",
            "state_steps",
        )
        if validate_steps
        else ("self", "state")
    )
    if definition.decorator_list or not compat.has_positional_signature(
        original, names
    ):
        return None
    # No defaults need evaluation for these two methods. Annotations are
    # restored by update_wrapper; avoid re-evaluating upstream annotations.
    definition.returns = None
    for arg in definition.args.args:
        arg.annotation = None
    # Refuse stale source/foreign bytecode, even if inspect finds a known file.
    baseline = _compile_method(tree, original)
    if baseline is None:
        return None
    observed = original.__code__
    if (
        original.__defaults__ != baseline.__defaults__
        or original.__kwdefaults__ != baseline.__kwdefaults__
    ):
        return None
    expected = baseline.__code__
    if any(
        getattr(observed, name) != getattr(expected, name)
        for name in (
            "co_code",
            "co_consts",
            "co_names",
            "co_varnames",
            "co_freevars",
            "co_cellvars",
            "co_flags",
            "co_argcount",
            "co_posonlyargcount",
            "co_kwonlyargcount",
        )
    ):
        return None
    # Only rewrite the allocation assigned to the optimizer state's "step" key.
    # Other uses of torch.zeros/tensor in the method keep their device policy.
    allocations = [
        node.value
        for node in ast.walk(definition)
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Subscript)
        and isinstance(node.targets[0].slice, ast.Constant)
        and node.targets[0].slice.value == "step"
        and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func) == "torch." + constructor
    ]
    if len(allocations) != 1:
        return None
    call = allocations[0]
    if (
        len(call.args) != 1
        or len(call.keywords) != 1
        or call.keywords[0].arg != "dtype"
        or ast.unparse(call.keywords[0].value) != "torch.float32"
    ):
        return None
    if validate_steps and not (
        isinstance(call.args[0], ast.Tuple) and not call.args[0].elts
    ):
        return None
    if not validate_steps and not (
        isinstance(call.args[0], ast.Call)
        and ast.unparse(call.args[0].func) == "float"
        and len(call.args[0].args) == 1
        and isinstance(call.args[0].args[0], ast.Subscript)
        and isinstance(call.args[0].args[0].slice, ast.Constant)
        and call.args[0].args[0].slice.value == "step"
    ):
        return None
    call.keywords.append(ast.keyword(arg="device", value=ast.Constant("cpu")))
    if validate_steps:
        if not isinstance(definition.body[-1], ast.Return) or any(
            isinstance(node, ast.Return) and node is not definition.body[-1]
            for node in ast.walk(definition)
        ):
            return None
        guard = ast.parse("""
for _musa_step in state_steps:
    if isinstance(_musa_step, torch.Tensor) and (
        _musa_step.device.type != "cpu"
        or _musa_step.dtype != torch.float32
        or _musa_step.layout != torch.strided
        or _musa_step.numel() != 1
    ):
        raise RuntimeError("MUSA FusedAdamW requires each step counter to be a single CPU float32 strided tensor; checkpoint counters are not implicitly migrated")
""").body[0]
        ast.increment_lineno(guard, definition.body[-1].lineno - 1)
        definition.body.insert(-1, guard)
    ast.fix_missing_locations(tree)
    ast.increment_lineno(tree, first_line - 1)
    fixed = _compile_method(tree, original)
    return None if fixed is None else functools.update_wrapper(fixed, original)


def replace_adamw_init_group(original: Any) -> Any:
    return _replace_step_allocation(original, "zeros", True)


def replace_adamw_setstate(original: Any) -> Any:
    return _replace_step_allocation(original, "tensor", False)


def replace_adamw_load_policy(original: Any) -> Any:
    """Restore vendor-owned host counters after distributed map_location loads."""
    if compat.distribution_version("torch-musa") is None:
        return None
    import torch

    descriptor = isinstance(original, staticmethod)
    function = original.__func__ if descriptor else original

    @functools.wraps(function)
    def load_policy(param, value, param_id, param_groups, key=None):
        result = function(param, value, param_id, param_groups, key)
        if (
            key != "step"
            or type(param) not in (torch.Tensor, torch.nn.Parameter)
            or param.device.type != "musa"
            or type(result) is not torch.Tensor
            or result.device.type != "musa"
            or result.dtype != torch.float32
            or result.layout != torch.strided
            or result.numel() != 1
        ):
            return result
        group = next((pg for pg in param_groups if param_id in pg["params"]), None)
        if (
            group is None
            or not group.get("fused", False)
            or group.get("capturable", False)
        ):
            return result
        # One scalar transfer per saved parameter at load time. Moments retain
        # the original placement policy; neither the input state nor step() is
        # rewritten. The existing pre-kernel guard still rejects invalid states.
        return result.to(device="cpu")

    return staticmethod(load_policy) if descriptor else load_policy


PATCHES = (
    AttrPatch(
        id="torch-musa.optim.fused-adamw.cpu-step",
        target="torch_musa.optim.fused_adamw:FusedAdamW._init_group",
        replace=replace_adamw_init_group,
        version_gates=("torch_musa >=2.9.0,<2.10.0",),
        rationale="Vendor FusedAdamW dereferences step.data_ptr() on the host, but implicit-device zeros puts step on MUSA under a device context or global default.",
        strategy="Verify initialization AST and runtime bytecode, then allocate new step counters explicitly on CPU. Before returning a group's kernel argument lists, reject tensor counters that are not CPU float32 strided singletons. Preserve native initialization, lazy timing, signatures, globals and tensor dispatch; no value reads, device switches, per-step dispatch mode or implicit migration of loaded tensors. Earlier groups retain the optimizer's native non-transactional step behavior.",
        upstream="torch_musa v2.7.1 (5ee0a647), v2.9.0 (0680da10), v2.9.1 (a18d871c) and vendor 08d66e7 have identical _init_group and step ASTs. Hardware validation is the current 2.9.0 vendor build; the gate spans the audited 2.9 line, and <2.10 is a conservative unvalidated boundary, not a proven API incompatibility.",
        remove_when="Remove when vendor step initialization explicitly uses CPU and updates/resume work under CPU and MUSA device contexts without moving moments or changing the caller default; validate AMP and ZeRO state ownership separately.",
    ),
    AttrPatch(
        id="torch-musa.optim.fused-adamw.cpu-step-restore",
        target="torch_musa.optim.fused_adamw:FusedAdamW.__setstate__",
        replace=replace_adamw_setstate,
        version_gates=("torch_musa >=2.9.0,<2.10.0",),
        rationale="Vendor legacy numeric step restoration omits device=cpu, creating a device counter under a MUSA default even though its fused kernel dereferences the counter on the host.",
        strategy="Verify the legacy step allocation and loaded method and preserve its original __class__ closure for zero-argument super. Add device=cpu to the native legacy-format conversion branch, preserving its format detection and float conversion. Tensor-format checkpoints, hooks, parameter groups and moments retain native behavior; no general cross-optimizer migration or default-device mutation.",
        upstream="__setstate__, load_state_dict, value casting and _init_group have identical ASTs in torch_musa v2.7.1 (5ee0a647), v2.9.0 (0680da10), v2.9.1 (a18d871c) and vendor08d66e7. Hardware validation is the current 2.9.0 vendor build; the gate spans the audited 2.9 line and the upper boundary excludes unvalidated stacks.",
        remove_when="Remove when native legacy counter restoration explicitly uses CPU and subclass/super, default-device, save/resume and optimizer-state contracts pass without this patch.",
    ),
    AttrPatch(
        id="torch-musa.optim.fused-adamw.cpu-step-load",
        target="torch_musa.optim.fused_adamw:FusedAdamW._process_value_according_to_param_policy",
        replace=replace_adamw_load_policy,
        version_gates=("torch_musa >=2.9.0,<2.10.0",),
        rationale="Distributed Trainer loads optimizer checkpoints with map_location=args.device, while the vendor load policy casts fused step dtype without restoring its required CPU placement.",
        strategy="Preserve the original static loading policy, then copy only plain single-element strided FP32 MUSA step tensors for native MUSA parameters in fused non-capturable groups to CPU. Preserve moments, hooks, input state, malformed states, subclasses and other groups; transfer counters once at loading, never during step.",
        upstream="Vendor _process_value_according_to_param_policy, load_state_dict and step are AST-identical at torch_musa v2.7.1 (5ee0a647), v2.9.0 (0680da10), v2.9.1 (a18d871c) and 08d66e77. Transformers 5.16.1 Trainer._load_optimizer_and_scheduler selects device map_location for world_size>1. Hardware validation is the current 2.9.0 stack; the gate spans the audited 2.9 line, and <2.10 is an unaudited boundary, not a proven API break.",
        remove_when="Vendor loading restores CPU step ownership after device map_location and ordinary distributed Trainer/SP fresh-process continuation matches uninterrupted updates without this patch.",
    ),
)
