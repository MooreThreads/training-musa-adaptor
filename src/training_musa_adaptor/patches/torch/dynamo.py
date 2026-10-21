"""Preserve native query identities and MUSA state in compiler contracts."""

from __future__ import annotations

import functools
import inspect
from typing import Any

from ..._engine import AttrPatch


def _cached_lookup(original: Any, extend: Any) -> Any:
    """Copy a native lookup lazily and reset both caches through every layer."""

    @functools.lru_cache(None)
    @functools.wraps(original)
    def lookup():
        return extend(original())

    clear = lookup.cache_clear

    def clear_both():
        clear()
        original.cache_clear()

    cached: Any = lookup
    cached.cache_clear = clear_both
    return cached


def replace_sdp_probe_table(original: Any) -> Any:
    import torch

    if not isinstance(original, dict) or not hasattr(torch, "musa"):
        return None
    if torch.version.cuda is not None:
        return None
    probes = tuple(
        getattr(torch.backends.cuda, f"{backend}_sdp_enabled")
        for backend in ("math", "flash", "mem_efficient", "cudnn")
    )
    if any(
        getattr(probe, "__module__", None) != "torch.backends.cuda" for probe in probes
    ):
        return None
    result = dict(original)
    for probe in probes:
        result.setdefault(probe, None)
    return result


def replace_native_operator_rules(original: Any) -> Any:
    import torch

    if not hasattr(torch, "musa") or torch.version.cuda is not None:
        return None
    namespace = inspect.unwrap(original).__globals__
    variable = namespace.get("TorchInGraphFunctionVariable")
    if variable is None or not hasattr(original, "cache_clear"):
        return None
    operators = tuple(
        getattr(torch._C._VariableFunctions, name)
        for name in ("mean", "softmax", "where")
    )

    def extend(rules):
        result = dict(rules)
        for operator in operators:
            result.setdefault(operator, variable)
        return result

    return _cached_lookup(original, extend)


# v2.7.1 and v2.8.0 already have the guarded constant-fold mechanism, but
# compile acceptance here is restricted to the audited MUSA 2.9 build line.
# v2.9.0 and vendor 0fabc3ba use CallFunctionNoArgsSource + EQUALS_MATCH for
# this table. The second patch requires the first: never fold without guards.
_GATES = ("torch >=2.9.0,<2.9.1", "torch_musa >=2.9.0,<2.9.1")
PATCHES: tuple[AttrPatch, ...] = (
    AttrPatch(
        id="torch.dynamo.native-reduction-bindings",
        target="torch._dynamo.trace_rules:get_torch_obj_rule_map",
        replace=replace_native_operator_rules,
        version_gates=_GATES,
        rationale="Replacing torch.mean/softmax/where before Dynamo loads hides the original C builtins from its public-name rule map; delegated ordinary calls are then incorrectly skipped.",
        strategy="Cache a copy of the native rule map with the three actual ATen builtin identities added only when absent. Keep existing rules and clear both caches on Dynamo reset. The public wrappers still execute their dtype/device checks, including FP64 eager-only behavior.",
        upstream="PyTorch v2.7.1/v2.8.0/v2.9.0 trace_rules.get_torch_obj_rule_map resolves public-name strings and uses lru_cache; native _C._VariableFunctions identities persist in the audited 2.9 vendor build.",
        remove_when="Remove when Dynamo recognizes captured original reduction builtins with the public compatibility wrappers installed; verify registered fullgraph forward/backward and cache reset without these aliases.",
    ),
    AttrPatch(
        id="torch.dynamo.sdp-probe.guards",
        target="torch._dynamo.variables.torch:constant_fold_functions_need_guards",
        replace=replace_sdp_probe_table,
        version_gates=_GATES,
        rationale="MUSA SDPA layout repairs query mutable backend flags; Dynamo otherwise emits an unsupported bool-valued torch op.",
        strategy="Copy the guarded-function table and add only the four native no-argument SDP probes, preserving existing entries and non-MUSA behavior. Dynamo must guard the current return value rather than freezing import-time state.",
        upstream="PyTorch v2.7.1/v2.8.0/v2.9.0 variables/torch.py constant_fold_functions_need_guards and TorchInGraphFunctionVariable.call_function; vendor 0fabc3ba uses CallFunctionNoArgsSource and GuardBuilder.EQUALS_MATCH.",
        remove_when="Remove when native Dynamo traces all four probes and recompiles correctly across SDP backend changes; verify explicit Flash-only and Math selection without these entries.",
    ),
    AttrPatch(
        id="torch.dynamo.sdp-probe.constant-fold",
        target="torch._dynamo.variables.torch:constant_fold_functions",
        replace=replace_sdp_probe_table,
        requires=("torch.dynamo.sdp-probe.guards",),
        version_gates=_GATES,
        rationale="Native SDP probes return Python booleans, not tensors, and need guarded constant evaluation during Dynamo tracing.",
        strategy="Add the same exact native probes to a copied fold table only after the guard-table patch applies. Preserve existing owners, unsupported calls, actual backend state and fullgraph execution; never disable compilation or force Math.",
        upstream="PyTorch v2.7.1/v2.8.0/v2.9.0 BaseTorchVariable.can_constant_fold_through and TorchInGraphFunctionVariable.call_function; current MUSA compiler uses this unchanged table protocol.",
        remove_when="Remove alongside the guard entries after fullgraph probe and state-switch acceptance passes natively. Unknown later Torch releases are outside the reviewed range.",
    ),
)


def replace_native_autocast_fold(original: Any) -> Any:
    import torch

    if (
        not isinstance(original, dict)
        or not hasattr(torch, "musa")
        or torch.version.cuda is not None
    ):
        return None
    result = dict(original)
    # The public name resolves to torch_musa's Python wrapper. Its captured
    # builtin is still covered by Dynamo's global AutocastState guard, whose
    # supported devices include PrivateUse1 in the audited 2.9 implementation.
    result.setdefault(torch._C.is_autocast_enabled, None)
    return result


PATCHES += (
    AttrPatch(
        id="torch.dynamo.autocast.native-probe",
        target="torch._dynamo.variables.torch:constant_fold_functions",
        replace=replace_native_autocast_fold,
        version_gates=_GATES,
        rationale="The MUSA public is_autocast_enabled wrapper hides the captured C builtin from Dynamo's constant-fold table, so fullgraph rejects its Python bool result.",
        strategy="Copy the existing fold table and add only the original C is_autocast_enabled identity if absent. Rely on native 2.9 GlobalStateGuard AutocastState, which tracks enabled/dtype/cache for all supported devices including PrivateUse1; preserve explicit device arguments and actual state, and never freeze the result at import time.",
        upstream="Torch vendor 0fabc3ba variables/torch.py lists the public query for folding, while csrc/dynamo/guards.cpp AutocastState iterates _AUTOCAST_SUPPORTED_DEVICES including PrivateUse1. The same guard structure exists in v2.7.1; runtime compile validation and this variant remain restricted to the 2.9 line.",
        remove_when="Native Dynamo recognizes the captured MUSA autocast builtin and fullgraph plus autocast state/dtype switching pass without this identity entry.",
    ),
)


def replace_musa_autocast_cache_details(original: Any) -> Any:
    import torch

    if not hasattr(torch, "musa") or torch.version.cuda is not None:
        return None
    is_enabled = torch._C.is_autocast_enabled
    get_dtype = torch._C.get_autocast_dtype

    @functools.wraps(original)
    def initialize(self, gm, example_inputs, aot_config, fx_config):
        result = original(self, gm, example_inputs, aot_config, fx_config)
        enabled = is_enabled("musa")
        self.musa_autocast_state = (
            enabled,
            get_dtype("musa") if enabled else None,
            torch.is_autocast_cache_enabled(),
        )
        return result

    return initialize


PATCHES += (
    AttrPatch(
        id="torch.aot-autograd.musa-autocast-cache-key",
        target="torch._functorch._aot_autograd.autograd_cache:AOTAutogradCacheDetails.__init__",
        replace=replace_musa_autocast_cache_details,
        version_gates=_GATES,
        rationale="Dynamo correctly retraces when MUSA autocast dtype changes, but AOT cache details record only an any-autocast boolean and can reuse a BF16 compiled result under FP16.",
        strategy="Extend the native cache-detail object with MUSA enabled/dtype/cache state using native query handles. Keep existing fields, constructor errors, cache infrastructure and deterministic keys; do not disable or clear caches.",
        upstream="AOTAutogradCacheDetails constructor signature and disable_amp-only field match Torch v2.7.1 and vendor 2.9.0.post1 0fabc3ba; this patch is limited to the device-validated 2.9 line.",
        remove_when="Native AOT cache keys distinguish MUSA BF16/FP16 contexts and repeated-process fullgraph forward/backward plus cache reuse work without the added state field.",
    ),
)


def replace_native_contiguous_methods(original: Any) -> Any:
    import torch

    if (
        not hasattr(torch, "musa")
        or torch.version.cuda is not None
        or not hasattr(original, "cache_clear")
    ):
        return None
    native = torch._C.TensorBase.contiguous

    return _cached_lookup(original, lambda methods: methods | frozenset((native,)))


PATCHES += (
    AttrPatch(
        id="torch.dynamo.native-contiguous-binding",
        target="torch._dynamo.trace_rules:get_tensor_method",
        replace=replace_native_contiguous_methods,
        version_gates=_GATES,
        rationale="The UE8M0 contiguous wrapper hides TensorBase.contiguous from Dynamo's descriptor scan; calls delegated through a scoped TorchFunctionMode are then marked skipped.",
        strategy="Add only the native TensorBase.contiguous descriptor to a cached copy of the method set and propagate cache_clear to both caches. Preserve every existing member and keep the public dtype/layout wrapper active; no global allow_in_graph or generic descriptor allowlist expansion.",
        upstream="Torch v2.7.1 and vendor 2.9.0.post1 get_tensor_method scan public torch.Tensor attributes for native descriptors and return a frozenset; this identity repair is gated to the validated 2.9 compile line.",
        remove_when="Native Dynamo recognizes the captured contiguous descriptor with the UE8M0 wrapper installed and EOMT fullgraph plus UE8M0 delegation regressions pass without this entry.",
    ),
)


def replace_native_sdpa_overrides(original: Any) -> Any:
    import torch

    if (
        not hasattr(torch, "musa")
        or torch.version.cuda is not None
        or not hasattr(original, "cache_clear")
    ):
        return None
    native = torch._C._nn.scaled_dot_product_attention

    return _cached_lookup(original, lambda overrides: overrides | {native})


PATCHES += (
    AttrPatch(
        id="torch.dynamo.sdpa.native-override",
        target="torch._dynamo.variables.torch:get_overridable_functions",
        replace=replace_native_sdpa_overrides,
        version_gates=_GATES,
        rationale="Public SDPA wrapping hides its native builtin from Dynamo's overridable-function scan, so compilation silently omits scoped TorchFunctionMode transformations that eager execution applies.",
        strategy="Add only native scaled_dot_product_attention to a copied cached override set, preserving existing members and both cache-clear operations. Let Dynamo trace the actual mode body so EOMT FP32 promotion and autocast disabling remain in the graph; do not replace SDPA or disable compilation.",
        upstream="Torch v2.7.1 and vendor 2.9.0.post1 variables/torch.py get_overridable_functions scans public torch.overrides functions; torch_function_override_enabled requires membership before dispatching an active mode. Enabled only on the audited 2.9 line.",
        remove_when="Native Dynamo honors SDPA TorchFunctionMode overrides behind public compatibility wrappers and eager/fullgraph EOMT finite-mask numerics and gradients match without this entry.",
    ),
)


def replace_native_type_methods(original: Any) -> Any:
    import torch

    if (
        not hasattr(torch, "musa")
        or torch.version.cuda is not None
        or not hasattr(original, "cache_clear")
    ):
        return None
    native = torch._C.TensorBase.type

    return _cached_lookup(original, lambda methods: methods | frozenset((native,)))


PATCHES += (
    AttrPatch(
        id="torch.dynamo.native-type-binding",
        target="torch._dynamo.trace_rules:get_tensor_method",
        replace=replace_native_type_methods,
        version_gates=_GATES,
        rationale="TE/adaptor Tensor.type wrappers hide the original C descriptor from Dynamo's public Tensor scan. A previously populated cache can mask the issue until trace_rules.clear_lru_cache rebuilds it, then dtype conversions fail fullgraph tracing.",
        strategy="Keep the native TensorBase.type descriptor in a cached copy of the method set, propagating cache_clear through the captured chain. Leave public type wrappers, no-argument string aliases, dtype/string/class overloads, CPU/subclass dispatch and native errors unchanged; reuse Dynamo's existing method_type lowering.",
        upstream="Torch v2.7.1 and vendor 0fabc3ba get_tensor_method scan public Tensor attributes and return a frozenset; TensorVariable.method_type already implements native handling. Runtime support remains gated to the audited MUSA 2.9 line.",
        remove_when="Remove when rebuilding Dynamo method caches after TE and adaptor import retains native TensorBase.type and all import orders pass fullgraph dtype/query behavior without this binding.",
    ),
)


def replace_type_mode_dispatch(original: Any) -> Any:
    if (
        getattr(original, "__module__", None)
        != "torch._dynamo.variables.torch_function"
        or getattr(original, "__name__", None) != "dispatch_torch_function"
        or "call_torch_function_mode"
        not in getattr(getattr(original, "__code__", None), "co_names", ())
    ):
        return None
    import torch

    if not hasattr(torch, "musa") or torch.version.cuda is not None:
        return None
    native = torch._C.TensorBase.type

    @functools.wraps(original)
    def dispatch_torch_function(tx, fn, args, kwargs):
        if getattr(fn, "value", None) is native and torch.Tensor.type is not native:
            # Both TensorVariable and TorchInGraphFunctionVariable dispatch here.
            # The latter can bypass call_method when its override cache is warm.
            from torch._dynamo.source import AttrSource
            from torch._dynamo.variables.builder import VariableBuilder

            source = AttrSource(AttrSource(tx.import_source("torch"), "Tensor"), "type")
            fn = VariableBuilder(tx, source)(torch.Tensor.type)
        return original(tx, fn, args, kwargs)

    return dispatch_torch_function


PATCHES += (
    AttrPatch(
        id="torch.dynamo.type-mode-public-binding",
        target="torch._dynamo.variables.torch_function:dispatch_torch_function",
        replace=replace_type_mode_dispatch,
        rebind_prefixes=("torch._dynamo.variables.torch",),
        version_gates=_GATES,
        rationale="TensorVariable's all_tensor_attrs snapshot can retain the old type descriptor after TE/adaptor wrapping. Under TorchFunctionMode, eager presents the current public type callable but compiled dispatch can present the old descriptor and change custom behavior.",
        strategy="Only when the native dispatcher receives TensorBase.type behind a public wrapper, supply the current public callable with a guarded torch.Tensor.type source. Keep native mode/subclass order, arguments, errors and caller strict checks; rebind only the proven variables.torch import alias. Do not mutate all_tensor_attrs or public methods.",
        upstream="Torch v2.7.1 resolves Tensor attributes dynamically with inspect.getattr_static; vendor 0fabc3ba instead uses an import-time all_tensor_attrs snapshot. Restore dynamic public identity only for wrapped type dispatch on the validated MUSA 2.9 line, preserving the native strict checks and dispatcher.",
        remove_when="Remove when native Dynamo dispatches wrapped Tensor.type through the same callable identity as eager under modes and subclasses, including cache rebuild and import-order changes.",
    ),
)
