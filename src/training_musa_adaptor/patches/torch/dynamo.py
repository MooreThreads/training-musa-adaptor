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
        for name in ("mean", "softmax", "where", "bucketize", "equal")
        if hasattr(torch._C._VariableFunctions, name)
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
_GATES = ("torch_musa >=2.9.0,<2.10.0",)
PATCHES: tuple[AttrPatch, ...] = (
    AttrPatch(
        id="torch.dynamo.native-reduction-bindings",
        target="torch._dynamo.trace_rules:get_torch_obj_rule_map",
        replace=replace_native_operator_rules,
        # torch_musa 2.13.0.post1+ea6d1ac keeps the exact same trace_rules
        # get_torch_obj_rule_map lru_cache + TorchInGraphFunctionVariable
        # contract; torch.double, torch.ops.bucketize.mixed-int-musa and
        # torch.ops.equal.fp8-musa wrap native _C._VariableFunctions handles
        # before Dynamo loads, so this rule-map preservation extends to <2.14
        # (unverified release boundary).
        version_gates=("torch_musa >=2.9.0,<2.14",),
        rationale="Replacing torch.mean/softmax/where/bucketize/equal before Dynamo loads hides the original C builtins from its public-name rule map; delegated ordinary calls are then incorrectly skipped.",
        strategy="Cache a copy of the native rule map with the actual ATen builtin identities added only when absent. Keep existing rules and clear both caches on Dynamo reset. The public wrappers still execute their dtype/device checks, including FP64 eager-only behavior.",
        upstream="PyTorch v2.7.1/v2.8.0/v2.9.0/v2.13.0 trace_rules.get_torch_obj_rule_map resolves public-name strings and uses cache/lru_cache; native _C._VariableFunctions identities persist in the audited 2.9 and 2.13 vendor builds.",
        remove_when="Remove when Dynamo recognizes captured original operator builtins with the public compatibility wrappers installed; verify registered fullgraph forward/backward and cache reset without these aliases.",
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
    tensor_base = getattr(getattr(torch, "_C", None), "TensorBase", None)
    native_type = getattr(tensor_base, "type", None)
    if native_type is None:
        return None
    methods_to_keep = frozenset(
        getattr(tensor_base, name)
        for name in ("type", "zero_", "equal")
        if hasattr(tensor_base, name)
    )

    return _cached_lookup(original, lambda methods: methods | methods_to_keep)


PATCHES += (
    AttrPatch(
        id="torch.dynamo.native-type-binding",
        target="torch._dynamo.trace_rules:get_tensor_method",
        replace=replace_native_type_methods,
        version_gates=_GATES,
        rationale="TE/adaptor Tensor.type, Tensor.zero_ (UE8M0) and Tensor.equal (FP8) wrappers hide the original C descriptors from Dynamo's public Tensor scan. A previously populated cache can mask the issue until trace_rules.clear_lru_cache rebuilds it, then wrapped tensor method calls fail fullgraph tracing.",
        strategy="Keep the native TensorBase.type, TensorBase.zero_ and TensorBase.equal descriptors in a cached copy of the method set, propagating cache_clear through the captured chain. Leave public method wrappers, dtype/string/class overloads, CPU/subclass dispatch and native errors unchanged; reuse Dynamo's existing method lowering.",
        upstream="Torch v2.7.1 and vendor 0fabc3ba get_tensor_method scan public Tensor attributes and return a frozenset; TensorVariable already implements native handling. Runtime support for this variant stays gated to the audited MUSA 2.9 line (2.13 is served by torch.dynamo.native-type-binding-213).",
        remove_when="Remove when rebuilding Dynamo method caches after TE and adaptor import retains native TensorBase.type/zero_/equal and all import orders pass fullgraph tracing without this binding.",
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


# Torch 2.13 wraps torch-namespace callables through trace_rules.lookup_callable,
# which resolves is_callable_allowed (the allow_in_graph registry predicate)
# before the builtin/dispatch rules; a callable instance that is neither an
# allowed entry nor an inline-traceable function then falls through to the
# skip rules. The 2.9 line resolves public-name rule maps instead and is
# served by torch.dynamo.native-reduction-bindings (gate 2.9,<2.10). Dynamo
# 2.10-2.12 sources were not obtained, so this variant starts at the audited
# 2.13 build; <2.14 is the unverified next release boundary, not a known
# incompatibility.
def replace_double_builtin_allow(original: Any) -> Any:
    if (
        getattr(original, "__module__", None) != "torch._dynamo.trace_rules"
        or getattr(original, "__name__", None) != "is_callable_allowed"
        or "_allowed_callable_ids"
        not in getattr(getattr(original, "__code__", None), "co_names", ())
    ):
        return None
    import torch

    if not hasattr(torch, "musa") or torch.version.cuda is not None:
        return None

    @functools.wraps(original)
    def is_callable_allowed(obj: Any) -> bool:
        if original(obj):
            return True
        # Same self-marker protocol as torch.ops.double.torchscript-builtins;
        # structural only, so this module never imports the double bridge.
        marker = getattr(obj, "__dict__", {}).get("_tma_cpu_double_builtin")
        if (
            isinstance(marker, tuple)
            and len(marker) == 2
            and marker[0] is obj
            and marker[1] in ("aten::softmax", "aten::mean", "aten::where")
        ):
            return True
        return False

    return is_callable_allowed


PATCHES += (
    AttrPatch(
        id="torch.dynamo.double-wrapper-allow-binding",
        target="torch._dynamo.trace_rules:is_callable_allowed",
        replace=replace_double_builtin_allow,
        version_gates=("torch_musa >=2.13,<2.14",),
        rationale="The FP64 functional bridges replace torch.where/softmax/mean with callable instances whose update_wrapper metadata mirrors the native builtins' torch-namespace identity; Dynamo 2.13 then marks the public functions skipped and fullgraph tracing fails with Unsupported.",
        strategy="Recognize only the double-bridge functional wrapper identities through their (instance, aten symbol) self-marker before returning False; otherwise defer to the captured native predicate. Keep the disallowed-first lookup order, every native verdict, lazy-module initialization, exceptions and ownership; do not mutate the allow registry or call allow_in_graph, and absent markers leave behavior identical.",
        upstream="Torch 2.13.0.post1 trace_rules.py lookup_callable resolves is_callable_disallowed then is_callable_allowed into the _allowed_callable_ids FunctionIdSet, and variables/builder.py wraps torch-namespace callables through trace_rules.lookup_callable; /home/pytorch release/2.13 cf30153 matches. The 2.9 line resolves public-name rule maps instead (torch.dynamo.native-reduction-bindings, gate 2.9,<2.10); 2.10-2.12 sources were not obtained, so this variant starts at the audited 2.13 build.",
        remove_when="Remove when Dynamo natively traces callable-instance wrappers with builtin metadata through fullgraph without this predicate; verify registered fullgraph forward/backward plus eager and compiled numeric equality for the three public functions.",
    ),
)


# Torch 2.13 resolves tensor-method callables through trace_rules
# _lookup_inner Step 1: is_aten_op_or_tensor_method consults the
# functools.cache'd get_tensor_method scan of public torch.Tensor
# attributes. The TMA _type / UE8M0 zero_ / FP8 equal wrappers and the
# torchada wrapped_to replacement swap public Tensor.type/to/zero_/equal with
# Python functions before that cache first builds, so the native TensorBase
# descriptors drop out of the method set and the wrappers' delegated
# original_*(self, ...) calls are then marked skipped ("Attempted to call
# function marked as skipped"). The 2.9 line repairs type/zero_/equal via
# torch.dynamo.native-type-binding (gate 2.9,<2.10); this variant additionally
# restores the torchada-hidden to descriptor and is gated to the audited 2.13
# build like the other -213 patches.
def replace_native_type_methods_213(original: Any) -> Any:
    import torch

    if (
        not hasattr(torch, "musa")
        or torch.version.cuda is not None
        or not hasattr(original, "cache_clear")
    ):
        return None
    from torch._dynamo import trace_rules

    if not callable(getattr(trace_rules, "is_aten_op_or_tensor_method", None)):
        return None
    tensor_base = getattr(getattr(torch, "_C", None), "TensorBase", None)
    native_type = getattr(tensor_base, "type", None)
    native_to = getattr(tensor_base, "to", None)
    if native_type is None or native_to is None:
        return None
    methods_to_keep = frozenset(
        getattr(tensor_base, name)
        for name in ("type", "to", "zero_", "equal")
        if hasattr(tensor_base, name)
    )

    return _cached_lookup(
        original,
        lambda methods: methods | methods_to_keep,
    )


PATCHES += (
    AttrPatch(
        id="torch.dynamo.native-type-binding-213",
        target="torch._dynamo.trace_rules:get_tensor_method",
        replace=replace_native_type_methods_213,
        version_gates=("torch_musa >=2.13,<2.14",),
        rationale="The TMA _type / UE8M0 zero_ / FP8 equal wrappers and the torchada wrapped_to replacement swap public Tensor.type/to/zero_/equal before Dynamo 2.13 first builds its method set, hiding the native TensorBase descriptors; the wrappers' delegated original_*(self, ...) calls then fail fullgraph tracing with Unsupported.",
        strategy="Keep the native TensorBase.type, TensorBase.to, TensorBase.zero_ and TensorBase.equal descriptors in a cached copy of the method set, propagating cache_clear through both layers exactly like the 2.9 binding. Leave the public wrappers, string/dtype/class overloads and Dynamo's in-graph method lowering unchanged.",
        upstream="Torch 2.13.0.post1 trace_rules.py get_tensor_method (functools.cache over dir(torch.Tensor) public attributes) feeds is_aten_op_or_tensor_method, which _lookup_inner resolves at Step 1 before the rule tables, and clear_lru_cache propagates get_tensor_method.cache_clear. The 2.9 line scans the same shape (torch.dynamo.native-type-binding, gate 2.9,<2.10); 2.10-2.12 sources were not obtained, so this variant starts at the audited 2.13 build.",
        remove_when="Remove when rebuilding Dynamo's method cache after wrapper installation keeps the native type/to/zero_/equal descriptors reachable and fullgraph dtype/query/conversion/tensor-op calls pass without this binding.",
    ),
)


# Torch 2.13 models device context managers through ctx_manager's
# _device_context_manager_map: torch.cuda.device, torch.xpu.device and
# torch.accelerator.device_index map to GenericDeviceVariable subclasses
# whose enter()/exit() exchange the host device and emit call_function
# nodes for the same exchange builtins, so `with torch.cuda.device(i)`
# traces under fullgraph. torch_musa's DeviceContext (torch.musa.device)
# is absent from the map, so FLA's input_guard `with custom_device_ctx(idx)`
# falls back to inlining Device.__enter__, whose
# torch_musa._MUSAC._musa_exchangeDevice builtin is then marked skipped
# and fullgraph tracing fails with Unsupported.
def replace_musa_device_context_map(original: Any) -> Any:
    import sys

    import torch

    if (
        not isinstance(original, dict)
        or not hasattr(torch, "musa")
        or torch.version.cuda is not None
    ):
        return None
    musa = torch.musa
    core_device = getattr(getattr(musa, "core", None), "device", None)
    provider = musa
    device_cls: Any = getattr(musa, "device", None)
    if (
        device_cls is None
        and musa is sys.modules.get("torch_musa")
        and getattr(getattr(musa, "__spec__", None), "_initializing", False)
    ):
        # Importing torch_musa.distributed can load Dynamo before _full
        # re-exports these handles. core.device is already initialized.
        core_device = sys.modules.get("torch_musa.core.device")
        provider = core_device
        device_cls = getattr(core_device, "Device", None)
    exchange: Any = getattr(provider, "_exchange_device", None)
    maybe_exchange: Any = getattr(provider, "_maybe_exchange_device", None)
    get_index: Any = getattr(core_device, "_get_musa_device_index", None)
    if (
        not isinstance(device_cls, type)
        or not callable(exchange)
        or not callable(maybe_exchange)
        or not callable(get_index)
    ):
        return None
    if "optional" not in inspect.signature(get_index).parameters:
        return None
    from torch._dynamo.variables.ctx_manager import GenericDeviceVariable

    if not isinstance(GenericDeviceVariable, type) or not callable(
        getattr(GenericDeviceVariable, "enter", None)
    ):
        return None
    if device_cls in original:
        # The stack already registered the MUSA device context natively.
        return None

    class MUSADeviceVariable(GenericDeviceVariable):
        """represents torch.musa.device"""

        _exchange_fn = staticmethod(exchange)
        _maybe_exchange_fn = staticmethod(maybe_exchange)
        _get_device_index_fn = staticmethod(get_index)

        def module_name(self) -> str:
            return "torch.musa"

        def python_type(self) -> type:
            return device_cls

    result = dict(original)
    result[device_cls] = MUSADeviceVariable
    return result


PATCHES += (
    AttrPatch(
        id="torch.dynamo.musa-device-ctx",
        target="torch._dynamo.variables.ctx_manager:_device_context_manager_map",
        replace=replace_musa_device_context_map,
        version_gates=("torch_musa >=2.13,<2.14",),
        rationale="torch.musa.device (torch_musa's DeviceContext) is missing from Dynamo 2.13's device-context map, so a graph-entered `with torch.musa.device(i)` from FLA input_guard inlines Device.__enter__ and the _musa_exchangeDevice builtin is marked skipped; fullgraph tracing fails with Unsupported.",
        strategy="Copy the map and register one GenericDeviceVariable subclass bound to torch_musa's native exchange, maybe-exchange and index-parser handles, reusing Dynamo's enter/exit protocol: host-side device exchange plus a call_function node and a cleanup hook that restores the previous device. Preserve every existing mapping and reject when the type is already registered.",
        upstream="Torch 2.13.0.post1 variables/ctx_manager.py defines _device_context_manager_map with torch.cuda.device/xpu.device/accelerator.device_index keys, GenericDeviceVariable.enter/exit calling _exchange_fn and emitting call_function nodes, and register_device_context_manager/get_device_context_manager accessors; torch_musa core/device.py Device.__enter__ calls torch_musa._exchange_device (MUSAC._musa_exchangeDevice). 2.10-2.12 sources were not obtained, so this variant starts at the audited 2.13 build.",
        remove_when="Remove when Dynamo or a later torch_musa build natively registers the torch_musa device context and graph-entered device contexts trace through fullgraph without this mapping.",
    ),
)


# Torch 2.13 keeps the guarded constant-fold table protocol of the 2.9 line:
# variables/torch.py defines both tables as lists and converts them with
# dict.fromkeys, and TorchInGraphFunctionVariable.call_function still installs
# CallFunctionNoArgsSource + GuardBuilder.EQUALS_MATCH guards before folding.
# The public torch.backends.cuda SDP probe wrappers stay outside both tables,
# so fullgraph tracing still graph-breaks on the bool-valued probe call (the
# smoke stateful section reproduces gb0208). Dynamo 2.10-2.12 sources were
# not obtained, so these variants start at the audited 2.13 build like
# torch.dynamo.double-wrapper-allow-binding; <2.14 is the unverified next
# release boundary, not a known incompatibility.
PATCHES += (
    AttrPatch(
        id="torch.dynamo.sdp-probe.guards-213",
        target="torch._dynamo.variables.torch:constant_fold_functions_need_guards",
        replace=replace_sdp_probe_table,
        version_gates=("torch_musa >=2.13,<2.14",),
        rationale="MUSA SDPA layout repairs query mutable backend flags; Dynamo 2.13 otherwise graph-breaks on the bool-valued public probe call under fullgraph.",
        strategy="Copy the guarded-function table and add only the four native no-argument SDP probes, preserving existing entries and non-MUSA behavior. Dynamo must guard the current return value rather than freezing import-time state.",
        upstream="Torch 2.13.0.post1 variables/torch.py builds constant_fold_functions_need_guards with dict.fromkeys after the list definitions and call_function keeps CallFunctionNoArgsSource + GuardBuilder.EQUALS_MATCH; the four torch.backends.cuda probe wrappers keep __module__ 'torch.backends.cuda' in the MUSA 2.13 build, and both tables exclude them. 2.10-2.12 sources were not obtained, so this variant starts at the audited 2.13 build.",
        remove_when="Remove when native Dynamo traces all four probes and recompiles correctly across SDP backend changes; verify explicit Flash-only and Math selection without these entries.",
    ),
    AttrPatch(
        id="torch.dynamo.sdp-probe.constant-fold-213",
        target="torch._dynamo.variables.torch:constant_fold_functions",
        replace=replace_sdp_probe_table,
        requires=("torch.dynamo.sdp-probe.guards-213",),
        version_gates=("torch_musa >=2.13,<2.14",),
        rationale="Native SDP probes return Python booleans, not tensors, and need guarded constant evaluation during Dynamo tracing.",
        strategy="Add the same exact native probes to a copied fold table only after the guard-table patch applies. Preserve existing owners, unsupported calls, actual backend state and fullgraph execution; never disable compilation or force Math.",
        upstream="Torch 2.13.0.post1 variables/torch.py can_constant_fold_through and call_function use the same membership-table protocol as the 2.9 line; runtime validation covers fullgraph stateful guard switching. 2.10-2.12 sources were not obtained, so this variant starts at the audited 2.13 build.",
        remove_when="Remove alongside the guard entries after fullgraph probe and state-switch acceptance passes natively. Unknown later Torch releases are outside the reviewed range.",
    ),
)
