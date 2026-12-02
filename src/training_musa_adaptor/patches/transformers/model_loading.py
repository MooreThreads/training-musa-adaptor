"""Preserve resolved single-device placement metadata after successful loading."""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch

# HF targets/callers match v5.16.1; public Torch operations and unchanged
# DeepSpeed partitioner re-audited on the 2.9.0.post1 image. <2.9.1 remains
# a conservative review boundary; see IMAGE_VERSION_GATE_AUDIT_2026-10-19.md.


def replace_finalize_device_map(original: Any) -> Any:
    import torch

    musa = getattr(torch, "musa", None)
    if musa is None or not musa.is_available():
        return None
    descriptor = isinstance(original, staticmethod)
    function = original.__func__ if descriptor else original
    if getattr(function, "_tma_single_device_map", False) is True:
        return None

    @functools.wraps(function)
    def finalize(model, load_config, loading_info):
        result = function(model, load_config, loading_info)
        device_map = load_config.device_map
        if (
            isinstance(device_map, dict)
            and device_map
            and len(set(device_map.values())) == 1
            and "disk" not in device_map.values()
            and not hasattr(model, "hf_device_map")
        ):
            # from_pretrained skips accelerate_dispatch for this case, so no
            # hooks are needed and no dispatcher will publish the map. Keep
            # the actual resolved mapping, including integer device IDs.
            model.hf_device_map = dict(device_map)
        return result

    finalize.__dict__["_tma_single_device_map"] = True
    return staticmethod(finalize) if descriptor else finalize


PATCHES: tuple[AttrPatch, ...] = (
    AttrPatch(
        id="transformers.loading.single-device-map-metadata",
        target="transformers.modeling_utils:PreTrainedModel._finalize_model_loading",
        replace=replace_finalize_device_map,
        version_gates=("transformers >=5.16.1,<5.20",),
        rationale="HF from_pretrained bypasses accelerate_dispatch for a single non-disk device, which also omits hf_device_map even when a device_map was explicitly requested or auto-resolved. Consumers cannot inspect the actual placement.",
        strategy="After the captured loading finalizer succeeds in the MUSA stack, publish a copy of the resolved nonempty single-device map only if the model has no existing hf_device_map. Preserve original return/descriptor/errors, actual placement, budgets, existing metadata and multi-device/disk dispatch. Do not invent split placements or attach unnecessary hooks.",
        upstream="PreTrainedModel._finalize_model_loading is identical in v5.15.1/v5.16.0/v5.16.1/v5.17.0; all audited from_pretrained callers skip dispatch for a single non-disk target. Gate remains the verified 5.16.1/MUSA2.7.1 stack.",
        remove_when="Remove when upstream publishes the resolved map on the single-device loading path; validate explicit CPU/MUSA and automatic maps, loading failures, existing third-party metadata and save/reload without this patch.",
    ),
)


PATCHES += (
    AttrPatch(
        id="transformers.loading.single-device-map-qwen4-boundary",
        target="transformers.models.qwen4_exp.modeling_qwen4_exp:PreTrainedModel._finalize_model_loading",
        replace=replace_finalize_device_map,
        version_gates=("transformers >=5.16.1,<5.20",),
        rationale="Framework-first imports may already be executing modeling_utils when torch installs the watcher. Qwen4's completed model module exposes the exact PreTrainedModel class after that missed boundary.",
        strategy="Apply the same independently guarded finalizer through Qwen4's actual PreTrainedModel alias at its real import boundary. Preserve the staticmethod, reject double wrapping, and let normal AttrPatch ownership handle undo and third-party replacement. No eager scan or framework import.",
        upstream="modeling_qwen4_exp imports PreTrainedModel from modeling_utils in v5.16.0/v5.16.1/v5.17.0; the original offload pytest order leaves the regular modeling_utils target pending. Qwen4 is absent in v5.15.1.",
        remove_when="Remove when the standard modeling_utils target is observed in framework-first Qwen4 loading; verify both import orders, one wrapper and descriptor restoration.",
    ),
)


PATCHES += (
    AttrPatch(
        id="transformers.loading.single-device-map-layers-boundary",
        target="transformers.modeling_layers:PreTrainedModel._finalize_model_loading",
        replace=replace_finalize_device_map,
        version_gates=("transformers >=5.16.1,<5.20",),
        rationale="Framework-first activation can miss modeling_utils while it is initializing, leaving single-device placement metadata unpublished outside Qwen4.",
        strategy="Use modeling_layers' real PreTrainedModel alias at its completed import boundary to apply the same independently guarded finalizer. Preserve descriptor and existing wrapper ownership, avoid double wrapping, and publish only the actual resolved non-disk single-device map. No eager import, global scanning or budget changes.",
        upstream="modeling_layers imports the actual PreTrainedModel from modeling_utils in HF v5.15.1/v5.16.0/v5.16.1/v5.17.0; source audit and original Higgs framework-first entry recorded.",
        remove_when="Remove when framework-first imports consistently observe modeling_utils completion and the recorded single-device metadata appears without an alternate alias boundary.",
    ),
)


def _fits_planning_budget(sizes, candidate, budget):
    """Necessary coverage/byte check; not a promise about activation peaks."""
    if not isinstance(candidate, dict) or not isinstance(budget, dict):
        return False
    if any(
        type(name) is not str or type(size) is not int or size < 0
        for name, size in sizes.items()
    ):
        return False
    parents: set[str] = set()
    for name in sizes:
        parts = name.split(".")
        parents.update(".".join(parts[:i]) for i in range(len(parts)))
    leaves = [(name, size) for name, size in sizes.items() if name not in parents]
    if sum(size for _, size in leaves) != sizes.get("", 0):
        return False
    used: dict[int | str, int] = {}
    for name, size in leaves:
        parts = name.split(".")
        for length in range(len(parts), -1, -1):
            prefix = ".".join(parts[:length])
            if prefix in candidate:
                device = candidate[prefix]
                break
        else:
            return False
        if type(device) not in (int, str):
            return False
        if device != "disk":
            if device not in budget or type(budget[device]) is not int:
                return False
            used[device] = used.get(device, 0) + size
    return all(size <= budget[device] for device, size in used.items())


def replace_offload_fallback(original: Any) -> Any:
    """Use Accelerate's budget-preserving BFS only after an all-offload plan."""
    import inspect

    import torch

    musa = getattr(torch, "musa", None)
    namespace: dict[str, Any] = getattr(original, "__globals__", {})
    compute_sizes: Any = namespace.get("compute_module_sizes")
    balance: Any = namespace.get("get_balanced_memory")
    if (
        musa is None
        or not musa.is_available()
        or torch.version.cuda is not None
        or not callable(compute_sizes)
        or not callable(balance)
    ):
        return None
    signature = inspect.signature(original)

    @functools.wraps(original)
    def infer(model, device_map, max_memory, hf_quantizer):
        result = original(model, device_map, max_memory, hf_quantizer)
        if (
            not isinstance(result, dict)
            or not result
            or any(device not in ("cpu", "disk") for device in result.values())
        ):
            return result
        bound = signature.bind(model, device_map, max_memory, hf_quantizer)
        bound.apply_defaults()
        values = bound.arguments
        model = values["model"]
        memory = values["max_memory"]
        mode = values["device_map"]
        if (
            mode not in ("auto", "balanced", "balanced_low_0")
            or id(namespace.get("compute_module_sizes")) != id(compute_sizes)
            or id(namespace.get("get_balanced_memory")) != id(balance)
            or not isinstance(memory, dict)
            or not any(type(device) is int for device in memory)
            or values["hf_quantizer"] is not None
            or getattr(model, "hf_quantizer", None) is not None
            or getattr(model, "is_quantized", False)
        ):
            return result
        no_split = model._no_split_modules
        if no_split is None:
            no_split = []
        elif isinstance(no_split, (list, tuple, set)):
            no_split = list(no_split)
        else:
            no_split = [no_split]
        no_placement = getattr(model, "_no_placement_params", None) or ()
        if no_placement and any(
            module.__class__.__name__ in no_split
            and any(name in no_placement for name, _ in module.named_parameters())
            for module in model.modules()
        ):
            return result
        from accelerate.utils import modeling as planner

        # HF 5.x can represent declared ties even before parameters are tied.
        # Do not discard those constraints when delegating to identity-based
        # Accelerate sizing/allocation, nor its special quantized accounting.
        keys = model.all_tied_weights_keys
        declared = [
            [source for source, target in keys.items() if target == group] + [group]
            for group in set(keys.values())
        ]

        def canonical(groups):
            return {frozenset(group) for group in groups if len(group) > 1}

        if canonical(declared) != canonical(planner.find_tied_parameters(model)):
            return result
        sizes, _ = compute_sizes(model, None, only_modules=False)
        if sizes != planner.compute_module_sizes(model):
            return result
        # Reproduce the caller's balancing policy; explicit sequential maps
        # never enter this path. No parameter has been loaded or moved yet.
        budget = balance(
            model,
            max_memory=dict(memory),
            no_split_module_classes=model._no_split_modules,
            hf_quantizer=None,
            low_zero=(mode == "balanced_low_0"),
        )
        candidate = planner.infer_auto_device_map(
            model,
            max_memory=budget,
            no_split_module_classes=no_split,
            clean_result=True,
            offload_buffers=False,
            fallback_allocation=True,
        )
        if not _fits_planning_budget(sizes, candidate, budget):
            return result
        # A zero-sized placeholder is not evidence of a useful GPU placement.
        if not any(
            type(device) is int and sizes.get(name, 0) > 0
            for name, device in candidate.items()
        ):
            return result
        return candidate

    return infer


PATCHES += (
    AttrPatch(
        id="transformers.loading.offload-bfs-fallback",
        target="transformers.integrations.accelerate:_get_device_map",
        replace=replace_offload_fallback,
        rebind_prefixes=("transformers.modeling_utils",),
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "accelerate >=1.12,<1.17",
        ),
        rationale="HF's sequential planner spills Qwen4 entirely to CPU/disk when its first projection plus reserve cannot fit, despite a later smaller module fitting within the same budget.",
        strategy="After a successful all-CPU/disk auto/balanced plan in the MUSA stack (never explicit sequential or dictionary maps), use Accelerate's existing BFS fallback only with explicit accelerator budgets, no quantizer/active no-placement special case, identical size accounting and equivalent tied groups. Preserve budgets, no-split classes and buffer policy; retain the original plan unless a complete size-tree candidate stays within normalized budgets and has a positive-sized accelerator placement. Do not change model modules or fabricate device metadata.",
        upstream="HF integrations/accelerate.py infer_auto_device_map and Accelerate fallback_allocation; the BFS fallback target infer_auto_device_map is source-identical through accelerate 1.15.0 (wheels 1.12.0-1.15.0 diffed) and v1.16.0 (symbol audit: infer_auto_device_map/compute_module_sizes/find_tied_parameters hashes unchanged, get_balanced_memory swaps the backend probe for get_torch_accelerator_backend, which still resolves musa, and fixes the low_zero non-contiguous GPU-id slice; installed 1.16.0 matches the tag); source audit and actual Qwen CPU/disk hooks in the 2026-10-09 offload report.",
        remove_when="Remove when HF's own planner finds the same feasible placement under the original budgets; verify CPU/disk output parity, tied weights, buffers and the original offload nodes without the fallback.",
    ),
)


def replace_empty_no_split_balance(original: Any) -> Any:
    """Ignore no-split declarations absent from this particular model instance."""
    import torch

    musa = getattr(torch, "musa", None)
    if musa is None or not musa.is_available() or torch.version.cuda is not None:
        return None

    @functools.wraps(original)
    def balance(
        model,
        max_memory=None,
        no_split_module_classes=None,
        hf_quantizer=None,
        low_zero=False,
    ):
        classes = no_split_module_classes
        if classes is None:
            return original(
                model, max_memory, no_split_module_classes, hf_quantizer, low_zero
            )
        names = classes if isinstance(classes, (list, tuple, set)) else [classes]
        if not names or any(
            module.__class__.__name__ in names for module in model.modules()
        ):
            return original(
                model, max_memory, no_split_module_classes, hf_quantizer, low_zero
            )
        # An absent class constrains no block. Keep the original reserve
        # heuristic (mean leaf <5.18, biggest leaf 5.18+), quantizer accounting
        # and user budgets; never edit the model.
        no_split_module_classes = []
        return original(
            model, max_memory, no_split_module_classes, hf_quantizer, low_zero
        )

    return balance


# Install before _get_device_map captures this helper for its BFS fallback.
PATCHES = (
    AttrPatch(
        id="transformers.loading.empty-no-split-balance",
        target="transformers.integrations.accelerate:get_balanced_memory",
        replace=replace_empty_no_split_balance,
        version_gates=("transformers >=5.16.1,<5.20",),
        rationale="DepthPro and SAM variants declare no-split classes absent from the instantiated model; HF balancing takes max over an empty set and aborts CPU/disk offload.",
        strategy="On the MUSA stack, pass an empty no-split list only when none of the declared classes occurs in the actual model. Delegate budgeting, quantizer handling, low-zero policy and the original reserve heuristic (mean leaf before 5.18, biggest leaf from 5.18) to the captured original once; preserve present classes, caller arguments and model metadata without exception retries.",
        upstream="HF get_balanced_memory still calls max over matching named_modules without a default in v5.15.0-v5.19.0; 5.18.0 replaces the mean-leaf reserve with the biggest leaf or no-split block, which the delegated call inherits unchanged.",
        remove_when="Remove when upstream balancing accepts absent no-split classes while retaining present block constraints, original budgets and reserve, and the recorded DepthPro/SAM offload nodes pass without this patch.",
    ),
) + PATCHES


def replace_timm_offload_device(original: Any) -> Any:
    """Use the dispatch hook's execution device for offloaded Timm inputs."""
    import torch
    from accelerate.hooks import AlignDevicesHook

    musa = getattr(torch, "musa", None)
    if (
        musa is None
        or not musa.is_available()
        or not isinstance(original, property)
        or original.fget is None
    ):
        return None
    getter = original.fget

    @functools.wraps(getter)
    def device(self):
        result = getter(self)
        hook = getattr(self, "_hf_hook", None)
        if result.type != "meta" or not isinstance(hook, AlignDevicesHook):
            return result
        execution = hook.execution_device
        if type(execution) is int and execution >= 0:
            return torch.device("musa", execution)
        if isinstance(execution, str) and (
            execution == "musa" or execution.startswith("musa:")
        ):
            return torch.device(execution)
        if getattr(execution, "type", None) == "musa":
            return execution
        return result

    return property(device, original.fset, original.fdel, original.__doc__)


PATCHES += (
    AttrPatch(
        id="transformers.timm-wrapper.offload-execution-device",
        target="transformers.models.timm_wrapper.modeling_timm_wrapper:TimmWrapperPreTrainedModel.device",
        replace=replace_timm_offload_device,
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "accelerate >=1.12,<1.17",
        ),
        rationale="Timm wrapper moves pixels to self.device, which reads a meta child parameter under Accelerate offload; the next execution hook cannot recover the discarded input data.",
        strategy="Only when Timm's original device is meta and its real AlignDevicesHook specifies MUSA execution, report that execution device for the wrapper. Preserve original physical parameter placement, budgets, hook lifecycle, dtype and unhooked meta/CPU behavior; leave other model classes untouched.",
        upstream="TimmWrapperModel/ForImageClassification.forward and ModuleUtilsMixin.device are identical in HF v5.15.1/v5.16.0/v5.16.1/v5.17.0. AlignDevicesHook.execution_device is the dispatcher destination. Accelerate hooks.py 1.13 only adds lazy @_compiler_disable wrappers and 1.14 only extracts int8 SCB statistics (1.14→1.15 identical); big_modeling 1.14 is identical to 1.13 and 1.15's dispatch_model picks the same non-cpu/disk main device via a set difference — execution_device and cpu-offload semantics are unchanged across 1.12–1.15 (wheels v1.12.0/v1.13.0/v1.14.0/v1.15.0 diffed) and 1.15→1.16 only extracts the onload/offload bodies into _onload_weights/_offload_weights with a normalized execution device (AlignDevicesHook.__init__ byte-identical v1.12.0-v1.16.0; symbol audit; installed 1.16.0 matches the tag). <1.17 is a conservative unaudited boundary, not a proven incompatibility; device acceptance remains the original HF5.16.1/Accelerate1.12/MUSA2.7.1 round, with 1.13–1.16 included by source audit.",
        remove_when="Remove when offloaded Timm forwarding no longer sends real inputs to meta; verify original PE AudioVideo CPU/disk nodes and hook removal, CPU/meta construction and unchanged weight placement without the property override.",
    ),
)


def replace_tied_disk_index(original: Any) -> Any:
    """Complete missing safe-file aliases after weights have actually been tied."""
    import inspect

    import torch

    musa = getattr(torch, "musa", None)
    get_device = getattr(original, "__globals__", {}).get("get_device")
    if (
        musa is None
        or not musa.is_available()
        or torch.version.cuda is not None
        or not callable(get_device)
    ):
        return None
    signature = inspect.signature(original)

    @functools.wraps(original)
    def dispatch(
        model, hf_quantizer, device_map, offload_folder, offload_index, offload_buffers
    ):
        bound = signature.bind(
            model,
            hf_quantizer,
            device_map,
            offload_folder,
            offload_index,
            offload_buffers,
        )
        bound.apply_defaults()
        values = bound.arguments
        model = values["model"]
        mapping = values["device_map"]
        index = values["offload_index"]
        if (
            values["hf_quantizer"] is not None
            or not isinstance(mapping, dict)
            or not any(
                type(device) is int
                or getattr(device, "type", None) == "musa"
                or isinstance(device, str)
                and device.split(":", 1)[0] == "musa"
                for device in mapping.values()
            )
            or not isinstance(index, dict)
            or not index
        ):
            return original(
                model,
                hf_quantizer,
                device_map,
                offload_folder,
                offload_index,
                offload_buffers,
            )
        aliases = []
        for target, source in getattr(model, "all_tied_weights_keys", {}).items():
            info = index.get(source)
            if (
                target not in index
                and isinstance(info, dict)
                and isinstance(info.get("safetensors_file"), str)
                and isinstance(info.get("weight_name"), str)
                and get_device(mapping, source) == "disk"
                and get_device(mapping, target) == "disk"
            ):
                aliases.append((target, source))
        if not aliases:
            return original(
                model,
                hf_quantizer,
                device_map,
                offload_folder,
                offload_index,
                offload_buffers,
            )
        parameters = dict(model.named_parameters(remove_duplicate=False))
        completed = dict(index)
        for target, source in aliases:
            if target in parameters and parameters[target] is parameters.get(source):
                completed[target] = dict(index[source])
        if len(completed) == len(index):
            return original(
                model,
                hf_quantizer,
                device_map,
                offload_folder,
                offload_index,
                offload_buffers,
            )
        bound.arguments["offload_index"] = completed
        return original(*bound.args, **bound.kwargs)

    return dispatch


PATCHES += (
    AttrPatch(
        id="transformers.loading.tied-disk-index",
        target="transformers.integrations.accelerate:accelerate_dispatch",
        replace=replace_tied_disk_index,
        rebind_prefixes=("transformers.modeling_utils",),
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "accelerate >=1.12,<1.17",
        ),
        rationale="Bin checkpoint conversion offloads only the canonical tied tensor, but dispatch later looks up its lm_head alias and raises KeyError; the safetensors preparation path already creates such aliases.",
        strategy="Before the captured dispatcher, copy the index and fill only missing declared aliases that are actually the same Parameter and both mapped to disk, using the existing safetensors file and weight_name metadata. Preserve existing entries, caller index, device map and original dispatcher; decline quantized and raw-memmap entries. Do not write or duplicate tensor files.",
        upstream="HF accelerate_dispatch/accelerate_disk_offload/offload_weight audited across v5.15.1/v5.16.0/v5.16.1/v5.17.0; accelerate 1.15.0/1.16.0 offload.py changes are FP8-only branches (load_offloaded_weight/offload_weight symbol-identical v1.15.0-v1.16.0, disk-index format unchanged); finalizer ties parameters before dispatch; device acceptance remains the original HF5.16.1/Accelerate1.12/MUSA2.7.1 round, with 1.13-1.16 included by source audit.",
        remove_when="Remove when bin loading produces complete tied disk indices; verify canonical shard reuse, actual ties, missing-source/existing-entry behavior and original GLM4V-MoE disk output parity without the patch.",
    ),
)
