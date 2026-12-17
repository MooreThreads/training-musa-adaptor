"""DeepSpeed device identity, construction and launcher visibility.

``CUDA_Accelerator.visible_devices_envs`` and both launcher consumers
(runner's ``[0]`` detection, launch's per-name write) are byte-identical
across the 0.19.2-0.19.9 sdists and the installed 0.19.9 editable tree
(fragment-md5 audit, 2026-12-07).  0.20.0-0.20.2 exist on the index but
remain unverified; ``<0.20`` is a documented conservative verification
boundary, not a proven incompatibility.
"""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch


def replace_on_accelerator(original: Any) -> Any:
    """Count MUSA-device tensors as accelerator-resident."""

    @functools.wraps(original)
    def on_accelerator(self, tensor):
        if str(tensor.device).startswith("musa:"):
            return True
        return original(self, tensor)

    return on_accelerator


def replace_on_device_enter(original: Any) -> Any:
    """Bind captured pure-Python torch constructors as static members."""

    import types

    @functools.wraps(original)
    def __enter__(self):
        cls = type(self)
        for name in (
            "_orig_torch_empty",
            "_orig_torch_zeros",
            "_orig_torch_ones",
            "_orig_torch_full",
        ):
            captured = cls.__dict__.get(name)
            if isinstance(captured, types.FunctionType):
                setattr(cls, name, staticmethod(captured))
        return original(self)

    return __enter__


def replace_visible_devices_envs(original: Any) -> Any:
    """Put the MUSA device selector first; keep DeepSpeed's own names.

    The list of selector names an accelerator reports is static: it never
    depends on device availability, so the wrapper carries no call-time
    device probe (a deliberate difference from the distributed wrappers,
    whose per-call decisions need it).  The factory gates on the
    import-stage stack form only -- ``torch.musa`` bound and no real CUDA
    -- which is safe to probe at any import stage and declines on stock
    or true-CUDA stacks, leaving upstream's names untouched.
    """
    import torch

    if not (hasattr(torch, "musa") and not getattr(torch._C, "_has_cuda", False)):
        return None

    @functools.wraps(original)
    def visible_devices_envs(self):
        names = original(self)
        if "MUSA_VISIBLE_DEVICES" in names:
            return names
        return ["MUSA_VISIBLE_DEVICES", *names]

    return visible_devices_envs


def replace_device_name(original: Any) -> Any:
    """Report the MUSA device identity the bridge actually produces.

    DeepSpeed 0.19.x has no ``device_type()``: ``CUDA_Accelerator.device_name``
    is the only accelerator identity surface, and the flatten-on-GPU tests
    derive the expected flat-buffer device type from it while buffers
    created through the MUSA bridge carry device type ``musa``.  The factory
    reads only the ``torch.musa`` binding and ``torch._C._has_cuda`` (never
    ``torch.musa`` attributes): the import-time sweep can observe a
    half-initialized ``torch_musa``, and identity is static -- a MUSA-form
    stack with no devices up still reports ``musa``.
    """
    import torch

    if not (hasattr(torch, "musa") and not getattr(torch._C, "_has_cuda", False)):
        return None

    @functools.wraps(original)
    def device_name(self, device_index=None):
        if device_index is None:
            return "musa"
        return f"musa:{device_index}"

    return device_name


PATCHES = (
    AttrPatch(
        id="deepspeed.accelerator.musa-on-accelerator",
        target=(
            "deepspeed.accelerator.cuda_accelerator:CUDA_Accelerator" ".on_accelerator"
        ),
        replace=replace_on_accelerator,
        version_gates=("deepspeed >=0.19.3,<0.21",),
        rationale=(
            "CUDA_Accelerator.on_accelerator matches str(tensor.device) "
            "against the 'cuda:' prefix only, so MUSA-device tensors answer "
            "False. activation_checkpointing's offload manager then skips "
            "every saved tensor (_should_skip returns True and "
            "offloaded_tensors stays 0) and ZeRO-3 partitioning call sites "
            "treat MUSA parameters as non-accelerator tensors; the audited "
            "16 offload/CPU-checkpoint test failures all reduce to this one "
            "string check."
        ),
        strategy=(
            "Only when the device string starts with 'musa:' return True; "
            "every other input delegates to the captured method with the "
            "original (self, tensor) signature and return value. This "
            "mirrors upstream mlu/npu accelerators, which answer their own "
            "device prefix on their own class, and changes no other "
            "accelerator behaviour."
        ),
        upstream=(
            "on_accelerator's str(device).startswith('cuda:') check is "
            "byte-identical across tags v0.12.2/v0.13.1/v0.14.0/v0.15.1/"
            "v0.16.5/v0.17.0/v0.18.0/v0.19.9 and master (top-level "
            "accelerator/cuda_accelerator.py at each tag; deepspeed/"
            "accelerator is a symlink to it). Upstream mlu_accelerator.py "
            "and npu_accelerator.py precedent: each non-CUDA accelerator "
            "checks its own device prefix. Runtime entry is single: "
            "real_accelerator.py imports CUDA_Accelerator package-relative "
            "('from .cuda_accelerator import'), so the class loads as "
            "deepspeed.accelerator.cuda_accelerator; a runtime probe "
            "(get_accelerator().__class__.__module__ == "
            "'deepspeed.accelerator.cuda_accelerator', sys.modules carries "
            "no top-level accelerator.cuda_accelerator) confirms the repo's "
            "top-level accelerator/ copy -- the same dual-entry layout as "
            "op_builder -- never loads at runtime, unlike A#1's op_builder "
            "orphan. Call sites audited in the installed 0.19.9 tree: "
            "activation_checkpointing/offload_activations.py:127 "
            "_should_skip, zero/partition_parameters.py:323/:1242/:2090, "
            "sequence/vocab_parallel_ops.py:44, plus inference-op assert "
            "guards that never run on MUSA. Gate floor follows the "
            "family-consistent 0.19.3 line; <0.20 is the documented "
            "conservative verification boundary."
            " Upper bound widened to <0.21 on 2026-12-15: on_accelerator "
            "is method-hash identical across the five audited sources "
            "(0.19.9/0.20.0/0.20.1/0.20.2/0.20.3)."
        ),
        remove_when=(
            "Remove when DeepSpeed's CUDA accelerator recognizes MUSA "
            "device strings or a MUSA accelerator class exists upstream; "
            "re-run the activation-checkpointing offload suite and ZeRO-3 "
            "partitioning checks with this patch disabled."
        ),
    ),
    AttrPatch(
        id="deepspeed.on-device.torchada-constructor-binding",
        target="deepspeed.utils.init_on_device:OnDevice.__enter__",
        replace=replace_on_device_enter,
        version_gates=("deepspeed >=0.19.3,<0.21",),
        rationale=(
            "OnDevice captures torch.empty/zeros/ones/full as class "
            "attributes at class-definition time, and __enter__ passes "
            "self._orig_torch_empty into fp_tensor_constructor. Instance "
            "attribute access binds a captured pure Python function as a "
            "method, injecting the OnDevice instance as the first "
            "positional argument; torchada (the MUSA vendor stack's torch "
            "adaptation layer) replaces those torch constructors with "
            "plain Python functions, so on MUSA the native empty() "
            "receives two positional arguments and raises 'TypeError: "
            "empty() takes 1 positional argument but 2 were given' "
            "(tests/unit/utils/test_init_on_device.py, both the meta and "
            "cuda:0 variants). Stock CUDA torch.empty is a C builtin with "
            "no __get__, instance access returns it unbound, and upstream "
            "never sees this failure."
        ),
        strategy=(
            "Before delegating to the captured __enter__, rewrap the four "
            "captured class attributes that are still plain Python "
            "functions (types.FunctionType on the defining class's "
            "__dict__, so inheritance is not followed) as staticmethod "
            "objects. The isinstance check is the trigger: stock torch "
            "constructors are C builtins and do not match, making the "
            "wrapper a behavioural no-op there, and already-staticmethod "
            "values no longer match, making it idempotent. Instance access "
            "then yields the original function, __enter__ hands it to "
            "fp_tensor_constructor unbound, and __exit__'s "
            "torch.empty = self._orig_torch_empty restores the original "
            "function exactly as on stock stacks. "
            "get_new_tensor_fn_for_dtype's class-level "
            "OnDevice._orig_torch_empty access never bound in the first "
            "place. The captured original __enter__ receives self "
            "unchanged."
        ),
        upstream=(
            "deepspeed/utils/init_on_device.py is byte-identical (3004 "
            "bytes) across tags v0.12.2, v0.13.1, v0.14.0, v0.15.1, "
            "v0.16.5, v0.17.0, v0.18.0, v0.19.3, v0.19.9 and master, so "
            "the class-attribute capture + instance-access pattern is "
            "stable across the whole audited range. torchada _patch.py "
            "_wrap_factory_function (installed vendor stack) replaces "
            "torch.empty/zeros/ones/full with plain functions; a settrace/"
            "descriptor probe reproduced the bound-method injection and "
            "verified the staticmethod repair on this stack. Gate floor "
            "follows the family-consistent 0.19.3 line; <0.20 is the "
            "documented conservative verification boundary (master already "
            "carries the identical file)."
            " Upper bound widened to <0.21 on 2026-12-15: init_on_device.py "
            "is byte-identical across the five audited sources."
        ),
        remove_when=(
            "Remove when torchada stops exposing the torch tensor "
            "constructors as plain Python functions or DeepSpeed stops "
            "capturing them as instance-bindable class attributes; verify "
            "tests/unit/utils/test_init_on_device.py both variants with "
            "this patch disabled."
        ),
    ),
    AttrPatch(
        id="deepspeed.accelerator.musa-visible-devices",
        target=(
            "deepspeed.accelerator.cuda_accelerator:"
            "CUDA_Accelerator.visible_devices_envs"
        ),
        replace=replace_visible_devices_envs,
        version_gates=("deepspeed >=0.19.3,<0.21",),
        rationale=(
            "CUDA_Accelerator.visible_devices_envs reports only "
            "'CUDA_VISIBLE_DEVICES', a name no MUSA consumer reads. "
            "runner.py's single-node detection reads visible_devices_envs()"
            "[0] and deletes that name, and launch.py writes each worker's "
            "local ids to every listed name: with --include/--exclude or a "
            "hostfile, workers get only the dead CUDA spelling while device "
            "pinning follows MUSA_VISIBLE_DEVICES, so local ranks land on "
            "the wrong physical devices."
        ),
        strategy=(
            "Prepend MUSA_VISIBLE_DEVICES ahead of DeepSpeed's own names "
            "and keep every listed name: set_visible_devices_envs and "
            "launch's per-name logging iterate the same patched list, so "
            "each name the accelerator reports is written to the worker "
            "env, and runner's [0] detection now reads the selector the "
            "MUSA runtime consumes. Idempotent when upstream already "
            "declares the MUSA name (verbatim list, no reorder, no "
            "duplicates). The factory gates on the import-stage stack form "
            "only (torch.musa bound, torch._C._has_cuda unset); selector "
            "names are static, so the wrapper deliberately has no "
            "call-time device probe. No rebind_prefixes: both consumers "
            "call through get_accelerator() at run time."
        ),
        upstream=(
            "cuda_accelerator.py visible_devices_envs/"
            "set_visible_devices_envs, launcher/runner.py:449-460 (the [0] "
            "single-node VISIBLE_DEVICES detection and del) and "
            "launcher/launch.py:172-174 (write plus per-name log) are "
            "byte-identical across the 0.19.2-0.19.9 sdists and the "
            "installed editable 0.19.9 tree (fragment-md5 audit 2026-12-07). "
            "Own-name precedent: mlu/npu/sdaa/supa/xpu accelerators return "
            "their vendor's selector (MLU_/ASCEND_RT_/SDAA_/SUPA_VISIBLE_"
            "DEVICES, ZE_AFFINITY_MASK), cpu/mps keep CUDA's. The 0.19.3 "
            "MUSA fork carries the same CUDA accelerator body and no "
            "musa_accelerator.py. Gate floor follows the family-consistent "
            "0.19.3 line (the 0.19.2 fragments match but stay unclaimed); "
            "<0.20 is the documented conservative verification boundary."
            " Upper bound widened to <0.21 on 2026-12-15: "
            "visible_devices_envs is method-hash identical across the five "
            "audited sources and the 0.20.3 launcher call sites keep the "
            "[0] index and dict contract (runner.py:449, launch.py:172-173)."
        ),
        remove_when=(
            "Remove when DeepSpeed grows a MUSA accelerator that returns "
            "MUSA_VISIBLE_DEVICES or the CUDA accelerator recognizes the "
            "MUSA stack's selector; verify --include/--exclude and "
            "hostfile device selection plus the runner [0] detection path "
            "with this patch disabled."
        ),
    ),
    AttrPatch(
        id="deepspeed.accelerator.musa-device-name",
        target=(
            "deepspeed.accelerator.cuda_accelerator:" "CUDA_Accelerator.device_name"
        ),
        replace=replace_device_name,
        version_gates=("deepspeed >=0.19.3,<0.21",),
        rationale=(
            "CUDA_Accelerator.device_name() is DeepSpeed 0.19.x's only "
            "accelerator identity surface (no device_type() exists) and it "
            "always answers 'cuda'/'cuda:N'. Buffers DeepSpeed creates "
            "through the MUSA stack carry device type 'musa', so "
            "test_stage2_flatten_on_gpu.py:433-435 -- which derives the "
            "expected flat-buffer device from device_name() and compares it "
            "to flat.device.type -- fails all six fp32/fp16/bf16 "
            "zero-stage-1/2 flat-buffer cases (the six remaining failures "
            "of the 512-case regression) while the buffers are physically "
            "on the accelerator. The name is also creation-side: through "
            "the translation layer torch.device('cuda:0') resolves to a "
            "musa device, so the 'cuda' spelling misdirects any consumer "
            "that builds a device object from the reported name."
        ),
        strategy=(
            "Wrap CUDA_Accelerator.device_name to answer 'musa' and "
            "'musa:{index}', mirroring upstream's exact two-branch format "
            "(device_index=None returns the bare type, otherwise "
            "'{type}:{index}'). The wrapper never consults the original: "
            "the answer comes from the stack form, and upstream's spelling "
            "is the defect being repaired. Signature stays upstream's "
            "(self, device_index=None) with the same default, so keyword "
            "calls and the TypeError rejection of extra positional "
            "arguments are preserved. The factory gates on the "
            "import-stage stack form only (torch.musa bound, "
            "torch._C._has_cuda unset); identity is static, so the wrapper "
            "deliberately carries no call-time device probe. No "
            "rebind_prefixes: every consumer calls through "
            "get_accelerator() at run time."
        ),
        upstream=(
            "cuda_accelerator.py device_name(self, device_index=None) "
            "returning 'cuda'/'cuda:{}' is byte-identical across the "
            "0.19.2-0.19.9 sdists and the installed editable 0.19.9 tree "
            "(fragment-md5 4d60719e96e7941ac421b507f8cba2bd, 2026-12-07 "
            "audit); none of them ships a device_type(). The separate "
            "current_device_name() (cuda_accelerator.py:81-82) is not "
            "touched, so translation-form device resolution is unchanged. "
            "Callers audited in 0.19.9: env_report.py:138-146 (compares "
            "device_name() against known accelerator names for the report), "
            "module_inject/policy.py:180/183/197 (passes "
            "device_name()/device_name(0) into inference constructors), "
            "workspace.py:63/66 (device_name() into zero.HP parameters), "
            "fast_file_writer.py:228 (device_name() string only); none "
            "flips behavior on the reported identity. The 0.19.3 MUSA fork "
            "carries the same CUDA accelerator body. Gate floor follows the "
            "family-consistent 0.19.3 line (0.19.2 fragments match but stay "
            "unclaimed); <0.20 is the documented conservative verification "
            "boundary."
            " Upper bound widened to <0.21 on 2026-12-15: device_name is "
            "method-hash identical across the five audited sources and "
            "env_report.py still compares the returned name (0.20.3 "
            "lines 139/146)."
        ),
        remove_when=(
            "Remove when DeepSpeed grows a MUSA accelerator whose "
            "device_name reports the bridge's real identity; verify the six "
            "flatten-on-GPU cases and the workspace/env_report/policy "
            "consumers with this patch disabled."
        ),
    ),
)
