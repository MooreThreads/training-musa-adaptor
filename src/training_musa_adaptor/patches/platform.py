"""Device-layer hooks: install the ``torch.cuda`` compat layer per framework.

Each framework installs the same idempotent helper at its own verified import
boundary, and a transformers-only run is a first-class scenario. Every hook
below calls :func:`backends.torch_cuda.ensure_cuda_compat`; whichever hook
fires first owns the undo, later hooks decline (``False`` -> skipped).

Triggers need a real exec body before the behavior the hook prepares;
namespace roots are not hook points. Verified against
megatron-core 0.16.1 and transformers 5.16.1 by tracing ``find_spec`` calls
alongside watcher installation:

- ``megatron`` is a *namespace* package in both the megatron-core wheel and
  the Megatron-LM source checkout (no ``__init__.py``): it cannot be a hook
  boundary; choose a concrete executable submodule.
- Order ``import torch; import megatron.core``: the watcher is installed at
  the end of ``import torch``, so ``megatron.core`` is the earliest legal
  megatron boundary.
- Order ``import megatron.core`` (no prior torch): ``megatron.core``'s own
  boundary is gone before torch finishes importing (torch is first imported
  inside ``megatron/core/tensor_parallel/cross_entropy.py`` line 5). The
  first boundary that still lands in time is ``megatron.core.parallel_state``
  (imported by cross_entropy.py line 7, and unconditionally by
  ``megatron/core/__init__.py``). All torch.cuda uses in the modules that
  execute earlier are runtime calls, not import-time, so the layer is still
  installed before any CUDA API is exercised.
- transformers: the root package is lazy and does not import torch, so the
  universal model boundary is ``transformers.modeling_utils`` (every model
  module imports ``PreTrainedModel`` from it -- verified first-catchable
  boundary even when the modeling module's own import triggered torch).
  The ``transformers`` root hook covers the dominant ``import torch;
  import transformers`` order at the earliest point. Testing-suite flows
  (``import transformers.testing_utils``) never reach a modeling module:
  there the first post-torch transformers boundary is
  ``transformers.configuration_utils`` (verified against the 5.16.1
  import graph with an audit hook).

Known gaps (recorded in docs/PATCH_LEDGER.md, not silently worked
around):

- In the megatron-first order the ``megatron.core`` hook never fires and
  stays reported ``pending``; the parallel_state hook does the work.
- If the very first torch import is triggered by a transformers *modeling*
  module (``import transformers.models....modeling_...`` before any
  ``import torch``/``import transformers``), the modeling module's own
  boundary is missed. The device layer lands via the configuration_utils
  utils-boundary hook (verified to load after torch even in this order);
  AttrPatches targeting that modeling module (e.g. the RMSNorm patch) still
  cannot apply in that order -- pinned by
  ``tests/test_torch_cuda.py::test_transformers_modeling_first_order_uses_
  modeling_utils_boundary``.
- megatron source-checkout entry points that never import ``megatron.core``
  (there are none in 0.16.1 -- ``megatron.training`` imports torch first,
  then core) would need their own audited boundary.

Undo restores this project's overrides only: imported torch_musa/torchada
side effects remain (see backends/torch_cuda.py's mutation boundary).
"""

from __future__ import annotations

from .._engine import HookPatch
from ..backends import torch_cuda

# 2.7.1 and 2.9.0.post1 targets/callers audited; no torch_musa 2.8 line.
# <2.9.1 is an unaudited-release boundary, not a known incompatibility.
# Evidence: docs/PATCH_LEDGER.md, image version-gate audit round.


__all__ = ["PATCHES"]

_STRATEGY = (
    "Always activate torchada's general CUDA-to-MUSA adaptation (activation "
    "verifies the >=0.1.112 floor; a missing or outdated wheel fails loudly "
    "with install/upgrade guidance), then apply identity-tracked tensor "
    "type, the graph class on the routed graphs module, graph-safe RNG "
    "method restoration on the adapter's Generator proxy, the "
    "torch.backends.musa namespace when the torch_musa build lacks it, "
    "torch's standard inductor device-op overrides, subclass transfer and "
    "allocator OOM-observer overrides, and mirror PyTorch's standard "
    "fp32-matmul TF32 switch into torch_musa's own flag; undo only "
    "project-owned bindings, not external adapter side effects or another "
    "caller's active layer. Declines (hook skipped) when the layer is "
    "already active or when no MUSA device is visible, so CPU/CUDA "
    "processes keep their original behavior and never import torchada."
)

_RATIONALE = (
    "Training frameworks require working CUDA APIs on MUSA, a truthful "
    "availability probe, CUDA-spelled Tensor.type() queries, graph classes "
    "and a routed capture context, graph-safe Generator methods their RNG "
    "trackers assert on the class, and device transfers that preserve "
    "TransformerEngine tensor subclasses. Memory-history recording "
    "(Megatron's start_memory_history_recording, Megatron-Bridge's memory "
    "profiling) attaches an OOM snapshot observer through "
    "torch._C._cuda_attach_out_of_memory_observer, which the MUSA build and "
    "torchada do not provide. torch_musa ignores "
    "torch.backends.cuda.matmul.allow_tf32 / set_float32_matmul_precision and "
    "defaults its own TF32 flag on, so fp32 matmuls silently lose precision "
    "(RoPE angles off by 0.35 rad at 1024 positions); CUDA defaults to full "
    "precision."
)

_REMOVE_WHEN = (
    "The supported torchada/torch_musa stack provides the covered CUDA "
    "adaptation plus CUDA tensor type names, the graph class on the "
    "routed graphs module, graph-safe RNG methods visible on "
    "torch.Generator, subclass-safe transfers with transfer options "
    "intact, the torch._C._cuda_attach_out_of_memory_observer binding, "
    "and honours PyTorch's standard TF32 switches with CUDA's default; "
    "verify the contracts in tests/test_torch_cuda.py without these "
    "overrides."
)

PATCHES: tuple[HookPatch, ...] = (
    HookPatch(
        id="torch.cuda.compat-layer",
        trigger="megatron.core",
        run=torch_cuda.ensure_cuda_compat,
        undo=torch_cuda.unapply,
        strategy=_STRATEGY
        + " Boundary: earliest legal megatron boundary in the dominant "
        "'import torch, then megatron' order (megatron itself is a "
        "namespace package, not an executable boundary).",
        rationale=_RATIONALE,
        upstream="torchada; torch_musa/core/tensor_attrs.py; Megatron CUDA consumers",
        remove_when=_REMOVE_WHEN,
    ),
    HookPatch(
        id="torch.cuda.compat-layer.megatron-late-boundary",
        trigger="megatron.core.parallel_state",
        run=torch_cuda.ensure_cuda_compat,
        undo=torch_cuda.unapply,
        strategy=_STRATEGY + " Boundary: first megatron boundary still reachable when "
        "'import megatron.core' itself triggers the first torch import "
        "(megatron.core and megatron.core.tensor_parallel boundaries are "
        "already gone); earlier modules make no import-time CUDA calls.",
        rationale=_RATIONALE,
        upstream="torchada; megatron/core/tensor_parallel/cross_entropy.py import chain",
        remove_when=_REMOVE_WHEN,
    ),
    HookPatch(
        id="torch.cuda.compat-layer.transformers",
        trigger="transformers",
        run=torch_cuda.ensure_cuda_compat,
        undo=torch_cuda.unapply,
        strategy=_STRATEGY
        + " Boundary: earliest legal transformers boundary in the dominant "
        "'import torch, then transformers' order; transformers-only runs "
        "install the device layer independently of megatron.",
        rationale=_RATIONALE,
        upstream="torchada; transformers 5.x lazy root package",
        remove_when=_REMOVE_WHEN,
    ),
    HookPatch(
        id="torch.cuda.compat-layer.transformers-late-boundary",
        trigger="transformers.modeling_utils",
        run=torch_cuda.ensure_cuda_compat,
        undo=torch_cuda.unapply,
        strategy=_STRATEGY
        + " Boundary: universal model boundary (every model module imports "
        "PreTrainedModel from transformers.modeling_utils); still reachable "
        "when 'import transformers' ran before torch, and even when the "
        "modeling module's own import triggered the first torch import.",
        rationale=_RATIONALE,
        upstream="torchada; transformers/models/* import chain",
        remove_when=_REMOVE_WHEN,
    ),
    HookPatch(
        id="torch.cuda.compat-layer.transformers-utils-boundary",
        trigger="transformers.configuration_utils",
        run=torch_cuda.ensure_cuda_compat,
        undo=torch_cuda.unapply,
        version_gates=("transformers >=5.16,<5.20",),
        strategy=_STRATEGY
        + " Boundary: first universally-loaded transformers module still "
        "reachable in torch-late flows -- 'import transformers.testing_utils' "
        "(the test suites) imports the lazy transformers root without any "
        "modeling module, so neither the root boundary nor modeling_utils "
        "ever fires there; the first post-torch transformers module in that "
        "flow is transformers.configuration_utils (verified against the "
        "5.16.1 and 5.19.0 import graphs). In torch-first orders this hook fires after "
        "the root hook and declines.",
        rationale=_RATIONALE
        + " Without this boundary, torch-late transformers processes keep "
        "the unadapted torch.cuda namespace: torch.Generator(device='cuda') "
        "raises 'Cannot get CUDA generator without ATen_cuda library' and "
        "every CUDA-spelled probe reports unavailable.",
        upstream="torchada; transformers/configuration_utils.py import chain; boundary audited on the 5.16.1 and 5.19.0 lazy roots",
        remove_when=_REMOVE_WHEN,
    ),
)


# DeepSpeed snapshots torch tensor factories while importing its partitioner.
# Prepare the existing device layer before those snapshots, including when
# the root module itself triggered the first torch import.
PATCHES += tuple(
    HookPatch(
        id=patch_id,
        trigger=trigger,
        run=torch_cuda.ensure_cuda_compat,
        undo=torch_cuda.unapply,
        version_gates=("deepspeed >=0.19.3,<0.21",),
        rationale="DeepSpeed-first imports otherwise capture CPU tensor constructors before the MUSA device layer is installed, so later ZeRO broadcasts receive CPU tensors on an MCCL-only group.",
        strategy=_STRATEGY
        + " Boundary: before the DeepSpeed root or its real_accelerator module snapshots device and tensor-factory behavior.",
        upstream="Through v0.20.3 the root imports torch before ops, and op_builder selects the accelerator via real_accelerator before ZeRO captures tensor factories. The upper bound is the next unaudited minor release.",
        remove_when="Remove when DeepSpeed-first and torch-first initialization and checkpoint restoration use the correct device without these import boundaries.",
    )
    for patch_id, trigger in (
        ("torch.cuda.compat-layer.deepspeed", "deepspeed"),
        (
            "torch.cuda.compat-layer.deepspeed-late-boundary",
            "deepspeed.accelerator.real_accelerator",
        ),
    )
)
