"""Version-gate declaration pins, Engine lifecycle and boundary tests for Core 0.20 / Bridge 0.7 patches.

Follows the three-part non-Cartesian layout:
1. Per-ID exact ``version_gates`` declaration pin.
2. Per-ID real ``Engine`` install/apply/uninstall verification on synthetic targets.
3. Per-family version boundary matrix (below lower, lower rc, exact lower, vendor/post,
   upper bound) verifying rejection detail, no factory/hook execution and target intact.
"""

from __future__ import annotations

import importlib
from dataclasses import replace
from unittest.mock import Mock

import pytest

from training_musa_adaptor._engine import AttrPatch, HookPatch
from training_musa_adaptor._engine import compat as _compat
from training_musa_adaptor.patches import PATCHES

_BY_ID = {patch.id: patch for patch in PATCHES}

_EXPECTED_GATES: dict[str, tuple[str, ...]] = {
    "megatron.attention.cp-padded-selector.te220": (
        "transformer_engine >=2.20,<2.21",
        "flash-attn >=2.8,<2.9",
        "torch_musa >=2.13,<2.14",
    ),
    "megatron.attention.cp-ring-dropout.backward": (
        "transformer_engine >=2.13,<2.14",
        "flash-attn >=2.8,<2.9",
    ),
    "megatron.attention.cp-ring-dropout.backward.te220": (
        "transformer_engine >=2.20,<2.21",
        "flash-attn >=2.8,<2.9",
    ),
    "megatron.attention.cp-ring-dropout.forward": (
        "transformer_engine >=2.13,<2.14",
        "flash-attn >=2.8,<2.9",
    ),
    "megatron.attention.cp-ring-dropout.forward.te220": (
        "transformer_engine >=2.20,<2.21",
        "flash-attn >=2.8,<2.9",
    ),
    "megatron.attention.cp-ring-padded-offsets": (
        "transformer_engine >=2.13,<2.14",
        "flash-attn >=2.8,<2.9",
        "torch_musa >=2.9,<2.10",
    ),
    "megatron.attention.cp-ring-padded-offsets.te220": (
        "transformer_engine >=2.20,<2.21",
        "flash-attn >=2.8,<2.9",
        "torch_musa >=2.13,<2.14",
    ),
    "megatron.audio.rope-packed-policies": (
        "megatron-core >=0.20,<0.21",
        "transformer_engine >=2.13,<2.14",
    ),
    "megatron.batch-invariant.persistent-matmul": (
        "megatron-core >=0.20,<0.21",
        "triton_musa >=3.2,<3.3",
    ),
    "megatron.bridge.mapping.mxfp8-qkv-bytes": (
        "megatron-bridge >=0.7,<0.8",
        "torch_musa >=2.9,<2.10",
    ),
    "megatron.bridge.modelopt-optional.models.qwen_vl.qwen3_vl_step": (
        "megatron-bridge >=0.7,<0.8",
    ),
    "megatron.bridge.modelopt-optional.training.checkpointing": (
        "megatron-bridge >=0.4.2,<0.8",
    ),
    "megatron.bridge.peft.grouped-mm-eligibility": (
        "megatron-bridge >=0.7,<0.8",
        "torch_musa >=2.9,<2.14",
    ),
    "megatron.bridge.peft.grouped-mm-namespace": (
        "megatron-bridge >=0.7,<0.8",
        "torch_musa >=2.9,<2.10",
    ),
    "megatron.bridge.peft.mccl-cpu-broadcast": (
        "megatron-bridge >=0.7,<0.8",
        "torch_musa >=2.9,<2.14",
    ),
    "megatron.bridge.qwen3-vl.rope.inv-freq": (
        "megatron-bridge >=0.7,<0.8",
        "torch_musa >=2.9,<2.14",
    ),
    "megatron.bridge.qwen3-vl.rope.musa-fused": ("megatron-bridge >=0.4.2,<0.8",),
    "megatron.bridge.qwen3-vl.vision.attention-backend": (
        "megatron-bridge >=0.7,<0.8",
        "megatron-core >=0.20,<0.21",
    ),
    "megatron.bridge.qwen3-vl.vision.forward.shape-cache.bridge062": (
        "megatron-bridge >=0.6.2,<0.8",
    ),
    "megatron.bridge.training.flex-dispatcher.musa-deepep": (
        "megatron-bridge >=0.7,<0.8",
        "deep-ep >=1.1,<2.0",
    ),
    "megatron.csa.repeated-kv-gradient": (
        "megatron-core >=0.20,<0.21",
        "torch_musa >=2.9,<2.14",
    ),
    "megatron.ddp.multiple-optimizer-reduction-wait": ("megatron-core >=0.20,<0.21",),
    "megatron.dist-ckpt.local-async-pageable": (
        "megatron-core >=0.20,<0.21",
        "nvidia-resiliency-ext >=0.4,<0.8",
        "torch_musa >=2.9,<2.14",
    ),
    "megatron.dist-ckpt.local-async-scope": (
        "megatron-core >=0.20,<0.21",
        "nvidia-resiliency-ext >=0.4,<0.8",
        "torch_musa >=2.9,<2.14",
    ),
    "megatron.dist-ckpt.nvrx-spawn-device": (
        "megatron-core >=0.20,<0.21",
        "nvidia-resiliency-ext >=0.7,<0.8",
    ),
    "megatron.dist-ckpt.replica-device": (
        "megatron-core >=0.20,<0.21",
        "nvidia-resiliency-ext >=0.4,<0.8",
        "torch_musa >=2.9,<2.14",
    ),
    "megatron.distributed.initialize-reduce-scatter-sum": (
        "megatron-core >=0.20,<0.21",
        "torch_musa >=2.9,<2.14",
    ),
    "megatron.dsa.hadamard-rotation": (
        "megatron-core >=0.20,<0.21",
        "torch_musa >=2.9,<2.14",
    ),
    "megatron.dsa.tilelang-indexer-backward": (
        "megatron-core >=0.20,<0.21",
        "tilelang-musa >=0.1.12,<0.2",
    ),
    "megatron.dsa.tilelang-sparse-mla-backward": (
        "megatron-core >=0.20,<0.21",
        "tilelang-musa >=0.1.12,<0.2",
    ),
    "megatron.dsa.tilelang-sparse-mla-forward": (
        "megatron-core >=0.20,<0.21",
        "tilelang-musa >=0.1.12,<0.2",
    ),
    "megatron.dsa.tilelang-sparse-target": (
        "megatron-core >=0.20,<0.21",
        "tilelang-musa >=0.1.12,<0.2",
    ),
    "megatron.dsv4.native-backend-default": ("megatron-core >=0.20,<0.21",),
    "megatron.embeddings.rope-fusion.unfused-fallback.core20": (
        "megatron-core >=0.20,<0.21",
    ),
    "megatron.fsdp.premul-sum.device-prescale.core20": ("megatron-core >=0.20,<0.21",),
    "megatron.fsdp.v2-context.musa": ("megatron-core >=0.20,<0.21",),
    "megatron.fsdp.v2-sharded-grad-dtype": (
        "megatron-core >=0.20,<0.21",
        "torch_musa >=2.9,<2.10",
    ),
    "megatron.fusions.gated-norm-bwd.triton32": (
        "megatron-core >=0.20,<0.21",
        "triton_musa >=3.2,<3.3",
    ),
    "megatron.fusions.gated-norm-fwd.triton32": (
        "megatron-core >=0.20,<0.21",
        "triton_musa >=3.2,<3.3",
    ),
    "megatron.inference.paged-decode.mate": (
        "megatron-core >=0.20,<0.21",
        "flash-attn >=2.8,<2.9",
        "mate >=0.2.8,<0.3",
    ),
    "megatron.inference.paged-kv-append.musa": ("megatron-core >=0.20,<0.21",),
    "megatron.inference.paged-prefill.mate": (
        "megatron-core >=0.20,<0.21",
        "flash-attn >=2.8,<2.9",
        "mate >=0.2.8,<0.3",
    ),
    "megatron.inference.swiglu.batch-invariant": (
        "megatron-core >=0.20,<0.21",
        "triton_musa >=3.2,<3.3",
    ),
    "megatron.inference.swiglu.bounded": (
        "megatron-core >=0.20,<0.21",
        "triton_musa >=3.2,<3.3",
    ),
    "megatron.local-graph.current-thread-pool": (
        "megatron-core >=0.20,<0.21",
        "torch_musa >=2.9,<2.14",
    ),
    "megatron.local-graph.default-generator": (
        "megatron-core >=0.20,<0.21",
        "torch_musa >=2.9,<2.10",
    ),
    "megatron.moe.grouped-precision-override": (
        "megatron-core >=0.20,<0.21",
        "transformer_engine >=2.13,<2.14",
    ),
    "megatron.moe.permutation.unfused-musa.core20": ("megatron-core >=0.20,<0.21",),
    "megatron.moe.unpermutation.unfused-musa.core20": ("megatron-core >=0.20,<0.21",),
    "megatron.multimodal.cp-gather-gradient": (
        "megatron-core >=0.20,<0.21",
        "torch_musa >=2.9,<2.14",
    ),
    "megatron.offloading.external-musa-event": (
        "megatron-core >=0.20,<0.21",
        "torch_musa >=2.9,<2.10",
    ),
    "megatron.offloading.musa-activation-device": ("megatron-core >=0.20,<0.21",),
    "megatron.optimizer.tensor-clip-coefficient": ("megatron-core >=0.20,<0.21",),
    "megatron.resharding.mccl-group-connect": (
        "megatron-core >=0.20,<0.21",
        "torch_musa >=2.9,<2.14",
    ),
    "megatron.ssm.causal-conv1d-availability": ("megatron-core >=0.20,<0.21",),
    "megatron.ssm.fla-dense-dqkwg-tile": (
        "fla-core >=0.5,<0.6",
        "triton_musa >=3.2,<3.3",
    ),
    "megatron.ssm.fla-gdn-wide-state-backward": (
        "fla-core >=0.5,<0.6",
        "triton_musa >=3.2,<3.3",
    ),
    "megatron.ssm.fla-gdn-wide-state-forward": (
        "fla-core >=0.5,<0.6",
        "triton_musa >=3.2,<3.3",
    ),
    "megatron.ssm.fla-gdp-prefill-tile": (
        "fla-core >=0.5,<0.6",
        "triton_musa >=3.2,<3.3",
    ),
    "megatron.ssm.gdp-decode.eager-gates": (
        "megatron-core >=0.20,<0.21",
        "triton_musa >=3.2,<3.3",
    ),
    "megatron.ssm.gdp-recurrent.optional-state-pointers": (
        "megatron-core >=0.20,<0.21",
        "triton_musa >=3.2,<3.3",
    ),
    "megatron.ssm.mamba-chunk-scan.optional-state": (
        "megatron-core >=0.20,<0.21",
        "triton_musa >=3.2,<3.3",
    ),
    "megatron.ssm.mamba-training.causal-convolution": (
        "mamba-ssm >=2.3,<2.4",
        "triton_musa >=3.2,<3.3",
    ),
    "megatron.ssm.mamba-training.chunk-decay-backward": (
        "mamba-ssm >=2.3,<2.4",
        "triton_musa >=3.2,<3.3",
    ),
    "megatron.ssm.mamba-training.packed-sequences": (
        "megatron-core >=0.20,<0.21",
        "mamba-ssm >=2.3,<2.4",
        "triton_musa >=3.2,<3.3",
    ),
    "megatron.straggler.mccl-control-device": ("megatron-core >=0.20,<0.21",),
    "megatron.straggler.mtml-telemetry": (
        "megatron-core >=0.20,<0.21",
        "mthreads-ml-py >=2.4,<2.5",
    ),
    "megatron.te.attention.capability-dispatch.core20": ("megatron-core >=0.20,<0.21",),
    "megatron.tensor-parallel.embedding.deterministic-weight-gradient": (
        "megatron-core >=0.20,<0.21",
        "torch_musa >=2.9,<2.14",
    ),
    "megatron.tensor-parallel.graph-rng.native-registration": (
        "megatron-core >=0.20,<0.21",
        "torch_musa >=2.9,<2.10",
    ),
    "megatron.training.packed-stats.fp64-median": (
        "megatron-core >=0.20,<0.21",
        "torch_musa >=2.9,<2.14",
    ),
    "megatron.training.tensor-metric.fused-l2": (
        "megatron-core >=0.20,<0.21",
        "transformer_engine >=2.13,<2.21",
    ),
    "te.flash-attention.sbh3d-prepare": ("transformer_engine >=2.13,<2.21",),
    "torch.distributed.all_gather.mccl-single-stream": ("torch_musa >=2.13,<2.14",),
    "torch.distributed.all_gather_coalesced.mccl-single-stream": (
        "torch_musa >=2.13,<2.14",
    ),
    "torch.distributed.all_gather_single.mccl-single-stream": (
        "torch_musa >=2.13,<2.14",
    ),
    "torch.distributed.all_reduce.mccl-onerank-avg": ("torch_musa >=2.13,<2.14",),
    "torch.distributed.all_reduce.mccl-single-stream": ("torch_musa >=2.13,<2.14",),
    "torch.distributed.all_reduce_coalesced.mccl-onerank-avg": (
        "torch_musa >=2.13,<2.14",
    ),
    "torch.distributed.all_reduce_coalesced.mccl-single-stream": (
        "torch_musa >=2.13,<2.14",
    ),
    "torch.distributed.all_to_all.mccl-single-stream": ("torch_musa >=2.13,<2.14",),
    "torch.distributed.all_to_all_single.mccl-single-stream": (
        "torch_musa >=2.13,<2.14",
    ),
    "torch.distributed.barrier.mccl-single-stream": ("torch_musa >=2.13,<2.14",),
    "torch.distributed.broadcast.mccl-single-stream": ("torch_musa >=2.13,<2.14",),
    "torch.distributed.coalescing-manager.mccl-single-stream": (
        "torch_musa >=2.13,<2.14",
    ),
    "torch.distributed.gather.mccl-single-stream": ("torch_musa >=2.13,<2.14",),
    "torch.distributed.mccl.process-group-options": ("torch_musa >=2.9,<2.14",),
    "torch.distributed.reduce.mccl-onerank-avg": ("torch_musa >=2.13,<2.14",),
    "torch.distributed.reduce.mccl-single-stream": ("torch_musa >=2.13,<2.14",),
    "torch.distributed.reduce_scatter.mccl-single-stream": ("torch_musa >=2.13,<2.14",),
    "torch.distributed.reduce_scatter_single.mccl-single-stream": (
        "torch_musa >=2.13,<2.14",
    ),
    "torch.distributed.scatter.mccl-single-stream": ("torch_musa >=2.13,<2.14",),
    "torch.musa-graph.backward-capture-thread": ("torch_musa >=2.9,<2.14",),
    "torch.musa-graph.device-capture-stream": ("torch_musa >=2.9,<2.14",),
    "torch.ops.bucketize.mixed-int-musa": ("torch_musa >=2.13,<2.14",),
    "torch.ops.equal.fp8-musa": ("torch_musa >=2.9,<2.14",),
    "torch.ops.equal.fp8-tensor-musa": ("torch_musa >=2.9,<2.14",),
    "torch.ops.mean.empty-musa": ("torch_musa >=2.9,<2.14",),
    "torch.ops.mean.empty-tensor-musa": ("torch_musa >=2.9,<2.14",),
    "torch.ops.norm.empty-musa": ("torch_musa >=2.9,<2.14",),
    "torch.ops.ue8m0.zero_-bytes": ("torch_musa >=2.9,<2.14",),
    "torch.ops.ue8m0.zeros-bytes": ("torch_musa >=2.9,<2.14",),
    "torch.ops.ue8m0.zeros-bytes.megatron-late-boundary": ("torch_musa >=2.9,<2.14",),
    "transformer_engine.attention.fa2-capability.s5000": (
        "transformer_engine >=2.20,<2.21",
    ),
    "transformer_engine.fp8.delayed-bgrad-quantize": (
        "transformer_engine >=2.13,<2.14",
        "torch_musa >=2.9,<2.10",
    ),
    "transformer_engine.fp8.dequantize-row": (
        "transformer_engine >=2.13,<2.14",
        "torch_musa >=2.9,<2.10",
    ),
    "transformer_engine.fp8.grouped-split-quantize": (
        "transformer_engine >=2.13,<2.14",
        "torch_musa >=2.9,<2.10",
    ),
    "transformer_engine.fp8.grouped-wgrad": (
        "transformer_engine >=2.13,<2.14",
        "torch_musa >=2.9,<2.10",
    ),
    "transformer_engine.fp8.normalized-row": (
        "transformer_engine >=2.13,<2.14",
        "torch_musa >=2.9,<2.10",
    ),
    "transformer_engine.fp8.quantize-row.current": (
        "transformer_engine >=2.13,<2.14",
        "torch_musa >=2.9,<2.10",
    ),
    "transformer_engine.fp8.quantize-row.delayed": (
        "transformer_engine >=2.13,<2.14",
        "torch_musa >=2.9,<2.10",
    ),
    "transformer_engine.fp8.wgrad-tn": (
        "transformer_engine >=2.13,<2.14",
        "torch_musa >=2.9,<2.10",
    ),
    "transformer_engine.graph.musa-pool-handle": (
        "transformer_engine >=2.13,<2.21",
        "torch_musa >=2.9,<2.14",
    ),
    "transformer_engine.graph.musa-weak-storage": (
        "transformer_engine >=2.13,<2.21",
        "torch_musa >=2.9,<2.14",
    ),
    "transformer_engine.grouped-gemm.deterministic-bf16": (
        "transformer_engine >=2.13,<2.14",
        "torch_musa >=2.9,<2.10",
    ),
    "transformer_engine.layernorm.functional.musa": (
        "transformer_engine >=2.20,<2.21",
    ),
    "transformer_engine.moe.mask-permutation.probability-gradient": (
        "transformer_engine >=2.13,<2.14",
        "torch_musa >=2.9,<2.10",
    ),
    "transformer_engine.moe.mask-permutation.s5000": (
        "transformer_engine >=2.13,<2.14",
        "torch_musa >=2.9,<2.10",
    ),
    "transformer_engine.moe.mask-permute.buffer-argument": (
        "transformer_engine >=2.13,<2.14",
        "torch_musa >=2.9,<2.10",
    ),
    "transformer_engine.moe.padded-permute.buffer-argument": (
        "transformer_engine >=2.13,<2.14",
        "torch_musa >=2.9,<2.10",
    ),
    "transformer_engine.ops.gelu.bf16": (
        "transformer_engine >=2.13,<2.21",
        "torch_musa >=2.9,<2.14",
    ),
    "transformer_engine.softmax.kernel-availability.musa": (
        "transformer_engine >=2.20,<2.21",
    ),
}

_CLAUSE_SAMPLES: dict[str, tuple[str, str, tuple[str, ...], tuple[str, ...]]] = {
    "deep-ep >=1.1,<2.0": (
        "deep-ep",
        "1.2.1",
        ("1.0.9", "1.1.0rc1", "2.0.0"),
        ("1.1.0", "1.2.1+musa"),
    ),
    "fla-core >=0.5,<0.6": (
        "fla-core",
        "0.5.0",
        ("0.4.9", "0.5.0rc1", "0.6.0"),
        ("0.5.0", "0.5.1+vendor"),
    ),
    "flash-attn >=2.8,<2.9": (
        "flash-attn",
        "2.8.3",
        ("2.7.9", "2.8.0rc1", "2.9.0"),
        ("2.8.0", "2.8.3+musa"),
    ),
    "mamba-ssm >=2.3,<2.4": (
        "mamba-ssm",
        "2.3.2",
        ("2.2.9", "2.3.0rc1", "2.4.0"),
        ("2.3.0", "2.3.2.post1"),
    ),
    "mate >=0.2.8,<0.3": (
        "mate",
        "0.2.8",
        ("0.2.7", "0.2.8rc1", "0.3.0"),
        ("0.2.8", "0.2.9+musa"),
    ),
    "megatron-bridge >=0.4.2,<0.8": (
        "megatron-bridge",
        "0.7.1",
        ("0.4.1", "0.4.2rc1", "0.8.0"),
        ("0.4.2", "0.6.2", "0.7.1+vendor"),
    ),
    "megatron-bridge >=0.6.2,<0.8": (
        "megatron-bridge",
        "0.7.1",
        ("0.6.1", "0.6.2rc1", "0.8.0"),
        ("0.6.2", "0.7.1+vendor"),
    ),
    "megatron-bridge >=0.7,<0.8": (
        "megatron-bridge",
        "0.7.1",
        ("0.6.2", "0.7.0rc1", "0.8.0"),
        ("0.7.0", "0.7.1+vendor"),
    ),
    "megatron-core >=0.20,<0.21": (
        "megatron-core",
        "0.20.1",
        ("0.19.2", "0.20.0rc1", "0.21.0"),
        ("0.20.0", "0.20.1+vendor"),
    ),
    "mthreads-ml-py >=2.4,<2.5": (
        "mthreads-ml-py",
        "2.4.0",
        ("2.3.9", "2.4.0rc1", "2.5.0"),
        ("2.4.0", "2.4.1.post1"),
    ),
    "nvidia-resiliency-ext >=0.4,<0.8": (
        "nvidia-resiliency-ext",
        "0.7.0",
        ("0.3.9", "0.4.0rc1", "0.8.0"),
        ("0.4.0", "0.7.0+vendor"),
    ),
    "nvidia-resiliency-ext >=0.7,<0.8": (
        "nvidia-resiliency-ext",
        "0.7.0",
        ("0.6.9", "0.7.0rc1", "0.8.0"),
        ("0.7.0", "0.7.1+vendor"),
    ),
    "tilelang-musa >=0.1.12,<0.2": (
        "tilelang-musa",
        "0.1.12",
        ("0.1.11", "0.1.12rc1", "0.2.0"),
        ("0.1.12", "0.1.13+s5000"),
    ),
    "torch_musa >=2.13,<2.14": (
        "torch-musa",
        "2.13.0",
        ("2.12.9", "2.13.0rc1", "2.14.0"),
        ("2.13.0", "2.13.0.post1"),
    ),
    "torch_musa >=2.9,<2.10": (
        "torch-musa",
        "2.9.0",
        ("2.8.9", "2.9.0rc1", "2.10.0"),
        ("2.9.0", "2.9.0.post1"),
    ),
    "torch_musa >=2.9,<2.14": (
        "torch-musa",
        "2.13.0",
        ("2.8.9", "2.9.0rc1", "2.14.0"),
        ("2.9.0.post1", "2.13.0.post1"),
    ),
    "transformer_engine >=2.13,<2.14": (
        "transformer-engine",
        "2.13.0",
        ("2.12.9", "2.13.0rc1", "2.14.0"),
        ("2.13.0", "2.13.0+496599c8"),
    ),
    "transformer_engine >=2.13,<2.21": (
        "transformer-engine",
        "2.20.2",
        ("2.12.9", "2.13.0rc1", "2.21.0"),
        ("2.13.0", "2.20.2+14b44a12"),
    ),
    "transformer_engine >=2.20,<2.21": (
        "transformer-engine",
        "2.20.2",
        ("2.19.9", "2.20.0rc1", "2.21.0"),
        ("2.20.0", "2.20.2+14b44a12"),
    ),
    "triton_musa >=3.2,<3.3": (
        "triton-musa",
        "3.2.0",
        ("3.1.9", "3.2.0rc1", "3.3.0"),
        ("3.2.0", "3.2.1+musa"),
    ),
}

_FAMILY_REPRESENTATIVES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "megatron.ssm.fla-dense-dqkwg-tile",
        ("fla-core >=0.5,<0.6", "triton_musa >=3.2,<3.3"),
    ),
    (
        "megatron.ssm.mamba-training.causal-convolution",
        ("mamba-ssm >=2.3,<2.4", "triton_musa >=3.2,<3.3"),
    ),
    (
        "megatron.bridge.modelopt-optional.training.checkpointing",
        ("megatron-bridge >=0.4.2,<0.8",),
    ),
    (
        "megatron.bridge.qwen3-vl.vision.forward.shape-cache.bridge062",
        ("megatron-bridge >=0.6.2,<0.8",),
    ),
    (
        "megatron.bridge.modelopt-optional.models.qwen_vl.qwen3_vl_step",
        ("megatron-bridge >=0.7,<0.8",),
    ),
    (
        "megatron.bridge.training.flex-dispatcher.musa-deepep",
        ("megatron-bridge >=0.7,<0.8", "deep-ep >=1.1,<2.0"),
    ),
    (
        "megatron.bridge.qwen3-vl.vision.attention-backend",
        ("megatron-bridge >=0.7,<0.8", "megatron-core >=0.20,<0.21"),
    ),
    (
        "megatron.bridge.mapping.mxfp8-qkv-bytes",
        ("megatron-bridge >=0.7,<0.8", "torch_musa >=2.9,<2.10"),
    ),
    (
        "megatron.bridge.peft.grouped-mm-eligibility",
        ("megatron-bridge >=0.7,<0.8", "torch_musa >=2.9,<2.14"),
    ),
    ("megatron.ddp.multiple-optimizer-reduction-wait", ("megatron-core >=0.20,<0.21",)),
    (
        "megatron.inference.paged-decode.mate",
        ("megatron-core >=0.20,<0.21", "flash-attn >=2.8,<2.9", "mate >=0.2.8,<0.3"),
    ),
    (
        "megatron.ssm.mamba-training.packed-sequences",
        (
            "megatron-core >=0.20,<0.21",
            "mamba-ssm >=2.3,<2.4",
            "triton_musa >=3.2,<3.3",
        ),
    ),
    (
        "megatron.straggler.mtml-telemetry",
        ("megatron-core >=0.20,<0.21", "mthreads-ml-py >=2.4,<2.5"),
    ),
    (
        "megatron.dist-ckpt.local-async-pageable",
        (
            "megatron-core >=0.20,<0.21",
            "nvidia-resiliency-ext >=0.4,<0.8",
            "torch_musa >=2.9,<2.14",
        ),
    ),
    (
        "megatron.dist-ckpt.nvrx-spawn-device",
        ("megatron-core >=0.20,<0.21", "nvidia-resiliency-ext >=0.7,<0.8"),
    ),
    (
        "megatron.dsa.tilelang-indexer-backward",
        ("megatron-core >=0.20,<0.21", "tilelang-musa >=0.1.12,<0.2"),
    ),
    (
        "megatron.fsdp.v2-sharded-grad-dtype",
        ("megatron-core >=0.20,<0.21", "torch_musa >=2.9,<2.10"),
    ),
    (
        "megatron.csa.repeated-kv-gradient",
        ("megatron-core >=0.20,<0.21", "torch_musa >=2.9,<2.14"),
    ),
    (
        "megatron.audio.rope-packed-policies",
        ("megatron-core >=0.20,<0.21", "transformer_engine >=2.13,<2.14"),
    ),
    (
        "megatron.training.tensor-metric.fused-l2",
        ("megatron-core >=0.20,<0.21", "transformer_engine >=2.13,<2.21"),
    ),
    (
        "megatron.batch-invariant.persistent-matmul",
        ("megatron-core >=0.20,<0.21", "triton_musa >=3.2,<3.3"),
    ),
    ("torch.distributed.all_gather.mccl-single-stream", ("torch_musa >=2.13,<2.14",)),
    ("torch.distributed.mccl.process-group-options", ("torch_musa >=2.9,<2.14",)),
    (
        "megatron.attention.cp-ring-dropout.backward",
        ("transformer_engine >=2.13,<2.14", "flash-attn >=2.8,<2.9"),
    ),
    (
        "megatron.attention.cp-ring-padded-offsets",
        (
            "transformer_engine >=2.13,<2.14",
            "flash-attn >=2.8,<2.9",
            "torch_musa >=2.9,<2.10",
        ),
    ),
    (
        "transformer_engine.fp8.delayed-bgrad-quantize",
        ("transformer_engine >=2.13,<2.14", "torch_musa >=2.9,<2.10"),
    ),
    ("te.flash-attention.sbh3d-prepare", ("transformer_engine >=2.13,<2.21",)),
    (
        "transformer_engine.graph.musa-pool-handle",
        ("transformer_engine >=2.13,<2.21", "torch_musa >=2.9,<2.14"),
    ),
    (
        "transformer_engine.attention.fa2-capability.s5000",
        ("transformer_engine >=2.20,<2.21",),
    ),
    (
        "megatron.attention.cp-ring-dropout.backward.te220",
        ("transformer_engine >=2.20,<2.21", "flash-attn >=2.8,<2.9"),
    ),
    (
        "megatron.attention.cp-padded-selector.te220",
        (
            "transformer_engine >=2.20,<2.21",
            "flash-attn >=2.8,<2.9",
            "torch_musa >=2.13,<2.14",
        ),
    ),
)


def _norm(name: str) -> str:
    return name.replace("_", "-").lower()


def _in_range_versions(gates: tuple[str, ...]) -> dict[str, str]:
    versions: dict[str, str] = {}
    for clause in gates:
        pkg, ok_ver, _, _ = _CLAUSE_SAMPLES[clause]
        versions[_norm(pkg)] = ok_ver
    return versions


def _register_with_stub(engine, stub_module, fake_package, spec, *, mod_name: str):
    """Register ``spec`` (plus dummy prerequisites if needed) on synthetic targets."""
    if isinstance(spec, AttrPatch):
        target_mod = stub_module(mod_name, value=object())
        old = target_mod.value
        new = object()
        factory = Mock(return_value=new)
        patches = []
        for idx, req_id in enumerate(spec.requires):
            req_attr = f"req_{idx}"
            setattr(target_mod, req_attr, object())
            patches.append(
                AttrPatch(
                    id=req_id,
                    target=f"{mod_name}:{req_attr}",
                    replace=Mock(return_value=object()),
                )
            )
        patches.append(
            replace(
                spec,
                target=f"{mod_name}:value",
                replace=factory,
                rebind_prefixes=(),
            )
        )
        engine.register(patches)
        return ("attr", mod_name, target_mod, old, new, factory, None)
    assert isinstance(spec, HookPatch)
    pkg_name = fake_package(mod_name, "value = 1\n")
    run = Mock(return_value=True)
    undo = Mock()
    engine.register([replace(spec, trigger=pkg_name, run=run, undo=undo)])
    return ("hook", pkg_name, None, None, None, run, undo)


@pytest.mark.parametrize("patch_id", sorted(_EXPECTED_GATES))
def test_new_and_merged_patch_version_gate_declarations(patch_id: str):
    assert patch_id in _BY_ID, f"{patch_id} missing from PATCHES registry"
    assert _BY_ID[patch_id].version_gates == _EXPECTED_GATES[patch_id]


@pytest.mark.parametrize("patch_id", sorted(_EXPECTED_GATES))
def test_new_and_merged_patch_engine_apply_and_uninstall(
    engine, stub_module, fake_package, monkeypatch, patch_id: str
):
    spec = _BY_ID[patch_id]
    versions = _in_range_versions(spec.version_gates)
    monkeypatch.setattr(
        _compat,
        "distribution_version",
        lambda name: versions.get(_norm(name)),
    )
    mod_name = f"_gate_apply_{patch_id.replace('.', '_').replace('-', '_')}"
    kind, target_name, target_mod, old, new, callback, undo = _register_with_stub(
        engine, stub_module, fake_package, spec, mod_name=mod_name
    )
    engine.install()
    if kind == "hook":
        importlib.import_module(target_name)
    record = next(p for p in engine.report()["patches"] if p["id"] == patch_id)
    assert record["status"] == "applied", (patch_id, record)
    if kind == "attr":
        assert target_mod.value is new
        callback.assert_called_once_with(old)
    else:
        callback.assert_called_once_with()

    engine.uninstall()
    if kind == "attr":
        assert target_mod.value is old
    else:
        undo.assert_called_once_with()


def _build_boundary_cases() -> list[tuple[str, tuple[str, ...], str, str, bool]]:
    cases = []
    for rep_id, gates in _FAMILY_REPRESENTATIVES:
        for clause in gates:
            pkg, _, bad_vers, good_vers = _CLAUSE_SAMPLES[clause]
            for v in bad_vers:
                cases.append((rep_id, gates, _norm(pkg), v, False))
            for v in good_vers:
                cases.append((rep_id, gates, _norm(pkg), v, True))
    return cases


_BOUNDARY_CASES = _build_boundary_cases()


@pytest.mark.parametrize(
    "rep_id,gates,pkg,version,allowed",
    _BOUNDARY_CASES,
    ids=[
        f"{rep_id}[{pkg}={version}:{'allow' if allowed else 'deny'}]"
        for rep_id, _, pkg, version, allowed in _BOUNDARY_CASES
    ],
)
def test_gate_family_boundaries_via_engine(
    engine, stub_module, fake_package, monkeypatch, rep_id, gates, pkg, version, allowed
):
    spec = _BY_ID[rep_id]
    assert spec.version_gates == gates
    versions = _in_range_versions(gates)
    versions[pkg] = version
    monkeypatch.setattr(
        _compat,
        "distribution_version",
        lambda name: versions.get(_norm(name)),
    )
    mod_name = f"_gate_bound_{rep_id.replace('.', '_').replace('-', '_')}"
    kind, target_name, target_mod, old, new, callback, _ = _register_with_stub(
        engine, stub_module, fake_package, spec, mod_name=mod_name
    )
    engine.install()
    if kind == "hook":
        importlib.import_module(target_name)
    record = next(p for p in engine.report()["patches"] if p["id"] == rep_id)
    if allowed:
        assert record["status"] == "applied", (rep_id, pkg, version, record)
        if kind == "attr":
            assert target_mod.value is new
            callback.assert_called_once_with(old)
        else:
            callback.assert_called_once_with()
    else:
        assert record["status"] == "skipped", (rep_id, pkg, version, record)
        assert "does not match" in record["detail"], (rep_id, pkg, version, record)
        if kind == "attr":
            assert target_mod.value is old
        callback.assert_not_called()


@pytest.mark.parametrize(
    "patch_id,pkg,version,allowed",
    [
        # Fixed: audio rope packed policies uses megatron-core >=0.20,<0.21 (not 0.20.1 point range)
        ("megatron.audio.rope-packed-policies", "megatron-core", "0.19.2", False),
        ("megatron.audio.rope-packed-policies", "megatron-core", "0.20.0", True),
        ("megatron.audio.rope-packed-policies", "megatron-core", "0.20.1", True),
        ("megatron.audio.rope-packed-policies", "megatron-core", "0.21.0", False),
        # Fixed: mamba packed sequences now enforces megatron-core >=0.20,<0.21
        (
            "megatron.ssm.mamba-training.packed-sequences",
            "megatron-core",
            "0.19.2",
            False,
        ),
        (
            "megatron.ssm.mamba-training.packed-sequences",
            "megatron-core",
            "0.20.0",
            True,
        ),
        (
            "megatron.ssm.mamba-training.packed-sequences",
            "megatron-core",
            "0.21.0",
            False,
        ),
        # Merged: vision forward bridge062 covers both 0.6.2 and 0.7.1
        (
            "megatron.bridge.qwen3-vl.vision.forward.shape-cache.bridge062",
            "megatron-bridge",
            "0.6.1",
            False,
        ),
        (
            "megatron.bridge.qwen3-vl.vision.forward.shape-cache.bridge062",
            "megatron-bridge",
            "0.6.2",
            True,
        ),
        (
            "megatron.bridge.qwen3-vl.vision.forward.shape-cache.bridge062",
            "megatron-bridge",
            "0.7.1",
            True,
        ),
        (
            "megatron.bridge.qwen3-vl.vision.forward.shape-cache.bridge062",
            "megatron-bridge",
            "0.8.0",
            False,
        ),
        # Merged: absolute rope covers 0.4.2..0.7.1
        ("megatron.bridge.qwen3-vl.rope.musa-fused", "megatron-bridge", "0.4.1", False),
        ("megatron.bridge.qwen3-vl.rope.musa-fused", "megatron-bridge", "0.4.2", True),
        ("megatron.bridge.qwen3-vl.rope.musa-fused", "megatron-bridge", "0.7.1", True),
        ("megatron.bridge.qwen3-vl.rope.musa-fused", "megatron-bridge", "0.8.0", False),
        # Fixed: modelopt_optional hooks rely purely on Engine version_gates
        (
            "megatron.bridge.modelopt-optional.training.checkpointing",
            "megatron-bridge",
            "0.4.1",
            False,
        ),
        (
            "megatron.bridge.modelopt-optional.training.checkpointing",
            "megatron-bridge",
            "0.7.1",
            True,
        ),
        (
            "megatron.bridge.modelopt-optional.training.checkpointing",
            "megatron-bridge",
            "0.8.0",
            False,
        ),
        (
            "megatron.bridge.modelopt-optional.models.qwen_vl.qwen3_vl_step",
            "megatron-bridge",
            "0.6.2",
            False,
        ),
        (
            "megatron.bridge.modelopt-optional.models.qwen_vl.qwen3_vl_step",
            "megatron-bridge",
            "0.7.1",
            True,
        ),
        (
            "megatron.bridge.modelopt-optional.models.qwen_vl.qwen3_vl_step",
            "megatron-bridge",
            "0.8.0",
            False,
        ),
    ],
)
def test_fixed_and_merged_patch_gates_via_engine(
    engine, stub_module, fake_package, monkeypatch, patch_id, pkg, version, allowed
):
    spec = _BY_ID[patch_id]
    versions = _in_range_versions(spec.version_gates)
    versions[pkg] = version
    monkeypatch.setattr(
        _compat,
        "distribution_version",
        lambda name: versions.get(_norm(name)),
    )
    mod_name = f"_gate_fix_{patch_id.replace('.', '_').replace('-', '_')}"
    kind, target_name, target_mod, old, new, callback, _ = _register_with_stub(
        engine, stub_module, fake_package, spec, mod_name=mod_name
    )
    engine.install()
    if kind == "hook":
        importlib.import_module(target_name)
    record = next(p for p in engine.report()["patches"] if p["id"] == patch_id)
    if allowed:
        assert record["status"] == "applied", (patch_id, pkg, version, record)
        if kind == "attr":
            assert target_mod.value is new
            callback.assert_called_once_with(old)
        else:
            callback.assert_called_once_with()
    else:
        assert record["status"] == "skipped", (patch_id, pkg, version, record)
        assert "does not match" in record["detail"], (patch_id, pkg, version, record)
        if kind == "attr":
            assert target_mod.value is old
        callback.assert_not_called()
