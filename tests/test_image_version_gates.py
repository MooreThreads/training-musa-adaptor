"""Release-image decisions, with old/new boundaries independent of host metadata."""

from dataclasses import replace
from unittest.mock import Mock

import pytest

from training_musa_adaptor._engine import compat
from training_musa_adaptor.patches import PATCHES

# Explicit review decisions, not a list inferred from current gate contents.
EXTENDED = (
    "torch.cuda.compat-layer.deepspeed",
    "torch.cuda.compat-layer.deepspeed-late-boundary",
    "torch.sort.bool-keys",
    "torch.sort.bool-keys.megatron-late-boundary",
    "torch.checkpoint.musa-live-initialization",
    "torch.ops.softmax.double-cpu",
    "torch.ops.softmax.double-tensor-cpu",
    "torch.ops.mean.double-cpu",
    "torch.ops.mean.double-tensor-cpu",
    "torch.ops.where.double-cpu",
    "torch.ops.where.double-tensor-cpu",
    "torch.ops.double.torchscript-builtins",
    "torch.ops.ue8m0.to-cpu-conversion",
    "torch.ops.ue8m0.float-cpu-conversion",
    "torch.ops.ue8m0.copy-fp32-conversion",
    "torch.ops.ue8m0.to-fp32-conversion",
    "torch.ops.ue8m0.contiguous-bytes",
    "torch.ops.ue8m0.stack-bytes",
    "torch.ops.ue8m0.cat-bytes",
    "torch.fx.device-literal-binding",
    "torch.ops.sdpa.empty-additive-rows",
    "torch.random-sampler.musa-cpu-generator",
    "torch.ops.sdpa.short-value-pad",
    "torch.ops.pad.long-right-replicate",
    "torch.ops.sdpa.materialize-broadcast-mask",
    "torchada.multinomial.preserve-native-rng",
    "torch.ops.multinomial.double-selection",
    "torch.ops.multinomial.double-tensor-selection",
    "torch.ops.sdpa.unit-stride-operands",
    "torch.ops.sdpa.odd-half-head-math",
    "torch.ops.sdpa.fp32-single-query-math",
    "torch.ops.sdpa.flash-head256-local-fa3",
    "torch.distributed.init_process_group.musa-backend",
    "torch.distributed.new_group.musa-backend",
    "torch.ops.silu.bf16-fp32-intermediates",
    "torch.ops.silu.fp16-fp32-intermediates",
    "torch.inductor.baddbmm.musa-singleton-strides",
    "transformers.flash-attention.loader.failure-atomic",
    "transformers.fp8.dynamic-block-musa",
    "transformers.fp8.static-block-musa",
    "transformers.fp8.tensor-scale-musa",
    "transformers.fp8.experts-block-musa",
    "transformers.fp8.explicit-musa-environment",
    "transformers.fp8.parallel-plan-defaults",
    "transformers.fp8.offload-read-bytes",
    "transformers.fp8.offload-write-bytes",
    "transformers.gguf.distribution-version",
    "transformers.images.integer-normalization-values",
    "transformers.hub-kernels.empty-user-agent",
    "transformers.hub-kernels.causal-conv1d-mapping",
    "transformers.hub-kernels.fla-cpu-fallback",
    "transformers.deepgemm.fp8-padding-bytes",
    "transformers.flash-attention.fa2-local-mate",
    "flash-attn.dense-gqa.native-mate.musa",
    "transformers.granite-swa.local-fa3-compatibility",
    "transformers.granitemoe-swa.local-fa3-compatibility",
    "transformers.gpt-oss.local-fa3-compatibility",
    "transformers.mamba2.musa-kernel-method-fallback",
    "transformers.flash-attention.wide-value-head",
    "transformers.mimo-v2-flash.local-fa3-compatibility",
    "transformers.ibert.quant.fixed-point-double-round",
    "transformers.ibert.quant.residual-gradient-slot",
    "transformers.oneformer.loss.double-exp",
    "transformers.bamba.initialize.log-arange-promotion",
    "transformers.falcon_h1.initialize.log-arange-promotion",
    "transformers.jamba.initialize.log-arange-promotion",
    "transformers.nemotron_h.initialize.log-arange-promotion",
    "transformers.zamba2.initialize.log-arange-promotion",
    "transformers.jamba.construct.log-arange-promotion",
    "transformers.glpn.silog.integer-target",
    "transformers.loading.empty-no-split-balance",
    "transformers.loading.single-device-map-metadata",
    "transformers.loading.single-device-map-qwen4-boundary",
    "transformers.loading.single-device-map-layers-boundary",
    "transformers.loading.offload-bfs-fallback",
    "transformers.timm-wrapper.offload-execution-device",
    "transformers.loading.tied-disk-index",
    "transformers.inkling.scale-plan.cpu-context",
    "transformers.granite_speech.projector.window-batch",
    "transformers.granite_speech_plus.projector.window-batch",
    "transformers.vit-mae.masking.fp64-noise-sort",
    "transformers.qwen4-exp.eager.masked-rows",
    "transformers.bark.flash.cache-head-layout",
    "transformers.moshi.eager.missing-causal-mask",
    "transformers.moe.grouped-experts.deterministic-counts",
    "transformers.moe.grouped-experts.registry-binding",
    "transformers.pp_doclayout_v2.relation-buffer.device",
    "transformers.zero3.resize.tied-bias-shape",
    "transformers.zero3.resize.partitioner-boundary",
    "transformers.diffusion-gemma.zero3.resize-tied-embeddings",
    "transformers.dtensor.strided-shard.classification",
    "transformers.zero3.initialize.gather-parameters",
    "transformers.zero3.initialize.partitioner-boundary",
    "transformers.zero3.from-config.reuse-outer-init",
    "transformers.zero3.from-config.partitioner-boundary",
    "transformers.funnel.zero3.initialize-child-parameters",
    "transformers.t5gemma.zero3.initialize-child-parameters",
    "transformers.sew.zero3.initialize-nested-gather",
    "transformers.sew_d.zero3.initialize-nested-gather",
    "transformers.hubert.zero3.initialize-nested-gather",
    "transformers.patchtst.zero3.initialize-nested-gather",
    "transformers.siglip.zero3.initialize-child-parameters",
    "transformers.d-fine.zero3.frozen-batch-norm",
    "transformers.deformable-detr.zero3.frozen-batch-norm",
    "transformers.pp-doclayout-v3.zero3.frozen-batch-norm",
    "transformers.rt-detr.zero3.frozen-batch-norm",
    "transformers.d-fine.zero3.initialize-detector-children",
    "transformers.deformable-detr.zero3.initialize-detector-children",
    "transformers.pp-doclayout-v3.zero3.initialize-detector-children",
    "transformers.rt-detr.zero3.initialize-detector-children",
    "transformers.blt.zero3.initialize-child-projections",
    "transformers.detr.zero3.frozen-batch-norm",
    "transformers.conditional-detr.zero3.frozen-batch-norm",
    "transformers.dab-detr.zero3.frozen-batch-norm",
    "transformers.table-transformer.zero3.frozen-batch-norm",
    "transformers.rt-detr-v2.zero3.frozen-batch-norm",
    "transformers.rt-detr-v2.zero3.initialize-detector-children",
    "transformers.t5gemma2.zero3.initialize-shape-children",
    "transformers.whisper.zero3.initialize-shape-children",
    "transformers.siglip2.zero3.initialize-shape-children",
    "transformers.unispeech-sat.zero3.initialize-audio-children",
    "transformers.wav2vec2.zero3.initialize-audio-children",
    "transformers.wav2vec2-conformer.zero3.initialize-audio-children",
    "transformers.mamba.zero3.initialize-state-parameters",
    "transformers.mamba.zero3.initialize-parent-projections",
    "transformers.omdet-turbo.zero3.initialize-child-parameters",
    "transformers.grounding-dino.zero3.initialize-child-parameters",
    "transformers.mm-grounding-dino.zero3.initialize-child-parameters",
    "transformers.maskformer.zero3.initialize-detr-children",
    "transformers.maskformer.zero3.initialize-main-children",
    "transformers.detr.zero3.initialize-child-parameters",
    "transformers.conditional-detr.zero3.initialize-child-parameters",
    "transformers.dab-detr.zero3.initialize-child-parameters",
    "transformers.chinese-clip.zero3.initialize-child-parameters",
    "transformers.unispeech.zero3.initialize-audio-children",
    "transformers.wavlm.zero3.initialize-audio-children",
    "transformers.falcon-mamba.zero3.initialize-state-parameters",
    "transformers.falcon-mamba.zero3.initialize-parent-projections",
    "transformers.table-transformer.zero3.initialize-position-children",
    "transformers.lw-detr.zero3.initialize-child-parameters",
    "transformers.mask2former.zero3.initialize-child-parameters",
    "transformers.oneformer.zero3.initialize-child-parameters",
    "transformers.oneformer.zero3.clone-query-parameters",
    "transformers.asr.preserve-input-dict",
    "transformers.audio.video-pyav-auto",
    "transformers.loading.nested-buffer-work-queue",
    "transformers.loading.accelerate-buffer-work-queue",
    "transformers.loading.accelerate-bool-storage-size",
    "deepspeed.cpu-adam.musa-cpu-jit",
    "deepspeed.lr-scheduler.zero-warmup-initial-lr",
    "deepspeed.lr-scheduler.zero-warmup",
    "deepspeed.accelerator.musa-fp16-capability",
    "deepspeed.fused-adam.local-musa-apex",
    "deepspeed.fused-adam.musa-builder-apex",
    "mate.attention.learnable-sink-gradient",
)

# TORCH_MUSA_THROUGH_213_IDS: ids whose defects persist on torch_musa
# 2.13.0.post1 (device-verified) with the patched repair route verified,
# so their torch_musa window extends to <2.14, the unverified release
# boundary — not a proven incompatibility. Per-family native-failure
# evidence and the silu/distributed/baddbmm/sort probes are recorded in
# the ledger; every other EXTENDED id keeps its reviewed window.
TORCH_MUSA_THROUGH_213_IDS = (
    "torch.random-sampler.musa-cpu-generator",
    "torch.ops.sdpa.short-value-pad",
    "torch.ops.pad.long-right-replicate",
    "torch.ops.multinomial.double-selection",
    "torch.ops.multinomial.double-tensor-selection",
    "torch.ops.sdpa.unit-stride-operands",
    "torch.ops.softmax.double-cpu",
    "torch.ops.softmax.double-tensor-cpu",
    "torch.ops.mean.double-cpu",
    "torch.ops.mean.double-tensor-cpu",
    "torch.ops.where.double-cpu",
    "torch.ops.where.double-tensor-cpu",
    "torch.ops.double.torchscript-builtins",
    "torch.ops.silu.bf16-fp32-intermediates",
    "torch.ops.silu.fp16-fp32-intermediates",
    "torch.distributed.init_process_group.musa-backend",
    "torch.distributed.new_group.musa-backend",
    "torch.inductor.baddbmm.musa-singleton-strides",
    "torch.sort.bool-keys",
    "torch.sort.bool-keys.megatron-late-boundary",
    # both ids hard-crash natively on 2.13 (SIGFPE, exit 136) and their
    # patched routes pass the device smoke/probe; see the ledger's mate
    # entries.
    "torch.ops.sdpa.flash-head256-local-fa3",
    "flash-attn.dense-gqa.native-mate.musa",
)

# TORCH_MUSA_THROUGH_213_FROM_29_IDS: members whose audited lower bound
# sits above the 2.7.1 line — the baddbmm interceptor was born on the 2.9
# Python-extern stack and the dense GQA repair's clause starts at >=2.9.0 —
# so they refuse the 2.7.1/2.8 rows the 2.7-line members admit.
TORCH_MUSA_THROUGH_213_FROM_29_IDS = (
    "torch.inductor.baddbmm.musa-singleton-strides",
    "flash-attn.dense-gqa.native-mate.musa",
)


@pytest.mark.parametrize(
    "version,accepted_narrow,accepted_extended,refused_214",
    [
        ("2.7.1", True, True, TORCH_MUSA_THROUGH_213_FROM_29_IDS),
        ("2.9.0", True, True, ()),
        ("2.9.0.post1", True, True, ()),
        ("2.10.0", False, True, ()),
        ("2.13.0.post1", False, True, ()),
        ("2.14", False, False, ()),
    ],
)
@pytest.mark.parametrize("package", ["torch", "torch-musa"])
def test_reviewed_stack_boundaries(
    monkeypatch, version, accepted_narrow, accepted_extended, refused_214, package
):
    # A narrower Torch gate must not hide an accidentally wider MUSA gate.
    # Gate minimalism retired every bare-torch clause (the vendor window is
    # carried by torch_musa alone); ids with no vendor-stack contract gate
    # only their framework package. TORCH_MUSA_THROUGH_213_IDS admit
    # 2.10-2.13 (2.14 is their unverified boundary) while every other
    # reviewed id keeps the 2.10 boundary; FROM_29 members refuse the 2.7.1
    # row per their own lower bounds.
    monkeypatch.setattr(
        compat,
        "distribution_version",
        lambda name: version if name == package else "2.9.0.post1",
    )
    specs = {p.id: p for p in PATCHES}
    for name in EXTENDED:
        gates = [
            g
            for g in specs[name].version_gates
            if compat.parse_version_gate(g)[0].replace("_", "-") == package
        ]
        if package == "torch":
            assert not gates, name  # bare-torch clauses are retired
            continue
        if not gates:
            continue  # no vendor-stack contract: framework window only
        expected = (
            accepted_extended if name in TORCH_MUSA_THROUGH_213_IDS else accepted_narrow
        )
        if name in refused_214:
            expected = False
        assert all(not compat.check_version_gate(g)[0] for g in gates) is expected, name


@pytest.mark.parametrize(
    "version,accepted,accepted_extended,refused_214",
    [
        ("2.8.0", True, True, TORCH_MUSA_THROUGH_213_FROM_29_IDS),
        ("2.8.0rc1", True, True, TORCH_MUSA_THROUGH_213_FROM_29_IDS),
        ("2.9.1", True, True, ()),
        ("2.10.0", False, True, ()),
        ("2.13.0.post1", False, True, ()),
        ("2.13.0.post1+ea6d1ac", False, True, ()),
        ("2.14", False, False, ()),
        ("2.14.0rc1", False, False, ()),
    ],
)
def test_reviewed_torch_musa_vendor_window(
    monkeypatch, version, accepted, accepted_extended, refused_214
):
    # torch_musa is maintained in-house and rebuilt without adaptor-visible
    # releases, so these gates track the declared vendor maintenance window
    # (2.8/2.9.1 admitted; the 2.10 line is the unverified boundary) instead
    # of per-release source audits. Ids with no direct vendor contract gate
    # only their framework package and are skipped here.
    # TORCH_MUSA_THROUGH_213_IDS run through 2.13 on source and device
    # evidence: vendor local build suffixes stay admitted (range checks
    # ignore them) while a same-base prerelease of the 2.14 boundary stays
    # out (2.14.0rc1 is not < 2.14 under PEP 440 prerelease rules); FROM_29
    # members refuse the 2.8 rows.
    monkeypatch.setattr(
        compat,
        "distribution_version",
        lambda name: version if name == "torch-musa" else "2.9.0.post1",
    )
    specs = {p.id: p for p in PATCHES}
    checked = 0
    for name in EXTENDED:
        gates = [
            g
            for g in specs[name].version_gates
            if compat.parse_version_gate(g)[0].replace("_", "-") == "torch-musa"
        ]
        for gate in gates:
            expected = (
                accepted_extended if name in TORCH_MUSA_THROUGH_213_IDS else accepted
            )
            if name in refused_214:
                expected = False
            assert (not compat.check_version_gate(gate)[0]) is expected, (name, gate)
            checked += 1
    assert checked  # the reviewed set still pins the vendor stack


@pytest.mark.parametrize(
    "version,accepted",
    [
        ("0.1.85", False),
        ("0.1.86", True),
        ("0.1.97", True),
        ("0.1.103", True),
        ("0.1.104rc1", False),
        ("0.1.104", False),
        ("0.1.104.post1", False),
        ("0.1.105", True),
        ("0.1.106", True),
        ("0.2.0", False),
    ],
)
def test_torchada_loader_gate_precedes_factory(
    engine, stub_module, monkeypatch, version, accepted
):
    versions = {
        "torch": "2.9.0.post1",
        "torch-musa": "2.9.0.post1",
        "torchada": version,
    }
    monkeypatch.setattr(compat, "distribution_version", versions.get)
    spec = next(
        p for p in PATCHES if p.id == "torchada.multinomial.preserve-native-rng"
    )
    old, new = object(), object()
    target = stub_module("image_loader", load=old)
    factory = Mock(return_value=new)
    engine.register([replace(spec, target="image_loader:load", replace=factory)])
    engine.install()
    record = engine.report()["patches"][0]
    if accepted:
        assert record["status"] == "applied"
        factory.assert_called_once_with(old)
        assert target.load is new
    else:
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        factory.assert_not_called()
        assert target.load is old


@pytest.mark.parametrize(
    "version,expected",
    [
        ("0.5.6.post2", ["triton.sglang.next-power-of-two.constexpr"]),
        (
            "0.0.0.dev13011+gfba6600cd.d20261017",
            ["triton.sglang.next-power-of-two.constexpr.vendor-20261017"],
        ),
        (
            "0.0.0.dev13012+gunknown.d20261018",
            ["triton.sglang.next-power-of-two.constexpr.vendor-20261017"],
        ),
        (
            "0.5.12.post1",
            ["triton.sglang.next-power-of-two.constexpr.vendor-20261017"],
        ),
    ],
)
def test_sglang_variants_are_disjoint(monkeypatch, version, expected):
    versions = {"sglang": version, "triton-musa": "3.2.0", "torch-musa": "2.9.0.post1"}
    # The original released variant retains its old MUSA stack. The vendor
    # variant's gate carries only the vendor window; the exact build
    # fingerprint is probed by its factory
    # (which declines non-matching builds), so out-of-window sglang builds
    # stay gate-eligible for the vendor variant but never get patched.
    if version == "0.5.6.post2":
        versions["torch-musa"] = "2.7.1"
    monkeypatch.setattr(compat, "distribution_version", versions.get)
    eligible = [
        p.id
        for p in PATCHES
        if p.id.startswith("triton.sglang.")
        and not any(compat.check_version_gate(g)[0] for g in p.version_gates)
    ]
    assert eligible == expected


def test_retired_or_changed_contracts_remain_excluded(monkeypatch):
    versions = {
        "torch": "2.9.0.post1",
        "torch-musa": "2.9.0.post1",
        "transformer-engine": "2.13.0+213a232e",
    }
    monkeypatch.setattr(compat, "distribution_version", versions.get)
    ids = (
        "torch.export.dynamic-dim-hint",
        "torch.distributed.device-mesh.cpu-gloo",
        "transformer_engine.saved-tensors.offload-markers",
        "transformer_engine.grouped-gemm.wgrad-reference",
        "megatron.te.telinear.delayed-init",
    )
    specs = {p.id: p for p in PATCHES}
    for name in ids:
        assert any(
            compat.check_version_gate(g)[0] for g in specs[name].version_gates
        ), name
