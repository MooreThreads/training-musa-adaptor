# training-musa-adaptor

[中文（默认）](README.md) · [Contributor guide](CONTRIBUTING.md) · [Agent rules](AGENTS.md) · [Patch ledger](docs/PATCH_LEDGER.md)

`training-musa-adaptor` provides runtime compatibility patches and operator selection for
training on Moore Threads MUSA GPUs. Its goal is to preserve upstream source code, entry
points and training configuration **within explicitly validated stacks and workloads**.
It targets selected transformers, deepspeed, megatron and related training-framework call sites.

The package registers through PyTorch's `torch.backends` entry point and applies patches
when relevant framework modules load. That automatic channel is **off by default**: installing
the package changes no process until `TRAINING_MUSA_ADAPTOR_AUTOLOAD=1` is set before start-up
or the entry script calls `training_musa_adaptor.install()`. It does not ship drivers, a training framework or
model recipes, and does not automatically install or upgrade the vendor stack.

Status: **pre-alpha**. Implemented patches, matching version gates, unit coverage and
end-to-end training validation are different milestones. The
[patch ledger](docs/PATCH_LEDGER.md) is the authoritative per-patch status record.

The 2026-09-28 Transformers eager update adds scoped position-constant, SDPA, ZeRO initialization, DTensor/backend and model-shape repairs. See the [development record](docs/TRANSFORMERS_ADAPTATION_ROUND_2026-09-28.md) for measured coverage and remaining failures. This does not add torch.compile/inductor support to torch_musa 2.7.1.

A follow-up adds a bounded local MATE bridge for ordinary FA2 calls, exact ViTMAE double-noise sorting, MUSA checkpoint RNG preservation, SGLang/Triton constexpr compatibility, and GLM5 Next mask-index promotion. The [kernel assessment and remaining-work guide](docs/TRANSFORMERS_LOCAL_KERNEL_ASSESSMENT_2026-09-28.md) includes measured TransformerEngine behavior. Nonzero FA2 dropout and fused KV-cache updates remain outside the bridge; no Hub build is supplied.

The local FA2 bridge now accepts head widths 12 and 48, with independent forward/backward and checkpoint validation. AXK1/Longcat regression nodes pass; A [local router topk repair](docs/TRANSFORMERS_MUSA_ROUTER_TOPK_2026-10-08.md) also resolves the DeepSeek/Kimi continuation-logit regressions across three fixed seeds. See the [validation and next steps](docs/TRANSFORMERS_MUSA_FA2_WIDTHS_2026-10-08.md).

The [Kimi weighted position-bag repair](docs/TRANSFORMERS_MUSA_KIMI_POSITION_2026-10-08.md) also passes the original static-cache node and independent gradient checks; its expanded-tensor memory cost is documented.

The [EOMT FP32 additive-mask repair](docs/TRANSFORMERS_MUSA_EOMT_MASK_2026-10-08.md) passes all 16 original SDPA failures. It promotes Q/K/V only when Math is allowed and preserves explicit Flash-only requests.

The [SDPA broadcast-mask/stride repair](docs/TRANSFORMERS_MUSA_SDPA_BROADCAST_2026-10-08.md) passes 47 of 50 historical failures across BLIP-2, Pix2Struct and T5-family models; the remaining three cached-generation failures are resolved by the [sampling RNG repair](docs/TRANSFORMERS_MUSA_SAMPLING_RNG_2026-10-08.md), bringing the final rerun to 50 passes. Its FP64 sampling path preserves device RNG; startup and host-selection limits are documented.

The [SDPA layout and odd-head repairs](docs/TRANSFORMERS_MUSA_SDPA_LAYOUT_2026-10-09.md) pass all 115 remaining historical MuDNN SDPA failures, including 96 resolved by these new patches. Explicit Flash-only requests remain upstream.

The [fully masked SDPA row repair](docs/TRANSFORMERS_MUSA_EMPTY_MASK_ROWS_2026-10-09.md) passes 36 original Parakeet/Nemotron ASR failures and 181 related regressions. Performance acceptance remains pending because devices are shared with training jobs.

The [empty no-split matching repair](docs/TRANSFORMERS_MUSA_EMPTY_NO_SPLIT_2026-10-09.md) passes 12 original DepthPro and SAM/SAM-HQ CPU/disk offload failures while preserving actual block constraints and memory budgets.

The [Half constant-buffer repair](docs/TRANSFORMERS_MUSA_HALF_CONSTANT_BUFFERS_2026-10-09.md) passes three original Gemma3n/Reformer dtype-loading failures, preserving FP32-to-Half constant semantics and initialized-buffer guards.

The [FA2/MATE reduction-gradient repair](docs/TRANSFORMERS_MUSA_MATE_REDUCTION_2026-10-09.md) handles broadcast backward gradients for existing supported widths. It does not extend support to 256-wide heads or forced Efficient SDPA.

The [Timm offload execution-device repair](docs/TRANSFORMERS_MUSA_TIMM_OFFLOAD_2026-10-09.md) resolves three PE AudioVideo meta-input failures while preserving weight offloading and budgets.

The [Bark FA2 cache-layout repair](docs/TRANSFORMERS_MUSA_BARK_CACHE_2026-10-09.md) resolves two Semantic/Coarse continuation failures while preserving canonical cache storage, lengths and gradients.

The [tied disk-index repair](docs/TRANSFORMERS_MUSA_TIED_DISK_INDEX_2026-10-09.md) resolves GLM4V-MoE bin offloading by reusing the canonical weight file for verified aliases, without duplicating weights or changing budgets.

The [paged FA2 bridge](docs/TRANSFORMERS_MUSA_PAGED_FA2_2026-10-09.md) supports standard read/write-index caching and prewarmed inference graphs for head64/128. Two original CB cases, changing-offset replay and actual prefix-sharing parity pass; fused KV updates remain unavailable.

The [Moshi eager-mask repair](docs/TRANSFORMERS_MUSA_MOSHI_MASK_2026-10-09.md) resolves packed-input parity and passes independent model-gradient, sequence-isolation and cached-decoding checks. See the subsequent Gemma4 repair below.

The [Gemma4 PLE scalar repair](docs/TRANSFORMERS_MUSA_GEMMA4_REPRO_2026-10-09.md) preserves FP32 coefficient arithmetic and BF16 outputs. The original packed case and saved counterexample pass without changing expert routing or tolerances.

The [DiffusionGemma RoPE repair](docs/TRANSFORMERS_MUSA_DIFFUSION_ROPE_2026-10-09.md) aligns linear constants and preserves FP32 outer-product precision. The original scaling case and 27 related checks pass; five upstream reference-device failures remain open.
The [FX device literal repair](docs/TRANSFORMERS_MUSA_FX_DEVICE_2026-10-09.md) fixes two original cache export cases; the multiple-run case still requires bounded dynamic-hint API support.
The [keypoint matching repair](docs/TRANSFORMERS_MUSA_KEYPOINT_MAX_2026-10-09.md) fixes MUSA max on sliced single-batch scores. Original LightGlue/SuperGlue batching cases pass, with independent value, index and gradient checks.
The [FP8 padding repair](docs/TRANSFORMERS_MUSA_FP8_PADDING_2026-10-09.md) preserves quantized payload bytes and fixes the original DeepGEMM routing case; it does not enable its CUDA kernels on MUSA.
The [detector ZeRO initialization repair](docs/TRANSFORMERS_MUSA_ZERO_DETECTORS_2026-10-09.md) covers BN freezing and selected child initializers. Four original cases and two-rank parameter/forward checks pass; full training and resume remain unverified.
The [BLT ZeRO initialization repair](docs/TRANSFORMERS_MUSA_ZERO_BLT_2026-10-09.md) fixes two original resize cases; two-rank parameters and CPU/MUSA RNG match the original initializer exactly.
The [T5Gemma2/Whisper/Siglip2 ZeRO repair](docs/TRANSFORMERS_MUSA_ZERO_SHAPE_CHILDREN_2026-10-09.md) restores child parameter shapes for parent initialization. Five original cases and two-rank value/RNG checks pass.
The [audio ZeRO initialization repair](docs/TRANSFORMERS_MUSA_ZERO_AUDIO_2026-10-09.md) covers parametrized convolutions and selected child projections. Four original cases and two-rank effective-weight, gradient and RNG checks pass.
The [Mamba ZeRO initialization repair](docs/TRANSFORMERS_MUSA_ZERO_MAMBA_2026-10-09.md) covers state and parent projections. Two original cases and two-rank formula, RNG and parameter-metadata checks pass.
The [OmDetTurbo ZeRO repair](docs/TRANSFORMERS_MUSA_ZERO_OMDET_2026-10-09.md) restores child shapes needed by parent initialization; the original case and two-rank parameter/RNG checks pass.
The [GroundingDino/MMGroundingDino ZeRO repair](docs/TRANSFORMERS_MUSA_ZERO_GROUNDING_2026-10-09.md) covers bounded child initialization; two original cases and two-rank value/RNG and conditional-branch checks pass.
The [MaskFormer ZeRO repair](docs/TRANSFORMERS_MUSA_ZERO_MASKFORMER_2026-10-09.md) covers both parent initializers; the original case and two-rank parameter, buffer and RNG checks pass.
The [DiffusionGemma ZeRO resize repair](docs/TRANSFORMERS_MUSA_DIFFUSION_RESIZE_2026-10-09.md) prevents retying to the old vocabulary; the original case and two-rank resize, frozen-parameter, RNG and weight-tie restoration checks pass.
The [launcher batch and DETR-family repair](docs/TRANSFORMERS_MUSA_ZERO_LAUNCHER_DETR_2026-10-09.md) rechecks 297 historical cases: 286 now pass, with 11 initialization failures open. Three DETR variants receive scoped ZeRO repairs.
The [ChineseCLIP ZeRO repair](docs/TRANSFORMERS_MUSA_ZERO_CHINESE_CLIP_2026-10-09.md) fixes parent access to partitioned child embeddings; two original cases and two-rank parameter, buffer and RNG checks pass.
The [UniSpeech/WavLM ZeRO repair](docs/TRANSFORMERS_MUSA_ZERO_UNISPEECH_WAVLM_2026-10-09.md) fixes two original cases and extends two-rank value, gradient and RNG checks to five audio models.
The [FalconMamba ZeRO repair](docs/TRANSFORMERS_MUSA_ZERO_FALCON_MAMBA_2026-10-09.md) fixes two original cases while preserving its norm buffers and original initialization/RNG.
The [TableTransformer ZeRO repair](docs/TRANSFORMERS_MUSA_ZERO_TABLE_2026-10-09.md) covers BN freezing and optional learned positions; the original case and two-rank value/RNG checks pass.
The [RTDetrV2 ZeRO repair](docs/TRANSFORMERS_MUSA_ZERO_RTDETRV2_2026-10-09.md) covers BN and parent initialization; the original case and five-model two-rank sampling/parameter checks pass.
The [LwDetr ZeRO repair](docs/TRANSFORMERS_MUSA_ZERO_LWDETR_2026-10-09.md) restores child parameters for parent initialization; the original case and two-rank grid/head/RNG checks pass.
The [Mask2Former ZeRO repair](docs/TRANSFORMERS_MUSA_ZERO_MASK2FORMER_2026-10-09.md) restores grid/projection initialization and logical-rank selection; the original case and two-rank value/RNG checks pass.
The [OneFormer ZeRO repair](docs/TRANSFORMERS_MUSA_ZERO_ONEFORMER_2026-10-09.md) covers parent initialization and deepcopy of partitioned layers; the original case and two-rank value/RNG/clone-independence checks pass.

The [FP64 operator bridge](docs/TRANSFORMERS_MUSA_DOUBLE_OPS_2026-10-09.md) resolves all three SynthID statistical failures; all 46 logits-processor tests pass. Double precision and MUSA outputs are preserved, with documented host-copy costs and API limits.

The [budget-preserving offload fallback](docs/TRANSFORMERS_MUSA_OFFLOAD_FALLBACK_2026-10-09.md) passes all three original Qwen4 CPU/disk nodes while preserving explicit sequential placement. The same round repairs TorchScript builtin recognition for the FP64 operator wrappers.


The next-round priorities and patch plan are in the [2026-09-29 plan](docs/TRANSFORMERS_NEXT_ROUND_PLAN_2026-09-29.md).

The next round adds scoped outer-ZeRO reuse, Funnel/T5Gemma child initialization, SSM/GLPN integer promotion and deterministic MoE counts. See the [development and validation record](docs/TRANSFORMERS_MODEL_ZERO_ROUND_2026-09-28.md) for tested versions, two-rank training/resume evidence and remaining work.

## Features

- Device-interface compatibility through torchada and targeted contract fixes.
- Local patches for norm, RoPE, MoE, GEMM and selected training-system interfaces.
- Configurable attention selection across integrated implementations such as MuDNN,
  mate and TE unfused, with input-specific capability checks.
- Shared GDN dispatch at independent Megatron and mcore-bridge call sites.
- Per-patch switches, effective-configuration inspection and in-process diagnostics.

Checkpoint, communication, offload and graph behavior require their own validation;
the existence of a patch does not establish support for an entire training framework.

## Quick start

Use Python **3.10+** with matching MUSA drivers, `torch`, `torch_musa`, `torchada` and
the target framework already installed. Optional acceleration packages depend on the
selected path. All workers need consistent software and configuration.

From this repository, using the training interpreter:

```bash
# Preinstall packaging and, on Python 3.10, tomli as declared in pyproject.toml.
python3 -m pip install --no-deps .
python3 -m training_musa_adaptor list
python3 -m training_musa_adaptor config
```

Use `--no-deps -e .` for development. `PYTHONPATH` alone does not install the autoload
entry point. Do not activate another adaptor engine that modifies the same targets.

With transformers installed, this small check uses no model download or Megatron.
Enable the automatic channel first:

```bash
export TRAINING_MUSA_ADAPTOR_AUTOLOAD=1
```

```python
import torch
import torch_musa
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextRMSNorm

import training_musa_adaptor as tma

assert torch.musa.is_available(), "Check the MUSA runtime and visible devices"
patch_id = "transformers.qwen3-vl.text-rms-norm.fused-torch"
assert tma.is_applied(patch_id), tma.report()

norm = Qwen3VLTextRMSNorm(128).to(device="musa", dtype=torch.bfloat16)
x = torch.randn(2, 8, 128, device="musa", dtype=torch.bfloat16, requires_grad=True)
y = norm(x)
y.float().square().mean().backward()
assert torch.isfinite(y).all().item()
assert torch.isfinite(x.grad).all().item()
print("MUSA RMSNorm forward/backward OK")
```

Run in a fresh process with autoload enabled. This checks activation and a forward/backward
pass, not numerical equivalence or complete training. Use a validated transformers version
that contains this model class. See the [RMSNorm tests](tests/integration/test_rms_norm_musa.py)
for broader checks.

Then run your existing training command in that environment with
`TRAINING_MUSA_ADAPTOR_AUTOLOAD=1` set. Normal use requires no adaptor import; each worker
activates independently. Without the switch the package stays inactive. The following shows
the command structure and optional configuration, not a complete training recipe:

```bash
export TRAINING_MUSA_ADAPTOR_AUTOLOAD=1
export TRAINING_MUSA_ADAPTOR_ATTN_POLICY=prefer
export TRAINING_MUSA_ADAPTOR_ATTN_IMPLS=mate,mudnn
# torchrun --nproc_per_node=2 /path/to/Megatron-LM/pretrain_gpt.py <existing arguments>
```

## Configuration

Priority: **defaults < explicit TOML < environment**. Within one source, per-patch options
win over generic attention options; lists replace rather than merge. Automatic activation
freezes configuration at the first relevant execution boundary; explicit `install()` freezes
it immediately, including the DEBUG log level. Configure before starting workers and use a
fresh process for changes.
There is no implicit config-file search. A fully commented sample covering every TOML
field lives at
[`examples/configs/training-musa-adaptor.toml`](examples/configs/training-musa-adaptor.toml);
copy it and edit as needed.

| Variable | Default | Purpose |
|---|---|---|
| `TRAINING_MUSA_ADAPTOR_ENABLED` | `1` | Master switch; `0` blocks both activation channels |
| `TRAINING_MUSA_ADAPTOR_AUTOLOAD` | `0` | Automatic channel; `1` activates on `import torch`. The explicit API works either way |
| `TRAINING_MUSA_ADAPTOR_CONFIG` | unset | Explicit TOML path |
| `TRAINING_MUSA_ADAPTOR_ONLY` | empty | Comma-separated patch whitelist |
| `TRAINING_MUSA_ADAPTOR_DISABLE` | empty | Comma-separated patch denylist |
| `TRAINING_MUSA_ADAPTOR_ATTN_POLICY` | `auto` | Selection policy |
| `TRAINING_MUSA_ADAPTOR_ATTN_IMPLS` | empty | Ordered implementation names |
| `TRAINING_MUSA_ADAPTOR_ATTN_FALLBACK` | `reference` | `reference / upstream / error` |
| `TRAINING_MUSA_ADAPTOR_DEBUG` | `0` | Emit patch-state logs at INFO; configure the application's logger to display them |

Booleans accept `0/1/true/false`. Lists use commas, not JSON arrays. Unknown values,
duplicate items and empty middle items are rejected. **Nonempty ONLY overrides DISABLE**;
both lists are validated. ONLY also filters device hooks and prerequisites without enabling
dependencies automatically. Use DISABLE when excluding a single patch. An entry may also be a
**suite name**, expanding to every patch id of that suite: `megatron` (the whole
patches/megatron/ adaptation, including its TE/torch-target patches), `transformer_engine`,
`transformers`, `mcore_bridge`, `torch_ops`, `peft`, `deepspeed`, `platform`, `python_compat` (typing names missing on
CPython 3.10), `megatron_bridge` (Megatron-Bridge). For example, to hand the Megatron adaptation
to another implementation wholesale:

```bash
export TRAINING_MUSA_ADAPTOR_DISABLE=megatron
```

The DeepSpeed zero-warmup constructor patch requires
`deepspeed.lr-scheduler.zero-warmup-initial-lr`. A manual ONLY list must include
both that ID and `deepspeed.lr-scheduler.zero-warmup`, or the deepspeed suite.
The default configuration includes both. See the [validation and limitations](docs/DEEPSPEED_ZERO_WARMUP_FIX_2026-10-08.md).

DeepSpeed FusedAdam can use the installed Apex MUSA `amp_C` provider on the verified
stack. The generic Apex `0.1` version is insufficient: the patch also checks the
provider source contract for fp32 moments. See [optimizer validation and limitations](docs/DEEPSPEED_MUSA_FUSED_ADAM_2026-10-08.md).

Qwen4-exp left-padding and cached/full precision repairs are available on the verified stack. With TF32 disabled, selected FLA BT=64/fp32 kernels use IEEE compile options; explicit Triton precision settings retain precedence. See [validation and performance costs](docs/TRANSFORMERS_MUSA_GDN_PRECISION_2026-10-08.md).

Single-device `from_pretrained` loading retains the resolved `hf_device_map` without changing budgets or placement. See [import-order coverage and validation](docs/TRANSFORMERS_MUSA_OFFLOAD_ANALYSIS_2026-10-08.md).

PatchTST noncontiguous fp32 BatchNorm input has a scoped MUSA repair; half-precision BatchNorm remains unverified. See the [PatchTST BN record](docs/TRANSFORMERS_MUSA_PATCHTST_BN_2026-10-08.md).

| Policy | Implementations | Behavior |
|---|---|---|
| `auto` | empty | Default candidates, then fallback |
| `prefer` | nonempty ordered list | Listed candidates, remaining defaults, then fallback |
| `force` | exactly one | Unsupported MUSA inputs fail; no fallback |
| `upstream` | empty | Original arguments go directly to the captured original function |

Declared names: `mudnn`, `mate`, `te_unfused`, `flash_attn`, `torch_sdpa_math`. A valid name
does not guarantee an installed backend or compatible input. Current default accelerated
order is `mudnn → mate`, not a performance ranking for every device.

Fallback applies only to auto/prefer: `reference` uses an integrated reference path;
`upstream` still needs the original path to be supported; `error` fails immediately.
Force/upstream normalize fallback to `error`. CPU/CUDA inputs retain the original behavior.
Errors after kernel execution starts propagate without retrying another implementation.

```toml
[patches]
only = []
disable = []

[attention]
policy = "prefer"
implementations = ["mate", "mudnn"]
fallback = "reference"

# Optional call-site override:
[patch_options."megatron.te.attention.capability-dispatch"]
policy = "force"
implementations = ["mate"]
```

Set `TRAINING_MUSA_ADAPTOR_CONFIG` to the file's absolute path and inspect `config`.
Only declared attention options are accepted in `patch_options`. Bootstrap switches remain
environment variables; there is no `[runtime]` table.

## Diagnostics and explicit activation

```bash
training-musa-adaptor list
training-musa-adaptor config
training-musa-adaptor report --json
```

The CLI reports its own process, not a running worker. Inspect the actual worker using:

```python
import json
import training_musa_adaptor as tma

print(json.dumps(tma.report(), indent=2, default=str))
```

States are `pending`, `applied`, `skipped`, `failed`, `reverted`; inspect `detail` for reasons.
Applied means a binding/hook was installed, not that every input used an accelerated kernel.
`last_attention_dispatch`, when present, describes the last successful dispatcher call per
site. Direct passthrough does not update it. `bootstrap_errors`, `cleanup_pending` and
`restart_required` expose initialization, incomplete cleanup and irreversible-hook effects.

For custom integration, call `tma.install()` or `tma.install(config_path="/absolute/path/config.toml")`
before importing target frameworks. An explicit config_path takes precedence over the
CONFIG environment variable when choosing a file; environment field overrides still apply.
Importing the adaptor alone does not install patches.
Diagnostic `tma.apply(patch_ids=(... ,))` requires explicit IDs. `tma.uninstall()` restores only
bindings still owned by this package and must run outside active training. It cannot reset
all imported vendor libraries, existing instances or compilation caches. Retry failed cleanup
before reinstalling; use a new process for configuration experiments.

## Limitations and troubleshooting

If activation is missing, first confirm `TRAINING_MUSA_ADAPTOR_AUTOLOAD=1` was set (the
automatic channel is off by default) or `install()` was called, then check installation in the
actual interpreter, the master switch and PyTorch's `TORCH_DEVICE_BACKEND_AUTOLOAD`. Inspect import order for pending
patches or `phase_missed` hooks. Review version-gate evidence instead of blindly widening it.
An explicit upstream attention policy does not undo device compatibility or other patches;
use `TRAINING_MUSA_ADAPTOR_ENABLED=0` in a fresh process for a fully disabled comparison.

RoPE may retain the upstream path when optional apex packages/extensions are absent; ABI or
internal-dependency failures in installed extensions propagate as errors.

Current recorded gaps include native TE DPA support, some modeling-first import orders,
full ms-swift/mcore-bridge training and recovery validation, and graph support on the recorded
vendor stack. See the [ledger](docs/PATCH_LEDGER.md). Historical test results do not prove
support for other stacks.

Development instructions and executable patch examples are maintained in the Chinese
[CONTRIBUTING guide](CONTRIBUTING.md); Coding agents must also read [AGENTS.md](AGENTS.md).
Architecture context: [docs/design.md](docs/design.md). License: [LICENSE](LICENSE).

For native CPUAdam builds and Trainer ZeRO offload validation, see the [2026-10-10 record](docs/TRANSFORMERS_MUSA_CPU_ADAM_2026-10-10.md).

For the FP32 single-token SDPA repair used by Pix2Struct cached generation, see the [2026-10-10 validation record](docs/TRANSFORMERS_MUSA_SDPA_DECODE_2026-10-10.md).

For the Wav2Vec2 FP32 perplexity reduction repair, see the [2026-10-10 validation record](docs/TRANSFORMERS_MUSA_WAV2VEC2_PERPLEXITY_2026-10-10.md).

The independent `mate` suite repairs trainable attention-sink gradients in the verified local MATE build; see [validation and limitations](docs/MATE_SINK_GRADIENT_2026-10-10.md).

See [local FA3 model selection and BF16 training limits](docs/TRANSFORMERS_MUSA_LOCAL_FA3_MODELS_2026-10-10.md); explicit Hub/FA4 requests are preserved.

For MiMo local FA3 selection and the wider-value-head interface repair, see the [2026-10-10 validation record](docs/TRANSFORMERS_MUSA_MIMO_FA3_2026-10-10.md). Explicit FA4 requests remain unchanged.

GLM5 Next CPU KDA dispatch and local index conversion are repaired. See [KDA validation](docs/TRANSFORMERS_MUSA_KDA_CPU_2026-10-10.md).

The [KDA FP32 precision repair](docs/TRANSFORMERS_MUSA_KDA_PRECISION_2026-10-10.md) extends scoped IEEE kernel rules. The original GLM5 Next MUSA continuation case and independent state/gradient comparisons pass, while explicit TF32 choices remain respected.

Both two-rank FSDP1/2 launcher environment parity tests pass using the upstream external device-spec interface. This validates initialization, not training. See [device-spec validation](docs/TRANSFORMERS_MUSA_FSDP_DEVICE_SPEC_2026-10-10.md).

The video-audio auto backend can use installed PyAV when TorchCodec is absent. Both original Omni cases and lossless-signal comparisons pass. Activation-order limits are documented in [PyAV audio validation](docs/TRANSFORMERS_MUSA_PYAV_AUDIO_2026-10-10.md).

Scoped UE8M0 encoding, decoding and FP32 copy repairs pass four original quantization-preparation cases. This does not provide DeepGEMM compute kernels. See [UE8M0 validation](docs/TRANSFORMERS_MUSA_UE8M0_2026-10-10.md).

The [remaining-environment validation record](docs/TRANSFORMERS_MUSA_REMAINING_ENV_2026-10-10.md) documents isolated sacrebleu/Quanto test dependencies, access restrictions and missing device expectations. Optional packages are pinned in scripts/ci/transformers-test-extras.txt.

GGUF distribution-version recovery fixes the N/A discovery error. The original file collects 65 tests, and local tensor loading/version-bound checks pass; this is not full-model coverage. See [GGUF validation](docs/TRANSFORMERS_MUSA_GGUF_METADATA_2026-10-10.md).

The MUSA dynamic-block FP8 composition passes both original linear cases and preserves activation quantization, bias-only gradients and provider errors. Scope and cost are documented in [FP8 block validation](docs/TRANSFORMERS_MUSA_FP8_BLOCK_2026-10-10.md).

Static calibrated block FP8 now passes saturation, numerical, bias-gradient and graph-replay checks. See [static FP8 validation](docs/TRANSFORMERS_MUSA_FP8_STATIC_2026-10-10.md).

The FP8 per-tensor weight-scale path now passes original linear nodes and independent numerical/graph checks. See [tensor-scale FP8 validation](docs/TRANSFORMERS_MUSA_FP8_TENSOR_2026-10-10.md).

The candidate FP8 grouped/batched expert patches were withdrawn after provider error handling and gradient boundary review. These paths retain upstream behavior; MUSA adaptation remains unvalidated. See [expert patch review](docs/TRANSFORMERS_MUSA_FP8_EXPERT_2026-10-10.md).

MUSA BF16 out-of-place SiLU uses native FP32 intermediates with native autograd and eager graph validation. See [SiLU validation](docs/TORCH_MUSA_SILU_2026-10-11.md) for numerical limits, inplace delegation and performance costs.
