# training-musa-adaptor

[中文](README.md) · [Documentation](docs/README.md) · [Contributing](CONTRIBUTING.md)

A Python runtime adaptor for running upstream training frameworks on Moore Threads MUSA
GPUs. It applies scoped compatibility repairs at module import boundaries and selects
suitable compute implementations at integrated call sites. Keep your existing model,
training entry point and configuration without maintaining a modified upstream source tree.

Adaptations cover selected PyTorch, Transformers, Megatron-Core, Transformer Engine,
DeepSpeed, PEFT, Megatron-Bridge and mcore-bridge interfaces. Support is specific to each
patch, software stack and workload. See [capabilities and limits](docs/compatibility.md)
and the [per-patch validation ledger](docs/PATCH_LEDGER.md).

Selected non-FP8 RC5 patches use audited version ranges. See the [UT repair record](docs/archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md) for standalone Core/Bridge imports, interface changes and unresolved graph/MATE stack issues.

## Quick start

Use Python **3.10+** and preinstall matching MUSA drivers, `torch`, `torch_musa`, `torchada`
and your target framework. Optional providers depend on the selected path. Lightweight
package dependencies are `packaging` and, on Python 3.10, `tomli`.
The adaptor intentionally does not install or upgrade the vendor stack.

From this repository, using the training interpreter:

```bash
python3 -m pip install --no-deps .
python3 -m training_musa_adaptor list --suites
python3 -m training_musa_adaptor config
export TRAINING_MUSA_ADAPTOR_AUTOLOAD=1
```

**Automatic activation defaults to `auto`:** PyTorch's installed `torch.backends` entry
point waits for ms-swift or Megatron-Bridge. `AUTOLOAD=1` forces the automatic channel;
`AUTOLOAD=0` disables it. A Miles startup marker (`MILES_MUSA_PATCH_AT_STARTUP` equal to
`1/true/yes/miles`) or an already-importing `miles` / `miles.*` module excludes automatic
activation, including force mode and indirect Bridge imports. Merely having Miles installed
does not exclude other workloads, and importing the adaptor remains allowed. Explicit
`tma.install()` stays usable; importing Miles after activation does not undo patches.
Set the startup marker before launching Python/Ray workers when exclusion must apply from startup.
Each worker activates independently. Use identical software and configuration across workers.
`PYTHONPATH` alone does not install the entry point.
Declared attribute patches also complete when a standard framework module first imports
PyTorch from its own module body. For custom import specs or before-exec hooks whose
boundary was missed, install before importing the target; see the [lifecycle guide](docs/design.md).

For a small no-download forward/backward check, use an applicable Transformers version
containing Qwen3-VL and run in a fresh process:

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
```

This checks activation and one forward/backward pass, not numerical equivalence or complete
training. Broader checks live in the [RMSNorm tests](tests/integration/test_rms_norm_musa.py).
For explicit integration, call `tma.install()` before importing target frameworks.
Importing the adaptor alone does not patch anything. Development installation uses `--no-deps -e .`.

For dedicated Python/bash launchers defaulting to Qwen3.5-4B on eight devices
(TP=2, PP=1), see the [Qwen3.5 example](examples/megatron_bridge/qwen35_vl/README.md).
It also records the Qwen3.8-27B and Qwen3.5-35B-A3B launch configurations and historical
1,000-step stress runs. These validate execution; HF numerical alignment and checkpoint
recovery remain unverified. The Qwen3.8 swish output-gate limitation is documented there.
The [Qwen3 text SFT example](examples/megatron_bridge/qwen3_sft/README.md) targets
pristine Bridge 0.6.2 with Adam/Muon configs, Tulu 3 cleaning, multi-node launchers
and a model-weight roundtrip script. See its README for validation limits.
For ms-swift video SFT and text CPT/DPO, see the [quick start](examples/ms_swift/README.md). Use the updated training image with all dependencies preinstalled. Check the bundled packages before running; no pip installation or constraints-based dependency setup is needed.
For checking the preconfigured RC5 image and launching training, see the [environment SOP](docs/archive/MEGATRON_BRIDGE_QWEN_SOP_2026-10-26.md); the retired earlier RC5 image (2026-10-16) is covered by its [SOP](docs/archive/MEGATRON_BRIDGE_RC5_QWEN_EXAMPLE_2026-10-19.md) and the [2026-10-19 validation record](docs/archive/RC5_ENV_VALIDATION_2026-10-19.md) (all Chinese).

## Configuration and suites

Priority is **defaults < explicit TOML < environment**. Within a source, patch-specific
options override generic attention options; lists replace rather than merge.
Automatic activation freezes configuration at the first relevant execution boundary;
explicit `install()` freezes it immediately. Use a new process for configuration changes.

| Variable | Default | Purpose |
|---|---|---|
| `TRAINING_MUSA_ADAPTOR_ENABLED` | `1` | Master switch; `0` blocks both activation channels |
| `TRAINING_MUSA_ADAPTOR_AUTOLOAD` | `auto` | Detect ms-swift / Megatron-Bridge; `0` disables, `1` forces automatic activation; Miles exclusion takes precedence |
| `TRAINING_MUSA_ADAPTOR_CONFIG` | unset | Explicit TOML path; no implicit search |
| `TRAINING_MUSA_ADAPTOR_ONLY` | empty | Patch ID / suite whitelist |
| `TRAINING_MUSA_ADAPTOR_DISABLE` | empty | Patch ID / suite exclusions |
| `TRAINING_MUSA_ADAPTOR_ATTN_POLICY` | `auto` | `auto / prefer / force / upstream` |
| `TRAINING_MUSA_ADAPTOR_ATTN_IMPLS` | empty | Ordered, comma-separated implementations |
| `TRAINING_MUSA_ADAPTOR_ATTN_FALLBACK` | `reference` | `reference / upstream / error` |
| `TRAINING_MUSA_ADAPTOR_DEBUG` | `0` | Emit patch-state logs at INFO; configure application logging |

Nonempty ONLY overrides DISABLE; both lists are validated. Prerequisites are not implicitly
enabled. Prefer DISABLE for a narrow exclusion. Suites group adaptation responsibilities,
not target-library prefixes. `torch_ops` remains the stable selector for Torch runtime
repairs in `patches/torch/`; early sort hooks remain in `platform`. Existing suite membership
and registration order are preserved.
The `ms_swift` suite owns Swift host-control synchronization; `flash_attn` owns
the audited MUSA dense GQA gradient repair. These selectors do not change model
parameters or attention masks. Version and hardware evidence is recorded in the
[patch ledger](docs/PATCH_LEDGER.md).

```bash
python3 -m training_musa_adaptor list --suite torch_ops
export TRAINING_MUSA_ADAPTOR_DISABLE=megatron
```

Attention configuration controls the integrated Megatron dispatcher, not all Transformers
attention or PyTorch SDPA calls. Force refuses unsupported MUSA inputs; upstream preserves
original arguments. Execution errors propagate without retrying a different kernel.
See the [complete configuration reference](docs/configuration.md) and
[commented TOML sample](examples/configs/training-musa-adaptor.toml).

## Diagnostics and limitations

The Zaya Q/K norm variant for the current 2.9 stack preserves output dtype/layout
and uses FP64 intermediates for small-norm gradient accuracy. Fused device kernels
handle ordinary first-order training; differentiable device rules retain higher
derivatives and function transforms. Operator-level MUSA eager and Inductor checks pass; upstream whole-model
compilation/static-cache restrictions remain.
The debug `torch.compile(..., backend="eager")` backend executes vendor FP64 ATen
CPU fallbacks, so it is not a device-only path. Other compiler backends are not covered.

On the audited MUSA-only 2.9 build, `torch.compiler.cudagraph_mark_step_begin()`
advances the native MUSA graph iteration counter, allowing multiple compiled
calls in one logical iteration to share state. Native iteration-boundary semantics
remain in effect; outputs are not automatically retained across iterations.
Enable the adaptor before creating compiled functions. CUDA/HIP builds and
third-party public markers retain their original entry point.

For Accelerate 1.12, the `accelerate` suite creates a missing sampler generator
on CPU when the getter reports MUSA but index factories still use CPU. Seeds
and epoch reseeding are retained. Real MUSA factories keep their MUSA generators,
including through the existing Torch 2.9 RandomSampler adaptation. Explicit
generators and non-MUSA defaults retain their original behavior.
The vendor gate is limited to torch_musa 2.9.0; see the [ledger](docs/PATCH_LEDGER.md)
for source and device validation scope.

For the audited torch_musa 2.9.0 FusedAdamW initializer, new step counters are
explicitly allocated on CPU even under local/global MUSA device defaults.
Moments follow the parameters. The patch verifies source, bytecode and signatures,
and rejects counters that are not CPU float32 strided singletons before each group's
update kernel. The independent `cpu-step-restore` variant keeps the native legacy
conversion on CPU under MUSA defaults, preserving `super()`, hooks and subclass behavior.
Installed files and ambient defaults stay unchanged. Tensor-format checkpoints are
not automatically migrated; cross-optimizer interchange and optimizer graph capture
remain outside the supported scope. Unknown source is declined.

For the audited MUSA `flash-attn 2.8.3.post2` (which natively serves unequal dense causal
attention for widths that are multiples of 8 but still rejects others such as 4/12),
unequal dense Q/K adaptation retains native flash kernels. Single-token causal decoding uses packed noncausal attention;
other causal calls align Q to preserve bottom-right masking. For Q shorter than K,
this adds computation that can approach K-squared work; no throughput gain is claimed.
Only verified dtypes/head widths and ordinary full-window requests are selected.
Softcap, dropout and auxiliary returns are not newly supported. Warmed-up native
graph capture of these dense unequal routes is validated, including values and
Q/K/V gradients after inputs and incoming gradients change. This does not establish
arbitrary packed, compiled or KV-cache capture support.
See the [validation record](docs/archive/HF29_PATCH_IMPLEMENTATION_2026-10-19.md).

The independent `transformers.flash-attention.fa2-features.musa` patch adds dense
softcap/window and packed causal/softcap/window for the audited native provider.
MTGPU Triton tiled online softmax and non-atomic GQA backward avoid a full attention
matrix. Unknown providers, unsupported devices/dtypes, dropout, auxiliary returns,
ALiBi and paged block tables delegate to the original entry point. Packed offsets
and maximum lengths must satisfy the native FA2 contract. HF must be able to load
local FA2; ONLY this ID does not bootstrap CUDA-to-MUSA interfaces or enable other patches.

On Torch/MUSA 2.9, `triton.fla.fp32-chunk-ieee.torch29` applies IEEE compile options
to eight audited FLA GDN/common FP32 kernels with BT=64 when `mudnn.allow_tf32=False`.
This fixes Qwen3-Next cached single-token/chunk precision differences. Explicit
Triton precision choices remain authoritative; the older 2.7 and KDA-specific
scopes are unchanged. Initial forward/backward JIT compilation can take minutes.



For the audited Torch 2.9.0.post1 (`0fabc3ba`) / torch_musa 2.9.0.post1 build,
the graph-tree TLS repair compiles and caches a small host-only C++ extension
at the first relevant import. A C++ compiler and Ninja must already be available.
The wheel includes its source; installed Torch files are not modified. Enable
the adaptor before importing graph modules. See the
[implementation evidence](docs/archive/HF29_PATCH_IMPLEMENTATION_2026-10-19.md)
for the remaining model-level acceptance gaps.

For the codec-less `torchvision 0.22.1+6b25dcc` build, a scoped HF image and
annotation fallback uses installed Pillow JPEG/zlib support. 16-bit color or
gray-alpha PNG additionally requires installed OpenCV, imported only on that
path. Dependencies are never installed or upgraded automatically. RGB and
UNCHANGED PNG/JPEG retain bit depth and explicit EXIF policy; other formats,
modes, and Pillow's relaxed truncation policy use the original entry point.
Public torchvision functions remain unchanged. See the implementation evidence
above for the exact validation scope.

The CLI reports its own process. Query the actual training worker with `tma.report()`.
Applied means the binding or Hook was installed, not that every input used an accelerated
kernel. Read `detail` for pending, skipped or failed patches. `last_attention_dispatch`,
when present, records the last successful dispatcher call per site.

`apply(patch_ids=(... ,))` imports named targets; normal configuration still governs patches
triggered by those imports. `uninstall()` restores only objects still owned by the adaptor
and cannot undo every imported-library effect, existing instance or compilation cache.
Run cleanup outside active training; incomplete cleanup must be retried before reinstalling.

Use `TRAINING_MUSA_ADAPTOR_ENABLED=0` in a fresh process for a fully disabled comparison.
Do not run another engine that writes the same targets. Historical hardware results do not
establish support for other stacks. The maintained torch_musa 2.7.1 stack has compile /
inductor limitations; eager JIT and graph capture require separate validation. Some
fallbacks involve host copies or synchronization. Full training, recovery and parallel
configuration coverage must be checked independently.

FP8 expert `batched_mm` / `grouped_mm` dispatch has a scoped MUSA dynamic-block composition. See the [validation record](docs/archive/TRANSFORMERS_MUSA_FP8_EXPERT_BLOCK_2026-10-11.md) for supported inputs, gradient limits and performance costs.

The maintained guides are in Chinese: [architecture](docs/design.md),
[Transformers usage](docs/guides/transformers.md), [troubleshooting](docs/troubleshooting.md),
[testing](docs/testing.md) and [contributing](CONTRIBUTING.md).
On Linux, commit/push checks reserve four physical cores with their SMT siblings
from the inherited CPU mask and use the remaining CPUs. Math-library pools stay
single-threaded, compiler/Black workers are capped at two, and CPU priority is lowered.
`TMA_CI_RESERVED_CORES`, `TMA_CI_MAX_CPUS` and `TMA_CI_NUM_THREADS` configure the limits; see
[CI resource limits](docs/testing.md#ci-资源限制). These apply to CI descendants only.
Dated development evidence is kept in the [archive](docs/archive/README.md).
License: [LICENSE](LICENSE). Attribution: [NOTICE](NOTICE).

FP8 linear adaptation preserves custom public loaders set before installation; see the [ownership validation](docs/archive/TRANSFORMERS_MUSA_FP8_LOADER_OWNERSHIP_2026-10-11.md).

FP16 SiLU has an independent precision patch, with HF SiLUActivation supported in expert dispatch. See the [validation record](docs/archive/TORCH_MUSA_SILU_FP16_2026-10-11.md) for numerical limits and costs.

Local FP8 on-load quantization with an explicit MUSA device map and fresh-process recovery is validated on a small model. See [checkpoint validation](docs/archive/TRANSFORMERS_MUSA_FP8_CHECKPOINT_2026-10-11.md) for scope.

FP8 automatic mapping and the actual MUSA CUDA alias also pass small-model quantization and fresh-process recovery; device-selection conditions are documented in the [checkpoint record](docs/archive/TRANSFORMERS_MUSA_FP8_CHECKPOINT_2026-10-11.md).

Accelerate FP8 `.dat` offload has paired byte writer/reader patches. See [validation](docs/archive/TRANSFORMERS_MUSA_FP8_DAT_2026-10-11.md) for supported formats and boundaries.

Synchronous dtype-only UE8M0 `Tensor.to(torch.float32)` has an independent decoding patch; see [validation](docs/archive/TRANSFORMERS_MUSA_UE8M0_TO_FP32_2026-10-11.md) for overload and synchronization limits.

Dynamic block FP8 linear and expert paths decode UE8M0 scales on device. Local MiniMax UE8M0 checkpoint saving and fresh-process restoration are validated with byte-layout patches; see [validation and limits](docs/archive/TRANSFORMERS_MUSA_UE8M0_LAYOUT_2026-10-12.md).

ASR preprocessing preserves plain audio input dictionaries for reuse without copying audio data or changing native generation policy. See [validation and limits](docs/archive/TRANSFORMERS_MUSA_ASR_INPUT_2026-10-12.md).

Explicit Flash-only MUSA SDPA with head_dim=256 can use local FA3 for scoped GQA/AMP forward and backward and prewarmed graph replay. Masks, dropout and nonpositive scales delegate; see [validation limits](docs/archive/TRANSFORMERS_MUSA_SDPA_FUSED_ASSESSMENT_2026-10-12.md).

Native image processors accept exactly representable integer image_mean/image_std values while preserving strict validation and caller containers; see [validation scope](docs/archive/TRANSFORMERS_MUSA_IMAGE_NUMERIC_2026-10-12.md).

The `megatron_bridge` suite includes the Bridge 0.6.2 Self import, checkpoint
validation, and layer-wise Muon patch series. Installed metadata must match the
source checkout. See [Bridge Muon](docs/BRIDGE_MUON.md) for fields, source guards,
and validation limits.

The `torch_ops` suite includes vectorized checkpoint shard/plan metadata
validation, replacing external entrypoint hooks. It is gated to torch and
torch_musa 2.9.0.post1 and supports per-ID disable and uninstall. See
[checkpoint validation](docs/CHECKPOINT_VALIDATION.md) for source audits and tests.
