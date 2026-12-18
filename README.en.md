# training-musa-adaptor

[中文](README.md) · [Documentation](docs/README.md) · [Contributing](CONTRIBUTING.md)

A Python runtime adaptor for running upstream training frameworks on Moore Threads MUSA
GPUs. At framework import time it applies scoped compatibility repairs to selected
functions, methods and initialization boundaries, and chooses suitable compute
implementations at integrated call sites. Keep your existing model, training entry point
and configuration — no forked upstream source tree to maintain.

Adaptations cover selected PyTorch device interfaces and operators, Transformers,
Megatron-Core, Transformer Engine, DeepSpeed, PEFT, LLaMA-Factory, NeMo AutoModel,
Megatron-Bridge and mcore-bridge call sites. **Support is per patch, per software stack and per workload**: see
[capabilities and limits](docs/compatibility.md) and the [per-patch validation
ledger](docs/PATCH_LEDGER.md). Installing this package does not validate every model or
training mode.

On DeepSpeed 0.19.9, v2 BLAS Linear can use MUSA GEMM directly. ZeRO++ skips building the quantizer when every gradient already qualifies for reduce-scatter, and the unfused FP16 optimizer initializes gradients on each parameter’s device. With the torchada translation layer active, workers can select MUSA explicitly with `DS_ACCELERATOR=musa`. See the [DeepSpeed validation records](docs/PATCH_LEDGER.md#deepspeed).

With the adaptor enabled, DeepSpeed 0.20.3 can select MUSA whether torch or DeepSpeed is imported first. Its op builder can compile and load MUSA extensions with mcc. Two S5000 devices passed BF16 training and checkpoint continuation on reduced-size Llama, DeepSeek-V3, Kimi-K2.5, Kimi Linear, GLM-4-MoE and MiniMax-M2 configurations. Each ran ZeRO-3 pretraining, ZeRO-2 LoRA SFT and ZeRO-3 LoRA DPO. AutoTP uses the upstream first-batch input check on this release. [0.20.3 validation record](docs/PATCH_LEDGER.md#deepspeed-0203-续验2026-12-16)

For the first AutoTP batch, the TP source rank sends CPU snapshots of MUSA tensor inputs for the native equality check. The [DeepSpeed training matrix](docs/PATCH_LEDGER.md#deepspeed-模型训练验收2026-12-11) covers two-device BF16 pretraining, LoRA SFT/DPO and checkpoint continuation on reduced-size Llama, DeepSeek-V3, Kimi-K2.5, Kimi Linear, GLM-4-MoE and MiniMax-M2 configurations.

On S5000 with torch_musa 2.13, two-node runs cover Ulysses at 4096 tokens with ZeRO-2 and 8192 tokens with ZeRO-3, plus GLM-4-MoE with TP=4 and EP=4. The vendor TransformerEngine 2.20.2+ce2766ea build passed eager DelayedScaling FP8 Linear training with ZeRO stages 0–3 and two-device ZeRO-2 checkpoint continuation. Six reduced-size models, including Kimi, GLM and MiniMax, also completed full-parameter pretraining and SFT steps with FP8 linears. [Configurations and validation scope](docs/PATCH_LEDGER.md#双节点长上下文与-delayedscaling-fp82026-12-11)

The `multi_modal_hetero` suite activates by default with Megatron-Bridge 0.7.x / Megatron-Core 0.20.x (exclude via `TRAINING_MUSA_ADAPTOR_DISABLE=multi_modal_hetero`), adding Colocated MIMO, WinPlan, ViT-in-PP-Bubble, and async encoder offload without modifying upstream source; see the [multimodal hetero guide](examples/multi_modal_hetero/README.md) and the [suite ledger](docs/PATCH_LEDGER.md#multi-modal-hetero-套件multi_modal_hetero28-项).

## What it does

| Need | Mechanism |
|---|---|
| Existing code uses CUDA-style device interfaces | torchada bridges MUSA with verified device contracts (hard binding — activation fails loudly without it) |
| A framework or operator has a specific MUSA gap | Scoped patches gated by version, device and input; other inputs keep the original path |
| One call site has multiple compute implementations | Capability checks before execution, attention implementation chosen by configuration; execution errors propagate unchanged |
| Investigating or verifying adaptations | Select by suite / patch ID; query status, reasons and the effective configuration |
| Developing, testing and maintaining patches | Explicit registration, lazy loading, ownership protection and bounded undo |

## Automatic activation

No setup is required after installation. PyTorch's installed `torch.backends` entry point
enables the automatic channel at the end of `import torch`. The packaged default
configuration (`config.toml`) is `on-framework`: it waits for an allowlisted import of
ms-swift, Megatron-Bridge or LLaMA-Factory and activates then, as if forced; an empty whitelist is
equivalent to `off`. To control the channel manually, set
`TRAINING_MUSA_ADAPTOR_AUTOLOAD`: `1` forces activation, `0` disables the channel; the
mode names `force` / `off` / `on-framework` are also accepted.

Once activated, the engine watches real import boundaries: preparation hooks run before
a module executes, and target attributes are replaced afterwards. Attribute patches also
complete when a standard framework module first imports PyTorch from its own module
body. Importing `training_musa_adaptor` alone patches nothing. See the
[lifecycle guide](docs/design.md).

A wheel install also drops a `training_musa_adaptor.pth` line into site-packages:
at interpreter startup -- before any import -- it applies setdefault-semantics
environment rules: `CUDA_VISIBLE_DEVICES` translates to `MUSA_VISIBLE_DEVICES`
(no-op when the source or the target is unset; an explicit empty string stays a
real value meaning no visible device); `CUDA_LAUNCH_BLOCKING` and
`PYTORCH_CUDA_ALLOC_CONF` translate to `MUSA_LAUNCH_BLOCKING` and
`PYTORCH_MUSA_ALLOC_CONF` (torch_musa twin implementations); `NCCL_ALGO` /
`NCCL_PROTO` / `NCCL_BUFFSIZE` / `NCCL_CHECK_POINTERS` translate to the
same-name `MCCL_*` knobs (MCCL 2.30.4 is a fork of NCCL 2.30.4; values pass
through verbatim and each consumer parses its own -- the knob names are
singular, no `MCCL_ALGOS` / `MCCL_PROTOS` consumer exists); `MUSA_HOME` is
completed with the canonical prefix when unset; and
`TORCHADA_FORCE_CUDA_AVAILABLE` defaults to `1` so
`torch.cuda.is_available()` reports MUSA visibility and CUDA-only
availability gates (framework accelerator probes, `"cuda" if
torch.cuda.is_available() else "cpu"` device picks) reach the GPU path.
Only names with a verified consumer on both sides are translated (source and
binary string-table audit, 2026-12-07). An explicit value wins -- `0`
restores torchada's native behavior. torch_musa and torchada both read the
environment once, at import time, which is why the translation has to run
before `import torch`. With the automatic channel off
(`TRAINING_MUSA_ADAPTOR_AUTOLOAD=0` or `autoload = "off"`) nothing is set:
the process environment stays stock; when it is on, the MUSA-specific names
written are inert on stacks without a matching consumer -- bootstrap does not
probe for torch_musa.

**Megatron patch provider:** set `megatron_patches = "megatron-musa-titan"` under
`[activation]` in the config file to hand this package's `megatron` suite to the external
megatron-musa-titan adaptor: those patches stay skipped (delegation wins over
`only` / `disable`), and this adaptor arms the provider's own startup switch at
`import torch`. The provider must be on `PYTHONPATH` from process start, otherwise it is
a configuration error. The selection is orthogonal to the activation mode (armed even
when the channel is off) and has no environment override. The default
`megatron_patches = "adaptor"` keeps this package's own adaptation; see the
[configuration reference](docs/configuration.md#启动与冻结).

## Quick start

### 1. Environment and installation

Use Python **3.12+** (the maintained training image uses Python 3.12; the older Python
3.10 image is no longer supported) and preinstall matching MUSA drivers, `torch`,
`torch_musa`, `torchada` (**>= 0.1.112**, an environment-side prerequisite, not a
pyproject dependency) and your target framework. Optional accelerators depend on the
selected path. The only lightweight dependency is `packaging`; the adaptor intentionally
does not install or upgrade the vendor stack. The torchada binding is hard: when it is
missing or too old, activation raises `MusaUnavailable` with install guidance — there is
no native CUDA-compat fallback.

Choose one installation method in your training environment.

- To install from source, run `python3 -m pip install --no-deps .` from the repository root.
- Once a published release is available on [PyPI](https://pypi.org/project/training-musa-adaptor/),
  run `python3 -m pip install training-musa-adaptor` to install the wheel.

Check the installed patch suites and configuration.

```bash
python3 -m training_musa_adaptor list --suites
python3 -m training_musa_adaptor config
```

Development installation uses `--no-deps -e .`: the in-tree PEP 517 build backend
appends the same `.pth` environment bootstrap to the editable wheel, so editable
and wheel installs behave identically at interpreter startup. Setting `PYTHONPATH`
alone still installs neither the autoload entry point nor the `.pth` line (there
is no install for `site` to process); copy `src/training_musa_adaptor.pth` into
site-packages by hand when needed. Use identical software and configuration
across workers.

#### Internal GitLab development wheel (master)

- [Browse the latest wheel build artifacts](https://sh-code.mthreads.com/ai/training-musa-adaptor/-/jobs/artifacts/master/browse?job=build-wheel)
- [Download the latest wheel build artifacts (ZIP)](https://sh-code.mthreads.com/ai/training-musa-adaptor/-/jobs/artifacts/master/download?job=build-wheel)

The links always resolve to the `build-wheel` job of the most recent successful
pipeline on `master`. The download is the artifacts ZIP, not the `.whl` itself:
unpack it, find the wheel — its filename carries the short Git hash — in the
`dist/` directory, and install with `python3 -m pip install --no-deps
dist/<filename>.whl`. These links require access to the internal GitLab project.
Job artifacts have a retention limit (currently 7 days).
The links remain valid beyond that period if the instance retains the artifacts
from the most recent successful pipeline.

### 2. Check a real call site in a fresh process

The following check needs an applicable Transformers version containing Qwen3-VL; it
downloads no model and does not need Megatron. It verifies activation and one
forward/backward pass; broader numerical checks live in the
[RMSNorm tests](tests/integration/test_rms_norm_musa.py).

```bash
export TRAINING_MUSA_ADAPTOR_AUTOLOAD=1
python3 - <<'PY'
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
PY
```

### 3. Launch your existing training command

Run your existing `python` or `torchrun` command in the same environment. Each worker
activates independently. Auto-detected frameworks need no extra settings. For other
entry points, set `TRAINING_MUSA_ADAPTOR_AUTOLOAD=1` to force activation.

`examples/` contains sample launch scripts for Megatron-Core, Megatron-Bridge and ms-swift:
the [Qwen3-30B-A3B MoE pretraining](examples/megatron_core/qwen3_30b_a3b/README.md) example under
`examples/megatron_core/`, the
[Qwen3-VL multimodal](examples/megatron_bridge/qwen3_vl/README.md),
[Qwen3 text SFT](examples/megatron_bridge/qwen3_sft/README.md) and
[Qwen3.5-series](examples/megatron_bridge/qwen35_vl/README.md) examples under
`examples/megatron_bridge/`, and the ms-swift [quick start](examples/ms_swift/README.md)
(video SFT, text CPT / DPO). Each example documents its environment checks, launch steps
and validation boundaries in its README.

See the [AutoModel example](examples/automodel/README.en.md) for the runtime requirements, device check and native VLM training command.

For LLaMA-Factory 0.9.5, see the [quick start](examples/llamafactory/README.md) for installation and single- or multi-GPU recipes, and the [validation guide](examples/llamafactory/VALIDATION.md) for tested configurations and limitations (both in Chinese).

## Configuration

Priority is **built-in defaults < packaged config.toml < user TOML file < environment**;
lists replace rather than merge. Without `TRAINING_MUSA_ADAPTOR_CONFIG`, the packaged
`config.toml` defaults are used — no configuration file is required. Configuration
freezes at the first relevant execution boundary; use a new process for changes.

| Variable | Default | Purpose |
|---|---|---|
| `TRAINING_MUSA_ADAPTOR_AUTOLOAD` | `on-framework` | Detect ms-swift / Megatron-Bridge / LLaMA-Factory (activation on the first hit); `1` forces activation, `0` disables the channel; the mode names `force` / `off` / `on-framework` are also accepted |
| `TRAINING_MUSA_ADAPTOR_CONFIG` | unset | User TOML path that replaces the packaged defaults wholesale; no implicit search |
| `TRAINING_MUSA_ADAPTOR_DISABLE` | empty | Comma-separated patch ID / suite exclusions |

The `only` whitelist is file-only (`[patches]`); nonempty `only` overrides `disable`, and
prerequisites are not implicitly enabled. Both lists are validated. Apart from the three
variables above, any other `TRAINING_MUSA_ADAPTOR_*` name raises an error. For example,
exclude one patch or list the Torch operator adaptations:

```bash
export TRAINING_MUSA_ADAPTOR_DISABLE=transformers.qwen3-vl.text-rms-norm.fused-torch
python3 -m training_musa_adaptor list --suite torch_ops
```

Full fields, suite boundaries, attention policies and priority examples: the
[configuration reference](docs/configuration.md) and the
[commented TOML sample](examples/configs/training-musa-adaptor.toml).

## Diagnostics

```bash
python3 -m training_musa_adaptor list             # all registered patches and targets
python3 -m training_musa_adaptor list --suites    # configurable suites and patch counts
python3 -m training_musa_adaptor config          # effective configuration of this environment
python3 -m training_musa_adaptor report --json   # status of the current CLI process
```

The CLI reports its own process. To confirm behavior inside training, query the actual
worker:

```python
import json
import training_musa_adaptor as tma

print(json.dumps(tma.report(), indent=2, default=str))
```

`applied` means the binding or Hook was installed, not that every input used an
accelerated kernel; `pending` means the target has not been imported; `skipped` means a
gate / configuration / whitelist rejection (reasons included in the report); `failed`
means a factory or application error. Import order, version gates and undo limits:
[lifecycle guide](docs/design.md) and [configuration reference](docs/configuration.md).

## Validation boundaries

Per-patch applicability and validation status live only in the
[per-patch ledger](docs/PATCH_LEDGER.md); overall capabilities, known gaps and stack
records are in [compatibility](docs/compatibility.md). Numerics, gradients, RNG,
communication, recovery, offload and graph behavior each require their own validation.
No in-training hot switching is promised, and some fallbacks involve host copies or
synchronization. For an unpatched comparison, set `TRAINING_MUSA_ADAPTOR_AUTOLOAD=0`
in a fresh process.

The maintained guides are in Chinese: [architecture](docs/design.md),
[testing](docs/testing.md) and [contributing](CONTRIBUTING.md).
License: [LICENSE](LICENSE). Attribution: [NOTICE](NOTICE).
