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

A follow-up adds a bounded local MATE bridge for ordinary FA2 calls, exact ViTMAE double-noise sorting, MUSA checkpoint RNG preservation, SGLang/Triton constexpr compatibility, and GLM5 Next mask-index promotion. The [kernel assessment and remaining-work guide](docs/TRANSFORMERS_LOCAL_KERNEL_ASSESSMENT_2026-09-28.md) includes measured TransformerEngine behavior. Nonzero FA2 dropout and paged KV-cache integration remain outside the bridge; no Hub build is supplied.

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
