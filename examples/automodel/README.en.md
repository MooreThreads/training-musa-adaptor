# Run NeMo AutoModel on MUSA

[Project home](../../README.en.md) · [中文](README.md) · [VLM training](#launch-the-native-vlm-recipe) · [MoE training](#launch-a-single-node-moe-recipe)

TMA checks the reviewed package ranges (`nemo-automodel >=0.8,<0.9`, `torch-musa >=2.13,<2.14`) and the bound callables. Use the same compatible environment on every worker. AutoModel does not trigger automatic activation by default. The examples install patches explicitly in each worker.

## Install TMA and check device visibility

Install TMA from [PyPI](https://pypi.org/project/training-musa-adaptor/) in a MUSA environment with TorchAda and AutoModel.
Get a checkout of this repository for [run_vlm.sh](run_vlm.sh) and [run_moe.sh](run_moe.sh).
Replace the example paths with absolute paths on your machine.

```bash
pip install training-musa-adaptor
python3 - <<'PY'
import torch
print(torch.musa.is_available(), torch.musa.device_count())
PY
```

Expect `True` and the visible device count. This only checks that PyTorch can see the devices.
Both launchers set `TORCHADA_DISABLE_OP_OVERRIDE_multinomial=1` to keep sampling on the native RNG path.
For custom patches, see the [external patch registration API](../../docs/configuration.md#automodel-外部补丁).

## Launch the native VLM recipe

Use a MUSA environment with compatible TMA and TorchAda installations and a compatible AutoModel release.
Choose a native YAML with `recipe: FinetuneRecipeForVLM` and provide the model, processor and dataset
it references. For example, upstream's `examples/vlm_finetune/qwen2_5/qwen2_5_vl_3b_rdr.yaml`
uses Qwen2.5-VL and RDR data. Launch from a writable working directory outside the source tree
so the recipe can write its logs and checkpoints there.

```bash
NPROC_PER_NODE=1 bash /path/to/training-musa-adaptor/examples/automodel/run_vlm.sh \
    --config /path/to/recipe.yaml \
    --step_scheduler.global_batch_size 1 --step_scheduler.max_steps 1
```

`NPROC_PER_NODE` defaults to one. Adjust the global batch size for your topology when using more devices.
Set `PYTHON` to select a Python interpreter. The script launches torchrun on one host.
Each worker installs the [built-in AutoModel suite](automodel.toml) before importing the upstream recipe,
checks the device root hook, and passes the YAML and dotted overrides to the native argument parser.
Check the update count, loss and grad norm in the training log. The root hook verifies device binding at the framework import boundary.

The script completed one AdamW update on a single S5000 with Torch 2.13.0.post1, a reduced, randomly initialized Qwen2.5-VL model and real MedPix image–text data. Eager attention can run without the optional Transformer Engine package. If the recipe import fails inside that package, use a compatible TE build or a separate environment with only the dependencies your recipe needs.

## Launch a single-node MoE recipe

Use Python ≥ 3.11, PyYAML and a single-node BF16 FSDP2 MoE recipe for `TrainFinetuneRecipeForNextTokenPrediction`
or `FinetuneRecipeForVLM`. Choose `torch` or `deepep` for the dispatcher and set the experts backend via
`--experts-backend` or `model.backend.experts` in the YAML (`torch_mm` by default); CLI flags must match any
values already set in the YAML. This example uses one process to check the configuration and pending patches
for a four-device DeepEP run.

```bash
MOE_SCRIPT=/path/to/training-musa-adaptor/examples/automodel/run_moe.sh
args=(--config /path/to/moe_recipe.yaml --dispatcher deepep
      --experts-backend torch_mm --distributed.ep_size 4
      --step_scheduler.max_steps 5)
NPROC_PER_NODE=4 bash "$MOE_SCRIPT" "${args[@]}" --preflight
```

After `PREFLIGHT_OK`, run the following command in the same Bash session. The preflight skips training and device communication.

```bash
NPROC_PER_NODE=4 bash "$MOE_SCRIPT" "${args[@]}"
```

[moe_worker.py](moe_worker.py) uses [_moe_recipe.py](_moe_recipe.py) to allow disabled, `full` and `selective`
activation checkpointing while rejecting TE, FP8/NVFP4/MXFP8, `nccl_ep`, multiple nodes, TP/PP/CP greater than one,
and `ep_size` values that do not divide the world size, and checks routed expert modules and 16-byte BF16 alignment
after model construction. The `torch` path registers an extra expert bias patch; the `deepep` path checks that the
required DeepEP patches applied before training. With the public AutoModel MoE patches, native MoE models require a
nonquantized base even at EP=1 with omitted `experts` (checked at factory entry for recognized configurations or
before the first native MoE layer initializes), while default dense and HF-only models retain their own precision
rules and explicit `torch_mm` / `gmm` mappings or distributed MoE builds remain strict. Set `PYTHON` to select an
interpreter. The launcher sets `PYTHON_EXEC` and `PYTHONSAFEPATH=1` to keep workers on that interpreter and avoid
loading modules from the working directory.

### Optional offline MATE grouped GEMM

To opt into offline MATE grouped GEMM (backed by prebuilt `mate-mubin` kernels, `experts="torch_mm"` only) for BF16
forward and input-gradient execution, append `--mate-grouped-mm` to the command above or mount the external
`grouped_gemm_mate.PATCHES` pair in custom scripts. When mounted directly, missing `mate >=0.2.8,<0.2.9` or incomplete
local `gemm` artifacts skip both patches cleanly and retain native `torch._grouped_mm` (pre-MP31 devices and
out-of-window inputs also pass through to native). Passing `--mate-grouped-mm` or calling `require_mate_patches()`
raises an error before model construction if required patches are inactive, reporting the required package version or
local cache path; omit the flag to return to the native implementation. On read-only `$HOME` systems,
[moe_worker.py](moe_worker.py) supplies writable local defaults for Triton, Inductor, and TileLang caches (plus
`MATE_WORKSPACE_BASE` when MATE is enabled) while preserving explicit overrides, and forces `MATE_MUBIN_NO_DOWNLOAD=1`
when `--mate-grouped-mm` is set.

## Frontier model examples

The native examples above run independently of Frontier. The following links require internal GitLab access. For model cropping, weight preparation and model-specific patches, see the
[Frontier launcher](https://sh-code.mthreads.com/ai/musa-frontier/-/blob/master/scripts/README.md)
and the [Kimi K3.1 Pro example](https://sh-code.mthreads.com/ai/musa-frontier/-/blob/master/docs/kimi_k31.md).
Frontier pins the companion versions in its source lock.
