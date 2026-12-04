# Run NeMo AutoModel on MUSA

TMA checks the reviewed package ranges (`nemo-automodel >=0.8,<0.9`, `torch-musa >=2.13,<2.14`) and the bound callables. Use the same compatible environment on every worker. Frontier pins the training checkout separately.

## Verify device adaptation

This example checks the root hook and the RNG patch. Save the configuration as `rng-only.toml`
and start a fresh process in the same directory. For training, use `only = ["automodel"]` to
select the full built-in suite. When selecting individual IDs, include the root hook and the
prerequisites of the selected patches.

```toml
[patches]
only = ["automodel.import-boundary.device-compat", "automodel.rng.seed.musa"]
```

```bash
export TRAINING_MUSA_ADAPTOR_AUTOLOAD=0
export TORCHADA_DISABLE_OP_OVERRIDE_multinomial=1
export PYTHONDONTWRITEBYTECODE=1
python3 - <<'PYTHON'
import training_musa_adaptor as tma
from training_musa_adaptor.patches import automodel

automodel.install(config_path="rng-only.toml")
from nemo_automodel.shared import rng

assert tma.is_applied("automodel.rng.seed.musa")
print([row["id"] for row in tma.report()["patches"] if row["status"] == "applied"])
PYTHON
```

With a visible MUSA device, the root hook checks the import boundary and leaves CUDA availability
under TorchAda's control. Separately, `TORCHADA_DISABLE_OP_OVERRIDE_multinomial=1` disables
TorchAda's multinomial override so sampling uses the native RNG path. The output lists the applied patches in the current process. Projects with additional
patches can use the [external patch registration API](../../docs/configuration.md#automodel-外部补丁).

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

## Frontier model examples

For model cropping, weight preparation and model-specific patches, see the
[Frontier launcher](https://sh-code.mthreads.com/ai/musa-frontier/-/blob/master/scripts/README.md)
and the [Kimi K3.1 Pro example](https://sh-code.mthreads.com/ai/musa-frontier/-/blob/master/docs/kimi_k31.md).
Frontier pins the companion versions in its source lock.
