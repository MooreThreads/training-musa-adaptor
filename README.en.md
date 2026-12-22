# Training MUSA Adaptor (TMA)

[中文](README.md) · [PyPI](https://pypi.org/project/training-musa-adaptor/) · [Preview wheels](https://github.com/MooreThreads/training-musa-adaptor/actions/workflows/preview-wheel.yml) · [Docs and examples](docs/README.md) · [Contributing](CONTRIBUTING.md)

**Run your existing CUDA training scripts on Moore Threads MUSA GPUs.** TMA adapts Megatron-Bridge, ms-swift, LLaMA-Factory and other open-source frameworks at runtime without changing their source code.

Our goal is to make upstream training scripts work out of the box and reduce the cost of switching hardware. Reuse your model, data and training configuration to compare loss and gradients across CUDA and MUSA. See the [500-step Wan2.1-14B comparison on S5000 and H20](examples/megatron_bridge/wan21/ACCURACY.md).

## Quick start

**1. Install TMA in your training environment.** We recommend a TrainingSuite development image with Python 3.12, PyTorch, `torch_musa` and `torchada` (≥ 0.1.112). Check that a MUSA GPU is available and install your training framework first. TMA leaves these dependencies to your environment.

```bash
pip install training-musa-adaptor
```

**2. Run the framework’s own script.** By default, importing Megatron-Bridge, ms-swift or LLaMA-Factory activates TMA automatically. Keep your usual launch command and Python code.

For example, with ms-swift 4.5.3 installed, run the [single-GPU LoRA script](https://github.com/modelscope/ms-swift/blob/v4.5.3/examples/train/lora_sft.sh) from the ms-swift source root. The first run needs access to Qwen2.5-7B-Instruct and the sample datasets, either online or in your local cache.

```bash
bash examples/train/lora_sft.sh
```

TMA maps the script’s `CUDA_VISIBLE_DEVICES=0` to `MUSA_VISIBLE_DEVICES=0` if unset. For a smaller first run, try [three steps with LLaMA-Factory on one GPU](examples/llamafactory/README.md).

## Frameworks and versions

| Framework | Main patch version range | Examples and results |
|---|---|---|
| Megatron-Bridge | `>=0.4.2,<0.8` | [Qwen3-VL multimodal training](examples/megatron_bridge/qwen3_vl/README.md) |
| ms-swift | `>=4.0,<4.7` | [Video fine-tuning, text pretraining and DPO](examples/ms_swift/README.md) |
| LLaMA-Factory | `>=0.9.5,<0.9.6` · `torch_musa 2.13.x` | [Single- and multi-GPU fine-tuning](examples/llamafactory/README.md) |
| NeMo AutoModel | `>=0.8,<0.9` · `torch_musa 2.13.x` | [VLM and MoE launchers](examples/automodel/README.en.md) |
| DeepSpeed | `>=0.19.3,<0.21` | [ZeRO training and checkpoint recovery](docs/PATCH_LEDGER.md#deepspeed-0203-续验2026-12-16) |

Individual patches may have narrower requirements. Check [compatibility](docs/compatibility.md) for tested models, precision and parallel configurations.
For standalone DeepSpeed, Megatron-Core or Transformers, set `TRAINING_MUSA_ADAPTOR_AUTOLOAD=1` before launch to force activation. Set it to `0` to disable automatic loading. Start a fresh process after changes. See [configuration](docs/configuration.md) and [troubleshooting](docs/troubleshooting.md). Most detailed guides are in Chinese.

## How TMA works

**Environment variables.** By default, at Python startup TMA copies the following values from your shell into the process environment. Existing MUSA or MCCL values take precedence. The parent shell stays unchanged.

| CUDA / NCCL | MUSA / MCCL |
|---|---|
| `CUDA_VISIBLE_DEVICES` | `MUSA_VISIBLE_DEVICES` |
| `CUDA_LAUNCH_BLOCKING` | `MUSA_LAUNCH_BLOCKING` |
| `PYTORCH_CUDA_ALLOC_CONF` | `PYTORCH_MUSA_ALLOC_CONF` |
| `NCCL_ALGO` | `MCCL_ALGO` |
| `NCCL_PROTO` | `MCCL_PROTO` |
| `NCCL_BUFFSIZE` | `MCCL_BUFFSIZE` |
| `NCCL_CHECK_POINTERS` | `MCCL_CHECK_POINTERS` |

**On-demand patches.** TMA applies patches as the relevant modules load. Each patch has its own ID and can be disabled individually. TMA checks each patch’s declared version gates and runtime requirements before applying it.

**Automatic operator selection.** TMA integrates MUSA operator libraries across frameworks. For example, supported attention calls share a dispatcher that checks input dtype, layout and backend capabilities before choosing an implementation such as muDNN or MATE.

## Adapting another framework

Start with the full upstream test suite on MUSA. Group failures by root cause, write a focused patch for each reproducible compatibility issue and rerun the original tests. Check numerical results and checkpoint recovery in real training runs. Track skipped and unrun tests separately. Follow the [testing and adaptation guide](docs/testing.md#适配一个上游框架) to get started.

[MIT license](LICENSE) · [Attribution](NOTICE)
