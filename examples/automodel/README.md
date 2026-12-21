# 在 MUSA 上运行 NeMo AutoModel

[项目首页](../../README.md) · [English](README.en.md) · [单卡 VLM 训练](#启动原生-vlm-训练) · [单机 MoE 训练](#启动单机原生-moe--deepep-训练)

TMA 按已审查的包版本（`nemo-automodel >=0.8,<0.9`、`torch-musa >=2.13,<2.14`）和目标接口启用补丁。每个 worker 应使用相同的配套环境。AutoModel 不在默认自动识别列表中，下方脚本会在各 worker 内显式安装补丁。

## 安装并检查设备

在已配好 TorchAda 和 AutoModel 的 MUSA 环境中从 [PyPI](https://pypi.org/project/training-musa-adaptor/) 安装 TMA。
请另备本仓库的源码，直接运行 [run_vlm.sh](run_vlm.sh) 或 [run_moe.sh](run_moe.sh)，将示例路径替换为本地绝对路径。

```bash
pip install training-musa-adaptor
python3 - <<'PY'
import torch
print(torch.musa.is_available(), torch.musa.device_count())
PY
```

预期输出 `True` 和可见设备数。此检查只确认 PyTorch 能看到设备。两个启动脚本都会设置
`TORCHADA_DISABLE_OP_OVERRIDE_multinomial=1`，让采样沿用原生 RNG 路径。
如需在脚本中集成自己的补丁，见[外部补丁注册 API](../../docs/configuration.md#automodel-外部补丁)。

## 启动原生 VLM 训练

在与 TMA、TorchAda 和 AutoModel 版本匹配的 MUSA 环境中运行。选用
`recipe: FinetuneRecipeForVLM` 的原生 YAML，准备其中指定的模型、processor 和数据集。
例如上游的 `examples/vlm_finetune/qwen2_5/qwen2_5_vl_3b_rdr.yaml` 使用 Qwen2.5-VL 与 RDR 数据。
从源码树外的可写工作目录启动，便于保存 recipe 的日志和 checkpoint。

```bash
NPROC_PER_NODE=1 bash /path/to/training-musa-adaptor/examples/automodel/run_vlm.sh \
    --config /path/to/recipe.yaml \
    --step_scheduler.global_batch_size 1 --step_scheduler.max_steps 1
```

`NPROC_PER_NODE` 默认 1，多卡时按拓扑调整全局 batch。可用 `PYTHON` 指定训练环境的解释器。
脚本在单机启动 torchrun，每个 worker 先安装[内置 AutoModel 套件](automodel.toml)，
再导入上游 recipe，核对设备根补丁，并把 YAML 与点号覆盖参数交给原生参数解析器。
根据训练日志核对更新数、loss 和 grad norm。根 hook 成功只说明设备绑定与源码检查通过。

此脚本已在单张 S5000、Torch 2.13.0.post1 上完成裁剪 Qwen2.5-VL、随机初始化、真实 MedPix 图文的一次 AdamW 更新。使用 eager 注意力时可以省略可选依赖 Transformer Engine。如果 recipe 导入在该包内失败，请使用兼容的 TE 构建，或在独立环境中仅安装该 recipe 所需的依赖。

## 启动单机原生 MoE / DeepEP 训练

准备 Python ≥ 3.11、PyYAML 和单机 BF16 FSDP2 MoE 配方。支持 `TrainFinetuneRecipeForNextTokenPrediction`
和 `FinetuneRecipeForVLM`。可选 `torch` 或 `deepep`，命令行的 `--dispatcher` 必须与 YAML 中已指定的值一致。
以下示例用单进程预检四卡 DeepEP 配方，检查参数和待启用的补丁。

```bash
MOE_SCRIPT=/path/to/training-musa-adaptor/examples/automodel/run_moe.sh
args=(--config /path/to/moe_recipe.yaml --dispatcher deepep
      --distributed.ep_size 4 --model.backend.experts torch_mm
      --step_scheduler.max_steps 5)
NPROC_PER_NODE=4 bash "$MOE_SCRIPT" "${args[@]}" --preflight
```

确认输出 `PREFLIGHT_OK` 后，在同一 Bash 会话中启动四卡训练。预检不会运行训练或验证设备通信。

```bash
NPROC_PER_NODE=4 bash "$MOE_SCRIPT" "${args[@]}"
```

[moe_worker.py](moe_worker.py) 使用 [_moe_recipe.py](_moe_recipe.py) 校验配方，拒绝 TE、FP8/NVFP4/MXFP8、
`nccl_ep`、多机、TP/PP/CP 大于 1 或 `ep_size` 无法整除进程数等组合。使用 `torch` 时会额外注册专家偏置补丁，
使用 `deepep` 时会在正式训练前核对 DeepEP 补丁是否生效。可用 `PYTHON` 指定解释器，启动器会设置
`PYTHON_EXEC` 和 `PYTHONSAFEPATH=1`，避免 worker 误用其他解释器或从工作目录加载同名模块。

## Frontier 模型示例

下列链接需要内部 GitLab 访问权限，运行上述原生示例无需访问 Frontier。模型裁剪、权重准备及模型专用补丁见
[Frontier 统一训练入口](https://sh-code.mthreads.com/ai/musa-frontier/-/blob/master/scripts/README.md)
和 [Kimi K3.1 Pro 模型示例](https://sh-code.mthreads.com/ai/musa-frontier/-/blob/master/docs/kimi_k31.md)。
使用 Frontier 时，配套版本以其源码锁为准。
