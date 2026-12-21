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
和 `FinetuneRecipeForVLM`。通信后端可选 `torch` 或 `deepep`，专家计算后端可通过 `--experts-backend` 或
YAML 中的 `model.backend.experts` 指定（默认 `torch_mm`）；命令行参数必须与 YAML 中已指定的值一致。
以下示例用单进程预检四卡 DeepEP 配方，检查参数和待启用的补丁。

```bash
MOE_SCRIPT=/path/to/training-musa-adaptor/examples/automodel/run_moe.sh
args=(--config /path/to/moe_recipe.yaml --dispatcher deepep
      --experts-backend torch_mm --distributed.ep_size 4
      --step_scheduler.max_steps 5)
NPROC_PER_NODE=4 bash "$MOE_SCRIPT" "${args[@]}" --preflight
```

确认输出 `PREFLIGHT_OK` 后，在同一 Bash 会话中启动四卡训练。预检不会运行训练或验证设备通信。

```bash
NPROC_PER_NODE=4 bash "$MOE_SCRIPT" "${args[@]}"
```

[moe_worker.py](moe_worker.py) 使用 [_moe_recipe.py](_moe_recipe.py) 校验配方，支持关闭、`full` 和 `selective`
激活检查点，拒绝 TE、FP8/NVFP4/MXFP8、`nccl_ep`、多机、TP/PP/CP 大于 1 或 `ep_size` 无法整除进程数等组合，
并在模型构造后核验路由专家实现与 16 字节 BF16 对齐。使用 `torch` 时会额外注册专家偏置补丁，使用 `deepep` 时
会在正式训练前核对 DeepEP 补丁是否生效。启用 AutoModel 公共 MoE 补丁后，EP=1 的原生 MoE 即使省略 `experts`
也会检查非量化基座（已识别配置在工厂入口检查，未知配置在首层原生 MoE 初始化前检查）；默认 Dense 与纯 HF 模型
沿用各自精度规则，显式指定 `torch_mm` / `gmm` 或分布式 MoE 仍严格检查。可用 `PYTHON` 指定解释器，启动器会设置
`PYTHON_EXEC` 和 `PYTHONSAFEPATH=1`，避免 worker 误用其他解释器或从工作目录加载同名模块。

### 按需启用离线 MATE 分组 GEMM

如需在 BF16 前向与输入梯度路径启用离线 MATE 分组 GEMM（底层调用 `mate-mubin` 预编译核，仅限 `experts="torch_mm"`），
可在上方命令中追加 `--mate-grouped-mm`，或在自定义脚本中按需挂载外部补丁对 `grouped_gemm_mate.PATCHES`。
仅直接挂载外部补丁时，缺少 `mate >=0.2.8,<0.2.9` 或本地 `gemm` 资产不完整会自动跳过并保留原生 `torch._grouped_mm`
（运行期低于 MP31 或窗口外输入亦透传原生）；显式传入 `--mate-grouped-mm` 或调用 `require_mate_patches()` 时，
补丁未生效会在模型构造前报错并提示安装包版本或离线缓存路径，移除该开关即可回到原生实现。
只读 `$HOME` 环境下，[moe_worker.py](moe_worker.py) 会自动为 Triton、Inductor 与 TileLang（及开启 MATE 时的
`MATE_WORKSPACE_BASE`）提供可写本地默认缓存并保留已有环境变量覆盖，开启 `--mate-grouped-mm` 时强制设置
`MATE_MUBIN_NO_DOWNLOAD=1`。

## Frontier 模型示例

下列链接需要内部 GitLab 访问权限，运行上述原生示例无需访问 Frontier。模型裁剪、权重准备及模型专用补丁见
[Frontier 统一训练入口](https://sh-code.mthreads.com/ai/musa-frontier/-/blob/master/scripts/README.md)
和 [Kimi K3.1 Pro 模型示例](https://sh-code.mthreads.com/ai/musa-frontier/-/blob/master/docs/kimi_k31.md)。
使用 Frontier 时，配套版本以其源码锁为准。
