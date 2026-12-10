# 在 MUSA 上运行 NeMo AutoModel

TMA 按已审查的包版本（`nemo-automodel >=0.8,<0.9`、`torch-musa >=2.13,<2.14`）和目标接口启用补丁。每个 worker 应使用相同的配套环境。训练源码的 commit 由 Frontier 单独锁定。

## 验证设备适配

下面的最小示例验证根 hook 和 RNG 补丁。将配置保存为 `rng-only.toml`，在同一目录启动新进程。
训练时可将 `only` 设为 `["automodel"]` 选择整套内置补丁；按 ID 选择时须列出根 hook 及所需前置补丁。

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

根 hook 在可见 MUSA 设备上检查实际导入边界，把 CUDA 可用性的管理交给 TorchAda。
`TORCHADA_DISABLE_OP_OVERRIDE_multinomial=1` 单独关闭 TorchAda 的 multinomial 替换，
使采样沿用原生 RNG 路径。输出列出了本进程已经生效的补丁。
需要额外登记项目补丁时，见[外部补丁注册 API](../../docs/configuration.md#automodel-外部补丁)。

## 启动原生 VLM 训练

在与 TMA、TorchAda 和AutoModel 版本匹配的 MUSA 环境中运行。选用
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

对单机 BF16 FSDP2 MoE 原生 YAML（支持 `TrainFinetuneRecipeForNextTokenPrediction` 与
`FinetuneRecipeForVLM`，`dispatcher="torch"` 或 `"deepep"`；需安装 `PyYAML`，正式运行 NeMo AutoModel 需 Python `>= 3.11`），可使用同目录的
[run_moe.sh](run_moe.sh) 与 [moe_worker.py](moe_worker.py)：

```bash
# 先单进程预检配方准入与待激活补丁（不启动多卡训练）
NPROC_PER_NODE=4 bash /path/to/training-musa-adaptor/examples/automodel/run_moe.sh \
    --config /path/to/moe_recipe.yaml --dispatcher deepep --preflight

# 正式单机 4 卡启动（通过 --dispatcher 或 YAML 内的 model.backend.dispatcher 选择 torch / deepep）
NPROC_PER_NODE=4 bash /path/to/training-musa-adaptor/examples/automodel/run_moe.sh \
    --config /path/to/moe_recipe.yaml --dispatcher deepep \
    --distributed.ep_size 4 --model.backend.experts torch_mm \
    --step_scheduler.max_steps 5
```

脚本在每个 worker 导入 `nemo_automodel` 之前依次完成：

1. 通过同目录 [_moe_recipe.py](_moe_recipe.py) 的 `validate_moe_recipe` 校验单机 BF16 MoE 准入（拒绝 TE、FP8/NVFP4/MXFP8、`nccl_ep`、多机或 TP/PP/CP > 1、`ep_size` 不整除等不支持组合），构造后由 `training_musa_adaptor.backends.automodel_moe` 执行运行时路由专家核验；
2. 冻结并安装[内置 AutoModel 套件](automodel.toml)：`dispatcher="torch"` 时额外以 `automodel` suite 挂载按需外部补丁 `automodel.moe.public-torch-bias-edges`（无偏置模型零开销透传，含可训练专家 bias 时自动补齐空路由零边）；`dispatcher="deepep"` 时通过 `deepep.require_deepep_patches()` 校验当前 `deep_ep` 所需的全部 DeepEP 补丁；
3. 显式导出 `PYTHON_EXEC` 与 `PYTHONSAFEPATH=1`，避免宿主环境变量覆盖 `--python` / `PYTHON` 或将工作目录注入 `sys.path[0]`。

## Frontier 模型示例

模型裁剪、权重准备及模型专用补丁见
[Frontier 统一训练入口](https://sh-code.mthreads.com/ai/musa-frontier/-/blob/master/scripts/README.md)
和 [Kimi K3.1 Pro 模型示例](https://sh-code.mthreads.com/ai/musa-frontier/-/blob/master/docs/kimi_k31.md)。
使用 Frontier 时，配套版本以其源码锁为准。
