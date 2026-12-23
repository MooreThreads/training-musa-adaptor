# LLaMA-Factory 0.9.5 配方与验证脚本

日常训练直接使用原版 `llamafactory-cli`。这里的工具在仓库根目录按需运行，不改安装包；请先激活已安装 LF、TMA 和 PyYAML 的独立环境。见[使用指南](../../examples/llamafactory/README.md)与[验证步骤](../../examples/llamafactory/VALIDATION.md)。

## 生成与启动

`LF_ROOT` 指向上游 0.9.5 源码，`MODEL` 指向本地模型，`RUN_ROOT` 是尚不存在的输出目录。只生成配方不需要设备。示例使用 Qwen2 模板；其他模型按使用指南调整。

```bash
LF_ROOT=/path/to/LLaMA-Factory
MODEL=/path/to/Qwen2.5-0.5B-Instruct
RUN_ROOT=/path/to/new-run
python scripts/llamafactory/generate_matrix.py \
  --lf-root "$LF_ROOT" --dataset-dir "$LF_ROOT/data" \
  --model "$MODEL" --run-root "$RUN_ROOT"
```

以下命令**实际训练**，仅在已分配相应设备时运行。每个任务使用新输出目录。`--env` 为环境根目录，`--devices` 数量须等于 `--world-size`。

```bash
bash scripts/llamafactory/run_case.sh --env "$VIRTUAL_ENV" \
  --run-root "$RUN_ROOT" --case cp --world-size 2 --devices 0,1
```

运行器会先清除继承的 `USE_V1`、`FORCE_TORCHRUN` 和 `NPROC_PER_NODE` 设置。上下文并行（`cp`）任务通过 `USE_V1=1` 启用新版训练入口 `llamafactory-cli sft`，其余任务使用默认训练入口 `llamafactory-cli train`。

多卡进程数由 `--world-size` 指定。脚本不会强制指定 DeepSpeed 加速器，调用前请检查已有的 `DS_ACCELERATOR` 设置。

原配方与社区 DeepSpeed `0.19.9` 做过联合验证。另在 [PEFT 0.21.0 的两组环境](../../examples/llamafactory/VALIDATION.md#peft-0210)中验证了社区 DeepSpeed `0.20.3`。Transformers `5.16.1` 和 `5.17.0` 分别搭配 TRL `0.29.1`，各完成 7 项双卡任务，覆盖 ZeRO-2 和 ZeRO-3 的 LoRA SFT、DPO、SFT 续训，以及 ZeRO-2 PPO。DPO 分片续训未验证，SFT 续训后观察到数值差异。其他 DeepSpeed 验证见[独立记录](../../docs/PATCH_LEDGER.md#deepspeed-0203-续验2026-12-16)。

## 选择验证入口

除聚合已有回执外，下列模型检查需分配 MUSA 设备并准备本地数据与权重。命令参数见各脚本 `--help`；回执和模型请写入仓库外新目录。

| 入口 | 用途与边界 |
| --- | --- |
| [compute_audit.py](compute_audit.py) | `run --wheel <本地 wheel>` 调用 LF 训练，记录各 rank 的过滤前实际损失、打包布局、参数更新和量化 / FP8 证据；`aggregate` 在训练结束后聚合。 |
| [packing_parity.py](packing_parity.py) | 通过扰动前段并对比独立后段，检查 neat packing 的隔离性。 |
| [qlora_nf4_musa_probe.py](qlora_nf4_musa_probe.py) | 微型 NF4 基座与 LoRA 更新；不替代完整模型训练和重载。 |
| [forward_check.py](forward_check.py) | 在独立单进程加载训练输出，检查固定输入、奖励和可选参数见证。 |
| [preferences_matrix.py](preferences_matrix.py) | 校验已安装包与传入 wheel，执行 RM、DPO、PPO、SFT 和重载。多卡 DPO 用普通分布式，PPO 才使用 `--deepspeed-z2`。 |
| [ppo_audit_worker.py](ppo_audit_worker.py) | 由偏好训练脚本调用，接受 YAML/JSON 配置及 LF 覆盖参数，合并后必须为 `stage: ppo`。先校验初始 adapter，再记录 policy、critic 与冻结模型的参数切片。不接受裸参数列表；普通 CLI 请用 `llamafactory-cli`。 |
| [interface_smoke.py](interface_smoke.py) | 每次验证一个 CLI、导出或接口任务。API 与 Gradio 仅绑定回环，Web 子进程禁止分享；不代表公网或浏览器端到端验收。 |

可选 PPO 审计工具暂不解析 `adapter_folder`。审计时请让 `adapter_name_or_path` 直接指向包含配置和权重的实际子目录，不另设 `adapter_folder`。此限制不影响 LF 普通训练入口。

训练类接口探针只在单卡 worker 产出指定步数的有限 MUSA 损失、且训练状态记录齐全时通过。仅命令成功记录为 `cli_ok`，不视为设备验证。v1 SFT/RM 逐步检查已记录的 `grad_norm`，允许旧格式缺字段，不允许空值、非数值或非有限值。v1 RM 必须指定成对数据；自定义数据路径及训练产物请使用独立目录。计算审计的 schema 2 需要重新采集，不接受旧版回执。

接口与偏好训练脚本在独立进程组中运行训练。Linux 上在 launcher 存活时跟踪其独立会话 worker，先让 Elastic 自行关闭，必要时对身份一致的本次 worker 使用 pidfd 兜底。已持有 pidfd 时以其退出事件为准，无法读取 `/proc` 不视为退出；无法确认时记录失败，不按进程名或卡号清理。仅覆盖已观察到的后代，不承诺接管外部调度器的作业。

偏好矩阵需一并保留同目录的 `interface_smoke.py` 与 `compute_audit.py`。两个验收入口都要求传入的 wheel 与非 editable 安装的发行清单、运行时目录和文件内容一致，包含启动 `.pth` 和内置配置。此检查不证明包相对源码完整；交付时还要独立比对候选提交中的 Python 模块、声明的包数据及根 `.pth`。
