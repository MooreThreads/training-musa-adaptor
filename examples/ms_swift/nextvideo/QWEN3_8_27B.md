# Qwen3.8-27B：full-SFT、continued-pretrain、DPO

[示例入口](README.md) · [文本数据来源](DATASETS.md)

三个独立脚本均默认使用 `/home/mount/models/Qwen3.8-27B`，通过 ms-swift Megatron 训练。
脚本各自包含环境配置、数据转换、输入检查和训练命令，不调用共享 runner 或数据准备脚本。

| 脚本 | 数据 | 训练范围 |
|---|---|---|
| [run_qwen3_8_27b_full_sft.sh](run_qwen3_8_27b_full_sft.sh) | NeXTVideo 视频问答，32 条 | 语言模型、视觉编码器、投影层全部参数 |
| [run_qwen3_8_27b_continued_pretrain.sh](run_qwen3_8_27b_continued_pretrain.sh) | WikiText-2，默认 256 条非空文本 | 语言模型全部参数，冻结视觉及投影层 |
| [run_qwen3_8_27b_dpo.sh](run_qwen3_8_27b_dpo.sh) | UltraFeedback Binarized，默认 256 个有效偏好对 | policy 语言模型全部参数；reference、视觉及投影层冻结 |

## 模型与后端

本地配置是 `Qwen3_5ForConditionalGeneration`、`model_type=qwen3_5`，包含 64 层 dense
混合注意力 decoder。ms-swift 4.5.3 将 Qwen3.8-27B 注册在 `qwen3_5` loader 下，但使用
`qwen3_8` 模板。因此三个脚本明确设置 **`--model_type qwen3_5 --template qwen3_8`**，
不能将模型类型改成不存在的 `qwen3_8` loader，也不套用 35B-A3B 的 MoE 参数。

默认 8 卡、TP=1、PP=8、CP=1、DP=1，每个 stage 放 8 层，micro batch=1、global batch=8。
采用 BF16、逐层 full recompute、50% optimizer CPU offload、`mcore-bridge`。
本例默认不启用 TP；CPU offload 需要主机内存和锁页内存，DPO 还要加载 reference 权重。
2026-10-20 的视频 full SFT 已完成 4 步并保存 checkpoint，日志峰值显存为 59.97 GiB；
文本 CPT/DPO 也已各完成默认 32 步并保存、正常退出，见下方当前记录。

三个脚本均保留 `TORCHDYNAMO_DISABLE=1` 的既有 eager 配置，
不关闭独立的 Triton/TileLang kernel JIT。Megatron 语言 attention 使用 `flash`，视觉使用
`sdpa`，沿用既有 fusion/overlap 关闭配置。

SFT/DPO 数据没有推理过程，脚本设置 `enable_thinking=false` 和 non-thinking 前缀。
CPT 使用 `pt` 入口、`use_chat_template=false`、`loss_scale=all`，并禁用自动追加的
`ignore_empty_think`，不将纯文本变成助手回答监督。三个任务默认均不 packing，避免小切片
packing 后不足一个 global batch；严格模式下数据或超长样本错误直接暴露。

## 启动

在 `training-musa-adaptor` 根目录执行，三个任务使用同一组设备，应顺序运行：

```bash
bash examples/ms_swift/nextvideo/run_qwen3_8_27b_full_sft.sh
DATA_LIMIT=256 bash examples/ms_swift/nextvideo/run_qwen3_8_27b_continued_pretrain.sh
DATA_LIMIT=256 bash examples/ms_swift/nextvideo/run_qwen3_8_27b_dpo.sh
```

先检查生成命令或数据：

```bash
DRY_RUN=1 bash examples/ms_swift/nextvideo/run_qwen3_8_27b_full_sft.sh
DRY_RUN=1 MAX_STEPS=1 bash examples/ms_swift/nextvideo/run_qwen3_8_27b_dpo.sh
CHECK_ONLY=1 bash examples/ms_swift/nextvideo/run_qwen3_8_27b_full_sft.sh
```

`DRY_RUN=1` 检查模型配置、分片和数据转换，不加载训练权重、不解码视频。
`CHECK_ONLY=1` 做数据检查，SFT 额外解码每个视频的首帧与中间帧，不启动训练。
两者不能同时开启。正常 SFT 启动也会先进行视频解码检查。

短程训练示例（会保存 checkpoint）：

```bash
MAX_STEPS=1 bash examples/ms_swift/nextvideo/run_qwen3_8_27b_full_sft.sh
MAX_STEPS=1 DATA_LIMIT=256 bash examples/ms_swift/nextvideo/run_qwen3_8_27b_continued_pretrain.sh
MAX_STEPS=1 DATA_LIMIT=256 bash examples/ms_swift/nextvideo/run_qwen3_8_27b_dpo.sh
```

## 配置与保存

| 环境变量 | 默认值 / 用途 |
|---|---|
| `MODEL_DIR` | `/home/mount/models/Qwen3.8-27B`，需 HF 格式权重索引及分片 |
| `DATASET_ROOT` | SFT：`/home/mount/sam.chen/datasets/NeXTVideo_subset` |
| `DATA_ROOT` | CPT/DPO：`/home/mount/sam.chen/datasets/ms_swift_preference` |
| `PT_SOURCE` | `$DATA_ROOT/raw/wikitext2-train.parquet` |
| `DPO_SOURCE` | `$DATA_ROOT/raw_hf2/data/train-00000-of-00001.parquet` |
| `DATA_LIMIT` | CPT/DPO：256；DPO 跳过空响应、相同响应、不匹配上下文，并报告数量 |
| `REF_MODEL_DIR` | DPO：默认等于 MODEL_DIR，固定 reference，不随 policy 更新 |
| `BETA` / `RPO_ALPHA` | DPO：0.1 / 0.1，sigmoid DPO 加 RPO 的 SFT 项 |
| `TP` / `PP` | 1 / 8；PP 须整除 64，worker 数须为 TP×PP 的整数倍 |
| `MICRO_BATCH_SIZE` / `GLOBAL_BATCH_SIZE` | 1 / 8；global batch 须为 micro batch×DP 的整数倍 |
| `OPTIMIZER_OFFLOAD_FRACTION` | 0.5 |
| `MAX_LENGTH` / `LEARNING_RATE` | 4096 / 1e-5 |
| `NUM_TRAIN_EPOCHS` / `MAX_STEPS` | 1 / -1；正 MAX_STEPS 映射到 train_iters 和 lr_decay_iters，优先于 epoch |
| `MUSA_VISIBLE_DEVICES` / `NPROC_PER_NODE` | 默认 0–7 / 可见设备列表长度 |
| `MASTER_PORT` | SFT 29571；CPT 29572；DPO 29573 |
| `RUN_ROOT` | SFT：`/home/mount/sam.chen/runs/nextvideo-full-sft`；CPT/DPO：`.../ms-swift-pt` / `.../ms-swift-dpo` |
| `RUN_DIR` | RUN_ROOT 下按模型、时间、进程号生成，不复用旧结果目录 |
| `SAVE_ONLY_MODEL` | true，映射 no_save_optim/no_save_rng；false 保存完整训练状态 |

脚本末尾可追加对应的 Megatron CLI 参数；并行和步数参数优先用上表变量，以保留脚本校验。
缓存位于挂载盘，临时目录位于本地 `/tmp/training-musa-adaptor-${UID}`，可分别覆盖。
输出包含 `train.jsonl`、`train.log` 和 `checkpoints/`。默认保存 MCore 分片权重，最多保留
两个 checkpoint，后续使用 `--mcore_model` 读取，不可直接当作 HF 权重目录。
模型原始权重约 55.6 GB，完整优化器状态和保存峰值需额外空间。

## 当前验证（2026-10-20/21，已完成）

Torch/Torch-MUSA 2.9.0.post1、Transformers 5.16.1、MT-TE 2.13.0+213a232e 下，
原视频 full SFT 完成 4 步，CPT、DPO 各完成 32 步，均保存并正常退出；日志指标、checkpoint 全量有限值、
SFT 语言/视觉/merger 更新和文本任务语言更新/视觉冻结均有抽查证据。[本轮修复记录](../../../docs/archive/SWIFT_NEXTVIDEO_FIX_2026-10-20.md)
包含完整证据路径和限制。

## 历史检查（2026-10-19）

- 本地 18 个权重分片齐全；核对了模型配置、ms-swift 模型注册和 `qwen3_8` 模板。
- 三脚本 Shell / 内嵌 Python 语法、独立 dry-run、真实 Megatron CLI 参数解析通过。
- SFT 32 个视频文件存在且真实解码通过；CPT 256 条、DPO 256 对经本地 processor/template
  编码通过，最长分别为 453 / 2208 tokens，均存在监督 token。
- 当时完成了数据、配置和入口检查，未据此宣称完整训练通过；后续训练结果见上方当前验证。长程收敛与完整状态恢复仍不在本轮范围。
