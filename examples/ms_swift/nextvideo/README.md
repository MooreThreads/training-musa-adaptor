# ms-swift NeXTVideo 全参数 SFT

[项目首页](../../../README.md) · [视频导入排障](../../../docs/troubleshooting.md)

Qwen3.8-27B 的三个独立 Megatron 脚本见 [Qwen3.8-27B 使用说明](QWEN3_8_27B.md)，
默认 TP=1、PP=8，包含各自的数据转换；训练验收状态单独记录。

在单机 MUSA 上使用 ms-swift：**Qwen3.5-9B 走 Trainer + DeepSpeed ZeRO-3，
Qwen3-VL-32B-Instruct 和 Qwen3.5-35B-A3B 走 Megatron**。三个脚本均为 `tuner_type=full`，语言模型、视觉编码器和
投影层均不冻结，共用视频数据转换流程；启动参数和 checkpoint 格式按后端分别配置。

| 文件 | 用途 |
|---|---|
| [run_qwen3_5_9b_full_sft.sh](run_qwen3_5_9b_full_sft.sh) | Qwen3.5-9B，Trainer + ZeRO-3，无 TP |
| [run_qwen3_vl_32b_full_sft.sh](run_qwen3_vl_32b_full_sft.sh) | Qwen3-VL-32B，Megatron，默认 TP=1 / PP=8 |
| [run_qwen3_5_35b_a3b_full_sft.sh](run_qwen3_5_35b_a3b_full_sft.sh) | Qwen3.5-35B-A3B MoE，TP=1 / PP=8 / EP=1 |
| [train_sft.py](train_sft.py) | 9B 的 ms-swift Trainer 入口；正常训练返回后同步设备并销毁通信组 |
| [prepare_dataset.py](prepare_dataset.py) | 转换本地标注、检查视频路径，可执行 CPU 解码检查 |
| [check_video_pipeline.py](check_video_pipeline.py) | 在真实 Trainer 导入上下文验证视频模板编码，不加载模型权重 |
| [VIDEO_DEPENDENCIES.md](VIDEO_DEPENDENCIES.md) | 当前 Torch 2.9 镜像的 TorchCodec/FFmpeg 手动安装与验证 |
| [run_*_continued_pretrain.sh](run_qwen3_5_9b_continued_pretrain.sh) | 三个模型的文本 continued-pretrain |
| [run_*_dpo.sh](run_qwen3_5_9b_dpo.sh) | 三个模型的文本 DPO |
| [prepare_text_data.py](prepare_text_data.py) | 固定 revision 数据集切片与 DPO 格式转换 |
| [DATASETS.md](DATASETS.md) | 数据来源、revision、许可证和本地路径 |

## 模型和数据

| 模型 | 默认权重目录 | 后端 |
|---|---|---|
| `qwen3_5` | `/home/mount/sam.chen/models/Qwen3.5-9B` | `trainer` |
| `qwen3_vl` | `/home/mount/models/Qwen3-VL-32B-Instruct` | `megatron` |
| `qwen3_5_moe` | `/home/mount/models/Qwen3.5-35B-A3B` | `megatron` |

每个脚本固定对应模型类型和训练后端，不再通过 MODEL / BACKEND 分支选择。
可用 `MODEL_DIR` 覆盖同结构的模型路径；其他模型结构需独立核对。

默认数据目录为 `/home/mount/sam.chen/datasets/NeXTVideo_subset`。已检查其中
`train.jsonl` 的 32 条视频问答及对应的 32 个视频文件。原标注的 `messages[].content`
是内容块，`video` 是相对于数据目录的路径；转换器保留问答内容和顺序，将视频块转换为
`<video>`，生成 `messages` 字符串与 `videos` 绝对路径列表，不修改原文件、不复制视频。
遇到缺失文件或未知内容块直接失败。

## 安装视频依赖

训练解释器需已安装本项目、ms-swift 和匹配的 torch/torch_musa。Trainer 后端需要 DeepSpeed；
Megatron 后端需要 Megatron-Core、厂商 TransformerEngine、mcore-bridge 和 TensorBoard。
2026-10-15/16 历史验收对应 ms-swift 4.5.3、Megatron-Core 0.16.1、MT-TE 2.0.0+b260a55d、
mcore-bridge 1.6.5。此处使用 `bridge_backend=mcore-bridge`，不是 `megatron-bridge`；
当前 ms-swift 的后者入口明确不支持多模态训练。
自动加载需要安装本项目的 `torch.backends` entry point，仅添加源码到 `PYTHONPATH` 不够。

当前 torch/torch_musa **2.9.0.post1** 镜像选用 **CPU 版 TorchCodec 0.8.1**，
系统 FFmpeg 4.4.2 已通过共享库加载和视频解码验证。此前 torch 2.7.1.post1 环境使用的
0.3.0 保留为历史记录，不作为当前安装版本。

在 Debian/Ubuntu 镜像内安装（已有正常 FFmpeg 可跳过系统安装）：

```bash
apt-get update
apt-get install -y --no-install-recommends ffmpeg
python3 -m pip install --force-reinstall --no-cache-dir --no-deps \
  --only-binary=:all: --index-url https://pypi.org/simple 'torchcodec==0.8.1'
```

`--no-deps` 保留厂商 Torch；FFmpeg 需有 libavcodec/libavformat/libavutil 等共享库，
只有静态可执行文件不足以满足 TorchCodec。详细步骤、官方兼容表、校验和与验证命令见
[视频依赖手动安装指导](VIDEO_DEPENDENCIES.md)。

本镜像使用 `qwen-vl-utils==0.0.14`，脚本固定 `FORCE_QWENVL_VIDEO_READER=torchcodec`。
TorchCodec 0.9 起默认跟随设备；TE 将默认设备报告为 MUSA，而当前 Qwen reader 没有
显式传入 decoder device。这会先触发 `Unsupported device: musa:<rank>`，回退后又报
`KeyError: video_fps`。0.8.1 默认 CPU，已验证在实际 Trainer 导入上下文中正常编码。

训练输出和 HF/ModelScope 缓存默认放在挂载盘；`TMPDIR` 默认使用本地
`/tmp/training-musa-adaptor-${UID}`，避免 multiprocessing 退出时出现 NFS `.nfs* resource busy`。
已有环境变量可覆盖位置，临时目录应保持在本地文件系统。
训练前检查输出文件系统容量；9B / 32B 的单份模型权重约为 19.3 GB / 66.7 GB，
完整优化器状态还会增加占用。本轮依赖安装与训练结果见文末验证记录。

## 运行

以下命令从本仓库根目录执行，脚本启动前会切换到示例目录，避免工作区中未安装的
`torchada/` 同名目录被识别为空命名空间包。

先查看命令和转换结果（不导入训练框架、不解码、不加载权重）：

```bash
DRY_RUN=1 bash examples/ms_swift/nextvideo/run_qwen3_5_9b_full_sft.sh
DRY_RUN=1 bash examples/ms_swift/nextvideo/run_qwen3_vl_32b_full_sft.sh
DRY_RUN=1 bash examples/ms_swift/nextvideo/run_qwen3_5_35b_a3b_full_sft.sh
```

安装解码依赖后，检查全部视频的首帧和中间帧；此模式不加载权重：

```bash
CHECK_ONLY=1 bash examples/ms_swift/nextvideo/run_qwen3_5_9b_full_sft.sh
```

随后在与 worker 相同的导入上下文检查模板编码；显式 CPU 首帧检查不能代替这一步：

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python3 examples/ms_swift/nextvideo/check_video_pipeline.py
```

该命令只加载 tokenizer/processor；当前 32 个样本均已通过，未在此步骤加载 9B 权重。

文本 continued-pretrain 和 DPO 使用独立脚本，默认取 256 条本地切片：

```bash
DATA_LIMIT=256 bash examples/ms_swift/nextvideo/run_qwen3_5_9b_continued_pretrain.sh
DATA_LIMIT=256 bash examples/ms_swift/nextvideo/run_qwen3_5_9b_dpo.sh
DATA_LIMIT=256 bash examples/ms_swift/nextvideo/run_qwen3_5_35b_continued_pretrain.sh
DATA_LIMIT=256 bash examples/ms_swift/nextvideo/run_qwen3_5_35b_dpo.sh
DATA_LIMIT=256 bash examples/ms_swift/nextvideo/run_qwen3_vl_32b_continued_pretrain.sh
DATA_LIMIT=256 bash examples/ms_swift/nextvideo/run_qwen3_vl_32b_dpo.sh
```

9B 使用 Trainer + ZeRO-3；35B 和 Qwen3-VL 使用 Megatron、TP=1、PP=8，并启用 50% optimizer
CPU offload。DPO 默认加载同一路径的 reference model、`sigmoid` loss、`beta=0.1` 和
`rpo_alpha=0.1`，会增加内存与计算。文本 DPO 不包含视频；视频偏好训练需要另行准备带有
`videos` 和 chosen/rejected 响应的数据。
Trainer DPO 默认使用 SDPA，避免当前镜像中 MATE TileLang backward 延迟导入缺失的
`tvm.tir`；不要为 DPO 设置 `ATTN_IMPL=flash_attn`，除非已安装与 MATE 匹配的完整 TVM/TileLang
运行时。continued-pretrain Trainer 不 packing，也使用 SDPA。
continued-pretrain 的 Trainer 路径默认关闭 packing，避免小规模 WikiText 切片在 packing 后
少于 world size 而跳过 optimizer step；使用 SDPA。Megatron continued-pretrain 默认也关闭
packing，使用自身的 `attention_backend=flash`，保证小规模本地切片能够凑满 global batch。
若需要开启 packing，必须传入 ms-swift 支持的
flash attention 实现，并提供足够大的数据切片。

### 35B DPO 的 Dynamo 重编译与异步超时

历史 2.7.1 验证曾在 `run_qwen3_5_35b_dpo.sh` 启动 worker 前设置
`TORCHDYNAMO_DISABLE=1`；当前脚本中这一 export 已被注释，不再默认关闭 Dynamo。Megatron-Core 0.16.1 的 `jit_fuser` 默认绑定 `torch.compile`，
即使没有传入编译训练参数，GDN 的 `_apply_gated_norm` 仍会进入 Dynamo。DPO 的 policy / reference
参数具有不同的 `requires_grad`，checkpoint 重算也会切换梯度模式，导致 guard 失配和重复编译。
当前 2.9 验证保留脚本现有开关、reference model、TP=1、PP=8 和 CPU optimizer offload。
脚本完成训练也不表示任意模型的完整 compile 支持；验收范围见下方本轮记录。

`recompile_limit` 是编译缓存上限警告，不能单独解释后续的设备错误。
`MUSA error: the launch timed out and was terminated` 在 `synchronize()` 报出时，
只能确定此前排队的设备工作未正常结束，不能据此定位为该行或 P2P 代码出错。
复核应运行相同数据直到越过原失败步数；若 eager 下仍发生超时，需保存所有 rank 日志，
在新进程使用 `MUSA_LAUNCH_BLOCKING=1` 继续定位。参见
2026-10-19 的复跑结果如下：
本轮相同 256 条输入（原生过滤后 254 条）完成 **31/31 步、checkpoint-31 保存及退出码 0**，
没有重编译上限警告或 MUSA launch timeout；日志报告峰值显存 71.28 GiB。

分别启动训练，三个脚本使用同一组设备，应顺序运行：

```bash
bash examples/ms_swift/nextvideo/run_qwen3_5_9b_full_sft.sh
bash examples/ms_swift/nextvideo/run_qwen3_vl_32b_full_sft.sh
bash examples/ms_swift/nextvideo/run_qwen3_5_35b_a3b_full_sft.sh
```

35B-A3B 使用 `model_type=qwen3_5_moe`、`template=qwen3_5`，40 层 decoder 在 8 个 PP
stage 上各放 5 层。EP=1、expert TP=1，保留 256 个专家、top-8 路由和配置中的
aux-loss coefficient 0.001；开启 grouped GEMM，关闭 permute fusion / shared expert overlap。
默认 50% optimizer CPU offload，主机需提供充足的内存与锁页内存额度。A3B 是每 token
激活参数规模，不表示全参数训练只需为 3B 参数分配权重和优化器状态。
该脚本使用 mcore-bridge 的 GDN，需安装 FLA（本机 flash-linear-attention / fla-core 0.5.2）；
首次运行包含 Triton 编译与自动调优开销，不能用首步耗时代表稳态训练速度。

默认均使用 8 卡、micro batch 1、global batch 8、1 epoch，32 条数据对应约 4 个优化器步。
Trainer 使用 ZeRO-3，数据并行 8、累积 1 步；Megatron 使用 **TP=1、PP=8、CP=1、DP=1**，
每个优化器步累积 8 个 micro batch。Megatron 的全局 batch 不乘 TP/PP。

三个脚本采用 BF16 和激活重算；Trainer 使用 SDPA，Megatron 语言模型使用 TE flash attention，
视觉模型使用 SDPA。Megatron 采用逐层 full recompute、视觉 checkpointing，沿用现有 MUSA
启动脚本的 fusion / overlap 关闭配置，默认关闭 TP。
32B 的 PP=8 将 64 层 decoder 分为 `6/9/9/9/8/8/8/7`，为首 stage 的视觉塔和 embedding、
末 stage 的输出头留出空间。单靠 PP 时，80 GiB 卡仍会在首次 Adam 状态分配时 OOM；
32B 因此默认启用 `optimizer_cpu_offload=true`、`use_precision_aware_optimizer=true`，
将 25% 优化器参数放到 CPU 更新，代价是主机内存和 CPU/MUSA 数据传输。
关闭 packing/padding-free，视频最多采样 16 帧、
每帧视觉 token 上限 128、采样 FPS 1，序列上限 4096。
Qwen3.5 增加 non-thinking 前缀以匹配数据集直接回答选项字母的监督格式。
`strict=true` 配合 `truncation_strategy=delete`：在当前 ms-swift lazy-tokenize 路径中，
超长样本触发异常，避免静默丢弃视频或答案。没有划分验证集，不将训练 loss 当作评估结果。

先做 3 步检查，可用：

```bash
MAX_STEPS=3 bash examples/ms_swift/nextvideo/run_qwen3_5_9b_full_sft.sh --save_strategy no
MAX_STEPS=3 bash examples/ms_swift/nextvideo/run_qwen3_vl_32b_full_sft.sh
```

第一条关闭 Trainer 保存；第二条使用 Megatron 的 `train_iters=3`，训练结束仍保存 checkpoint。
Megatron 不支持 Trainer 的 `--save_strategy no`，不能把两个后端的参数直接互换。

### 调整参数与输出

| 环境变量 | 默认值 / 含义 |
|---|---|
| `PYTHON_BIN` | `python3`，需指向安装了训练栈的解释器 |
| `MODEL_DIR` / `DATASET_ROOT` | 覆盖上表模型目录 / NeXTVideo 目录 |
| `MUSA_VISIBLE_DEVICES` | `0,1,2,3,4,5,6,7` |
| `NPROC_PER_NODE` | 默认等于可见设备列表长度，改变卡数需重新评估显存 |
| `MASTER_PORT` | 9B / 32B：`29551`；35B-A3B：`29553` |
| `MICRO_BATCH_SIZE` | 三个脚本均为 `1` |
| `GRADIENT_ACCUMULATION_STEPS` | 仅 Trainer：`1` |
| `TP` / `PP` | 仅 Megatron：`1` / `8`，CP 固定为 1；优先调整 PP，避免开启 TP |
| `PIPELINE_LAYOUT` | 32B 在 TP=1 / PP=8 时默认 `Et*6\|t*9\|t*9\|t*9\|t*8\|t*8\|t*8\|t*7L` |
| `OPTIMIZER_OFFLOAD_FRACTION` | Megatron：32B 默认 `0.25`，35B-A3B 默认 `0.5`；所有参数仍参与训练 |
| `GLOBAL_BATCH_SIZE` | 仅 Megatron：`8`，必须为 micro batch × DP 的整数倍 |
| `NUM_TRAIN_EPOCHS` / `MAX_STEPS` | `1` / `-1`；正的 MAX_STEPS 优先，Megatron 映射为 train_iters |
| `LEARNING_RATE` / `MAX_LENGTH` | `1e-5` / `4096` |
| `VIDEO_MAX_TOKEN_NUM` / `FPS_MAX_FRAMES` / `FPS` | `128` / `16` / `1` |
| `TMPDIR` | 本地 `/tmp/training-musa-adaptor-${UID}`，不要设为 NFS 目录 |
| `RUN_ROOT` | `/home/mount/sam.chen/runs/nextvideo-full-sft` |
| `RUN_DIR` | RUN_ROOT 下按模型、后端、时间和进程号生成独立目录 |
| `SAVE_ONLY_MODEL` | `true`；保存全模型权重，不保存 optimizer/RNG 状态 |

Trainer 全局 batch = NPROC_PER_NODE × MICRO_BATCH_SIZE × GRADIENT_ACCUMULATION_STEPS。
Megatron DP = NPROC_PER_NODE / TP / PP，累积步数 = GLOBAL_BATCH_SIZE / MICRO_BATCH_SIZE / DP。
脚本检查 Megatron worker 数及 batch 的整除约束。额外的后端 CLI 参数可追加在脚本末尾覆盖
默认值；并行与 batch 配置请使用上表环境变量，使脚本检查与实际启动值一致。生成的 `train.jsonl`、`train.log`
与 `checkpoints/` 均位于 RUN_DIR，缓存位于 RUN_ROOT/cache。

默认每 epoch 保存一次。Trainer 最多保留一个 checkpoint；Megatron 的接口要求至少保留两个，
本例设为 2。Megatron 默认 `save_safetensors=false`，保存 MCore 分片权重；后续使用
`--mcore_model` 读取，不能直接作为 HF 模型目录。Trainer 保存 HF 格式。
`SAVE_ONLY_MODEL` 在 Megatron 中映射到 `no_save_optim` / `no_save_rng`，在 Trainer 中映射到
`save_only_model`。仅单份 BF16 权重约需 19 GB / 67 GB / 72 GB（9B / 32B / 35B-A3B）；
保存时还需预留临时文件和其他运行产物空间。如需完整训练状态，设置
`SAVE_ONLY_MODEL=false`，并为优化器状态和保存峰值提供足够空间，不能仅按模型权重大小估计。
默认权重 checkpoint 可供继续微调，
不能作为精确断点恢复的验收证据。

## 2.9 环境验证（2026-10-20/21，已完成）

本轮使用 Torch/Torch-MUSA 2.9.0.post1、Transformers 5.16.1、MT-TE 2.13.0+213a232e、
MATE 0.2.4、TileLang MUSA 0.1.12+musa.2，在 8 × MTT S5000 上逐一执行这 12 个脚本。
12 个默认脚本均已完成实际训练、保存、有限值和参数更新检查。256 维 dense attention 使用原生 MATE，128 维保留原生 SDK；32B DPO 另完成一次独立默认异步复跑。
原脚本的训练参数和
开关保持任务开始时的内容；9B 文本任务按默认 3 epochs 执行，分别为 96 / 93 步。
源码修复、失败尝试、逐项 checkpoint/参数更新证据见
[本轮实施记录](../../../docs/archive/SWIFT_NEXTVIDEO_FIX_2026-10-20.md)。

## 历史验证记录（2026-10-15 / 16）

当时使用 8 × MTT S5000（每卡约 80 GiB），torch / torch_musa 2.7.1.post1、
Transformers 5.19.0、ms-swift 4.5.3；Megatron-Core 0.16.1、mcore-bridge 1.6.5、
MT-TE 2.0.0+b260a55d、DeepSpeed 0.19.3+3791c4da，未安装 torchada。
本轮安装 CPU TorchCodec 0.3.0、FFmpeg 4.4.2，全部 32 个视频首帧/中间帧解码通过。
FFmpeg 安装时保留了容器绑定的只读 OpenCL/GL 库，前后 SHA256 一致，`dpkg --audit` 无异常。

最终使用下列两个独立脚本的默认训练配置，均完成 32 条样本、1 epoch、4 个优化器步，
成功保存 `checkpoint-4`，退出码均为 **0**，最终日志无 traceback / SIGABRT：

| 模型 | 并行 / 优化器 | 4 步 loss | 日志报告峰值显存 | 结果子目录 |
|---|---|---|---|---|
| Qwen3.5-9B | ZeRO-3，DP=8，无 TP | 0.210188、0.164785、0.361882、0.294995 | 27.14 GiB | `qwen35-clean-exit` |
| Qwen3-VL-32B | TP=1、PP=8、DP=1，25% optimizer CPU offload | 0.115032、0.390558、0.045575、0.166933 | 69.17 GiB | `qwen3vl-final` |

每步 loss / grad_norm 均为有限值。两份最终 checkpoint 分别抽查语言层权重、视觉 patch
embedding 和视觉投影层，与输入权重比较均存在非零更新，保存值均为有限值；
并非只验证模型加载或一次 forward。完整参数比较、数值等价性和恢复训练不在这轮验收范围。

实跑命令（从仓库根目录执行）：

```bash
RUN_ROOT=/home/mount/sam.chen/runs/nextvideo-tp1-validation \
RUN_DIR=/home/mount/sam.chen/runs/nextvideo-tp1-validation/qwen35-clean-exit \
  bash examples/ms_swift/nextvideo/run_qwen3_5_9b_full_sft.sh
RUN_ROOT=/home/mount/sam.chen/runs/nextvideo-tp1-validation \
RUN_DIR=/home/mount/sam.chen/runs/nextvideo-tp1-validation/qwen3vl-final \
  bash examples/ms_swift/nextvideo/run_qwen3_vl_32b_full_sft.sh
```

上述目录用于定位本轮证据；再次运行请省略 RUN_DIR 自动生成新目录，或指定另一个目录。
各结果目录包含 `train.log`、`checkpoints/logging.jsonl`、`checkpoints/checkpoint-4/` 和
`weight_update_checks.json`；RUN_ROOT 下的 `validation_summary.json` 汇总最终结果。

实际训练暴露并修复了以下问题：

- `num_workers=0` 必须同时关闭 `dataloader_persistent_workers`。
- torch-kernels 的后端注册不证明 TileLang 编译器存在；adaptor 在绑定前检查可选编译器，
  缺失时保留上游 GDN，内部依赖错误仍抛出。本轮 9B 使用上游 FLA GDN 和参考 causal-conv1d。
- 无 torchada 的 factory 包装必须保留 PyTorch 设备上下文。本库在包装前填充
  `_device_constructors()` 缓存，避免 Megatron 的 meta 临时模型实际分配 CPU 权重。
- 32B 的 80 GiB 显卡在纯 GPU Adam 状态初始化时 OOM；通过 25% CPU optimizer offload
  保持 TP=1，并保留所有模型参数的训练。
- 运行时临时目录改为本地文件系统，避免 NFS 上的 multiprocessing 清理异常。
- 9B 的 Trainer CLI 未显式销毁通信组，训练/保存已完成后仍可能触发 MCCL watchdog SIGABRT。
  本例使用 torchrun 调用 `train_sft.py`，在 `swift.pipelines.sft_main()` 正常返回后同步 MUSA
  并销毁通信组；训练异常保持原始退出状态，不在异常路径增加等待其他 rank 的 barrier。
  Megatron 入口自身已有正常返回路径的通信组销毁。

相关回归：GDN / review 测试 54 passed、1 个未启用硬件用例 skipped；
设备上下文及相关 native fallback 测试 4 passed，覆盖真实 MUSA 与 TE factory 再包装。
CPU/MUSA 混合优化器单步分别与预期更新值比较通过。

训练日志与 checkpoint 保存在 `/home/mount/sam.chen/runs/nextvideo-tp1-validation/`。
这轮验收针对提供的 32 条样本、1 epoch / 4 步，不代表长程收敛、吞吐基准或精确断点恢复。

### Qwen3.5-35B-A3B 验收

当前 2.9 环境已完成视频 SFT、文本 CPT/DPO 及最终组合回归；逐脚本证据见上方本轮记录。
