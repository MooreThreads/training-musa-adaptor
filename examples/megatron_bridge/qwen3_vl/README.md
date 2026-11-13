# Qwen3-VL 训练示例

[项目首页](../../../README.md) · [兼容性](../../../docs/compatibility.md) · [0.6.2 环境 SOP](../../../docs/archive/MEGATRON_BRIDGE_QWEN_SOP_2026-11-03.md) · [0.6.2 验证](../../../docs/archive/MEGATRON_BRIDGE_0.6.2_ADAPTATION_2026-11-03.md) · [10-21 补充](../../../docs/archive/RC5_QWEN_PRETRAIN_AND_UT_2026-10-21.md)

本示例同时支持 **Megatron-Bridge 0.4.2 和 0.6.2**，在 MUSA 上运行 Qwen3-VL-32B 的 LLaVA-Pretrain 训练。
本例展示适配器与上游训练入口的接入方式；固定使用 8 个 worker、TP=1、PP=8、BF16，
不是任意模型和并行规模的通用启动器。

| 文件 | 职责 |
|---|---|
| [pretrain_qwen3_vl.py](pretrain_qwen3_vl.py) | 显式安装适配器，用 Bridge 公开接口构造模型和训练配置 |
| [run_qwen3_vl_bridge.sh](run_qwen3_vl_bridge.sh) | 设置运行环境，检查已安装的 Bridge / Core 并启动 worker |

## 版本与最新实测

- Bridge **0.4.2**：[预检与历史验收 SOP](../../../docs/archive/MEGATRON_BRIDGE_QWEN_SOP_2026-10-26.md)。
- Bridge **0.6.2**：[预检和 2026-11-04 实测 SOP](../../../docs/archive/MEGATRON_BRIDGE_QWEN_SOP_2026-11-03.md)。
- 两版分别适配，使用匹配版本的预装镜像；无需在训练前安装依赖或手动卸载包。

最新 worker35012 / Bridge 0.6.2 结果：8 卡 TP1/PP8、first4/last6、optimizer offload0.6、GBS64、micro batch2、seq2048、加载 HF 权重。
完成 20 步，首步 **128.267 s**，第 11–20 步中位数 **25.579 s**，lm loss **6.047277 → 3.649220**，skipped/NaN 均为 0。
日志：`/home/bridge-work/runs/qwen3vl_32b_20261104_215451/train.log`。完整环境和统计口径见 0.6.2 SOP 第 6 节。

## 前提

使用已配齐 MUSA 厂商栈、Megatron-Bridge、Megatron-Core 与 adaptor 的训练镜像，
按对应版本的 SOP 完成预检，再准备完整本地模型文件和解压后的数据。
历史记录使用 8 × MTT S5000（80 GB）；具体镜像、构建、源码 revision 和运行结果见
[环境与验证记录](../../../docs/archive/MEGATRON_BRIDGE_EXAMPLE_2026-09-29.md)。
这是特定栈的示例，不自动下载模型或数据，不安装驱动与框架。
模型和 [LLaVA-Pretrain](https://modelscope.cn/datasets/AI-ModelScope/LLaVA-Pretrain) 可从 ModelScope 下载，
步骤见 [环境 SOP 第 4 节](../../../docs/archive/MEGATRON_BRIDGE_QWEN_SOP_2026-11-03.md)。
模型、标注和图片应来自你有权使用的完整数据源；下载镜像与访问方式由运行环境选择。

数据目录包含 `blip_laion_cc_sbu_558k.json`，其中图片相对路径从该目录解析。
模型目录应包含配置、tokenizer / processor 文件、权重索引和索引引用的全部分片。
用实际训练解释器核对镜像预装的 adaptor，确认相关设备空闲并有足够输出空间。

历史 Bridge 0.4.2 的 RC5 更新版镜像（2026-10-26；MATE 0.2.8、flash-attn 2.8.3.post2、TE 2.13.0+4d33acc2）按 [0.4.2 SOP](../../../docs/archive/MEGATRON_BRIDGE_QWEN_SOP_2026-10-26.md)
完成 20 步训练（加载 HF 权重，首步 loss 6.06，稳态约 26 s / 步，退出码 0）。
此前 RC5 旧版的 Torch / torch_musa 2.9 + TE 2.13 组合已用本目录原始入口完成 8 卡 TP1 / PP8 的
5 步 SFT（10-19）和 100 步从头预训练（10-21），退出码 0，NaN / 跳步均为 0；见上方两份记录。
在该镜像上，适配器只把原生 FA2/MUSA shim 处理不了的 attention 交给 dispatcher（FP32、训练态 dropout、
q head dim 不在 [64, 192]、需要反向的混合 qk/v head dim、等宽 D=256）；Qwen3-VL-32B 的语言模型
D=128、视觉塔 D=64，均保留原生 flash。10-21 修复的 TE 2.13 RMSNorm zero-centered 缺陷
只影响使用 zero-centered norm 的模型（Qwen3.5 系列），Qwen3-VL 不受影响。

## 运行

在仓库根目录设置两个必填路径和仓库之外的输出目录：

```bash
export MODEL_PATH=/path/to/Qwen3-VL-32B-Instruct
export DATASET_ROOT=/path/to/LLaVA-Pretrain
export OUT=/path/to/runs/qwen3-vl-check

TRAIN_ITERS=5 bash examples/megatron_bridge/qwen3_vl/run_qwen3_vl_bridge.sh
```

worker35020 示例：

```bash
export ADAPTOR=/home/training-musa-adaptor
export WORKDIR=/home/training-suite-adaptor
export MODEL_PATH=/mnt/his_test/models/Qwen3-VL-32B-Instruct
export DATASET_ROOT=/mnt/his_test/datasets/LLaVA-Pretrain
export OUT="$WORKDIR/runs/qwen3_vl_32b_$(date +%Y%m%d_%H%M%S)"
```

脚本在创建输出和启动 worker 前检查解释器、目录及必要输入文件，并将输入目录转为绝对路径；
启动 worker 前还确认 `megatron.bridge` / `megatron.core` 可导入并打印其版本与位置。
默认使用 PATH 中的 `python3`，可通过 `PYTHON_BIN`
指定训练解释器。入口显式安装适配器，无需依赖自动加载。

| 参数 | 默认值 | 用途 |
|---|---|---|
| `PYTHON_BIN` | `python3` | 运行 worker 的解释器 |
| `TRAIN_ITERS` | `20` | 训练步数 |
| `GLOBAL_BATCH_SIZE` | `64` | 全局 batch |
| `MUSA_VISIBLE_DEVICES` | `0,1,2,3,4,5,6,7` | 本例的八张卡 |
| `OUT` | 当前目录下 `qwen3_vl_bridge_<TAG>` | 日志与 TensorBoard 输出（设置 `MEGATRON_LM_PATH` 时含 Core 版本元数据 shim） |
| `MBRIDGE_PATH` / `MEGATRON_LM_PATH` | 空 | 非空时用该源码 checkout 覆盖已安装的 Bridge / Core（开发或上游单测时使用） |
| `TAG` | 当前时间戳 | 默认输出目录后缀 |

尾部 `key=value` 作为 Bridge 配置覆盖，例如：

```bash
bash examples/megatron_bridge/qwen3_vl/run_qwen3_vl_bridge.sh train.global_batch_size=32
```

脚本带有指定栈的 MCCL / TE 运行参数，并在最后强制 `checkpoint.save=null`；
**本例不保存 checkpoint，不能用它证明恢复能力**。若要改变并行规模、保存策略或运行时参数，
先核对入口和目标框架契约，再进行对应验收。

## 从头预训练（随机初始化）

默认会在 DDP 包装前加载 `MODEL_PATH` 中的 HF 权重，相当于在已有权重上继续训练。
追加 `--load-hf-weights false` 时，只按 HF 配置构造同样的结构，权重由 Megatron 随机初始化
（Bridge `to_megatron_provider(load_weights=False)`）；输出目录中已有 checkpoint 时仍会续训，
从头预训练请使用新的 `OUT`。默认学习率沿用 SFT 设置（`1e-6`），从头预训练通常需要通过
`--lr` / `--min-lr` 显式设置。

随机初始化时首步 LM loss 约为 ln(V) + σ²/2，σ ≈ √hidden × `init_method_std` 是初始 logit 标准差。
2026-10-21 RC5 实测 Qwen3-VL-32B（TP1/PP8、lr 1e-4、warmup 10、GBS 64）：首步 13.06
（ln V = 11.93，σ ≈ √5120 × 0.02 ≈ 1.43），warmup 期间升到 23.5，第 20 步 10.31，第 100 步 7.91，
无 skipped / NaN 步；加载 HF 权重时首步约 6。

## 检查结果

输出目录中的 `train.log` 包含实际 Core 源码版本、训练前 patch 状态和各步 loss。
本次 0.6.2 首步 128.267 s，稳态 25.579 s / 步（第 11–20 步中位数）；看门程序以 iteration 编号是否推进判断停滞。
加载 HF 权重时首步 LM loss 6.047277，末步 3.649220；随机初始化历史值约 13，不能混作同一实验。
先检查 launcher 退出码、失败 ID 和原始异常，再检查 loss / 梯度是否有限以及所需训练行为。
`pending` 可表示未使用框架；`failed` 必须按目标与触发路径解释，不能沿用历史失败数量作为通过标准。

本例的几步运行只证明指定配置能够执行；数值等价、收敛、checkpoint / optimizer / RNG 恢复
需要独立验证。历史耗时和 loss 仅适用于原记录的输入与环境。

## 常见问题

| 现象 | 定位方向 |
|---|---|
| 缺少路径变量或不是 Core checkout | 检查必填变量与 `megatron/core/package_info.py` |
| 图片或模型分片缺失 | 对照标注相对路径及模型权重索引检查本地文件 |
| 目标版本门控拒绝 | 核对实际源码和 shim 生成的发行版本，不能直接放宽门控 |
| 导入 ABI / provider 失败 | 核对训练解释器、动态库和厂商构建 |
| 用户身份查询失败 | 确认容器中当前 UID 有正确的用户信息 |
| 启动失败或 worker 提前退出 | 查看首条 traceback 与 torchrun 汇总，保留原始日志 |
