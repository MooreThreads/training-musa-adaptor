# ms-swift 35B CPT：RC5 更新版基础环境验证（2026-10-26）

[补丁台账](../PATCH_LEDGER.md) · [ms-swift 快速开始](../../examples/ms_swift/README.md) · [Bridge 环境 SOP](MEGATRON_BRIDGE_QWEN_SOP_2026-10-26.md)

> **2026-10-27：安装方式已改回 pip constraints。** 本文前半部分记录 10-26 的 `--no-deps` 显式清单与 PEFT 0.21.2 运行；
> 现行步骤见 [ms-swift 快速开始](../../examples/ms_swift/README.md#1-准备运行环境)，复测结果见
> [文末](#2026-10-27-constraints-安装复测)。

## 目标与环境

按 `0aa6e09` 更新的 Bridge SOP 方法，直接使用升级镜像的基础 Python，补缺包并明确更新
HF 三件套，保留新版 PEFT 和厂商栈，不使用 venv、不降级 MATE / FlashAttention / TileLang。
本次只验证 Qwen3.5-35B-A3B 文本继续预训练，不扩大其他模型、Trainer、LoRA、DPO 的验收范围。

- 主机 / 容器：worker35020 / ms-swift-final-test；tmux session 2，pane %2。
- 镜像：`sh-harbor.mthreads.com/mcctest/training-suite:v2.2.0-rc5-py312-20261026`。
- 硬件：8 × MTT S5000（81920 MiB），启动前 8 卡 0 MiB、无训练进程。
- 解释器：`/usr/bin/python3`，Python 3.12.13；`sys.prefix == sys.base_prefix`。
- adaptor：`0aa6e0981b990911c0bbe195a7b0ec98db3cea81` 加本轮文档 diff；运行代码未改。
- Core：镜像 `/home/Megatron-LM`，`5be9626709af2722333bf54797c954c09edeada3`，版本 `0.19.1+5be962670`。
- ms-swift / mcore-bridge：4.5.3 / 1.6.5，均从基础 `/usr/local/lib/python3.12/site-packages` 导入。
- 模型：`/mnt/his_test/models/Qwen3.5-35B-A3B`，14/14 权重分片。
- 数据：`/mnt/his_test/sam.chen/datasets/ms_swift_preference/raw/wikitext2-train.parquet`，默认 256 条非空切片。
- 审计目录：`/mnt/his_test/sam.chen/runs/ms-swift-pt/qwen35_base_sop_20261026_2036`。

## 安装与包审计

所有安装均为 `--no-deps`。缺失分发包显式列出，已有包保留；Core 和 adaptor 只注册现有源码。
安装退出 0，包清单审计没有删除包，已有包仅有以下三项变化：

| 包 | 镜像原版 | 明确更新后 |
|---|---|---|
| transformers | 4.57.0 | 5.16.1 |
| tokenizers | 0.22.2 | 0.23.3 |
| huggingface-hub | 0.36.2 | 1.33.0 |

缺失的 24 个 distribution 已补齐，完整列表在审计目录 `package-diff.json`。现有厂商包保持：
Torch / Torch-MUSA 2.9.0.post1、torchada 0.1.102、TE 2.13.0+4d33acc2、DeepSpeed 0.19.3+ee8b3685、
MATE 0.2.8、flash-attn 2.8.3.post2、flash-attn-3 0.2.8+musa、TileLang 0.1.12+musa.4、
TVM FFI 0.1.11.post1+musa.1、Triton 3.2.0；**PEFT 保留基础版本 0.21.2**。

ms-swift / mcore-bridge 的包元数据仍要求 `peft<0.21`。本次没有改写元数据或放宽适配器 gate，
而是保存 `pip check` 结果，并验证指定 full CPT 路径。该声明不匹配仍然存在，不能据本次运行
宣称全部 PEFT API 支持。镜像已有的 miles / vLLM / grpc 声明问题单独保存，没有顺手修复。

## 基础环境复测

安装、真实导入与模型 AutoConfig 预检均退出 0，MUSA 可用、设备数 8。
命令使用原始 `run_qwen3_5_35b_continued_pretrain.sh`，只覆盖输入/新输出路径、基础解释器、
`MAX_STEPS=1`、独立端口 29673，并追加 `--logging_steps 1`。

保留 BF16、TP1/PP8/DP1、MBS1/GBS8、MAX_LENGTH4096、full recompute、distributed optimizer、
precision-aware optimizer、CPU offload 0.5、MATE attention 和 FLA GDN，未启用 torch_musa_op_extension。

| 项目 | 本轮结果 |
|---|---|
| 安装 / 导入预检 / DRY_RUN | 均退出 0；真实模块来源为基础环境 |
| 实际 CPT | 完成 1/1 optimizer step，退出 0 |
| loss / grad_norm | 2.87109756 / 16.87232399，均有限 |
| 日志 learning_rate | 0.0：在 optimizer 更新后读取 scheduler，单步计划已到衰减终点；启动配置 lr=1e-5 |
| 首步时间 | 5m19s，含未命中缓存的调优；复用已有缓存，不作为稳定步时 |
| 显存日志 | 54.73 GiB，跨模型并行组取最大 reserved memory |
| 保存 | checkpoint-1 保存成功；进度条结束时间含保存为 6m37s |
| checkpoint 文件检查 | 目录总大小 70305262496 bytes，含 8 个 distcp 数据文件；52288 条 storage entry 的文件与 offset/length 均有效，退出 0 |
| 结束 | main 于 2026-10-26 20:49:36.049873 结束，收尾检查 8 卡 0 MiB、无本轮 rank 残留 |
| 保存位置 | `base-run/checkpoints/v0-20261026-204208/checkpoint-1`，相对于审计目录 |

运行中没有 traceback、OOM 或非有限梯度报错。`train_step` 先调用 optimizer，只有各模型并行
rank 的 `update_successful` 均为真才推进 scheduler，随后记录学习率。此处不将该单步结果
扩写为跨环境数值对齐或长期训练结论。运行前后的启动脚本、预处理脚本及 attention 实现
SHA256 均相同，Core / adaptor runtime 没有修改。

## 验收边界

先前独立 venv + PEFT 0.20.0 的三步运行是历史结果，不作为本轮基础环境 PEFT 0.21.2 的证据。
本轮是单步启动验证；没有重跑此前 12 个模型/任务组合，也没有验证 LoRA、有效 4k 长度、
长期数值一致性或 optimizer/RNG 恢复。默认切片的原始 tokenizer 长度为 4–453 tokens，
`MAX_LENGTH=4096` 只表示上限。保存仍使用脚本默认 model-only，不能据此宣称完整续训恢复通过。

本轮复用了前轮 JIT 缓存，不能与先前约 32 分钟的冷启动直接作性能对比。
运行日志、包快照和完整启动命令保留在上述审计目录；本轮只更新文档，没有修改训练实现或版本门控。

## 2026-10-27 constraints 安装复测

在 worker35020 未改动的 RC5 更新版基础环境（`pip list` 与 10-26 安装前快照一致；tmux session 3）中，
用 `python3 -m venv --system-site-packages` 叠加层执行 [快速开始第 1 节](../../examples/ms_swift/README.md#1-准备运行环境)
的命令，基础环境保持干净：先以 `--no-deps -e` 注册 `/home/Megatron-LM`，再冻结已有包（放开 HF 三件套与 PEFT）、
用 `-c` 安装 ms-swift 4.5.3 等顶层依赖与本仓库。

| 项目 | 结果 |
|---|---|
| 安装 | 两条 pip 命令均退出 0；补装 22 个包，与 10-26 手写的 23 项清单相同（`qwen-vl-utils` 镜像已有），另有 Core 与本仓库 |
| 已有包变化 | transformers 4.57.0→5.16.1、tokenizers 0.22.2→0.23.3、huggingface-hub 0.36.2→1.33.0、**peft 0.21.2→0.20.0**；无删除 |
| `pip check` | 除 miles 对 transformers 版本的提示随之变化外，与安装前相同；ms-swift / mcore-bridge 的 `peft<0.21` 不匹配消失 |
| 导入来源 | swift、mcore_bridge、peft、transformers 来自叠加层；Core 来自 `/home/Megatron-LM`；MATE / FA / TileLang / TE / DeepSpeed 版本不变 |
| DRY_RUN | 退出 0 |
| 35B CPT 1 步 | 退出 0；loss 2.87338352、grad_norm 16.91665268；显存日志 54.72 GiB；checkpoint-1 保存成功（66 GB） |

命令与前文相同（`MAX_STEPS=1`、`MASTER_PORT=29673`、`--logging_steps 1`），`TILELANG_CACHE_DIR` 指向持久缓存；
FLA / MATE 等其余 JIT 缓存为冷启动，首步含保存共 31m47s，不作为步时。loss 与 10-26 的 2.87109756（PEFT 0.21.2）
差 0.08%；MUSA 上 MoE 前向本身不确定，单步差异不作为 PEFT 版本影响的结论。验收边界与前文相同：单步启动验证，不覆盖 LoRA、DPO、其他模型与续训恢复。
日志与包快照在 `/ipfs/jingyuan/megatron_bridge_training_suit/runs/sop_constraints_20261027/`。
