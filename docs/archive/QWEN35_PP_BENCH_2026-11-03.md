# 新版 35B PP 脚本本机复测（2026-11-03）

> 2026-11-04 配置修正：下文环境变量为历史实验记录。patch 不再读取
> `SWIFT_GDN_TORCH_COMPILE`、`SWIFT_GDN_ALLOW_EP_COMPILE` 或
> `SWIFT_EXPERIMENTAL_MROPE_ROPE_FUSION`。已注册 patch 默认应用，通过
> `TRAINING_MUSA_ADAPTOR_DISABLE` 禁用；EP/PP 编译拒绝仍保留。
> HF compile 开发模块仍未默认注册。历史吞吐未按此次修正重新测量。

## 脚本和有效参数

本次适配入口为
[run_qwen3_5_35b_pp.sh](../../examples/v20260826/run_qwen3_5_35b_pp.sh)，
旧 `run_qwen3_5_35b_s5000_test.sh` 保持本轮开始时的内容。

不能依据文件名推断 PP：新脚本的 `1n4`、`1n8` 分支均先设置 PP=1、EP=4，
后面的 `${PP_SIZE:-2}` 不会覆盖前面的值。同理，global batch 的实际默认值
是前面设置的 64，后面的 `${GLOBAL_BATCH_SIZE:-256}` 不生效。

与上次已适配入口相比，新脚本的关键差异是：

- `freeze_llm=true`、`freeze_vit=false`、`freeze_aligner=false`，训练 ViT 和 aligner。
- `finetune=false`、`perform_initialization=true`，使用随机初始化参数做 benchmark。
- warmup 为 1 步；保留新脚本的 `FLA_TILELANG=1` 请求。
- 本次只把旧镜像路径/入口改为当前安装栈，并把训练步数设为 30。

共同参数：TP=1、PP=1、CP=1、EP=4、ETP=1，BF16、micro batch=1、global batch=64，
四卡 GA=16、八卡 GA=8；序列长度上限 4096，8 帧、VIDEO_MAX_TOKEN_NUM=134，
packing=false、padding_free=false、MTP=1、flash attention。
LLM/MTP 重计算和 ViT gradient checkpointing 均关闭，无 CPU optimizer offload。

## 当前栈适配

仅使用当前安装的包和本仓库 adaptor，没有安装或运行 `/home/mt-ms-swift` 代码。
旧项目只用于阅读 `_prepare_peft_model` 对初始化和加载权重的处理。

旧 Swift 在 `perform_initialization=true` 时跳过加载 HF 权重，而当前 Swift
即使打开初始化仍会加载权重。因此新增专用
[benchmark 插件](../../examples/v20260826/qwen35_pp_benchmark.py)，
在 `full`、`finetune=false`、`perform_initialization=true`、无恢复/adapter 时，
只跳过准备模型阶段的 HF 权重加载；保留上游冻结逻辑，结束后恢复 bridge 方法。
其他初始化配置仍调用原实现。此行为只用于这个显式加载插件的示例。

新脚本原本 `save_strategy=no`，当前 CLI 不接受这个取值。插件保留默认 callback
的计数、日志和评估逻辑，仅禁止 benchmark 的 checkpoint 保存（包括最后一步），
避免每轮额外写出约 68 GiB 模型；训练完成时写出各 rank 的显存及实际补丁证据。

## 环境与证据

- 8 × MTT S5000，单卡 81920 MiB，驱动 3.3.5-server。
- Torch 2.9.0.post1，torch-musa 2.9.0.post1（运行 build `+f021653`）。
- Megatron-Core 0.19.2、mcore-bridge 1.6.5、ms-swift 4.5.3、Transformers 5.16.1。
- TransformerEngine 2.13.0+4d33acc2、fla-core 0.5.2、tilelang-musa 0.1.12+musa.4、
  torch-musa-op-extension 0.1.0。
- 上述框架来自 `/usr/local/lib/python3.12/site-packages`；adaptor 来自本仓库 `src/`。
- 模型配置：`/mnt/his_test/models/Qwen3.5-35B-A3B/config.json`；仅使用配置/processor，
  训练日志明确记录 `skip pretrained HF weights`。
- 两轮使用同一份 prepared NeXTVideo 数据；SHA256
  `a94c48f910b4ee5abba73d135b15c32b9903dd91688f48892f76a1c6f5f7e4ac`。
- 原始脚本、运行脚本快照、命令、环境版本、完整日志、`args.json`、各 rank
  `benchmark-rank*.json` 和结果保存在
  `outputs/qwen35-pp-bench/20261103-110711/`；原运行目录为 `/tmp/qwen35-pp-20261103/`。

复现命令（顺序执行，默认 30 步）：

```bash
TEST_CASE=1n4 bash examples/v20260826/run_qwen3_5_35b_pp.sh
TEST_CASE=1n8 bash examples/v20260826/run_qwen3_5_35b_pp.sh
```

默认从原始 NeXTVideo 自动准备数据；`DATA_PATH` 可以直接指定 prepared JSONL。
`OUTPUT_PATH`、`LOG_DIR`、`MASTER_PORT` 可按环境覆盖。

## 统计方法与限制

令日志中的累计平均步耗时为 `a_i`，累计时间 `t_i=i*a_i`。
后 20 步窗口吞吐为 `20*64/(t_30-t_10)`；逐步吞吐算术平均为
`mean(64/(t_i-t_(i-1)), i=11..30)`。峰值显存取所有 rank 的
`torch.musa.max_memory_reserved()` 最大值，另记录 max allocated。

| 单机卡数 | 窗口吞吐 samples/s | 逐步吞吐算术平均 samples/s | 单卡窗口吞吐 | 峰值 reserved GiB | 峰值 allocated GiB |
|---:|---:|---:|---:|---:|---:|
| 4 | 2.606539 | 2.609125 | 0.651635 | 33.6465 | 33.4306 |
| 8 | 4.885122 | 4.894038 | 0.610640 | 33.0371 | 32.8098 |

两轮均为 30/30 步、退出码 0；每一步 loss/grad_norm 均有限，各 rank 的
`gdn_tilelang_executed=true`。各 rank 可训练参数均为 446,571,248，
全部属于视觉部分，其中 aligner（merger）30,679,808。两轮均无 checkpoint 输出。
单轮测量不用于宣称微小性能差异具有统计显著性。

本次四卡/八卡结果与上次 2.608/4.901 samples/s 接近，仍低于同事提供的
6.038/11.034 samples/s；新的脚本和初始化条件没有复现历史速度。
没有旧运行的完整启动环境、模型配置和日志，不能据此给出确定的剩余差距归因。

验证：新 shell 的 `bash -n`、插件 Python 语法、`git diff --check`、
`python3 scripts/ci/check_docs.py`（163 份文档、17 个示例）均通过。
实际硬件训练同时验证了随机初始化加载分支、视觉参数冻结范围、30 步迭代和不保存行为。
本轮未改变生产补丁及版本门控，未运行无关的全仓库设备测试。

**更正前次 compile 结论：** HF GDN compile 模块未注册到默认补丁集合。
新脚本保留旧的 `SWIFT_GDN_TORCH_COMPILE=1` 请求，但这不能证明 HF GDN 编译生效。
`mcore_bridge.qwen35.gdn.compile-helpers` 显示 applied 也不代表当前 HF loader
会执行该方法。因此本次结果不能标为“全部旧优化均已迁移并执行”。
TileLang 实际执行由每个 rank 的 `gdn_tilelang_executed` 记录。

这些是当前安装栈的性能复测，不等同于旧 Core 0.16.1 镜像的性能或训练数值验收。
loss/梯度有限、训练完成不替代独立的数值和恢复对照。
