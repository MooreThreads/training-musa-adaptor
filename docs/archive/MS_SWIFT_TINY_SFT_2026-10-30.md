# 当前 ms-swift tiny 图像 SFT 入口验证（2026-10-30）

本记录服务于[性能 patch 实施指导](MS_SWIFT_ADAPTED_OPTIMIZATION_MIGRATION_2026-10-29.md)，
逐 ID 完成状态仍见[台账](../PATCH_LEDGER.md)。文档保留了最初的单卡入口记录，后续章节
补充了状态恢复和两卡验收；这些结果仍不构成大模型或完整性能承诺。

## 环境与输入

Python 3.12、Torch/torch_musa 2.9.0.post1、ms-swift 4.5.3（site-packages，非 editable）、
Transformers 5.16.1、Accelerate 1.12.0、单张 MTT S5000 80 GiB。
适配器来自本 checkout，包含本轮 TE 查询修复；框架安装源码未修改。
旧 benchmark 所指的大模型与 NeXTVideo 数据路径不存在，因此创建本地固定随机种子的
真实 Qwen3.5 多模态模型、processor、WordLevel tokenizer 和图像样本，无网络下载。

[fixture 生成器](../../tests/swift_qwen35_fixture.py)生成 701,064 个参数：两层 text
（一个 GDN、一个 full attention）、一层 ViT，词表 128，图像为 16×16 的红/绿/蓝色
方块，三条样本重复八次。标签用于检查图像 SFT 数据流，不用于评估语言能力。
生成器已在独立目录重复执行，退出码 0；模型、图片与日志均存放于任务临时目录。

## 实际入口与命令

~~~bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 TRAINING_MUSA_ADAPTOR_AUTOLOAD=0 \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python3 tests/swift_qwen35_fixture.py --output-dir /tmp/swift-tiny-sft

MUSA_VISIBLE_DEVICES=0 TORCH_DEVICE_BACKEND_AUTOLOAD=1 \
  TRAINING_MUSA_ADAPTOR_AUTOLOAD=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 MAX_JOBS=2 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
  WANDB_MODE=disabled PYTHONPATH=src python3 -m swift.cli.sft \
  --model /tmp/swift-tiny-sft/qwen35-tiny --model_type qwen3_5 --template qwen3_5 \
  --dataset /tmp/swift-tiny-sft/train.jsonl --tuner_type full \
  --freeze_vit false --freeze_aligner false --torch_dtype bfloat16 --attn_impl sdpa \
  --max_length 128 --max_steps 2 --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 1 --gradient_checkpointing false \
  --save_strategy no --eval_strategy no --report_to none \
  --dataloader_num_workers 0 --dataloader_persistent_workers false \
  --dataset_num_proc 1 --logging_steps 1 --output_dir /tmp/swift-tiny-sft/output
~~~

本轮实际使用物理卡 6，目录 `/tmp/swift-integration-20261030`，训练输出为
`worker-config/v0-20261030-053514`，完整日志为 `worker-config.log`。命令退出码 0，
日志确认 100% 参数可训练，两步 loss 为 5.062、5.057，grad_norm 均约 8.437，均有限。
总耗时 25.86 秒包含首次加载/JIT，不能据此宣称优化吞吐或作为前后性能对照。

最初的两次启动分别遇到可解释的配置错误：本地模型名同时匹配 qwen3_5/qwen3_8，需
显式 `--template qwen3_5`；零 worker 与当前默认 persistent_workers=True 冲突，需
显式 `--dataloader_persistent_workers false`。保留 `first-entry.log` 和
`explicit-template.log`，未放宽框架断言或为这两个配置问题添加补丁。

## 初始入口验证的范围

首轮入口验证只覆盖单卡、无 checkpoint 的两步训练；后续章节已增加真实训练回调、视觉
梯度/更新审计、禁用/启用对照、梯度累积、单卡和两卡 checkpoint 恢复以及 LoRA 负路径。
其他 Qwen dense/MoE 视觉塔、视频输入、大模型吞吐和仍未默认注册的 GDN compile 不由该
fixture 宣称完成。

## 真实训练运行审计与禁用对照

新增[训练审计脚本](../../tests/swift_qwen35_training_smoke.py)，通过 Swift 原生
callback 注册入口，在 optimizer step 前检查全部视觉参数梯度有限、PatchEmbed 权重
梯度非零，并在训练结束比较视觉参数更新。通过仅用于测试的 TorchFunctionMode 统计
投影权重对应的 linear/conv3d 调用，通过 cache get/put 记录构建与命中；不据这些带
审计开销的运行报告吞吐。

首次禁用对照揭示了一个归属问题：当前安装的 ms-swift 4.5.3 在 `swift/model/utils.py`
中，针对 Torch >=2.9,<2.10 自动全局替换 Conv3d.forward 为 GEMM。因此初次启用侧
观察到 linear=2，不能证明本包完成了该转换。保留 `audited-baseline.log` 的旧审计
断言失败；没有把这次失败改写成模型数值失败或忽略它。

现在记录 `projection_forward_owner`，已确认两侧均为 `swift.model.utils`。本包
PatchEmbed 的 preflight 增加第三方 forward 保留规则，不进入该计算作用域的拦截。
本包自己的 Conv3d→GEMM 路径仍由独立真实 HF 四塔测试覆盖；本轮相关回归
`foreign-projection-regression.log` 为 16 passed、退出码 0，包含第三方所有权负路径。
这项改动不修改 ms-swift 安装文件或撤销其原生优化。

同一 fixture、seed、单卡 BF16/SDPA、两步、学习率 0.001 的审计结果：

| 路径 | linear / conv3d | cache 构建 / 命中 | 视觉梯度与更新 |
|---|---|---|---|
| 禁用本包 qwen3_5 PatchEmbed/shape-cache | 2 / 0（Swift 原生 GEMM） | 0 / 0 | 两步梯度有限、投影梯度非零，18 个视觉参数更新 |
| 启用本包 | 2 / 0（保留 Swift 原生 GEMM） | 1 / 1 | 同上 |

两侧结束后的全部 **49 个模型参数逐值相同**，未扩大容差。原始运行目录为
`/tmp/swift-integration-20261030/native-swift-{baseline,enabled}`，记录包括每步视觉
梯度 norm、调用计数、forward 所有者、更新参数名称及最终参数。对照仅禁用
`transformers.qwen3_5.vision.patch-embed.linear` 与
`transformers.qwen3_5.vision.shape-cache`，其他兼容性补丁一致。

已纳入[端到端回归](../../tests/test_swift_qwen35_training.py)：

~~~bash
TMA_RUN_INTEGRATION=1 MUSA_VISIBLE_DEVICES=0 TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  TRAINING_MUSA_ADAPTOR_AUTOLOAD=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 MAX_JOBS=2 PYTHONPATH=src \
  python3 -m pytest tests/test_swift_qwen35_training.py -q --disable-warnings
~~~

`swift-entry-audit.log` / `.xml`：1 passed，退出码 0，108.75 秒。该用例在新目录生成
fixture 并运行两个真实 SwiftSft 子进程，再以 rtol=0、atol=0 比较最终参数。测试已固定
`MUSA_VISIBLE_DEVICES=0`；否则 `device_map=auto` 会把 tiny fixture 分散到多张可见卡，
使单卡回调快照依赖外部设备状态。
该段记录只覆盖本次安装版本、整数对齐的单图 grid、单卡 full SFT 与两步参数；后续的
optimizer/RNG 状态、保存恢复和 DDP/LoRA 结果见下文及 DDP 验收记录。

## 后续训练范围

当前单卡 full SFT 回归已重跑：1 passed，108.25 秒，退出码 0。普通两卡 full SFT
以及 2/8 rank 的真实 Swift LoRA 负路径和全状态 enabled/baseline 对照见
[DDP 验收记录](ACCELERATE_DDP_BUCKET_VIEW_2026-10-30.md#真实-swift-lora-负路径同日续)。
LoRA 使用同一 fixture、q_proj/v_proj adapter、gradient accumulation=2；检查实际 DDP
保留 bucket view=False、冻结参数不变、仅 LoRA 更新。它不是恢复或性能基准。

新增单卡 checkpoint round-trip：完整运行保持 `max_steps=4`，分段运行在第 2 步保存
并停止，随后从新进程加载 `checkpoint-2` 续训到第 4 步。三次运行都固定 seed=20261030，
gradient accumulation=2、gradient checkpointing=true；比较参数、optimizer、scheduler、
CPU/MUSA/Python/NumPy RNG 和 global step，未放宽误差。命令为：

~~~bash
TMA_RUN_INTEGRATION=1 PYTHONPATH=src MUSA_VISIBLE_DEVICES=0 \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python3 -m pytest tests/test_swift_qwen35_training.py::test_real_swift_image_checkpoint_resume \
  -q --junitxml=/tmp/swift-checkpoint-fixed2.xml
~~~

结果 **1 passed，156.92 秒，退出码 0**。这关闭了 tiny 单卡 full SFT 的新进程恢复。
随后以两卡 `torch.distributed.run` 重复完整、截断和新进程恢复流程，逐 rank 比较相同
状态，结果 **1 passed，189.92 秒，退出码 0**；该用例关闭 activation gradient
checkpointing。启用它时当前 Swift/Transformers DDP 重算触发上游
`CheckpointError`（29 个张量对 27 个），因此 activation checkpoint 仍是单独未关闭项。
长序列/大模型恢复和完整性能仍未由该 fixture 推广证明。
