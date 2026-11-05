# ms-swift 12 脚本无 checkpoint 验证（2026-11-04）

本轮在现有工作区顺序执行 [ms-swift 示例](../../examples/ms_swift/README.md) 的全部 12 个训练脚本，
每项默认 30 步、退出码 0。逐步 JSON 日志确认每项从 1/30 连续到 30/30，loss / grad_norm
均为有限数值。没有保存 checkpoint 权重、optimizer 或 RNG；输出目录名仍为 `checkpoints`，
其中只有参数 JSON、训练日志、TensorBoard 事件和曲线图片。最后设备查询无运行进程。

## 环境与范围

- 单机 8 × MTT S5000，每卡 80 GiB；驱动 3.3.5-server。
- Python 3.12；Torch 2.9.0.post1；Torch-MUSA import build `2.9.0.post1+f021653`。
- ms-swift 4.5.3、Transformers 5.16.1、mcore-bridge 1.6.5、megatron-core 0.19.2、
  DeepSpeed 0.19.3+ee8b3685、FLA 0.5.2、TileLang-MUSA 0.1.12+musa.4、Triton 3.2.0。
- 实际 adaptor 来源 `/home/training-musa-adaptor/src/training_musa_adaptor`；
  HEAD `f64c6f5701e306cecd53ddd4a0f5f289e27278c6` 加任务开始时已有暂存修改，不能视为纯 HEAD 验证。
  本轮未修改训练脚本、补丁或安装包。原有 14 个变更文件的 SHA256 已记录并在结束时核对一致。
  Torch、Torch-MUSA、Swift、Transformers 来自 `/usr/local/lib/python3.12/site-packages/`。
- BF16，最大长度 4096、micro batch 1、global batch 8；实际序列长度可变。
  9B 为 Trainer + ZeRO-3、梯度累积 1；其余为 Megatron TP=1 / PP=8，保留各脚本默认布局、offload、冻结策略。
- 视频 SFT 使用本地 NeXTVideo 34,132 条样本，3,870 个不同视频的 CPU 首帧/中间帧解码检查通过；
  VIDEO_MAX_TOKEN_NUM=128、FPS_MAX_FRAMES=16、FPS=1。CPT / DPO 各用默认 256 条本地文本，保留真实偏好对。
- 9B 权重 `/mnt/his_test/sam.chen/models/Qwen3.5-9B`；其余权重在 `/mnt/his_test/models/` 的对应模型目录。
  视频数据 `/mnt/his_test/datasets/NeXTVideo`，文本数据 `/mnt/his_test/sam.chen/datasets/ms_swift_preference`。

## 实际结果

耗时为脚本启动到退出的墙钟秒数，包含数据检查、加载、预热和清理，不是稳态吞吐基准。

| 脚本 | 步数 | 退出码 | 最后一步 loss | 最后一步 grad_norm | 墙钟秒 |
|---|---:|---:|---:|---:|---:|
| `run_qwen3_5_35b_continued_pretrain.sh` | 30 | 0 | 2.064595 | 7.926421 | 932.3 |
| `run_qwen3_5_35b_dpo.sh` | 30 | 0 | 0.530013 | 37.147205 | 1090.1 |
| `run_qwen3_5_35b_full_sft.sh` | 30 | 0 | 0.159565 | 40.328316 | 1340.1 |
| `run_qwen3_5_9b_continued_pretrain.sh` | 30 | 0 | 1.795199 | 11.313190 | 208.9 |
| `run_qwen3_5_9b_dpo.sh` | 30 | 0 | 0.888977 | 160.018799 | 217.9 |
| `run_qwen3_5_9b_full_sft.sh` | 30 | 0 | 0.301928 | 119.031822 | 297.8 |
| `run_qwen3_8_27b_continued_pretrain.sh` | 30 | 0 | 2.158608 | 7.119040 | 726.1 |
| `run_qwen3_8_27b_dpo.sh` | 30 | 0 | 5.822365 | 111.345093 | 919.3 |
| `run_qwen3_8_27b_full_sft.sh` | 30 | 0 | 0.284165 | 82.606384 | 1146.7 |
| `run_qwen3_vl_32b_continued_pretrain.sh` | 30 | 0 | 2.118247 | 6.961152 | 610.7 |
| `run_qwen3_vl_32b_dpo.sh` | 30 | 0 | 0.586201 | 33.713619 | 909.1 |
| `run_qwen3_vl_32b_full_sft.sh` | 30 | 0 | 0.175826 | 35.277409 | 874.0 |

## 命令与禁止保存

证据根目录（本机临时产物）：`/tmp/tma-ms-swift-validation-20261104-1/`。
其中 `results.jsonl` 保存逐脚本命令、退出码与耗时，`training/<脚本名>/launcher.log` 保存完整启动日志，
同目录 `train.log` 保存训练输出，`*.audit.json` 保存逐步检查和文件清单。
`environment.json`、`initial_worktree_sha256.json` 记录环境和原有修改摘要。
临时产物合计约 220 MiB；原始大日志、模型均未加入仓库。

所有命令在仓库根目录执行；每项使用独立 RUN_DIR 和端口 29710–29721，顺序使用全部 8 卡。
`MAX_STEPS` 未覆盖，保持脚本默认 30；每项外层使用 `timeout --signal=TERM --kill-after=60s 5400s`。
实际 runner 为上述证据根目录的 `run_all.py`。参数模式为：

```bash
# Trainer（9B 三项）；RUN_DIR 应为新的输出目录。
RUN_DIR=/tmp/new-9b-run MASTER_PORT=29713 \
  bash examples/ms_swift/run_qwen3_5_9b_continued_pretrain.sh --save_strategy no

# Megatron（其余九项）；插件路径为本轮临时扩展文件。
RUN_DIR=/tmp/new-35b-run MASTER_PORT=29710 \
  bash examples/ms_swift/run_qwen3_5_35b_continued_pretrain.sh \
  --external_plugins /tmp/tma-ms-swift-validation-20261104-1/no_checkpoint.py \
  --save_strategy steps --save_steps 0
```

Swift 4.5.3 的 Megatron `DefaultFlowCallback.on_step_end` 在最后一步无条件设置
`should_save=True`，仅设置 `save_steps=0` 不能禁用最后保存。因此通过官方 `external_plugins`
入口注册下面的临时回调，保留默认流程，仅清除保存请求；不修改上游安装源码。

```python
from swift.megatron.callbacks.default_flow import DefaultFlowCallback
from swift.megatron.callbacks import megatron_callbacks_map


class NoCheckpointFlow(DefaultFlowCallback):
    def on_step_end(self):
        super().on_step_end()
        self.state.should_save = False


megatron_callbacks_map["default_flow"] = NoCheckpointFlow
```

所有任务均显示未保存模型 checkpoint，输出文件清单未发现 `.pt`、`.bin`、`.safetensors`、`.distcp` 权重。
现有训练脚本的默认保存行为没有修改；再次运行时仍需显式使用上述禁用方式。

## hang 排查与限制

本轮没有复现持续挂起或异常退出，12 项均未经重试正常结束。35B CPT 首步约 317 秒，
35B DPO 首步约 322 秒；CPT 的现场 py-spy 栈先见 FLA causal_conv1d 的 Triton autotuner，
随后各 PP rank 交替处于前向/反向和通信等待，日志之后继续前进。不能仅凭首步几分钟无日志判定 hang。
这些观察不能证明用户此前的 hang 由同一原因导致；未获得此前具体脚本和卡点日志。

验收范围为当前工作区、当前设备栈和上述默认 30 步负载，不包含长期收敛、独立数值参考对照、
checkpoint 保存/恢复或其他版本兼容。没有做前后性能对比，不宣称吞吐提升。
本轮未调整 version_gates，也未提升 [补丁台账](../PATCH_LEDGER.md) 中任何补丁的支持范围。
