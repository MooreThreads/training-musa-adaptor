# Qwen3-30B-A3B 文本 SFT

[项目首页](../../../README.md) · [运行说明](how_to_run_sft_with_megatron_bridge_on_musa_platform.md) · [checkpoint 校验](../../../docs/CHECKPOINT_VALIDATION.md)

使用 Megatron-Bridge 在 MUSA 上进行 Tulu 3 全参数 SFT。使用已配齐依赖并预装新版
`training_musa_adaptor` 的镜像，使用原始 Bridge 源码；原物理 patch 和外部 `hook` 的功能由 adaptor 提供。
已验证组合包括 Core 0.19.1 / Bridge 0.6.2 和 Core 0.20.1 / Bridge 0.7.1，均使用 Python 3.12 和 torch / torch_musa 2.9.0.post1。

| 文件 | 用途 |
|---|---|
| [run_sft_multinodes.sh](run_sft_multinodes.sh) | 单机/多机启动、日志与自动续训 |
| [finetune_main.py](finetune_main.py) | 构建模型配置，合并 YAML 和命令行覆盖，调用 Bridge SFT |
| [conf/qwen3_30b_a3b_sft_adam.yaml](conf/qwen3_30b_a3b_sft_adam.yaml) | Adam，PP2/EP4、micro batch 1 |
| [conf/qwen3_30b_a3b_sft_muon.yaml](conf/qwen3_30b_a3b_sft_muon.yaml) | layer-wise Muon，PP1/EP8、micro batch 2 |
| [clean_tulu3_dataset.py](clean_tulu3_dataset.py) | 过滤多模态占位符、截断后 mask 错误及无监督 token 样本 |
| [run_verify_roundtrip.sh](run_verify_roundtrip.sh)、[verify_roundtrip.py](verify_roundtrip.py) | HF → Megatron checkpoint → 新进程加载后与 HF 权重比较 |

## 启动

模型和清洗后的数据准备方法见运行说明。`WORKSPACE_ROOT` 是仓库之外的工作目录，
其下默认包含 `data/tulu3-sft-mixture-clean/`。`BRIDGE_HOME` 和 `MEGATRON_HOME` 分别指向配套的 Bridge 和 Core 源码目录。
脚本按自身位置寻找 Python 入口和配置，不依赖当前目录中的脚本副本。

```bash
export EXAMPLE_DIR=/path/to/training-musa-adaptor/examples/megatron_bridge/qwen3_sft
export WORKSPACE_ROOT=/path/to/workspace
export MODEL_PATH=/ipfs/models/Qwen3-30B-A3B
export MEGATRON_HOME=/home/Megatron-LM
export BRIDGE_HOME=/path/to/Megatron-Bridge

bash "$EXAMPLE_DIR/run_sft_multinodes.sh"
```

默认 8 个 worker、20 步、GBS16、seq4096、BF16；使用镜像 adaptor 自动激活。
首次训练选择没有 checkpoint 的输出目录，已有 tracker 时会自动恢复。
仅检查配置可设置 `NPROC_PER_NODE=1 DRY_RUN=1`，该检查不验证显存或训练数值。

Muon 使用独立输出目录：

```bash
CONFIG_FILE="$EXAMPLE_DIR/conf/qwen3_30b_a3b_sft_muon.yaml" \
OUTPUT_DIR="$WORKSPACE_ROOT/outputs/qwen3_muon_run1" \
bash "$EXAMPLE_DIR/run_sft_multinodes.sh"
```

两份 YAML 的 `lr_decay_iters` 随 `train_iters` 变化，比较训练轨迹时需固定完整学习率调度。

Core 0.20.1 / Bridge 0.7.1 在单机 8 张 S5000 上使用 Adam、PP2/EP4、seq2048、GBS8 训练并同步保存了第 4 步，在新进程恢复模型和优化器后完成了第 5 步。该配置的模型、主权重和两个 Adam 状态共占约 427.4 GB。测试容器的 `/dev/shm` 为 100 GiB，默认异步保存曾在 PyTorch 共享 CPU 存储时触发 SIGBUS。可用以下参数复现同步保存。

```bash
EXTRA_ARGS="model.seq_length=2048 train.global_batch_size=8 train.train_iters=4 checkpoint.async_save=false checkpoint.use_persistent_ckpt_worker=false" \
bash "$EXAMPLE_DIR/run_sft_multinodes.sh"
```

`INIT_CKPT` 支持 HF 模型、Bridge checkpoint 根目录和 `iter_*` 目录。Bridge 格式从 `run_config.yaml` 读取模型配置及 tokenizer 的原始路径。模型或 tokenizer 移动后可用 `TOKENIZER_PATH` 指定本机目录；继续同一次训练时用 `CKPT_DIR` 指向带 tracker 的保存根目录。

## 权重 roundtrip

```bash
ROUNDTRIP_MODEL_PATH="$MODEL_PATH" \
ROUNDTRIP_ROOT="$WORKSPACE_ROOT/outputs/roundtrip_run1" \
bash "$EXAMPLE_DIR/run_verify_roundtrip.sh"
```

默认 8 个 worker、TP4/PP2/EP1/ETP1，容差 `ATOL=1e-1`、`RTOL=1e-5`。
保存使用 `ROUNDTRIP_ASYNC_STRATEGY=mcore`，等待异步写盘完成后启动第二个进程组加载。
该检查仅比较模型权重，不包含 optimizer、scheduler 和 RNG 恢复。
`nvrx` 需另有可用的 NVRX 环境；脚本不安装依赖。

## 验证边界

旧版本组合的入口在 `yl_megatron_bridge_sft` 通过 Adam/Muon 单进程配置 dry-run、
roundtrip 参数帮助及启动器路径检查；两份 YAML 与原配置逐字节一致。未启动多卡训练或完整权重 roundtrip。

迁移前的原工作区记录：Adam 在 Bridge monkey patch 环境已完成 20 步训练和第 10、20 步保存；
另一轮从已有第 10 步 checkpoint 恢复并训练至第 20 步。Muon 的多卡记录来自物理 patch 环境。
这些记录不等于此目录入口已重跑多卡验收，也不证明优化器数值或 HF 权重等价。
原始日志位于外部工作区 `outputs/megatron_bridge_sft/logs/20261111-{194201,203222}/`，不随示例分发。
