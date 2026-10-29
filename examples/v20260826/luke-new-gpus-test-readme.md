# 新 GPU 平台 SFT 测试(v20260826)

## 概述

在新 GPU 平台上对 Qwen3.5 系列做 SFT 训练冒烟测试,验证从基础镜像 → 封装镜像 → 单/多卡训练全链路。

测试结果:**Qwen3.5-9B / Qwen3.5-35B-A3B / Qwen3.5-122B-A10B 均可正常运行**。

## 镜像

| 用途 | 镜像 |
| --- | --- |
| 基础镜像 | `pytorch:2.9.0-gpu-py312-cu130-ubuntu24.04-accl` |
| 封装镜像(ac3 平台) | `luke-new-gpus-test-v04` |
| 基础镜像 → 封装镜像 | `env.sh`(尚未端到端验证) |

## 训练脚本

数字开头的 `.sh` 是训练入口。命名规则:`<序号>_<模型>_<卡数>_<batch>_<accumulate>_<seq_len>[_<并行策略>].sh`。

| 脚本 | 模型 | 配置 |
| --- | --- | --- |
| `01_qwen_3.5_9B_1gpu_bs1_ga2_8k.sh` | Qwen3.5-9B | 单卡,bs=1,grad_accum=2,seq=8k |
| `02_qwen3.5_9b_1gpu_bs1_ga2_16k.sh` | Qwen3.5-9B | 单卡,bs=1,grad_accum=2,seq=16k |
| `03_qwen3.5_9b_2gpus_bs1_ga2_8k_ddp.sh` | Qwen3.5-9B | 2 卡 DDP |
| `04_qwen3.5_9b_2gpus_bs1_ga2_8k_zero3.sh` | Qwen3.5-9B | 2 卡 ZeRO-3 |
| `05_qwen3.5_35b.sh` | Qwen3.5-35B-A3B | — |
| `06_qwen3.5_122b.sh` | Qwen3.5-122B-A10B | — |

每个脚本顶部已写明模型和数据路径。以 9B 为例:

```bash
MODEL_PATH=/mnt/data/vsai-tk-det/songpeng.yan/Qwen/Qwen3.5-9B
VAL_DATA=/mnt/data/vsai-tk-det/songpeng.yan/Benchmark_Dataset/benchmark_dataset.jsonl
TRAIN_DATA=/mnt/data/vsai-tk-det/songpeng.yan/Benchmark_Dataset/benchmark_dataset.jsonl
```

## 数据集

**来源**:[rhymes-ai/NeXTVideo](https://huggingface.co/datasets/rhymes-ai/NeXTVideo/tree/main),下载视频文件和原始 JSON(如 `0_30_s_nextqa_oe_qa_processed.json`)。

**格式转换**:原始 JSON 需要转成 messages 格式,每行一条 JSONL:

```json
{"messages": [{"role": "user", "content": "<video>\nWhat is the other boy doing while the boy with green shorts jumped at the end of the video?\nAnswer the question using few words or phrase."}, {"role": "assistant", "content": "looking at the boy."}], "videos": ["/mnt/data/cpfs/songpeng.yan/Benchmark_Dataset/NextQA/NExTVideo/1102/8903248754.mp4"]}
```

**已转换好的样本**:`dataset/v0721.jsonl`,注意里面的 `videos` 路径可能需要按本地情况替换。

**视频路径软链**:JSONL 里视频前缀是 `/mnt/data/cpfs`,当前挂载点是 `/mnt/data/vsai-tk-det`,建一次软链即可:

```bash
ln -s /mnt/data/vsai-tk-det /mnt/data/cpfs
```

## 挂载要求

在 DSW / 训练平台上需要挂载以下两个路径。

**NAS(用户工作区)**

| 字段 | 值 |
| --- | --- |
| 挂载路径 | `/mnt/data/nas/` |
| 用户路径 | `/user-ml/luke.gao/` |
| 文件集类型 | nas |
| URI | `nas://29f3cf4a832-fkk33.cn-wulanchabu.nas.aliyuncs.com` |
| 只读 | 否 |

**CPFS(模型/数据)**

| 字段 | 值 |
| --- | --- |
| 挂载路径 | `/mnt/data/vsai-tk-det` |
| 用户路径 | `/vsai-train-data-sws/vsai-tk-det/` |
| 文件集类型 | cpfs |
| URI | `bmcpfs://cpfs-29000ukj78d13mrwdoy8j-vpc-ejjaye.cn-wulanchabu.cpfs.aliyuncs.com` |
| 只读 | 否 |
