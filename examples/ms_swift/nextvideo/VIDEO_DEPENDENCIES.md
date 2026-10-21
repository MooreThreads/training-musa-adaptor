# MUSA 镜像视频依赖安装与验证

[示例说明](README.md) · [训练上下文检查](check_video_pipeline.py)

本指导针对 **Python 3.10、torch/torch_musa 2.9.0.post1、TransformerEngine 2.13、
ms-swift 4.5.3、qwen-vl-utils 0.0.14** 的 NeXTVideo 示例。
使用 **PyPI CPU 版 TorchCodec 0.8.1 + 系统 FFmpeg 4.4.2 共享库**。
视频在 CPU 解码，模型训练使用 MUSA。

## 本次错误与修复

2026-10-19 训练日志的首个异常是 `Unsupported device: musa:5`，随后 qwen-vl-utils
回退到 torchvision，再出现 `KeyError: 'video_fps'`。原视频有效；显式
`VideoDecoder(..., device="cpu")` 使用原有 TorchCodec 0.9.1 / FFmpeg 4.4.2 就能解码。

TorchCodec 0.8.1 的 VideoDecoder 默认 `device="cpu"`；0.9 起改为 `device=None`
并读取 `torch.get_default_device()`。当前 TE 返回 `musa:<rank>`，而
qwen-vl-utils 的 `_read_video_torchcodec` 没有指定 decoder device，于是请求了
TorchCodec 不支持的 MUSA 解码。版本变化见
[TorchCodec 0.9 发布记录](https://github.com/meta-pytorch/torchcodec/releases/tag/v0.9.0)。

本轮已将 TorchCodec 0.9.1 重装为 0.8.1。FFmpeg 4.4.2 的共享库与真实 CPU 解码已验证，
因此未重装 FFmpeg。没有修改 fps、跳过样本、关闭 strict 或更改厂商 Torch。
以下命令用于手动重建相同组合。

## 1. 确认使用训练解释器

从 training-musa-adaptor 仓库根目录执行。示例默认使用 python3；如果训练时设置了
`PYTHON_BIN`，下面也使用同一个解释器。

```bash
PYTHON_BIN="${PYTHON_BIN:-python3}"
"$PYTHON_BIN" - <<'PY'
import sys
from importlib.metadata import version
print(sys.executable)
print(sys.version)
for name in ("torch", "torch_musa", "transformer_engine", "qwen-vl-utils"):
    print(name, version(name))
PY
```

此处应确认 Torch/MUSA 为 2.9.0.post1。TorchCodec 的官方兼容表将 **0.8 对应 Torch 2.9**，
支持 Python 3.10；此前 Torch 2.7 镜像采用的 `torchcodec==0.3.0` 不应继续用于本镜像。
参考 [0.8.1 安装与兼容表](https://github.com/meta-pytorch/torchcodec/blob/v0.8.1/README.md#installing-torchcodec)。

## 2. 安装 FFmpeg 及共享库

本镜像为 Ubuntu 22.04。若 `ffmpeg -version` 与后续解码检查已通过，可保留当前安装。
在需要安装的镜像内，以 root 执行下面的命令；普通用户使用 sudo：

```bash
apt-get update
apt-get install -y --no-install-recommends ffmpeg
ffmpeg -version
```

Ubuntu 的 ffmpeg 包会安装匹配的 libavcodec、libavformat、libavutil、libswscale、
libswresample 等运行时共享库。TorchCodec 实际链接这些库，只有一个静态 ffmpeg
可执行文件不够。当前验证的是系统 FFmpeg 4.4.2，未使用 CUDA/NVDEC 解码。
本机实际加载 `libtorchcodec_core4.so` 与 `libavcodec.so.58`、`libavformat.so.58`、
`libavutil.so.56`，确认使用系统 FFmpeg 4 的共享库。
官方 0.8.1 文档支持 FFmpeg 4–8；其他版本或厂商构建仍需通过下面的实际解码检查。

## 3. 重装 CPU 版 TorchCodec 0.8.1

```bash
"$PYTHON_BIN" -m pip install --force-reinstall --no-cache-dir --no-deps \
  --only-binary=:all: --index-url https://pypi.org/simple 'torchcodec==0.8.1'
"$PYTHON_BIN" -m pip show torchcodec
```

PyPI 的默认 wheel 是 CPU 版；不要换用 CUDA wheel 索引。`--no-deps` 保留当前已安装的
厂商 torch/torch_musa，不通过 pip 安装普通 PyTorch 来替换它们。
当前实际安装的 x86_64 / CPython 3.10 wheel 为
`torchcodec-0.8.1-cp310-cp310-manylinux_2_28_x86_64.whl`，SHA256：

```text
de167b5a25357483ea89d54211c33ba3212e3ba426c91b6e41a9f0c51c63a946
```

固定 0.8.1 是这组 Qwen reader / TE 默认设备组合的依赖选择，不表示 TorchCodec 0.9
本身不能 CPU 解码。升级到默认跟随设备的版本前，需让调用方显式指定 CPU，并重新验证
训练导入后的完整视频路径；仅重装同一个 0.9.1 不能解决这次错误。

## 4. 验证二进制与真实训练导入上下文

先检查所有源视频的首帧和中间帧，不加载模型权重：

```bash
CHECK_ONLY=1 bash examples/ms_swift/nextvideo/run_qwen3_5_9b_full_sft.sh
```

这个检查显式使用 CPU，因此**单独通过它不能发现默认设备问题**。继续运行训练上下文
检查：它先导入与 worker 相同的 `train_sft.py`，再加载本地 tokenizer/processor，对数据
执行 Qwen3.5 `template.encode`，不加载 9B 权重、不执行训练，也不写入训练数据。

```bash
export TORCH_DEVICE_BACKEND_AUTOLOAD=1
export TRAINING_MUSA_ADAPTOR_ENABLED=1
export TRAINING_MUSA_ADAPTOR_AUTOLOAD=1
export FORCE_QWENVL_VIDEO_READER=torchcodec
export TORCHCODEC_NUM_THREADS=1
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 "$PYTHON_BIN" \
  examples/ms_swift/nextvideo/check_video_pipeline.py
```

默认使用 `/home/mount/sam.chen/models/Qwen3.5-9B` 与
`/home/mount/sam.chen/datasets/NeXTVideo_subset/train.jsonl`；其他路径用 `--model`、
`--source` 指定。可先加 `--limit 1` 快速检查，再去掉该参数验证全体样本。
最终应输出 `VIDEO_PIPELINE_PASS`；检查同时要求 CPU 视频像素、有效 token 和 assistant labels。

2026-10-19 本机已验证：32/32 视频样本编码成功，842–1257 tokens，无 torchvision 回退；
原首个视频 metadata 为 2303 帧、约 29.97003 fps。运行时默认设备仍为 `musa:0`，
TorchCodec 实际返回 CPU 视频。日志保留在 `/tmp/tma-video-pipeline-all.log`。
这些结果验证数据准备路径，不能替代模型前后向、优化器或完整训练验收。

## 5. 重新启动训练

```bash
export TRAINING_MUSA_ADAPTOR_AUTOLOAD=1
bash examples/ms_swift/nextvideo/run_qwen3_5_9b_full_sft.sh
```

依赖重装后使用新进程启动，不复用已经导入旧 TorchCodec 的 Python 进程。
如再次出现 `video_fps` 异常，先查看它之前的 TorchCodec 原始异常，再检查实际解释器和
安装版本；不要为缺失 metadata 填写任意 fps 或丢弃视频帧。
