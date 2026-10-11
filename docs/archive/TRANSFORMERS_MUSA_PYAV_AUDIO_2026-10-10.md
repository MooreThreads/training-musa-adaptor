# PyAV 视频音频自动后端（2026-10-10）

新增 `transformers.audio.video-pyav-auto`，使用当前已安装的 PyAV 17.1.0 解决 TorchCodec 缺失时视频音频的预处理失败。Qwen2.5 Omni 与 Qwen3 Omni MoE 的两个原始 `test_chat_template_audio_from_video` 均通过；没有安装额外依赖、修改上游源码或测试断言。

## 触发条件与契约

版本门控为 Transformers ==5.16.1、av ==17.1.0、torch_musa ==2.7.1。工厂只在 TorchCodec 不可 import 且 PyAV 可 import 时提供替换；已安装的 TorchCodec（包括版本不适用或内部依赖损坏）保留原路径与原错误，不在失败后偷偷换解码器。

仅处理 backend="auto"、字符串源且 `_format_from_source` 识别为 mp4/m4v/mov/mkv/webm/avi 的请求。采样率为 None 或正整数。数组、普通音频文件、无格式提示的原始 base64、非法参数、显式 torchcodec/librosa/torchaudio/其它 backend 均委托原函数。未新增 backend 参数值。

处理流程：

1. 捕获并复用上游 `_resolve_audio_source`，沿用 URL、文件、data URI 和 timeout 行为，只解析一次。
2. PyAV 以只读方式打开文件或 bytes，使用 `streams.best("audio")`（FFmpeg av_find_best_stream）选择音轨。
3. AudioResampler 使用 mono、fltp、目标采样率；处理所有解码帧并 flush 重采样器尾部。
4. 返回一维 float32 NumPy 数组；没有 GPU tensor 搬运、模型计算或梯度实现的改变。

不存在音轨或没有样本时明确报错；损坏输入、下载/解码/重采样异常直接传播，不重试其他 backend。容器用 context manager 关闭。完整音频会放入主机内存并拼接，与原 load_audio 的整段返回契约一致；未做流式/大文件峰值内存优化，也没有吞吐提升声明。

## 来源与门控依据

实际 torch/torch_musa 2.7.1；HF 当前源码 commit `93c8b7b485963a10800c91f55304db6be211c2bd`。PyAV 17.1.0 使用 libavcodec 62.28.101、libavformat 62.12.101、libswresample 6.3.101。当前 torchcodec 未安装，torchaudio 2.7.1a0+95c61b4 只有 soundfile 后端，无法作为 MP4 解码实现。

核对以下固定 HF 发行源码的 load_audio、格式识别与源解析：

| 版本 | commit | 核对 |
|---|---|---|
| 5.15.1 | 550d7b3834670483a4df436541272c055dc364bf | audio_utils 文件与 5.16.1 相同 |
| 5.16.1 | 93c8b7b485963a10800c91f55304db6be211c2bd | 实际验收版本 |
| 5.17.0 | 856157a2f3e9594954310df18fdccc31ffddebe9 | 三个目标均存在，文件已有变化，未扩大运行范围 |

源码 URL、哈希和目标片段见相邻报告 `development/20261010-pyav-audio/source-audit/`。PyAV best-stream 和 AudioResampler 的 API 以当前安装版本文档与真实调用核对；没有声明跨 PyAV 版本兼容。

## 验证

证据根目录为相邻 `transformers-musa-report/development/20261010-pyav-audio/`，独立检出本仓库需另取报告。

- `original-fixed/` 与最终冻结源码 `final/`：两个原始 Omni 用例均 passed，0 skipped；最终验收以 final 的 manifest/JUnit 为准。
- `tests/test_audio_decode.py`：18 项通过。包含三组真实无损 PCM（48k→16k、44.1k→16k、双声道→单声道）、字节源等价、无音轨/损坏文件、显式 backend 委托、安装的 TorchCodec 优先、实际参数声明及版本拒绝。
- 独立常量 PCM 参考最大差约 1.64e-7；stereo downmix 对照 `(L+R)/sqrt(2)`。另用量化后的 1kHz 正弦波，对照目标时间轴的解析正弦，验证重采样后相位/幅度；边缘滤波瞬态排除在解析正弦比较之外，完整输出长度仍检查，误差预算为三个 PCM 量化步长。
- 上述参考没有调用本补丁生成预期值；不宣称与未安装的 TorchCodec 对所有编解码器逐样本等价。
- `final-checks.log`：音频、签名、台账合并回归 484 passed；`final-evidence.json` 保存源码与最终冻结副本一致性。
- `explicit.log`：关闭自动入口后的显式 install 路径通过，返回 19691 个 float32 样本。
- `quality-final.log` / `mypy-final.log`：质量检查通过，mypy 检查 70 个源码文件通过。

可在本仓库执行：

```bash
python -m pytest tests/test_audio_decode.py tests/test_patch_signatures.py tests/test_ledger.py -q
bash scripts/ci/quick-check.sh
python -m mypy src
```

真实 codec 测试使用 integration marker，PyAV 不可用时仅这些真实依赖测试允许 skip；本轮全部执行通过。纯工厂/委托单元测试不依赖 PyAV 安装。

## 激活方式与限制

已验证 torch-first 自动入口。推荐在导入音频工具前先导入 torch；若关闭自动加载，则显式 install：

```python
import torch
import training_musa_adaptor as adaptor
adaptor.install()
from transformers.audio_utils import load_audio
waveform = load_audio("clip.mp4", sampling_rate=16000)
```

直接 audio-first 导入在本环境会于音频模块已经执行时才间接加载 torch，自动 watcher 未捕获其完成边界，补丁仍为 pending；`transformers-first.log` 和 `framework-only-state.log` 保留失败。此前诊断中的“可能没有加载 torch”已被实际状态否定。这一导入顺序限制未在本轮通过修改公共引擎解决，不应宣称任意导入顺序都支持。

本轮没有独立验证复杂时间戳间隙、动态格式变化、多音轨优先级、所有视频编码及超长媒体。它们继续遵循 PyAV/FFmpeg 的选择和报错行为；若用户需要具体场景，应补独立媒体对照后扩大验收声明。
