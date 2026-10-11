# FSDP 原始环境一致性验收与 MUSA 设备规范（2026-10-10）

FSDP1、FSDP2 两项原始 `torchrun_accelerate_*_env_parity` 用例已在两张 MTT S5000 上通过。修复属于测试启动配置：接入上游公开的外部设备规范接口，使用真实 `musa` 标签和设备回调；没有修改上游断言、增加 skip 或伪造设备属性，没有新增生产 patch ID。

## 问题与解决

当前 Transformers 5.16.1（commit `93c8b7b485963a10800c91f55304db6be211c2bd`）的 `testing_utils` 默认设备计数表不含 musa。直接设置 `TRANSFORMERS_TEST_DEVICE=musa` 会走默认计数 1，多设备用例无法正确收集。此前用 cuda 兼容标签能读到两张设备，但 FSDP parity 会将 `cuda:rank` 与真实 `musa:rank` 比较而失败。

新增 `tests/transformers_musa_device_spec.py`，通过 `TRANSFORMERS_TEST_DEVICE_SPEC` 注册：

| 上游规范字段 | 实际回调 |
|---|---|
| DEVICE_NAME | musa |
| DEVICE_COUNT_FN | torch.musa.device_count |
| MANUAL_SEED_FN | torch.musa.manual_seed |
| EMPTY_CACHE_FN | torch.musa.empty_cache |

回调使用真实 backend，不硬编码设备数量，不覆盖任何测试函数。当前上游接口只装载这三项回调；这不等于全部 memory/stream/device-property 测试工具已经支持 MUSA。

相邻报告仓库的 `run_selected.py` 增加可选 `--device-spec`：复制规范文件到新运行目录，记录来源与 SHA256，保留 `TRANSFORMERS_TEST_DEVICE_SPEC` 命令环境证据，并从冻结目录执行上游绝对路径测试节点。未传此选项时执行目录和节点规则不变。要求显式设置 `TRANSFORMERS_TEST_DEVICE`，防止设备身份不明确而混淆 CPU/MUSA 观察统计。

上游加载器要求规范文件同时可由文件路径和模块名找到。runner 使用固定 basename `device_spec.py`，不在上游 checkout 放文件、改源码或创建软链接。

## 复现与结果

环境：torch/torch_musa 2.7.1，Transformers 5.16.1，两张可见 MUSA 卡（物理 6/7）。在相邻 `transformers-musa-report` checkout 执行：

```bash
TRANSFORMERS_TEST_DEVICE=musa RUN_SLOW=1 python run_selected.py \
  --inventory development/20261008-baseline/inventory-20260929.jsonl \
  --nodes-file development/20261010-fsdp-parity/nodes.txt \
  --device-spec ../training-musa-adaptor/tests/transformers_musa_device_spec.py \
  --output development/20261010-fsdp-parity/new-run \
  --devices 6,7 --mode distributed --timeout 900
```

输出目录必须不存在。已完成证据在 `development/20261010-fsdp-parity/device-spec/`：冻结适配源码与规范文件、manifest、命令、JUnit、stdout/stderr；规范 SHA256 为 `ed487ac7edff463f09c8fc281d4b317176f4a302713126e2601af375ef5dff5f`。

两项均 passed，0 skipped，总耗时约 111 秒。每项分别通过 torchrun 与 Accelerate 启动两个 rank，核对 world size、rank/local rank、真实设备、FSDP plugin 版本及 Trainer 开关。

**这两项只覆盖 Trainer/Accelerator 初始化与环境一致性，不执行训练、梯度归约、优化器更新或 checkpoint 恢复，不能作为完整 FSDP 训练验收。** 原 cuda 标签运行的两项失败保留在 `current/`。

## 同轮音频 codec 复验

Qwen2.5 Omni 与 Qwen3 Omni MoE 的 `test_chat_template_audio_from_video` 原始用例均仍失败，证据在报告 `development/20261010-audio-codec-retest/current/`。这不否定此前图像 codec 修复：当前失败是 MP4 中的音频解码。

本机元数据核对：torchcodec 未安装且不可 import，torchaudio 为 2.7.1a0+95c61b4，PyAV 为 17.1.0，soundfile 为 0.13.1。上游 auto 选择到 librosa 后，对 MP4 提前报错；并非已经进入 GPU kernel 后失败。

后续应评估已安装 PyAV 的音频流选择、FFmpeg mono downmix、重采样、时间戳/空流及错误语义，与独立解码参考核对后再决定局部 auto 后端扩展。显式 torchcodec/librosa/torchaudio 请求应保持原有行为，不能捕获所有解码失败后换后端重试。当前没有宣称 PyAV 桥接已实现，也没有通过修改文件类型或过滤异常关闭这两项。

后续进展：上述两项视频音频失败已由 [PyAV 自动后端](TRANSFORMERS_MUSA_PYAV_AUDIO_2026-10-10.md)通过原用例；此处保留修复前环境分析。
