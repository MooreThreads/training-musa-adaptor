# Wav2Vec2 预训练 perplexity 归约修复（2026-10-10）

## 根因及修复范围

`Wav2Vec2RobustModelTest.test_model_for_pretraining` 在 MUSA 上因 loss 为 NaN
失败，同一原始节点在 CPU 通过。固定输入捕获证明这不是“增加 mask 后随机损失下降”：
两次 mask 数为 208/327（shape [13,35]），contrastive loss 有限，而 perplexity 和
由其计算的 diversity loss 出现 NaN。

实际 codevector softmax 概率 shape=[455,2,320]，最小概率约 5.59e-18，全部有限且
非负；`torch.where` 的 mask 选择与 CPU 逐元素完全相同。但 MUSA `sum(dim=0)`
对这组非负输入产生 **-2.8408192e-7** 的最小和，随后 xlogy 对负边际概率返回 NaN。
这不是 xlogy(0,0) 缺陷；其零值和次正规数最小测试正常。

固定概率重放：

| 归约实现 | 最小概率和 | 对 CPU sum 最大绝对误差 |
| --- | ---: | ---: |
| 原始 FP32 sum(dim=0) | -2.8408192e-7 | 1.5258789e-5 |
| 移动归约轴到连续末维后 sum | 5.3803735e-9 | 3.8146973e-6 |
| FP64 sum 再转 FP32（仅诊断） | 5.3803730e-9 | 7.6293945e-6 |
| 逐样本相加（仅诊断） | 5.3803713e-9 | 3.8146973e-5 |

分别用 where、连续化 mask、masked_fill、乘 mask 构造输入，原始 sum 均复现同样
错误；排除了 mask 选择路径。采用连续末维归约，不截断负值、不重新归一化概率。

新增普通 AttrPatch `transformers.wav2vec2.perplexity-contiguous-reduction`，实现位于
`patches/transformers/audio_quantization.py`，显式注册到 transformers 套件。
目标为静态方法 `Wav2Vec2GumbelVectorQuantizer._compute_perplexity(probs, mask=None)`：

- 仅匹配普通非空三维 FP32 MUSA probs，mask 为 None 或同设备且样本数匹配的 bool tensor。
- 保留原 mask 选择，将样本轴移到末维并 contiguous 后 sum；无 mask 时同样对连续
  样本轴 mean。保留原来的 mask.sum 分母及 xlogy/exp 熵公式。
- 保持 dtype/device、梯度、输入不变、随机状态和 staticmethod 绑定；其他输入委托原方法。
- 全零 mask 仍产生上游定义的 NaN，不“修复”为 0；零概率仍使用 xlogy(0,0)=0。
- 不对全局 torch.sum 打补丁，也不声称其他模型和所有归约轴已得到修复。

此布局转换增加一次 device 内 contiguous 拷贝；固定反例额外张量约 1.11 MiB。
没有 CPU 搬运、host 同步或概率扫描分支。未做端到端吞吐基准，不宣称加速。

## 版本依据

精确门控为 Transformers 5.16.1、torch 2.7.1、torch_musa 2.7.1。

| HF tag | commit |
| --- | --- |
| v5.15.1 | `550d7b3834670483a4df436541272c055dc364bf` |
| v5.16.0 | `93d1bcfbd2af5798e2f66bf7955e31a537902b64` |
| v5.16.1 | `93c8b7b485963a10800c91f55304db6be211c2bd` |
| v5.17.0 | `856157a2f3e9594954310df18fdccc31ffddebe9` |

四版 `_compute_perplexity` 内容一致，SHA256 为
`73eec6e128e1dc7a4aa4b351cce32dbd3841fe49e94cdcac5e819119252210ee`；同时读取
quantizer.forward 与 pretraining.forward 的调用契约。邻近版本拒绝仅表示未验收，
不是已证明不兼容，不因源码一致扩大硬件支持范围。

厂商 kuae-release-v2.1.4 / v2.1.5 / v2.1.6-rc1 的 `Reduce.cpp::ReduceCall`
均将输入连续化后按 dim 调用 MuDNN Reduce；目标 SHA256 一致：
`873b41476834aad580173e588ce7528bb67c15724c279ef8765dfec9d505c84f`。
完整固定提交、目标及文件哈希见证据的 source-audit.json/vendor-source-audit.json。
厂商内部 tag 不等同于 Python 包的适配支持声明。

## 真实验证

环境：MTT S5000，torch/torch_musa 2.7.1、torchada 1.86、HF 5.16.1。
相邻 checkout 证据目录：
`transformers-musa-report/development/20261010-wav2vec2-loss/`。

- `capture.json` / `capture-probs.log`：原始损失分量、mask 数、负边际概率；
  `probabilities.pt` / `replay.json`：固定反例与独立归约候选。大张量不放入 adaptor 仓库。
- `fixed/`：冻结源码下原始预训练用例 **1 passed**，保留原始断言。
- `gradients.log`：无/全/部分/单样本 mask、非连续输入五组 CPU double 前向及概率
  梯度对照通过；masked 样本梯度为零，RNG 与输入保持不变；另验证零 mask NaN 和
  one-hot 零概率行为。最大观测输出误差 5.88e-5、梯度绝对误差 2.72e-5，均在记录的
  FP32 相对/绝对容差内，未修改上游数值断言。
- `unit.log`：**11 passed**，覆盖 CPU/异常/非法关键字透传、套件、版本边界与
  staticmethod 类/实例访问绑定。
- `ordinary/`：普通模型前向 **1 passed**；training 与 gradient checkpointing 因
  上游 ModelTester.is_training=False 而 **2 skipped**，不记为训练验收通过。
- `train_step.py` / `train-step.json`：额外用捕获的真实权重和两组输入完成两次
  MUSA 预训练 forward/backward/AdamW 更新，loss/perplexity 有限，58 个梯度张量
  全部有限，quantizer.weight_proj 梯度非零、参数真实更新。该实验不证明所有训练
  配置、梯度 checkpoint 或 optimizer checkpoint 恢复均已覆盖。

```bash
# adaptor 根目录；设备脚本显式安装补丁。
MUSA_VISIBLE_DEVICES=2 TORCH_DEVICE_BACKEND_AUTOLOAD=1 \
  PYTHONPATH=src python tests/wav2vec2_perplexity_smoke.py
PYTHONPATH=src python -m pytest tests/test_wav2vec2_perplexity.py -q
```

这关闭上一轮 SDPA 文档中记录的 Wav2Vec2 预训练 NaN 工作项。全量适配仍未完成；
其他模型的概率归约若出现同类反例，应单独核对调用契约，不直接扩大本补丁范围。

收尾：台账检查 **360 passed**，quick-check、git diff --check 通过，mypy
**67 个源文件通过**。交付补丁文件与 `fixed/` 冻结副本 SHA256 相同，见
`final-evidence.json`。全量 baseline-active 的跨快照观察更新为 **886 passed /
86 failed / 47 not-observed / 3 skipped**；此索引不是当前源码的一次全量重跑，
整体适配目标仍开放，compile/Inductor 继续按 torch_musa 2.7.1 的范围延期。
