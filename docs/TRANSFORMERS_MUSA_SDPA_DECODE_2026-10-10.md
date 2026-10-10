# Pix2Struct 单 token SDPA 数值修复（2026-10-10）

## 根因与固定反例

原始 `Pix2StructModelTest.test_generative_model` 比较 use_cache=False/True 的
10 token 生成结果，在 MUSA 上失败，CPU 同节点通过。逐次记录实际 SDPA 输入并将
相同输入送到 CPU：绝大部分调用误差约 1e-6，单 query 解码的部分调用误差超过 1。
固定反例：Q=[12,4,1,3]、K/V=[12,4,12,3]、FP32、additive mask=[12,4,1,12]、
scale=1、dropout=0。其后 K 长度为 16 时也出现失配。

连续化与 head 宽度补到 4/8/16/64 均未消除错误；复制 query 到长度 2/4 绕过
该路径，但不采用额外 query 计算作为生产实现。独立小算子分解得到：

| TF32 | 原生融合 SDPA 对 CPU 最大绝对误差 | 小算子分解误差 |
| --- | ---: | ---: |
| 开启 | 1.01283085 | 8.1778e-4 |
| 关闭 | 1.01268089 | 2.3842e-7 |

该证据定位到 MuDNN FP32 math SDPA 单 query 路径，不能据此推广为所有 SDPA 错误。
生产补丁不改变用户 TF32 设置。

## 补丁契约

新增 `torch.ops.sdpa.fp32-single-query-math`，在 `patches/torch_ops.py` 中以普通
AttrPatch 包装 `torch.nn.functional.scaled_dot_product_attention`，保留完整调用签名。
只对以下输入采用分解：

- 同设备、相同 batch/head 的普通四维 MUSA FP32 Q/K/V，query 长度 1，非空序列；
- 可广播到注意力分数形状的四维 FP32 additive mask；
- dropout=0、is_causal=False、enable_gqa=False，未启用 MUSA autocast；
- Math 后端允许；scale 为默认值或有限数值。

按 ATen math 定义在 Q/K 两侧拆分 scale，计算矩阵乘法、加 mask、安全 softmax
及与 V 相乘；全 -inf 行产生零输出和零梯度，其他行的 NaN 不被消除。支持 learned
mask 的梯度和广播梯度归约。不消耗 RNG，不改变全局后端开关，无运行异常后的回退。
非 MUSA、其他 dtype、非零 dropout、GQA、causal、autocast、强制非 Math 后端等
仍委托捕获的原函数。本补丁不承诺覆盖这些未进入分解的单 query 组合。

分解新增若干小算子调用及 [B,H,1,S] 中间张量；尚无端到端吞吐基准，不宣称加速。

## 源码核查与门控

门控仅 `torch ==2.7.1`、`torch_musa ==2.7.1`。按本地固定提交读取：

- PyTorch v2.7.1-rc5 / v2.7.1 的 `attention.cpp::_scaled_dot_product_attention_math`：
  两版目标 SHA256 均为 `769c99bd781b543aecab2a51fd5c9aa23c5f4589d32b0271b87f6d45ca5b9e2e`。
  核查 split scaling、additive mask、safe softmax、最后矩阵乘法与 dtype 行为。
- torch_musa kuae-release-v2.1.4 / v2.1.5 / v2.1.6-rc1 的 `MuDNNMathSDPAFwd`：
  三版目标 SHA256 均为 `70b63a7f42004fff1d8ae3dea3ebed4273670f6c0138834a3c441cc8aa67fca9`。
  均将 query/key/value/mask 连续化后传给 MuDNN RunMath，采用当前 compute mode。

完整 tag→commit→文件哈希在证据 `sdpa-source-audit.json`，目标内容与哈希在
`*-target.cpp`、`target-contracts.json`。厂商源码 tag 不等于发行包兼容范围；
相邻版本拒绝是未验收边界，不能扩大为这些 tag 的设备支持声明。

## 验证与证据

环境：MTT S5000、torch/torch_musa 2.7.1、torchada 1.86、Transformers 5.16.1
源码 `93c8b7b485963a10800c91f55304db6be211c2bd`。

相邻 checkout 证据目录：`transformers-musa-report/development/20261010-cache-numerics/`。

- `current/` 保存 Pix2Struct 和 Wav2Vec2 原始 MUSA 失败；`cpu/` 同两个节点通过。
- `fixed/`：Pix2Struct 原始缓存生成节点通过，Wav2Vec2 预训练节点仍失败，未混同关闭。
- `pix-counterexample.pt`、`probe_pix2struct.py`、`replay-results.json` 和
  `math-results.json` 保存固定反例、不同候选及 TF32 对照；未放入 adaptor 源码仓库。
- `gradients.log`：18 组真实 MUSA 前向/梯度/RNG 对照通过；K 长 11/12/16，head
  宽 3/8，V 宽 5，scale None/1/-0.7，广播 learned mask 与全屏蔽行。与 CPU double
  参考比较 Q/K/V/mask 四项梯度。另 6 组验证 dropout/GQA/causal/非有限 scale/
  autocast/Flash-only 委托原方法。
- `unit.log`：70 passed，包含已有 bool/broadcast/layout/half/empty-row 设备回归、
  注册及精确版本门控检查，以及新补丁 CPU 透传、签名和错误传播。

```bash
# adaptor 根目录
MUSA_VISIBLE_DEVICES=2 TORCH_DEVICE_BACKEND_AUTOLOAD=1 \
  PYTHONPATH=src python tests/sdpa_decode_smoke.py
PYTHONPATH=src python -m pytest tests/test_torch_ops.py tests/test_sdpa_decode.py -q
```

## 仍开放的工作

Wav2Vec2RobustModelTest.test_model_for_pretraining 的“增加 mask 后 loss 必须增大”
断言仍在 MUSA 失败，CPU 通过。其两次 forward 包含训练随机行为，不能仅由本次
现象判定 vendor 缺陷；下一步需固定权重、mask/negative indices 和随机输入，分解
contrastive/diversity loss 及有效 mask 数量，保留原始断言，不放宽容差或修改 RNG。

同轮另外复测了历史剩余 17 个 ZeRO resize 节点：全部在复合模型子模块进入
`deepspeed.zero.Init` 时，因测试 ds_config 未提供 train_batch_size 或
train_micro_batch_size_per_gpu 被 DeepSpeed 配置验证拒绝。入口
`tests/test_modeling_common.py::_deepspeed_zero3` 只设 HfDeepSpeedConfig，
没有提供真实训练 batch，设置 rank/world_size 不能补足该配置。证据在相邻目录
`20261010-zero-final/current/`。不在生产 patch 中默默补 1 或关闭验证；这些节点仍
保留失败，不能将修复过的其他 297 个历史启动器节点推广为全家族关闭。

收尾检查：`ordinary/` 的 Pix2Struct 完整模型前向/训练、文本模型前向均通过；
文本模型 training 由上游主动跳过（合计 3 passed / 1 skipped）。台账 **357 passed**，
quick-check 与 git diff --check 通过，mypy **66 个源文件通过**。最终工作区
`torch_ops.py` 与 `fixed/` 冻结副本字节一致，见 `final-evidence.json`。

全量基线 active 节点跨快照最新观察为 **885 passed / 87 failed / 47 not-observed /
3 skipped**。失败数增加来自 17 个此前未观察节点的实际复测，Pix2Struct 关闭 1 项；
不是本轮引入 17 个新回归。这仍不是当前源码的完整全量验收，整个适配目标保持开放。

后续进展：上述 Wav2Vec2 工作项已定位到非末轴 FP32 概率求和产生负值，并由局部
连续归约修复关闭，见 [perplexity 验收记录](TRANSFORMERS_MUSA_WAV2VEC2_PERPLEXITY_2026-10-10.md)。
本段保留前轮观察，不把新证据改写为当时已完成。
