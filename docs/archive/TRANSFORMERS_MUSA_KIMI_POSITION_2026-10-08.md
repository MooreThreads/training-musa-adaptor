# Kimi 视觉半精度位置插值修复（2026-10-08）

## 问题与修改

新增 `transformers.kimi-k25.position.weighted-bags`，包装
`Kimi_K25VisionPositionEmbeddings.forward`。上轮 router 修复后唯一剩余的相关节点
`Kimi_K25ModelTest::test_generate_with_static_cache` 在 FP16 加权 `embedding_bag`
报 `Unsupported output data type`，本轮该原始节点已通过。

Kimi 将二维位置表按预计算的 16 个 bicubic 邻点加权求和，然后叠加时间位置编码。
补丁只在该模块内部、满足以下完整调用契约时用 MUSA `index_select` + 加权归约替代：

- plain Tensor，table/weights 同设备且 dtype 为 FP16 或 BF16，indices 为 MUSA int64；
- indices 二维，每 bag 4 或 16 个邻点，weights 同 shape，table 二维；
- mode=sum，offsets/max_norm/padding_idx 为 None；无 sparse、scale_grad_by_freq、include_last_offset。

注意 `F.embedding_bag` 的 TorchFunctionMode 入口会展开全部默认 kwargs，匹配依据为该规范化调用。
查表及乘加使用 FP32 中间值，返回 table 原 dtype；保留上游已经量化的插值权重。
时间位置编码、hidden-state 加法、模型参数及原始 forward 保持不变。
不把参数持久改成 FP32，不产生 CPU 数据回退，不改全局 embedding_bag。
CPU、FP32/FP64、不匹配的选项/布局及 tensor subclass 保留原调用。

最终查表采用 index_select，不使用允许负索引绕回的 Python 高级索引。
不额外扫描 indices 的数值，索引检查仍由原生索引算子负责；没有宣称验证非法输入的厂商错误行为。

## 数值依据与失败实验

独立参考使用 CPU FP64 `F.embedding_bag`，输入先量化到待测 dtype 再提升为 double；
对照输出、table 梯度与插值权重梯度，容差使用 torch.testing 对对应输出 dtype 的默认值。
全模块参考同样在 bag 边界调用 CPU FP64 kernel，再转回原输出 dtype，保留原时间项和加法。

直接用 CPU FP16 embedding_bag 的参数梯度作参考曾失败：重复邻点的半精度累加存在额外舍入。
改用相同量化输入的 FP64 独立算子是为对齐数学参考，没有提高容差或删除梯度验证。

曾试验临时提升参数后调用原生 MUSA FP32 embedding_bag：随机加权输入前向明显错误、
反向进程段错误，在未先执行失败半精度 kernel 的独立进程中也复现。
另一方面，简单固定系数 0/1/0.25 的 FP32 前向能通过；不能概括为所有 FP32 输入都错误。
该方案未进入生产。FP32 更一般的 per_sample_weights/autograd 缺陷保留为独立开放项。

## 环境、源码与门控

MTT S5000，torch / torch_musa 2.7.1，Transformers 相邻 checkout 5.16.1。
运行 gate 仍为 Transformers ==5.16.1 / torch_musa ==2.7.1。

| tag | commit | PositionEmbeddings 与 PatchEmbed 调用方 |
| --- | --- | --- |
| v5.15.1 | 550d7b3834670483a4df436541272c055dc364bf | 与当前代码相同 |
| v5.16.0 | 93d1bcfbd2af5798e2f66bf7955e31a537902b64 | 相同 |
| v5.16.1 | 93c8b7b485963a10800c91f55304db6be211c2bd | 相同；实际设备验收 |
| v5.17.0 | 856157a2f3e9594954310df18fdccc31ffddebe9 | 相同；未扩大运行 gate |

文件 `models/kimi_k25/modeling_kimi_k25.py`，两类文本 SHA256 分别为：
`73c966121d6b2f68edb3d007b4583e4b4db082b073154c08dd51a9aadeeec473`、
`f24477636bf5bc50cd56b7e682af5732ea403a45e2eca8f6286a5eafad771dd8`。
其他版本仅有源码证据，未宣称硬件支持；5.17 不是已证实不兼容点。

## 验证与成本

- 8 组独立算子验证：FP16/BF16 × 4/16 邻点 × 连续/非连续，输出与两个操作数梯度通过。
  包含重复索引及负插值系数。
- 2 组真实图像/视频位置模块：输出、hidden 输入及 position parameter 梯度通过。
- 原始 static-cache 节点最终冻结源码回归：1 passed / 0 skipped，退出码 0。
- 原始普通训练、reentrant/non-reentrant checkpoint：3 passed / 0 skipped；
  这些是原测试默认配置，不等同于全模型半精度训练验收。
- 相关模型 shape/门控整体 93 passed；最终改成 index_select 后专属回归再次 9 passed / 84 deselected。
  最终独立设备 smoke 与 static-cache 节点也重新通过。
- quick-check、mypy（52 源文件）、diff whitespace 检查通过。

FP16，16 邻点，table 256 行，5 次预热后 20 次前后向重复，设备同步计时，
峰值为相对预热后基线的 MUSA allocator 额外峰值：

| patches × hidden | 前后向 µs | 额外峰值 bytes |
| --- | ---: | ---: |
| 32 × 32 | 733.29 | 190464 |
| 1024 × 1024 | 950.51 | 207193088（约198 MiB） |

成本来自 `[patches, neighbors, hidden]` 的 FP32 展开及 autograd 中间张量，随输入增长。
不是与不可用 native 半精度 kernel 的加速比较，不宣称整模型吞吐提升；极大图像仍需容量评估。

## 复现与下一步

在 adaptor 仓库运行：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest \
  tests/test_transformers_model_shapes.py tests/test_transformers_model_zero_gates.py -k kimi -q
MUSA_VISIBLE_DEVICES=0 TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  PYTHONPATH="$PWD/src:$PWD/../transformers/src" python tests/kimi_position_smoke.py
```

证据位于相邻 `../transformers-musa-report/development/20261008-kimi-bag/`：
`source-audit.txt`、`smoke-final.log`、`unit-final.log`、`static-final/`（冻结源码与 JUnit）、
`training.xml`、`benchmark.py` / `benchmark-final.log`。
`probe.log` / `fp32-isolated.log` 保留失败候选证据，不能引用为通过。

本节点已修复；报告内其他模型的 eager 失败仍未全部关闭。
FP32 加权 embedding_bag 若继续适配，应先拆分 forward、table grad、per-sample grad 的最小输入，
用新进程复现，避免厂商 kernel 崩溃污染后续结果；再决定是否扩大现有局部补丁的 dtype 范围。
退役前需禁用本 patch，验证原生半精度的输出与两类梯度、真实位置模块及 static-cache 原节点。
