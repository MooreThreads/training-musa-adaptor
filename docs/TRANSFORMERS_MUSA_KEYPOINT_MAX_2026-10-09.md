# LightGlue / SuperGlue 的 max 布局修复（2026-10-09）

## 已定位的根因

两个原始 `test_batching_equivalence` 在 CPU 均通过、MUSA 均失败。
固定同一套权重和输入的逐层对照显示，SuperPoint 卷积、池化及检测到的关键点在
batch 与单行执行间完全一致。关闭 TF32 后，MUSA 匹配索引仍相差 256，分数相差约 0.498。
因此本轮没有改动卷积精度、关键点排序或模型阈值。

独立算子反例使用随机 `[B,257,257]` 张量，取 `[:, :-1, :-1]` 后执行 `max(1/2)`：

| 输入 | FP32 / FP16 / BF16 的值与索引 |
| --- | --- |
| B=1，带行间空隙的切片 | 与 CPU 不一致，FP32 最大值误差可达 1.4225 |
| B=1，同一切片 contiguous 后 | 与 CPU 逐位一致 |
| B=2，原切片和 contiguous | 均与 CPU 逐位一致 |

两个模型恰好都在匹配分数矩阵去除 dustbin 末行末列后做此 reduction。
本机 vendor `MaxDim -> ReductionIndices -> ReduceIndicesCall` 把输入原布局传给
`CreateMUTensor(self, permute_if_not_contiguous=false)`，再调用 muDNN reduction。
该源码与实测证明布局相关，但不足以断言闭源 kernel 内部具体哪条指令有误。

## 补丁与边界

- `transformers.lightglue.matching.max-layout`：包装 `get_matches_from_scores`。
- `transformers.superglue.matching.max-layout`：包装 `SuperGlueForKeypointMatching._match_image_pair`。

原函数内部使用有作用域的 TorchFunctionMode，仅截获 `Tensor.max`：plain MUSA tensor，
FP32/FP16/BF16，rank=3，batch=1，最后一维 stride=1、倒数第二维 stride 大于行宽，
非连续，dim 为 1/2 或对应负值，且无 out 参数。先 contiguous，再调用原生 max。

CPU、tensor subclass、其他布局/算子均走原路径；原参数、返回结构、异常及梯度保留。
作用域结束或异常退出均恢复 mode；不替换全局 Tensor.max，也不复制上游匹配算法。
这是一项模型调用范围内的小算子修复，不能宣称所有 MUSA max/argmax 已修好。

当前两次 reduction 各产生一次分数切片复制；256×256 FP32 矩阵每次约 256 KiB。
没有新增 CPU 数据搬运、数值扫描或设备同步，尚未做吞吐/峰值显存基准。

## 验证

环境：MTT S5000、torch2.7.1、torch_musa2.7.1、Transformers5.16.1。
实际 HF revision：`93c8b7b485963a10800c91f55304db6be211c2bd`。
vendor 参考 checkout `/home/torch_musa` revision：`1569808b657caa95b9c109df88a6a9dac2cba461`。

- 原始两个模型批量等价节点：2 passed，未修改上游用例或容差。
- 专用补丁测试：20 passed，无 skip，退出码 0。
- 其中真实设备 smoke：36 组独立 CPU 对照，覆盖三种 dtype、单/多批次、矩形和大矩阵、
  非零 storage offset、正负 dim、keepdim、相同最大值首索引、NaN 和完整输入梯度。
- 同时检查 CPU/非普通 Tensor 透传、异常清理和全局 Tensor.max 身份不变。

## 扩大回归与开放项

相邻补丁、模型门控和台账回归 397 passed；格式检查、mypy 54 个源码文件及 diff 检查通过。
扩大模型测试得到 150 passed / 10 failed / 158 skipped；不能把 skip 当作验收。
其中两个全局 device 用例的子进程使用相对 tests 路径，第一次从工作区根目录启动导致
找不到测试。随后从 transformers 目录、使用绝对 PYTHONPATH 复测：开启和禁用本轮
补丁都得到 2 passed / 8 failed，失败节点一致。其中一个节点的差值统计在 nan/inf 间变化，
不宣称所有错误消息逐字相同，详见 regression-comparison.json。
校正后的这一组模型结果为 152 passed / 8 failed / 158 skipped。

八个失败属于 LightGlue FP16 eager/SDPA hidden_states 数值比较，仍待独立定位。
下一轮应固定权重及输入，比较进入 matcher 前各层真实值；错误文本里的 nan/inf 来自
相对差值统计，不能仅凭该文本断言模型输出非有限值。不要修改断言容差或关闭指定 backend。

两个原始 keypoint pipeline 节点仍失败：首个匹配点的 x 坐标为 592，测试预期 698；旧错误坐标为 606。
此前把该字段描述为匹配数量有误，已按上游断言更正。
修复已纠正可独立证明的 max 读值错误，但不能据此关闭整条 pipeline。后续需固定真实 checkpoint
与图像，将检测器、descriptor、transport 分数和匹配输出逐层对照 CPU，继续定位剩余差异。

续轮已核验：原 pipeline 默认实际运行于 CPU（pipeline.device 与模型参数设备均为 CPU），
不能根据测试环境变量把该失败算成 MUSA 执行。显式 CPU 同样首点 x=592，预期点 x=698
位列第二；两者分数仅差约 8e-6。显式 MUSA device_map 加载后，原单对图像断言通过，
预期点排第一。但总匹配数 CPU=272、MUSA=288，尚未证明完整检测/匹配集合等价。
保留两个原始 pipeline 的 failed 状态，不改默认设备或人为重排匹配结果来满足硬编码首点。
证据为 pipeline-devices.json 和 pipeline-rank.json；pipeline-cpu.xml 仅设置测试设备变量，
真正显式设备的独立对照以这两个 JSON 为准。

156 节点子集现为 86 passed / 68 failed / 2 collection-error；其中 1 个 failed 为
compile 延期项，active 为 86 passed / 67 failed / 2 collection-error。不代表全部目标的剩余数。

## 源码与门控

以下四版的两个目标函数分别逐字一致，原调用链均在去除 dustbin 后执行两次 max：

| HF版本 | commit |
| --- | --- |
| v5.15.1 | `550d7b3834670483a4df436541272c055dc364bf` |
| v5.16.0 | `93d1bcfbd2af5798e2f66bf7955e31a537902b64` |
| v5.16.1 | `93c8b7b485963a10800c91f55304db6be211c2bd` |
| v5.17.0 | `856157a2f3e9594954310df18fdccc31ffddebe9` |

vendor MaxDim、ReductionIndices、ReduceIndicesCall 三段实际源码也已审计：

| torch_musa tag | commit |
| --- | --- |
| v2.7.0-rc3 | `8ae54fa75a9b9b6f9fadadd1d3df7220820e9fb1` |
| v2.7.1 | `5ee0a6470c70733f999a00cb262b43f86cfe888b` |
| v2.9.0 | `0680da1076fd19e95c749395119e28b22ef4b7bc` |

这三段源码在上述版本一致，但 muDNN 二进制可能不同；不能据此推断其他版本也存在同一 bug。
完整函数片段、SHA256 保存在 vendor-source-audit.json 和 musa-*-max.cpp。

运行 gate 限定 HF==5.16.1 / torch==2.7.1 / torch_musa==2.7.1。
其他 HF 版本仅源码审计，未做设备验收；不把保守排除边界描述为已证明不兼容。
退役前需在禁用补丁的新进程同时验证原生切片 max 的值、首索引、梯度及两个模型原始用例。

## 复现与证据

在 adaptor 目录：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest tests/test_keypoint_max.py -q
bash scripts/ci/quick-check.sh
python -m mypy src
```

相邻 checkout `transformers-musa-report/development/20261009-keypoint-audit/` 保存：

- cpu.xml / current/：真实 CPU 通过、冻结源码 MUSA 失败基线。
- stages.py / stages.log：同权重 CPU/MUSA、TF32 开/关的逐层诊断。
- max_probe.py / max-probe.log：不加载 adaptor 的原生 max 独立反例。
- fixed/：修复后的冻结源码、manifest、原始两节点 JUnit。
- unit.log：专用单元/设备验收；source-audit.json 与逐版本函数：实际源码契约。
- models-regression.xml：相关模型前向、attention、隐藏状态回归。
- pipelines/：两个原始关键点 pipeline 节点的独立复查，不用模型通过替代 pipeline 结果。

全部 09-29 非 compile 目标仍在继续；此轮只关闭有原始通过证据的节点。

后续固定反例及默认设备核查见 [FP16 与 pipeline 续轮记录](TRANSFORMERS_MUSA_LIGHTGLUE_FP16_AUDIT_2026-10-09.md)。
