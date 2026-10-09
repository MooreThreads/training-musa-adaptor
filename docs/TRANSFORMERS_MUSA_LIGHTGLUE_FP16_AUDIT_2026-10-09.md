# LightGlue FP16 与关键点 pipeline 续轮核查（2026-10-09）

本轮没有新增生产 patch。固定反例改变了剩余工作的归因：不能因错误消息出现 nan/inf，
就修改 attention 精度、替换 backend 或把输出强行归零；不能把 pipeline 的首点坐标误读为数量。
原始失败均保持开放，完整非 compile 适配目标继续。

## FP16 原始失败与完整模型回放

选取原始 `LightGlueModelTest::test_eager_matches_sdpa_inference_02_fp16_pad_left_no_attn_mask_sdpa_kernels`。
在原测试抛出 ValueError 后，从真实调用栈保存模型、输入和输出，没有改测试断言。
配置为 FP16、batch=7，最终 hidden_states 形状 `[14,256,64]`。

冻结样本的 eager/SDPA 输出均完全有限，最大绝对差 `4.76837158203125e-6`。
错误文本的 inf 是 FP16 相对差值统计产生的：分母 `abs(eager)+1e-12` 在零值处仍可舍入为零。
这不等于模型本身输出 inf。

真实测试对 CPU/CUDA FP16 配置有专门容差；`musa` 未列入已知设备分支，落入
`atol=1e-7, rtol=1e-4` 默认分支。源码位于 tests/test_modeling_common.py 的
_test_eager_matches_sdpa_inference，容差选择与报错计算均已核对。

完整模型、同一输入在两个设备分别比较 eager 与 SDPA：

| 设备 | 两种后端最大绝对差 | 按 MUSA 默认严格值逐行比较 | 模型输出 |
| --- | --- | --- | --- |
| CPU | 3.814697265625e-6 | 14/14 行不通过 | 全部有限 |
| MUSA | 4.76837158203125e-6 | 14/14 行不通过 | 全部有限 |

MUSA 完整回放与保存的原始 eager、SDPA 输出均逐位一致。CPU 和 MUSA 模型本身的最终
hidden_states 不能按同一关键点索引直接宣称接近：检测器输出的选点/排列也可能不同，
本轮只比较各设备内部同权重的两种 attention backend。
诊断中按上游已有 CPU/CUDA FP16 容差检查均通过，但没有把这种诊断计为原始测试通过，
没有修改容差、添加 skip 或替换运行设备名称。

早期仅凭 config/state_dict 重建时遗漏原测试将归一化 epsilon 改为 1.0 的非参数设置，
因此早期较大差值不作为结论；pre-epsilon-* 保存该实验。最终 capture.py/replay.py 保存并
回放完整模型对象，replay.json 中的 saved_*_max_abs=0 证明 MUSA 重现原始输出。

上述证据只直接覆盖这一个冻结反例。其余七个 FP16 节点仍需逐个验证，不能因此直接关闭。
下一步先对其余节点记录输出有限性与真实差值；若存在超出正常舍入的差异，再固定进入
attention 的 Q/K/V/mask 与 CPU double 对照，定位必要的小算子 patch。
若仅为设备容差分支，向上游提交带独立数值证据的测试设备支持变更，不在生产 adaptor
中改变模型计算来追逐比 CPU/CUDA 更严格的未识别设备默认值。

## Pipeline 默认设备与首匹配排序

原始两个 keypoint pipeline 失败的 `592 != 698` 是首个匹配点 x 坐标；上一轮文档误写
“匹配数量”，现已更正。明确核验 pipeline.device 与首个模型参数 device 后：

| 加载方式 | 实际设备 | 预期点在排序中的索引 | 匹配总数 |
| --- | --- | --- | --- |
| 原 pipeline 默认加载 | CPU | 1 | 272 |
| 显式 CPU device_map | CPU | 1 | 272 |
| 显式 MUSA device_map | MUSA | 0 | 288 |

CPU 前两个分数分别是 0.9905539155、0.9905459285，仅差约 8e-6。
MUSA 下对应两点顺序交换，分数约 0.9905859828、0.9905771017，原单对图像断言通过。
这是首点预期对排序敏感的证据，不是整组匹配已等价的证据；272/288 的数量差异仍需
检测器、descriptor、transport 与阈值前后逐层对照。两个原始默认设备节点继续 failed。
不修改 pipeline 默认设备，不按测试坐标人为重排，也不宣称本轮关闭了这两个用例。

## 证据和后续范围

环境沿用 torch2.7.1 / torch_musa2.7.1 / HF5.16.1、MTT S5000。
相邻 checkout（不随 adaptor 源码分发）的证据：

- transformers-musa-report/development/20261009-lightglue-fp16/：capture.py、capture.json、
  repro.pt、replay.py、replay.json，完整固定反例与 CPU/MUSA 对照。
- transformers-musa-report/development/20261009-keypoint-audit/：pipeline_devices.py、
  pipeline-devices.json、pipeline_rank.py、pipeline-rank.json，显式参数设备与真实排序。
- pipeline-cpu.xml 仅设置测试设备环境变量；显式设备证据以上述 JSON 为准。

不把 156 节点子集当作全量目标；当前子集 86 passed / 68 failed / 2 collection-error 未变。
继续处理未验证的 vendor 与训练失败。Kosmos2.5 续写项的下一步应先核验默认位置偏移：
上游 prepare_inputs_for_generation 明确丢弃 position_ids，让 embedding 按 padding_idx
偏移重建；原始通用用例手动输入零起点位置。需要比较这两条路径的真实位置，再判断
是否属于 FA2 算子错误，不能先改 cache 或 kernel。
