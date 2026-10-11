# 全盘 disk offload：预算与约束核查（2026-10-09）

## 结论与验证范围

本轮追踪剩余 12 个 bin/safetensors offload 失败，实际诊断重跑 6 个 safetensors 节点，
全部仍失败；未增加绕过预算或 no-split 的生产 patch。每个测试可能遍历多个模型类，
下表记录的是各节点第一个失败模型，不能声明后续模型已验收。
bin 测试成功加载分支使用相同的预算构造；预算结论对它的适用属于源码推断，本轮未再执行 bin。

当前实例的不可拆分块、buffer 常驻策略和显式预算不相容，单纯改变分配顺序不足以解决。
现有 `offload-bfs-fallback` 正确保留了原计划；不能将“全部 disk”改写成虚假 GPU 映射。
这些节点仍记失败，不计为修复、skip 或 deferred_compile。

## 逐模型证据（bytes）

| 第一个失败模型 | 每个 GPU/CPU 预算 | 决定性约束 |
| --- | ---: | --- |
| GPTBigCodeModel | 267573 | bool causal buffer 实占262144，剩5429；offload 的 wpe Embedding 需65536暂存，合计至少327680 |
| HiggsAudioV2TokenizerModel | 3071542 | 不可拆分 quantizer 为3370008，buffer 合计3170328也已超过预算 |
| PeVideoEncoder | 594574 | 不可拆分 embedder.vision_model 为752944 |
| PeVideoModel | 652864 | 不可拆分 video_encoder.embedder.vision_model 为752944 |
| SeamlessM4TForSpeechToText | 157147 | 单个位置编码 buffer 为196584，全部buffer为202888，offload_buffers=False |
| XcodecModel | 2547823 | 不可拆分 quantizer 为3170328，buffer合计也为3170328 |

输入预算来自原始 `test_modeling_common.py` 的 model_split_percents；未人为缩小。
约束来自模型实例和实际 tensor 的 `numel() * element_size()`，而非文件大小或猜测。

## 两个被否决的诊断候选

1. **直接传 set 的 Accelerate BFS**：HF 实例 `_no_split_modules` 为 set，
   Accelerate 1.12 `_init_infer_auto_device_map` 仅识别 list/tuple，其他对象被包装为单元素
   list。set 因此没有匹配任何类名，诊断中出现拆散 quantizer/TimmWrapper 的伪可行候选。
   改为 list 后，Higgs/PeVideo/Xcodec 均回到全 disk。生产 fallback 已规范化列表，未发生
   该误用；没有据早期 `observed.jsonl` 宣称通过。最终以 `normalized-observed.jsonl` 为准。
2. **GPTBigCode 的大小差异**：HF 按 bool 的 element_size=1 byte 计算 bias 262144；
   Accelerate 的 dtype_byte_size(bool)=1/8 将其算成32768，错误给出整个模型放GPU的候选。
   生产 fallback 的完整 size 字典一致性检查正确拒绝它。不能删除该保护以得到绿色测试。

同时检查 helper 捕获身份、quantizer、is_quantized、declared/实际 tied groups：
Xcodec 的 helper 身份一致、无 quantizer、非量化模型，重新构造 fallback 也返回全 disk。
它不是 patch 未激活或注册顺序错误。Seamless另有声明ties尚未真实绑定的差异，
但其单一buffer超过预算已足以阻止当前约束下的布局，不应绕过tie检查。

## 本轮回归改动

扩展 `tests/offload_fallback_smoke.py`，在已有4组CPU/disk和tied-weight布局、独立reserve
检查之外，新增两个真实 planner 拒绝场景：

- 4224-byte AtomicBlock 不可拆分，每设备预算3000；保留全disk。
- 1024-byte bool buffer，每设备预算600；不接受低估buffer后的GPU布局。

断言原预算、参数/buffer对象及data_ptr不变，两个场景均须返回原计划。
真实设备 smoke 退出码0：新增2个拒绝场景、已有4个BFS布局和reserve检查全部通过。
quick-check（ruff、black、isort）通过。
这是保护正确性，不代表上述模型已经适配完成。

## 后续开发决策

要使这些原始测试通过，需要先明确上游测试预算或模型结构契约的修正：
预算必须同时覆盖真实buffer驻留与不可拆分块的加载需求。当前任务不通过改测试预算、
放松no-split、强制offload_buffers或改用户device_map达成通过。
若后续开发更细粒度的模型offload，须证明该模型允许分块，并完成输出、梯度、状态与
checkpoint对照；不能仅删除类名就宣称支持。完整报告仍有其他可直接修复的工作，目标保持进行中。

下一项已定位的可修复问题为3个 `test_bc_torch_dtype`：
Gemma3n `_init_weights` 向Half gradient_clipping buffer填入1e10；
Reformer Local/LSH `_init_weights` 向Half mask_value_float32填入-1e9。
错误来自CPU加载阶段 `Tensor.fill_` 的标量溢出，不是MUSA attention kernel。
可评估模型局部的常量初始化策略，使其与正常FP32模型转Half的行为一致；必须比较
buffer dtype、±Inf是否为预期cast结果、mask/clip前向及梯度，禁止全局 clamp/fill_ 放宽。
此初始化修复尚未实现，不能计入通过数。

## 证据与重现

环境 torch/torch_musa2.7.1，Transformers5.16.1，Accelerate1.12.0，MTT S5000。
源码 checkout 与前轮一致；本轮未改变 gate。

相邻 `transformers-musa-report/development/20261009-all-disk/`：

- `probe.py` / `normalized.log` / `normalized-observed.jsonl`：六节点诊断及真实约束。
- `guard-observed.jsonl`：Xcodec保护条件和重新构造fallback结果。
- `assessment.json`：预算分类；每项status仍为still_failed。
- `observed.jsonl`：早期未规范set的错误候选，仅保留诊断历史。
- `budget-smoke.log`：真实planner拒绝回归。

在 adaptor 目录执行：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=1 PYTHONPATH=src python tests/offload_fallback_smoke.py
bash scripts/ci/quick-check.sh
```

156节点复验清单仍为68 passed / 86 failed / 2 collection-error，本轮没有虚增通过数。
