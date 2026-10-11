# 最新基线核对与 CPU kernel 路由修复（2026-10-08）

本轮修复五个模型中八个 CPU tensor 误入 Triton 的原始失败节点，并将后续开发清单对齐到用户指定的 `REPORT_2026-09-29.md`。Qwen4-exp 的完整非 compile 失败组从 151 passed/15 failed 改善为 **155 passed/11 failed**；没有把剩余数值/offload 问题记为完成。

## 基线来源纠正

原有 `adaptation-plan/inventory.jsonl` 的 3,626 行全部来自 **09-28** run。它仍保留用于历史复现，本轮未覆盖。

新清单由 09-29 run 的逐文件 results 生成并逐项核对：**1,517 failed + 2 collection error = 1,519 个唯一节点**。两项 collection error 保留为文件级复现入口。每行记录源 result 路径及 SHA256、原始消息、签名、粗分类与选择策略。

证据位于[本轮目录](../../../transformers-musa-report/development/20261008-baseline)（需要相邻 report checkout）：

- `build_inventory.py`：可重复生成清单，不修改原始报告或日志。
- `inventory-20260929.jsonl` / `inventory-summary.json`：新基线及核对统计。
- `qwen4-remaining.jsonl` / `qwen4-remaining.nodes`：本轮实际仍失败的 11 个 Qwen4 节点。

选择策略按明确的编译测试族及 Dynamo/Inductor 异常暂缓 497 项，其余 1,022 项列为基线范围内。**1,022 是历史失败选择集合，不是当前剩余失败总数**。该策略与报告按首个异常的粗分类口径不同，不能直接与报告的 compile 家族计数相加减。纯 exporter dispatch 测试、`test_cpu_offload_doesnt_compile` 没有仅因名字含关键字而排除；eager Triton CPU-pointer 错误也没有归入 compile。

相邻 report 的 `run_selected.py` 新增 `--inventory`，兼容旧 group 记录及新 family/policy 记录，并把 inventory 的绝对路径、SHA256 写入 manifest。默认仍保留旧入口以便历史复现；后续开发应明确传入新清单。`inventory-runner-smoke` 已用真实 checkpoint 节点验证新入口，退出码 0。

## 两个局部补丁

### `transformers.hub-kernels.fla-cpu-fallback`

实现：[hub_kernels.py](../../src/training_musa_adaptor/patches/transformers/hub_kernels.py)。目标是 HF `use_kernel_func_from_hub_with_fallback`，限定 FLA 的 chunk_gated_delta_rule / fused_recurrent_gated_delta_rule 两个名字。

原装饰器在 import 时选择已安装的 FLA，之后不检查输入设备。CPU checkpoint 加载和 CPU 训练也进入 Triton，报 CPU pointer 错误；同一装饰器已持有原始纯 Torch 函数，却未按设备使用它。

补丁对 plain CPU query 使用这个捕获的 Torch 函数，保留所有参数和梯度。不复制 GDN 算法、不迁移模型或 tensor、不改变 MUSA/CUDA 的原 dispatch，不在 kernel 抛错后重跑。显式 packed、custom scale、head-first 请求保持原路径，避免把上游 Torch reference 未实现的语义当作支持。

启用 Hub wrapper 时，保持原 nn.Module 实例、其新生成的 Func 类、kernel_layer_name 和签名，只包装该生成类的默认 forward。显式 Hub kernelize 仍能替换 instance.forward；其自带 fallback 恢复生成类时也保留 CPU 路由。关闭 Hub wrapper 时使用函数包装。单元测试验证了对象身份、签名、显式替换与恢复，CPU 独立梯度以及非 CPU 委托。

门控：Transformers 5.16.1、kernels 0.16.2、torch_musa 2.7.1。本轮 FLA 为 0.5.2。CPU reference 算法来自当前 HF；补丁不重写可选包的设备实现。

### `transformers.qwen4-exp.qsa.cpu-scatter-indices`

实现：[model_shapes.py](../../src/training_musa_adaptor/patches/transformers/model_shapes.py)。CPU GDN 路由修复后，三个 Qwen4 节点继续暴露其 QSA indexer 的 int32 scatter。原有全局 MUSA scatter 补丁按设计保留普通 CPU 行为，因此不能靠扩大它的 CPU 适用范围解决。

新增补丁只在 Qwen4ExpTextQSAIndexer.forward 的 CPU 调用域内，将 scatter 的 int32 index 转为 int64。保持索引值、原 int32 表、用于吸收 -1 的末列及后续截断/掩码逻辑；退出调用域后，普通 CPU int32 scatter 仍按原规则报错。MUSA 输入直接委托，不进入逐算子模式。

真实自动激活后，TorchFunctionMode 收到的是当前 public scatter wrapper，而不是 unwrap 后的 native descriptor。本轮先用独立探针确认此行为，再修正句柄捕获；回归覆盖 public method 有/无既有 wrapper 两种情形。

门控保持 Transformers 5.16.1、torch_musa 2.7.1。没有把 CPU index 转换扩大为全局算子行为。

## 源码与验证

- HF fallback 装饰器核查 v5.15.1/v5.16.0/v5.16.1/v5.17.0。5.16.0 增加 export guard；5.17.0 改变嵌套 import 和 reference 警告；这些版本均无所需 CPU dispatch。没有宣称四版实现完全相同。
- kernels 0.16.1/0.16.2 官方发行源码的 `_create_func_module`、`use_kernel_forward_from_hub`、`_replace_forward` 一致；archive SHA256、来源和源码保存于 audit/kernels-*/。
- Qwen4-exp 在 v5.15.1 不存在，v5.16.0/v5.16.1/v5.17.0 的 QSA indexer 一致；目标与 attention 调用者均已审计。逐项证据见 fallback-audit.json、qwen-indexer-audit.json。
- 硬件环境为 MTT S5000、torch/torch_musa 2.7.1、Transformers 5.16.1。源发行核查不等于跨版本设备验证。

| 验收 | 结果 |
| --- | --- |
| Qwen4 完整 09-29 非 compile 失败组，修复前 | qwen4-r1：166 项，151 passed、15 failed，退出码 1 |
| Qwen4 CPU 四项，最终局部修复 | qwen4-cpu-r3：4 passed，无 skip/error，退出码 0 |
| 其他相同 CPU/Triton 失败 | other-cpu-r1：OlmoHybrid、Qwen3.5、Qwen3.5-MoE、Qwen3-Next 的 training_overfit 各 1 passed，全部退出码 0 |
| Qwen4 完整组，修复后 | qwen4-r2：166 项，155 passed、11 failed，无 skip/error，退出码 1；本轮四个修复纳入整组通过结果 |
| 局部算子/配置/Hub 所有权回归 | unit-final.log/xml：97 passed，退出码 0 |
| 静态检查 | quick-check-r1.log：ruff/black/isort 通过；mypy-r1.log：51 个源码文件通过 |
| 新 inventory runner 入口 | inventory-runner-smoke：1 个真实 checkpoint 节点通过，manifest 记录 selected-v2 与新 inventory 哈希 |

八个 CPU 节点均在实际自动激活入口验证，events 显示 fallback patch applied；Qwen4 同时显示 indexer patch applied。training_overfit 保留原始 300 步、loss/梯度断言，未缩短训练以绕过成本。CPU reference 比 GPU FLA 慢，不作吞吐提升声明；本轮没有添加 CPU/GPU tensor 传输。

本轮 Qwen4 剩余问题没有通过放宽容差、跳过测试或修改上游源码处理：

| 数量 | 当前失败 | 下一步 |
| ---: | --- | --- |
| 7 | 左 padding 的 eager/SDPA 隐藏状态 NaN，跨 fp16/fp32/bf16，包含 output_attentions 路径 | 分别定位 eager 与 SDPA 第一处非有限值，重点核对 QSA 掩码组合、全屏蔽 query 行和线性注意力状态；不能先假定只是 SDPA 内核错误 |
| 1 | 所有 layer type 的 cached/full 前向不一致，最大绝对差约 3.83e-5，原容差 1e-5 | 保存第一处分歧层的输入、Q/K/V、cache 与 reference，保留原容差；当前 HF enable_tf32(False) 能设置原生 mudnn 开关，不用无证据的全局精度改写代替定位 |
| 3 | composite 模型 CPU/disk offload 的 hf_device_map 缺失或整模型被分配到 disk | 核对 infer_auto_device_map 的模型参数大小、预算及 base-model 前缀，区分映射所属对象与实际执行 hook |

TF32 诊断保留在 tf32-native-probe.log；直接调用 torch 2.9 风格 fp32_precision 的早期探针在当前 2.7.1 报不支持，未据此添加生产 workaround。

## 下一轮运行入口

从 adaptor 仓库根目录、为 output 选择一个新目录：

```bash
python ../transformers-musa-report/run_selected.py \
  --inventory ../transformers-musa-report/development/20261008-baseline/inventory-20260929.jsonl \
  --nodes-file ../transformers-musa-report/development/20261008-baseline/qwen4-remaining.nodes \
  --output /tmp/qwen4-next-round --mode ordinary --devices 0
```

后续应继续覆盖新基线其余失败，而非只围绕 Qwen4 子集。DeepSpeed 首次梯度累积 NaN、MCCL 退出清理、SynthID、MLA/cache/eager JIT 等已有开放项仍保留。全量 1,058 个文件尚未重跑，本轮不生成新的全量通过率或宣称总目标完成。
