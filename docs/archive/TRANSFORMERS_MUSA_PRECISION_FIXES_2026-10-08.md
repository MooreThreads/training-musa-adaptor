# Transformers MUSA 精度修复与验收（2026-10-08）

本轮纠正前轮 IBERT/OneFormer double 算子降精度实现，并修复验收中发现的 OneFormer 转置交叉熵反向错误。原始 IBERT 18 项、OneFormer 4 项均通过，未修改上游测试、断言或容差。这里不代表全量 Transformers 剩余工作已关闭。torch.compile/inductor 继续排除在当前 torch_musa 2.7.1 适配范围外。

## 实现和契约

实现位于 [model_initialization.py](../../src/training_musa_adaptor/patches/transformers/model_initialization.py)，使用捕获原函数的临时 `TorchFunctionMode`，不修改全局 torch 算子。

| 补丁 ID | 修复 | 精度、训练与成本边界 |
| --- | --- | --- |
| `transformers.ibert.quant.fixed-point-double-round` | 在 `FixedPointMul.forward` 内将 plain MUSA float64 Round 交给 CPU float64 内核，再复制回原设备 | float32 预转换会改变半整数邻值和大整数，本轮完全移除该路径。保留原 STE backward、缩放因子和 residual 前向；每次 double round 都有同步及双向传输。显式 out、子类和非 MUSA 委托。 |
| `transformers.oneformer.loss.double-exp` | 仅 `loss_contrastive` 的 0 维 double exp/clamp 使用 CPU double 和可微 device copy | 保留原 double Parameter 及梯度；clamp 仅处理标量边界，不转换 feature/logits，不修改 TF32 设置。每个标量操作有同步及双向传输。 |
| `transformers.oneformer.loss.contiguous-cross-entropy` | 对该 loss 内非连续 2D MUSA float32 cross_entropy 输入调用 contiguous 后委托原函数 | 转置 logits 的原生 fused CE 前向正常、反向错误；设备上的连续化使梯度与 CPU 参考一致。不复制 loss 公式、不改变 CE 参数或 logits 原存储；图像 loss 增加 batch×batch 个 float32 元素的拷贝。 |

两个 CPU 回退均在输入设备上检查 capture 状态，在传输前明确拒绝 graph capture。未支持 compile、CUDA/MUSA graph 或宣称异步执行。OneFormer 参数没有 detach、重建或改 dtype。

独立梯度诊断中，3×3 转置 logits 的 fused CE 输入梯度最大绝对误差为 `0.2275849`；连续化后为 `1.49e-8`，手工 log_softmax+nll_loss 参考也达到该量级。因此只看前向 loss 或模型测试不抛异常，无法证明训练正确。

## 源码核查与版本门控

三个补丁均保持 `transformers ==5.16.1`、`torch_musa ==2.7.1`。以下发布源码中，`FixedPointMul.forward/backward`、`batch_frexp`、调用者 `QuantAct.forward`，以及 `OneFormerLoss.__init__/loss_contrastive/forward` 均一致。

| tag | commit |
| --- | --- |
| v5.15.1 | `550d7b3834670483a4df436541272c055dc364bf` |
| v5.16.0 | `93d1bcfbd2af5798e2f66bf7955e31a537902b64` |
| v5.16.1 | `93c8b7b485963a10800c91f55304db6be211c2bd` |
| v5.17.0 | `856157a2f3e9594954310df18fdccc31ffddebe9` |

核查相邻版本不等于跨版本设备验收；本轮没有扩大 gate。其他版本的排除是保守验证边界，不宣称接口已不兼容。PEP 440 的 `==` 接受相同 release 的 local/vendor 后缀；测试覆盖其匹配语义，不代表任意 vendor build 已做硬件验收。门控测试还验证了 5.16.0、5.16.1rc1、5.17.0、2.7.0、2.7.2 的拒绝，拒绝时不调用工厂、不修改目标。

逐函数 SHA256、源码快照和原始日志在[证据目录](../../../transformers-musa-report/development/20261008-precision)（需要相邻 report checkout）。目标和调用者清单见其中 `source-audit.json`。

## 验证结果

环境：MTT S5000；torch 2.7.1、torch_musa 2.7.1、Transformers 5.16.1。测试显式使用本仓库 `src` 和相邻 `transformers/src`；原始节点 runner 保存冻结 adaptor 源码、revision/diff 标识及 JUnit。

| 检查 | 结果和证据 |
| --- | --- |
| 精度/梯度独立验收 | `precision-smoke-r4.log`：通过。double Round 覆盖 ties-to-even 及左右 nextafter、超过 2²⁴ 的整数、signed zero、NaN/Inf、decimals；结果零容差。 |
| IBERT 原公式 | CPU/MUSA residual 有/无的前向与原 STE backward 对照；实际无 residual 的 custom Function backward 通过。没有把 residual 参数的完整训练/checkpoint 恢复记为验收。 |
| OneFormer scalar | exp、clamp 阈值及 ±1e-10 邻值的 double 输出与参数梯度零容差；Parameter 保持 leaf、dtype、device。 |
| OneFormer 完整 contrastive loss | loss、图像/文本 query 梯度与 scale 梯度通过 `rtol=1e-5, atol=1e-6`。仅隔离参考测试关闭 TF32，生产补丁不改该设置。此前失败与分解诊断保留在 r2/r3 和 `ce-diagnose-r2.log`。 |
| IBERT 原始失败节点 | `ibert-r1/summary.json`：18 passed，0 failed/error/skipped，退出码 0。 |
| OneFormer 原始失败节点 | `oneformer-r1/summary.json`：4 passed，0 failed/error/skipped，退出码 0。 |
| 相关回归 | `targeted-r2.log/xml`：64 passed，退出码 0，含设备子进程、CPU/异常清理、门控及 torch_ops。 |
| 静态检查 | `quick-check-r2.log`：ruff、black、isort 通过；`mypy-r2.log`：51 个源文件通过，退出码 0。首次 mypy 的 4 个动态后端类型收窄错误已用显式 Any 标注修正。 |

第一次相关 pytest 混合 CPU 与 MUSA 测试时，CPU autograd 已启动后才导入 torch_musa，3 个旧 SDPA/scatter 硬件用例触发 `device_ready_queues_` 内部断言。保留 `targeted.log/xml`，没有修改或跳过这些断言；在首次 autograd 前显式导入 torch_musa 后全部通过。本轮独立精度验收始终在新进程先加载 MUSA。这个加载顺序限制不能当成设备数值回归已消失。

复现（在仓库根目录，已有依赖环境）：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=src:../transformers/src \
  python tests/transformers_double_precision_smoke.py

TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=src:../transformers/src python - <<'PY'
import torch_musa
import pytest
raise SystemExit(pytest.main([
    "tests/test_transformers_model_initialization.py",
    "tests/test_transformers_model_zero_gates.py",
    "tests/test_torch_ops.py", "-q",
]))
PY

bash scripts/ci/quick-check.sh
mypy
```

独立同步计时：10 次预热、100 次重复，包含 Python 调度和双向传输；4096 元素 double Round 平均约 **345 µs/次**，double 标量 exp+clamp 约 **288 µs/次**。这是兼容回退成本，不是相对原生内核的加速；没有测量整模型训练吞吐、峰值显存或多 rank 开销。

## 实验清理与仍开放的任务

1. **SynthID**：移除未发布、未验收的 `torch.ops.softmax.double-musa` 实验工厂、注册和专用测试。降到 float32 再恢复不能保留原 double 分布，double 最小有限值还可能变成 `-inf`；只包 update_scores 也未覆盖外层 where。若曾手工配置该 ID，需从 ONLY/DISABLE 删除。后续先对原始 bias/distribution 节点拆出 softmax、update_scores 和重复上下文 where 的 float64 参考；不能用全局降精度消除失败。本轮没有关闭 SynthID。
2. **IBERT residual 完整反向**：新增 `ibert-residual-probe.py/log` 已用真实 apply 证实：CPU 原实现与本轮 MUSA 实现的 residual.grad 都是 None（该输入按 STE 应为 16）。上游 backward 把 identity_grad 放到了 identity_scaling_factor 的位置；本轮 Round 补丁保留原 backward，没有修复这个共同的上游训练缺陷。**后续更新**：该缺陷已由独立 residual-gradient-slot 补丁修复，实际 apply、广播、scale None 梯度、累积与 SGD 验收见[训练契约续轮记录](TRANSFORMERS_MUSA_TRAINING_FIXES_2026-10-08.md)。此处保留发现时的原始证据。
3. **MATE mixed-width/MLA**：已在[算子评估文档](TRANSFORMERS_LOCAL_KERNEL_ASSESSMENT_2026-09-28.md)撤回无效 causal 参考推导的不兼容结论。先捕获四个原始节点的实际 Q/K/V 宽度、cache offset、mask，再以正确的右下 causal 和 bool mask 极性验证前反向，之后才能扩大桥接窗口。
4. **此前 ZeRO/DeepSpeed 修改**：本轮未重新验收并发 gather 所有权、新进程 checkpoint 恢复、zero-warmup resume 初始 step 或 fp16 accelerator 选择边界；前轮已存在的工作区修改保留，不用本轮 22 个模型节点为它们背书。
5. **其他报告工作项**：**后续更新**：Zaya norm 反向布局问题已修复，6 个原始节点通过，详见训练契约续轮记录。KDA eager JIT、Bark cache 等继续按已有原始节点逐项定位；本轮未重跑全量报告，不生成虚假的剩余数量。

补丁逐 ID 当前状态以[台账](../PATCH_LEDGER.md)为准。本轮保留可审查工作区修改，未自动提交。
