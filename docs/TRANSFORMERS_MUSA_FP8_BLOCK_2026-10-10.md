# MUSA 动态 block FP8 线性层修复（2026-10-10）

新增 `transformers.fp8.dynamic-block-musa`，解决当前环境动态 block E4M3 线性层没有匹配 Hub kernel 的缺口。两个原始 FP8Linear 形状节点通过；独立数值、梯度边界、provider 所有权与普通 MUSA graph 回放均验证通过。该实现是正确性优先的 MUSA 原语组合，不是原生 FP8 GEMM 加速内核。

## 输入与派发范围

目标为 HF finegrained_fp8_linear，门控为 Transformers 5.16.1、torch/torch_musa 2.7.1、kernels 0.16.2。

执行前要求：plain Tensor/Parameter，核心输入均为同一 MUSA 设备、dense 非 nested；激活为 FP16/BF16/FP32、二维以上且连续；权重为二维连续 E4M3；scales 为正确 ceil-block 形状的 FP32；N/K/M 非空；block 两维分别在 32/64/128/256 内；非 tensor-wide 路由，activation_scale=None。

已加载 `_FINEGRAINED_FP8` 或被替换的 load_finegrained_fp8_kernel 优先使用原函数，错误不重试。其它格式、设备、布局、子类/DTensor、静态 scale、per-tensor、MXFP8/FP4 和 grouped/batched 路由保留原路径。没有伪造全功能 provider bundle，也没有捕获 ImportError 后切换实现。

## 数值与梯度契约

按 v4 官方源码，每输入行/K block 计算 raw_scale=amax(abs(input))/448，仅量化除法分母截断到 1e-12；转换 E4M3 后，以 FP32 点积并乘回原始 raw_scale 和权重 block scale。尾块保持 ceil 索引。最后先转换为 input.dtype，再执行原有 bias.add_；已废弃 output_dtype 继续被忽略。

计算区域关闭外层 autocast 对 FP32 中间乘法的影响，退出后恢复调用方状态。所有张量计算保持在 MUSA，权重按块转换，不将整个权重永久解量化或搬到 CPU，不消费 RNG。

上游 v4 triton_op 未注册核心 autograd 公式。本实现同样允许带 requires_grad 参数的前向，但核心 backward 明确报错；没有返回零梯度或臆造训练支持。bias 保留在核心自定义 autograd 边界之外，支持原有 bias-only 梯度。初版返回 reshape view 导致合法 bias.add_ 失败，已改为分配最终形状的独立输出存储；原失败日志保留。

## 来源与验证

HF 5.15.1、5.16.1、5.17.0 的目标/loader 对比在报告 hf/audit.json、hf/comparison.json：5.15.1 与 5.16.1 四个目标 AST 相同，5.17.0 的 linear 函数已有变化。运行范围保持实际验证版本。

官方 kernel v4 commit 为 `3c8fcc86c0e42b7abe5bcf666d3a3afdce93a0e8`，与 main 不同。详见前轮 [源码语义与被撤回候选记录](TRANSFORMERS_MUSA_FP8_KERNEL_ASSESSMENT_2026-10-10.md)。正式实现是 fp8_block.py，与已撤回的 fp8_fallback.py 不同。

证据需相邻报告 checkout：`development/20261010-fp8-kernel-assessment/`。

- runtime-final/：最终冻结源码下两个原始 FP8Linear 节点通过，0 skipped。
- runtime-coverage-final.log/json：10 组独立 CPU double 逐列参考覆盖四种 block 尺寸、FP32/BF16/FP16、N/K 尾块、极小/零激活和 AMP。逐行激活量化使用 CPU 原生 E4M3 转换；未调用 MUSA 实现生成预期值。
- 同一隔离设备脚本验证 RNG 不变、bias-only 梯度、核心 backward 拒绝、显式 provider 异常不被吞掉、10 个不支持/委托条件，以及预热后普通 MUSA graph 捕获、修改输入、回放逐值相同。
- runtime-contracts-final.log：487 passed；设备检查在隔离子进程真实执行，不是此前未加载 MUSA 的 10 个 skip。
- runtime-quality-final.log / runtime-mypy.log：质量检查通过，mypy 检查 73 个源码文件通过。

```bash
TRAINING_MUSA_ADAPTOR_AUTOLOAD=1 TORCH_DEVICE_BACKEND_AUTOLOAD=1 \
  MUSA_VISIBLE_DEVICES=0 python tests/fp8_block_smoke.py
python -m pytest tests/test_fp8_block.py tests/test_patch_signatures.py tests/test_ledger.py -q
```

## 成本与未完成范围

BF16 输入，三次预热后十次同步主机计时：M/N/K=6/256/256 中位数 0.677ms、峰值额外显存约 104KB；64/1024/1024 为 5.664ms、约 849KB。见 runtime_benchmark.json。没有可用 MUSA 原生 Hub kernel 作同条件速度对照，也没有完整模型吞吐基准。

Python block 循环和 FP32 暂存有明显成本，大层性能仍需评估。该补丁不关闭完整 FP8 文件的所有模型验收，不提供核心权重/输入/scale 训练梯度，也未提供静态、per-tensor、FP4/MX 或 grouped/batched 算子；这些仍保留在整体适配目标中。torch.compile/Inductor 仍按原任务范围延期，普通图捕获已做上述限定验证。

后续：静态 activation_scale 路由由独立 [static-block 补丁](TRANSFORMERS_MUSA_FP8_STATIC_2026-10-10.md)验收通过；动态 ID 与其既有行为保留。

后续进展：per-tensor 权重尺度由独立 [tensor-scale 补丁](TRANSFORMERS_MUSA_FP8_TENSOR_2026-10-10.md)通过原始形状节点与数值边界验收。

专家 grouped/batched 候选补丁已在后续复审中撤回；本页三个线性层补丁的验证不能推广到专家路由。原因与恢复开发条件见 [专家补丁复审](TRANSFORMERS_MUSA_FP8_EXPERT_2026-10-10.md)。
