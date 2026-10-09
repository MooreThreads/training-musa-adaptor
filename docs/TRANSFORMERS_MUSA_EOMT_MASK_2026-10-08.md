# EOMT 加性 mask 与 SDPA dtype 修复（2026-10-08）

## 根因及最终行为

新增 `transformers.eomt.sdpa.fp32-additive-mask`，仅包装 `EomtAttention.forward`。
当前真实失败输入为半精度 Q/K/V `[7,2,425,4]`，mask 为 FP32 `[7,2,425,425]`。
同一模型前一层 `[7,2,420,4]` 无 mask 调用正常。
EOMT 的 mask 生成器使用 `.float().masked_fill(~attention_mask, -1e9)`，允许位置为 1，
不是只有 0/-inf 的通用布尔 mask。

MUSA math SDPA 拒绝该混合 dtype 组合。直接将 mask 转成 FP16 会把 -1e9 变成 -inf，
改变有限 bias；本补丁保留 mask 原对象与值，只临时将 Q/K/V 提升为 FP32 调用原生 SDPA，
再把输出还原为 query dtype。scale、输出 BHLD 布局及 Q/K/V 梯度保持正确。
独立 CPU FP64 参考已验证，未改 mask、容差、输出布局或模型配置。

## 后端语义的关键纠正

上游 `test_eager_matches_sdpa_inference_*_sdpa_kernels` **不是 Flash-only**。
`tests/test_modeling_common.py` 的实际上下文是：

```python
sdpa_kernel(enable_flash=enable_kernels, enable_math=True, enable_mem_efficient=enable_kernels)
```

因此这组节点允许 Math。之前按后缀或失败异常名将整组认作强制 Flash 的推断不成立。
本 patch 仅在 `torch.backends.cuda.math_sdp_enabled()` 为真时生效；不修改该开关，
不把明确禁用 Math 的调用改成 Math，不在执行异常后重试。
独立 ownership 测试确认 Flash-only 请求仍以原半精度 Q/K/V 和原 mask 传入 native 函数。

## 输入边界与源码门控

- 仅 EomtAttention 内捕获的 SDPA 调用，plain MUSA Tensor、同形状四维自注意力 Q/K/V。
- Q/K/V 同为 FP16 或 BF16，mask 为无梯度 FP32，形状精确匹配 `[B,H,L,L]`。
- dropout=0、is_causal=False、enable_gqa=False，且 Math 处于允许状态。
- 其他调用、CPU、tensor subclass、mask 梯度、非零 dropout、causal/GQA 保持原路径。
- 验证范围为 EOMT 生成的有限 mask；每行保留允许位置。不将其泛化为任意模型的任意 bias 修复。

运行 gate：Transformers ==5.16.1 / torch_musa ==2.7.1。实际环境 torch 2.7.1，MTT S5000。
核查 `models/eomt/modeling_eomt.py` 的 `EomtAttention` 及上层 mask 生成器：

| tag | commit | 核查结果 |
| --- | --- | --- |
| v5.15.1 | 550d7b3834670483a4df436541272c055dc364bf | 相同 attention 契约及有限 FP32 mask |
| v5.16.0 | 93d1bcfbd2af5798e2f66bf7955e31a537902b64 | 同上 |
| v5.16.1 | 93c8b7b485963a10800c91f55304db6be211c2bd | 同上；本次实际运行版本 |
| v5.17.0 | 856157a2f3e9594954310df18fdccc31ffddebe9 | 同上；未扩大 gate |

四个版本 `EomtAttention` 类文本 SHA256 均为
`c9e476a8d2ed45597af6d3591c41daff4eb41317daa86a158f78c6dcbe1b1cdf`。
5.17 为未做硬件验收的保守排除边界，不是已证明不兼容；门控边界、预发布与 vendor 后缀有测试。

## 验证

- 原始 EOMT SDPA 失败共 16 项全部通过，0 skipped。
  8 个 Math-only、8 个允许 Flash/Math/Efficient 的节点；FP16/BF16、左右 padding 和 mask 参数组合齐全。
  不宣称原生 Flash kernel 已修复，不包括独立 DeepSpeed launcher 失败。
- 6 组独立 CPU FP64 对照：FP16/BF16 × 长度/宽度/scale 的三组组合，
  包括长度 425、非连续布局、默认与显式 scale；输出及 Q/K/V 梯度通过，使用 dtype 默认容差。
- 对真实捕获输入的独立参考：输出最大误差 0.00015503，Q/K/V 梯度最大误差分别
  0.00011949 / 0.00002931 / 0.00006028，均在原 dtype 默认容差内。
- RNG 不变；mask 对象不变；显式 Flash-only、dropout、causal 的参数透传通过。
- 专属 CPU/硬件/门控测试 9 passed / 93 deselected；quick-check 与 mypy 52 源文件通过。

没有引入新的 dtype 降级，也没有通过改变原测试期待值来关闭节点。

## 成本与复现

真实形状 `[7,2,425,4]`，FP16、固定有限 mask、5 次预热、20 次同步计时：
前后向约 831.59 µs，额外 allocator 峰值 21639168 bytes（约 20.6 MiB）。
包含 Q/K/V FP32 副本及 math SDPA 工作区；未与不可用的原半精度混合 mask 路径比较吞吐。
不宣称整模型训练提速，也不宣称 dropout 或大形状容量已经验收。

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest \
  tests/test_transformers_model_shapes.py tests/test_transformers_model_zero_gates.py -k eomt -q
MUSA_VISIBLE_DEVICES=0 TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  PYTHONPATH="$PWD/src" python tests/eomt_mask_smoke.py
```

证据需要相邻 report checkout：`../transformers-musa-report/development/20261008-eomt-mask/`。
包含 `capture.log` / `failed-input.pt`、`promote_probe.log`、`source-audit.txt`、`smoke.log`、
`math-fixed/`（8 passed）、`flash-boundary/`（1 passed）、`auto-remaining/`（7 passed）
及可复现的 `benchmark.py` / `.log`。三个模型结果目录均含冻结源码、manifest 与 JUnit。
`flash-boundary/` 命名沿用执行前的错误假设，目录 README 已明确它实际是自动 backend 测试。

## 下一步

其他模型的 MuDNNFlash/MathSDPA 报错仍需逐个按真实输入与 backend 开关归类，
不能仅凭报错或测试名判断 force Flash。优先捕获 BLIP-2 等模型的 Q/K/V、mask dtype/stride、
scale 与开关；如同因混合 dtype，先建立该模型独立前后向参考再考虑共享算子 patch。
当前仅 EOMT 已验收，不据此全局提升所有半精度 attention。
退役前禁用本 patch，以原始半精度 Q/K/V + FP32 mask 验证 native 数值、梯度和全部16节点。
