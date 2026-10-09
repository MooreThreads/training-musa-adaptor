# SynthID FP64 算子修复（2026-10-09）

## 结果与触发条件

09-29 报告中的三个 `test_synthidtext_watermark_processor_bias_test_*` 已全部通过。
整份 `tests/generation/test_logits_process.py` 回归 **46 passed / 0 skipped**。
保留每项 20000 样本、原有理论偏差断言、输入 FP64 与 MUSA generator，没有调整容差或测试规模。

原始处理器内调用 `torch.softmax(scores)`，外部调用者继续使用 `F.softmax(updated_scores)`
和 MUSA 采样，所以只包装处理器的 update_scores 不足以关闭问题。
本轮独立原生探针确认：

| 原生操作 | 结果 |
| --- | --- |
| MUSA double softmax | MuDNN 明确只支持 float32/float16/bfloat16，拒绝 DOUBLE |
| MUSA double where | Ternary SELECT 不支持 DOUBLE |
| int64 mean(dtype=float64) | MEAN 不支持 INT64 输入与 DOUBLE 输出组合 |
| double sum、double isclose | 可用；没有修改 |

前轮 FP64 multinomial 与 MUSA RNG 修复继续使用，本轮不改采样逻辑。

## 补丁与契约

新模块 `patches/torch_double.py` 只含普通 AttrPatch、算子工厂及共享 CPU 传输辅助函数，
加入默认 `torch_ops` 套件。六个 ID 分别覆盖函数和 Tensor API：

| 算子 | 函数 ID | Tensor ID |
| --- | --- | --- |
| softmax | `torch.ops.softmax.double-cpu` | `torch.ops.softmax.double-tensor-cpu` |
| mean | `torch.ops.mean.double-cpu` | `torch.ops.mean.double-tensor-cpu` |
| where | `torch.ops.where.double-cpu` | `torch.ops.where.double-tensor-cpu` |

- 仅 plain dense MUSA Tensor/Parameter；所有 tensor 操作数在同一设备。
- softmax/mean 在输入或显式 dtype 需要 FP64 输出时进入 CPU 路径；where 仅处理 bool condition
  且按原生 result_type 得到 FP64 的三参数选择。condition-only where 保持原调用。
- 捕获原 CPU 实现，保留 dtype、dim、keepdim、广播及标量语义；不把概率或统计量转成 FP32。
- CPU 结果复制回原 MUSA 设备。CPU/GPU copy 保留 autograd，where 广播梯度也由原 CPU 算子归约。
- `torch.softmax/mean/where` 的 out 参数保留原对象身份；Tensor API 不新增 out 参数。
- 非 MUSA、其他结果 dtype、tensor subclass、未知调用形式原样委托；异常不重试。
- 图捕获在主机复制前拒绝，明确是 eager 适配。没有 CPU RNG 或 MUSA RNG 消耗。

函数通过已初始化的 `torch._tensor` 模块中的 torch 别名绑定同一公共属性，
避免 root torch 的 backend autoload 初始化时序。`F.softmax` 经 Tensor.softmax 路径覆盖。
直接 aten dispatcher 调用、其他 FP64 算子（例如 log_softmax）不在这些 ID 的覆盖声明中。

## 版本与源码审计

运行 gate：torch ==2.7.1 / torch_musa ==2.7.1；实际设备 MTT S5000、muDNN v3107。
完整框架验证为 Transformers 5.16.1 / torchada 0.1.86。

读取本地 PyTorch v2.7.1 公共签名及 F.softmax 的 Tensor 调用链；
厂商 `SoftMax.cpp`、`Ternary.cpp`、`Reduce.cpp` 在以下三个发行 tag 分别核查且各文件内容相同：

| tag | commit |
| --- | --- |
| kuae-release-v2.1.4 | 84708cc8fc1274df8a3cdbf0bc21ea9bd517f81e |
| kuae-release-v2.1.5 | d212062722ce0296690d69339f2e7e11ae5d1a55 |
| kuae-release-v2.1.6-rc1 | 1569808b657caa95b9c109df88a6a9dac2cba461 |

文件 hash 记录在证据目录 `source-audit.json`。缺失能力以当前设备原生探针为准，
不把这些内部 tag 当作 Python 包版本支持声明。其他 torch/torch_musa 版本未扩大 gate。

## 验证与成本

- 三个原始 SynthID 统计节点：3 passed / 0 skipped，使用冻结源码。
- logits processor 整文件：46 passed / 0 skipped。
- 新算子、全部相关 torch_ops 回归及六个 API 的版本上下界/预发布/vendor 后缀：102 passed。
- 独立 NumPy FP64 数学参考，输出和梯度容差 `1e-13`：大 logits、相差1e-8的近邻值、
  非连续输入、显式 dtype、广播/标量 where、int64→double mean、out、NaN/-inf 语义通过。
- MUSA RNG 不变；图捕获拒绝先于任何 `.cpu()` 调用。
- quick-check、mypy 53 源文件及 diff whitespace 检查通过。

在实际 SynthID 规模、64 CPU 线程、5次预热后20次同步前向计时：

| 算子 | 输入 | 前向 µs |
| --- | --- | ---: |
| softmax | [20000,100] double | 7688.74 |
| where | [20000,100] double，广播 bool condition | 3733.66 |
| mean | [20000,1,2] int64，输出 double | 331.28 |

这些数字包含主机复制和同步；每个 [20000,100] double 张量约16MB。
这是正确性路径，不宣称吞吐提升。未测大规模训练、分布式或图捕获支持；CPU中间张量在
需要梯度时会由 autograd 持有。普通FP32/FP16/BF16计算保持原路径。

## 复现与后续

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest tests/test_torch_double.py tests/test_torch_ops.py -q
MUSA_VISIBLE_DEVICES=0 TORCH_DEVICE_BACKEND_AUTOLOAD=1 \
  PYTHONPATH="$PWD/src" python tests/double_ops_smoke.py
```

证据需相邻 checkout：`../transformers-musa-report/development/20261009-double-ops/`。
包括 `native.log`、`source-audit.json`、`synthid-fixed/`（冻结源码与JUnit）、
`logits.xml` / `.log`、`unit.log`、`smoke.log` 和 `benchmark.py` / `.log`。

SynthID 这三个节点已关闭；全量报告的其余 eager/分布式/环境失败没有由此自动关闭。
退役需逐 ID 禁用，验证原生对应 FP64 dtype、数值/梯度、out 与全部原始统计节点。

## 后续导入回归修复

真实offload验证发现Python函数包装器影响TorchScript内置识别。现已使用可调用算子对象及有界builtin查找修复，验证自由函数、Tensor方法、模块算子属性、pickle与DeBERTa导入；46项logits测试再次通过。详见[回归修复记录](TRANSFORMERS_MUSA_OFFLOAD_FALLBACK_2026-10-09.md)。
