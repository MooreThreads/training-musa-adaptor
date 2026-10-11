# Gemma4 PLE 标量 opmath 修复与反例校正（2026-10-09）

## 最终结果

新增 `transformers.gemma4.ple.scalar-opmath`，原始Gemma4 BF16 eager padded/packed节点通过。
冻结的失败checkpoint和输入，无诊断hook重放：

| 路径 | 超差logit数 | 最大绝对差 |
| --- | ---: | ---: |
| 当前源码关闭新patch，MUSA | 131 / 6930 | 0.05859375 |
| 同一checkpoint/输入，显式CPU | 0 | 0 |
| 当前源码开启新patch，MUSA | 0 | 0 |

原始节点1 passed；相关回归128 passed，补充graph/异常检查后Gemma4三项再次通过。
quick-check、mypy53源文件通过。没有修改原断言或BF16容差。

## 先纠正无效CPU归因

上一轮cpu-adaptor实验设置了TORCH_DEVICE，但Transformers读取的是
TRANSFORMERS_TEST_DEVICE。该实验实际仍走默认加速器，不能证明CPU也失败。
[上一轮文档](TRANSFORMERS_MUSA_MOSHI_MASK_2026-10-09.md)已更正；本轮直接将模型和每个
输入tensor `.to("cpu")`，同一保存反例通过。Moshi独立参考明确调用.cpu()/double()，其验证不受影响。

## 根因证据

测试使用独立的tests.test_modeling_common.global_rng=random.Random()，普通set_seed不会固定它。
本轮固定Torch和该RNG，保存真实失败后再复制checkpoint/输入，避免读取中间tensor改变执行。
有效载荷约422KB，校验和见reproducer-manifest.json。

逐层记录先把差异定位到PLE分支。完整读取中间结果、保留根投影结果甚至根投影上的空hook
都可能使失败消失；因此这些通过不能算修复。前向间同步、各decoder层PLE前空hook/同步
仍失败。只做record_stream也通过，但根投影空hook同样通过，不能据此认定流管理是根因。
这些观察敏感候选没有进入生产代码。

对冻结样本，仅保存输入/输出引用，在模型执行完后读取数据：第0层per_layer_projection
输入已经不同（最大0.0009765625），其输出差约6.10e-5。
用各自真实输入分别对照CPU double，两个线性投影均逐位正确；不能把输入差异误当成GEMM错误。
早期projection-summary中的padded_reference_bad使用了packed输入参考，不作为算子错误证据。

继续比较根投影之后、RMSNorm之前的缩放值。系数
`32**-0.5 = 0.1767766952966369`，若先转BF16，会变成0.1767578125：

| MUSA实际输入布局 | 与逐步正确舍入不等的元素 | 与先舍入系数为BF16不等 | 与融合后一次舍入不等 |
| --- | ---: | ---: | ---: |
| padded | 109 | 0 | 1130 |
| packed | 0 | 109 | 1141 |

“逐步正确舍入”先将linear结果转BF16，再以保留精度的系数相乘后转BF16；
“融合后一次舍入”直接将高精度linear×系数转BF16。本次数据不支持后一种融合解释。
原生栈（autoload=0）与自动适配栈（autoload=1）的独立linear→scalar multiply探针
都能出现109个不等元素，说明不是新增adaptor数学改写造成的。

这些证据定位到提前舍入系数的可观察行为，不声称已获得muDNN内部shader中具体cast语句。
厂商MulImpl对CPU scalar走UnaryMul/UnaryAlphaCall，SetAlpha传入double；内部实现仍应由厂商核查。

## 局部修复

目标为Gemma4TextModel.project_per_layer_inputs。仅plain MUSA BF16输入且PLE启用时，
在原方法调用期间使用TorchFunctionMode，识别Tensor乘以该模型的两个Python float系数。
将该乘法输入临时转FP32，以原系数计算，再恢复BF16。

- 两个系数值不变：per_layer_model_projection_scale与per_layer_input_scale。
- 原linear、reshape、RMSNorm、tensor加法、返回分支保持，不重写整个PLE或decoder。
- 参数、输入和输出dtype保持；CPU、其他dtype、tensor subclass、无PLE路径交原方法。
- 局部禁用autocast以守住FP32中间计算，外层AMP状态保留。
- 没有全局精度标志修改、设备同步、CPU数据回退或保留训练tensor的缓存。

每个被修复乘法增加FP32临时张量与dtype转换，存在显存和带宽成本；未测大模型吞吐，
不宣称提速。后续如需融合小kernel，必须保留已确定的逐算子舍入和梯度契约。

## 数值与梯度验收

`gemma4_ple_smoke.py`包含：

- 512个正负BF16输入，两次标量乘法与CPU double逐步舍入参考逐位一致。
- 输入梯度逐位一致；AMP输出和RNG状态不变。
- 真实Gemma4 PLE原方法、真实Linear/RMSNorm，在有/无token-identity输入两种场景下，
  输出、输入/参数及token输入梯度与同权重CPU实现通过默认dtype容差。
- 无梯度MUSA graph预热、捕获、改变输入后重放，与eager逐位一致。
- 原函数错误传播，TorchFunctionMode栈恢复；公开torch算子不被替换。

原始随机节点之外，还用保存的同一个原失败样本完成enable/disable对照；不会把诊断hook
或换随机样本后的偶然通过计为修复。整模型分布式/训练graph没有由这些局部测试宣称通过。

## 版本审计

运行gate为HF5.16.1 / torch_musa2.7.1，实际torch2.7.1、MTT S5000。
以下四版project_per_layer_inputs完全相同：

| HF版本 | commit |
| --- | --- |
| v5.15.1 | `550d7b3834670483a4df436541272c055dc364bf` |
| v5.16.0 | `93d1bcfbd2af5798e2f66bf7955e31a537902b64` |
| v5.16.1 | `93c8b7b485963a10800c91f55304db6be211c2bd` |
| v5.17.0 | `856157a2f3e9594954310df18fdccc31ffddebe9` |

另核查torch_musa的kuae-release-v2.1.4/v2.1.5/v2.1.6-rc1中BinaryNew.cpp与
ElemwiseHelpers.cpp，tag/commit/文件hash保存在source-audit.json。内部tag不等于Python包
版本支持范围，未扩展gate。厂商升级后应关闭此patch复跑保存反例和独立标量参考，再决定退役。

## 重现及证据

在adaptor目录：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest \
  tests/test_gemma4_ple.py tests/test_moshi_mask.py tests/test_transformers_model_zero_gates.py -q
bash scripts/ci/quick-check.sh
python -m mypy src
```

相邻报告 `development/20261009-gemma4-stages/`：

- fixed/：原始节点最终冻结源码、manifest、JUnit。
- failing-checkpoint/、failing-inputs.pt、reproducer-manifest.json：可重复的完整失败样本。
- replay.py及replay-disabled.log/replay-fixed.log/replay-cpu.log：相同样本关闭/开启patch和CPU对照。
  从共享根目录运行脚本并设置PYTHONPATH包含adaptor/src及transformers/src；
  关闭新patch使用TRAINING_MUSA_ADAPTOR_DISABLE=transformers.gemma4.ple.scalar-opmath；
  CPU使用GEMMA_REPLAY_DEVICE=cpu。以日志JSON的status/bad判断，不仅看脚本退出码。
- unit.log：128项；unit-final.log：增强后的3项；opmath-smoke.log：最初数值/梯度对照。
- alpha.log、linear-oracle.json、linear-scale-0.log/1.log：系数提前舍入与独立算子证据。
- control-*.log、barrier-*.log、candidate-*.log、hold-*.log：被否决的观察/同步/引用候选。

156节点子集观测变为81 passed / 73 failed / 2 collection-error；其中1个failed属于
已记录的deferred_compile，active为81 passed / 72 failed / 2 collection-error。
其他适配工作仍未完成，不能把此子集当作完整报告剩余数。
