# Gemma3n / Reformer Half 常量初始化修复（2026-10-09）

## 结果

新增两个 ID：`transformers.gemma3n.initialize.half-constant-buffers`、
`transformers.reformer.initialize.half-constant-buffers`。
原始 `test_bc_torch_dtype` 三节点全部通过：Gemma3nVision2Text、ReformerLocalAttn、
ReformerLSHAttn。每个原始测试保留全部 dtype 参数、模型类遍历和加载断言。

初始化/门控回归124 passed，新增真实模块guard验收1 passed（同文件其他28项未选择）。
三种真实模块的标量值、dtype、身份、非持久属性、RNG以及clip/mask梯度通过。
quick-check、mypy53源文件和diff whitespace检查通过。

## 根因与语义选择

失败发生在CPU加载阶段，并非MUSA attention kernel：

- Gemma3n 向 Half `gradient_clipping` buffer 初始化1e10。
- Reformer 向 Half `self_mask_value_float32` / `mask_value_float32` 初始化-1e5 / -1e9。

`Tensor.fill_(Python scalar)` 拒绝不能表示的有限值；但正常先构造FP32模型再 `.half()`
会将这些非持久buffer转成正/负Inf。修复以这一标准转换流程为独立参考，保持Half dtype，
没有改为FP32 buffer或将常量裁剪到65504。
Reformer对Half attention scores使用另一组可表示的 `mask_value_float16` / `self_mask_value_float16`，
修复的float32命名buffer不会替代这组常量。Gemma3n的默认clip阈值在Half中转换为Inf，
与FP32模型转Half相同；不代表支持超过Half数值范围的激活或完整训练已通过。

## 实现范围

普通AttrPatch捕获各模型 `_init_weights`，在原初始化调用期间使用TorchFunctionMode。
仅匹配指定名字、已注册为非持久buffer、plain Tensor、零维、Half、CPU/MUSA的对象。
仅处理有限且超出Half范围的Python int/float常量；在原设备构造FP32标量并转Half，
交给原constant_/fill_完成写入。dtype、device、buffer对象身份不变，没有RNG消耗。

Torch constant_自身参与 `__torch_function__`，以 `tensor=... / val=...` 调用；
HF的guard上下文又会切换torch初始化入口。因此同时捕获torch入口和原模型源码实际引用的
HF initialization.constant_，保留原函数的no-grad和 `_is_hf_initialized` 保护。
不在模块全局改写torch算子，不绕过已加载参数/buffer，不捕获初始化异常后重试。
其他tensor、持久buffer、BF16/FP32、正常范围标量以及范围外设备保持原路径。
原无关Half填充仍抛溢出，异常后mode栈恢复。

只有初始化时创建小标量；不增加模型前向/训练每步操作。未进行训练吞吐基准，不宣称提速。

## 版本核查

运行gate限定 Transformers5.16.1 / torch_musa2.7.1。
四个HF版本的两个目标函数、constant_及guard上下文源码一致：

| 版本 | commit |
| --- | --- |
| v5.15.1 | `550d7b3834670483a4df436541272c055dc364bf` |
| v5.16.0 | `93d1bcfbd2af5798e2f66bf7955e31a537902b64` |
| v5.16.1 | `93c8b7b485963a10800c91f55304db6be211c2bd` |
| v5.17.0 | `856157a2f3e9594954310df18fdccc31ffddebe9` |

Gemma3n函数SHA256为 `50c5b2b711272acee46dbef1d761e46de9ec9522061b93202f257523a48714ac`；
Reformer为 `84d2f459ccb90460081c5a361d4afa14485ceeebc2c09fc805332a630bca652a`；
initialization.py为 `a2392653161633d4f8aefb473e776113ec5df8844acdba892569407ca56c2d6a`。
门控覆盖相邻版本、rc拒绝及vendor后缀接受；跨版本源码一致不等于跨版本设备验收。
实际环境torch/torch_musa2.7.1、HF5.16.1、MTT S5000。

## 验证边界与复现

- 单元：1e10/-1e9/-1e5、65505边界和可表示常量；Half/BF16/FP32；RNG、对象身份、
  持久buffer拒绝、无关fill异常及mode清理。
- 设备：真实Gemma3nAudioConformerFeedForward、LocalSelfAttention、LSHSelfAttention
  的原初始化函数；与FP32原初始化再Half的buffer逐位一致；HF guard已加载值17保持不变。
- 消费语义：Gemma clip及Reformer Half mask/softmax的输出、输入梯度对照CPU double，
  使用默认dtype容差。验证的是相关算子组合，不冒称三个完整模型的训练梯度已验收。
- 早期非均匀softmax输入出现原生Half梯度与CPU double最大3.66e-4差异；该算子未被本patch
  修改。最终使用等分两项的可精确参考mask样例，未扩大容差，不将原生softmax误差计为已修复。
- 初始仅捕获fill_的候选和未支持全关键字/HF别名的候选均失败；保留中间日志，最终只认accepted-typed。

在adaptor目录运行：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest \
  tests/test_transformers_model_initialization.py tests/test_transformers_model_zero_gates.py -q
bash scripts/ci/quick-check.sh
python -m mypy src
```

相邻报告目录 `development/20261009-half-buffers/`：
`accepted-typed/`含最终冻结源码、manifest和三节点JUnit；`models.nodes`为原始输入；
`source-audit.json`及四版本函数源码；`unit-accepted.log`（124项）、
`consumer-guard.log`（新增设备guard项）、`smoke-final.log`（三模块初次数值验收）。
运行器仍显式使用09-29 inventory，不使用默认09-28清单。

合并最终结果后，156节点复验子集变为 **71 passed / 83 failed / 2 collection-error**。
这是子集状态，不是全量报告剩余数。全disk预算约束等失败继续保留，compile/inductor延期。
