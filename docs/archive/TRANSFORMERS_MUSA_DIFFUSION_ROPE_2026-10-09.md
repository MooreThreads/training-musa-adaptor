# DiffusionGemma RoPE 精度修复与设备参考核查（2026-10-09）

## 结果

新增两个独立ID：

- `transformers.diffusion-gemma.rope.linear-constants`
- `transformers.diffusion-gemma.rope.fp32-outer-product`

原始DiffusionGemma `test_model_rope_scaling_frequencies`全部断言通过（1 passed）。
本文件相关测试16 passed，与已有position_embeddings回归合计 **27 passed**。
quick-check和mypy53源文件通过；未修改原始容差或测试代码。

## 两个独立问题

### 初始化常量不一致

DiffusionGemma的默认RoPE在CPU上创建arange/pow，再移到目标设备；generic linear RoPE则
在MUSA上计算频率和除法。小量常量误差在较长位置的cos比较中超过原FP32容差
（原失败最大约1.41e-5，容差1e-5）。正确指定CPU设备的原始用例通过；仅把linear生成
临时委托CPU的诊断也使MUSA原用例通过。

生产patch保留整个原构造流程。构造完成后，只对配置中rope_type=linear的层类型，
用canonical CPU generator重算小型频率向量，再copy_到已有的inv_freq和original_inv_freq。
保留原buffer对象、data_ptr、dtype、非持久标记、缓存长度和其他RoPE类型。

实际配置同时包含sliding linear和full proportional。初版只接受default/linear混合，
因此拒绝该真实配置；该版本未通过。最终实现只处理linear，proportional结果与未打补丁
的MUSA构造逐位一致，没有把整个模块改成CPU计算。

边界：exact rotary class、普通数字配置、明确或默认解析出的MUSA目标、已物化且不需要梯度
的plain buffers。CPU/meta、子类、自定义linear registry条目及符号/tensor配置保持原路径。
构造器传参形式保持，不因为补入device=None而新增弃用警告。capture中明确拒绝CPU常量初始化，
需要预先构造；没有修改全局ROPE_INIT_FUNCTIONS或转移训练activation。

### 前向FP32被TF32削弱

独立验证短位置列表[0,1,7,19,127,191]时，虽然常量已经正确，原频率matmul在TF32开启下
仍有约0.007185的cos绝对误差。源码明确禁用autocast以计算FP32，但没有避开该GEMM精度路径。

这里是[B,F,1] @ [B,1,S]，K=1，本来就等于广播乘法。第二个patch只在原DiffusionGemma
rotary forward范围内，对plain同设备MUSA FP32、rank3、相同batch、K=1的matmul返回A*B。
输出shape/dtype不变，原transpose/cat/cos/sin/scaling和动态频率更新照常执行。
其他设备、dtype、shape和操作继续调用原函数；异常不吞掉，TorchFunctionMode退出后恢复。
没有关闭全局TF32或改变其他矩阵乘法。

## 验证细节及成本

真实混合linear/proportional配置：sliding head256、full head512，linear factor10。

- linear两个buffer与同一CPU构造逐位一致；proportional与原始MUSA构造逐位一致。
- 原buffer的identity/data_ptr及非持久标记不变，config.to_dict和RNG不变。
- 显式开启TF32后，cos/sin与独立CPU double角度参考通过默认FP32容差，TF32仍保持开启。
- meta默认构造不被物化且不新增device弃用警告；自定义provider只收到原MUSA目标；子类保持原行为。
- 整数设备编号、capture拒绝、版本上下邻/rc/vendor后缀、CPU与异常透传均有回归。
- 原始测试还继续验证default、linear、dynamic和yarn分支，不只验证最早失败点。

linear初始化多计算一个小型CPU频率向量并拷回，不增加每步CPU回退。
本验证sliding频率为128个FP32元素，host→device载荷512 bytes，之后就地复制两个buffer。
外积替换仍只生成原来大小的FP32频率矩阵，没有CPU同步或额外精度标志切换。
未测模型吞吐，不宣称提速；这些验收不等于全部RoPE类型、分布式或compile支持。

## 五个未关闭的测试参考设备问题

以下原始MUSA失败没有用adaptor“修复”，仍保持active/failed：

1. 三个longrope numerical节点：default_inv_freq在没有device参数时创建于CPU，断言表达式却
   把short_factor/long_factor移到torch_device，再执行CPU频率除MUSA tensor。
2. 两个nested dynamic reset节点：模块在CPU构造并复制原频率为CPU参考，随后直接给它MUSA
   输入。更新/reset按输入设备把buffer放到MUSA，断言却仍与旧CPU副本直接比较。

正确设置 `TRANSFORMERS_TEST_DEVICE=cpu` 后，五个原始节点均通过。
独立MUSA正例还验证：默认频率确在CPU，显式MUSA longrope值与CPU参考接近；
先把dynamic模块移到MUSA再克隆参考，长序列更新后短序列reset逐位恢复，device仍为MUSA。
因此后续应修正上游测试的显式设备和参考副本，而非改变库的默认设备或把reset强行搬回CPU。
这些不是deferred_compile，未计为MUSA passed或skip；列表和源码依据保存在upstream-test-issues.json。

## 版本核查

运行gate限定HF5.16.1 / torch_musa2.7.1；实际torch2.7.1、MTT S5000。

| HF版本 | commit |
| --- | --- |
| v5.15.1 | `550d7b3834670483a4df436541272c055dc364bf` |
| v5.16.0 | `93d1bcfbd2af5798e2f66bf7955e31a537902b64` |
| v5.16.1 | `93c8b7b485963a10800c91f55304db6be211c2bd` |
| v5.17.0 | `856157a2f3e9594954310df18fdccc31ffddebe9` |

default频率、generic linear及forward四版分别相同。构造器v5.15.1使用set(layer_types)，
v5.16起改为sorted(set(...))；最终patch保留原初始化与排序，只校正指定linear buffer。
其他发行版本仅源码审计，未宣称设备兼容或扩大gate。

## 复现和证据

在adaptor目录：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest \
  tests/test_transformers_position_embeddings.py tests/test_diffusion_rope.py -q
bash scripts/ci/quick-check.sh
python -m mypy src
```

相邻 `transformers-musa-report/development/20261009-rope-audit/`：

- complete/：最终两个patch的原始节点、冻结源码、manifest、JUnit。
- regression.log：27项；unit-complete.log：16项混合配置/外积/gate检查。
- cpu.xml：真正CPU上的DiffusionGemma原始通过。
- cpu-devices.xml：五个参考设备问题的CPU通过；device-contract.log：独立MUSA值/reset正例。
- source-audit.json及逐版本函数：源码契约。
- constructor-calls.json：真实mixed linear/proportional配置；早期拒绝候选保留，不作为通过证据。

156节点子集观测为82 passed / 72 failed / 2 collection-error；其中1个failed是已记录的
compile延期项，active为82 passed / 71 failed / 2 collection-error。
完整目标继续，不能用此子集计数代表全项目剩余失败。
