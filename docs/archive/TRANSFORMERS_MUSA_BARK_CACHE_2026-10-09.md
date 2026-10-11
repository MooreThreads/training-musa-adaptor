# Bark FA2 缓存 head/sequence 布局修复（2026-10-09）

## 结果

新增 `transformers.bark.flash.cache-head-layout`。
BarkSemanticModelTest、BarkCoarseModelTest 的
`test_flash_attention_2_continue_generate_with_position_ids` 两个原始失败均通过。
最终冻结源码结果 **2 passed / 0 failed / 0 skipped**；原模型对照和容差未修改。
相关model_shapes及门控测试 **125 passed**，quick-check、mypy53源文件通过。

## 根因

BarkSelfFlashAttention2._split_heads输出BSHD（batch、sequence、heads、head_dim），
其forward将这个布局的K/V直接传给标准Cache.update。
DynamicLayer沿dim=-2拼接，而标准缓存约定这一维为sequence，即BHSD。
原缓存因此把head当作sequence，首次prompt可能恰好sequence=head而掩盖问题，
续写长度变为1时就产生“Expected size 4 but got size 1”。

FA kernel使用BSHD本身没有错，问题在其与标准缓存的边界。不能修改全局Cache拼接维度，
否则其他模型的正确BHSD缓存会被破坏。

## patch 范围

普通AttrPatch包装BarkSelfFlashAttention2.forward，捕获原函数及签名。
仅在hidden_states为plain MUSA Tensor且past_key_values为真实HF Cache时，
向本次原forward传入一个局部cache view。它的update：

1. 将输入K/V由BSHD转置为BHSD。
2. 调用调用者原cache.update，层号及其余参数不变。
3. 将返回K/V由BHSD转回BSHD，交给原FlashAttention执行。

外部cache对象不替换；状态更新、返回形状之外的模型逻辑和attention backend保持原实现。
局部view只提供审计过的Bark forward实际使用的update接口，不建立跨调用状态或改写cache方法。
CPU、无cache、非标准Cache及tensor subclass调用保持原路径。
异常自然传播，没有kernel重试、CPU数据回退或重写整个attention。

两次transpose是view操作，不复制tensor数据。缓存原有cat/index_copy仍按标准语义执行；
增加的是每次Bark Flash调用的签名绑定和一个临时Python view对象。未测吞吐，不宣称提速。

## 独立验证

`tests/bark_cache_smoke.py`使用真实Cache，在MUSA执行布局变换，参考不依赖attention kernel：

- FP32/FP16/BF16；heads=2、head_dim=4；prompt长度3，续写1和2，避免长度恰好等于heads。
- K=2X、V=3X，对输出和存储张量与CPU double拼接参考逐位比较。
- get_seq_length依次为3/4/6，内部keys为[1,2,6,4]。
- 对三步输出求和反向，各步输入梯度独立解析值分别为15/10/5，逐位相等。
- 原cache重排batch后形状为[2,2,6,4]，没有因内部view丢失对象功能。
- eager StaticCache容量6；返回BSHD仍包含完整容量，累计sequence为6，内部BHSD值正确。
  这是eager缓存测试，不是compile/export验收。
- CPU透传保留原参数；gate上下邻、预发布/vendor后缀及MUSA边界测试沿用相关测试入口。

原始Bark两个测试另覆盖实际模型FA2续写输出与基准对照。此处不将算子级缓存梯度证明
扩大成完整Bark分布式训练、所有自定义Cache变体或compile支持声明。

## 多版本源码审计

下列HF版本的BarkSelfFlashAttention2.forward、DynamicLayer.update/lazy_initialization、
StaticLayer.update分别完全一致：

| HF版本 | commit |
| --- | --- |
| v5.15.1 | `550d7b3834670483a4df436541272c055dc364bf` |
| v5.16.0 | `93d1bcfbd2af5798e2f66bf7955e31a537902b64` |
| v5.16.1 | `93c8b7b485963a10800c91f55304db6be211c2bd` |
| v5.17.0 | `856157a2f3e9594954310df18fdccc31ffddebe9` |

DynamicLayer沿-2拼接；StaticLayer用key_states.shape[-2]推进长度，并沿维2更新。
Bark原forward只调用cache.update，不依赖cache的类型判断或其他属性。
运行gate保守限定HF5.16.1 / torch_musa2.7.1，不从源码一致推导跨版本硬件支持。
实际栈torch/torch_musa2.7.1、HF5.16.1、MATE0.2.6、MTT S5000。

## 复现与证据

在adaptor目录：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest \
  tests/test_transformers_model_shapes.py tests/test_transformers_model_zero_gates.py -q
bash scripts/ci/quick-check.sh
python -m mypy src
```

相邻报告checkout `development/20261009-bark-cache/`：

- `models.nodes` / `fixed/`：两个原始节点、冻结源码、manifest、JUnit与返回码。
- `unit.log`：125项回归，包括独立真实Cache前后向。
- `source-audit.json`及逐版本函数源码：目标与标准缓存契约。

最终156节点复验子集为 **76 passed / 78 failed / 2 collection-error**。
未纳入的分布式等失败不据此关闭；全量适配目标继续，compile/inductor仍延期。
