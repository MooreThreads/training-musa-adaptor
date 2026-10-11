# Moshi eager causal/packed mask 修复与 Gemma4 数值诊断（2026-10-09）

> 后续进展：Gemma4已完成局部PLE标量opmath修复，见[反例与验收记录](TRANSFORMERS_MUSA_GEMMA4_REPRO_2026-10-09.md)。本页保留Moshi轮次的阶段结果，并已更正无效CPU归因。

## 本轮结果

新增 `transformers.moshi.eager.missing-causal-mask`，MoshiDecoderTest原始
`test_eager_padding_matches_padding_free_with_position_ids` 通过，未修改BF16容差。
相关契约、设备、旧model_shapes及门控测试 **140 passed**；quick-check、mypy53源文件通过。
Gemma4同类数值失败仍未关闭，诊断单独保留，不能据Moshi通过推导Gemma4也已修复。

## Moshi根因与实现

MoshiModel.forward只在attention_mask非None时创建causal mask。
packed调用只提供position_ids，没有attention_mask，eager attention直接对全部位置做softmax，
缺少未来token限制和packed序列边界。原始MUSA测试有55.1%的logit元素超出容差。

包装只作用于plain MUSA输入、eager后端、没有显式mask的MoshiModel.forward：

1. 若输入为input_ids，调用原embed_tokens一次；已有inputs_embeds直接复用。
2. 调用原模块引用的create_causal_mask，保持attention_mask=None，并传原position_ids和past_key_values。
3. 将生成的四维mask及embeddings传给原forward；四维mask在上游builder中原样透传。

不能传二维全1 mask：上游仅在attention_mask=None时识别position_ids中的packed边界。
mask必须在原forward创建新DynamicCache前生成，否则packed识别条件和cache偏移可能变化。
本实现保留这一时机，没有在每层重复构造mask，也不切换attention backend或复制整份forward。
CPU、显式mask、其他后端、tensor subclass保留原路径；异常不重试。

## 独立完整模型验证

小型两层MoshiModel（hidden16、2 heads、ffn32、dropout0），MUSA FP32与相同权重的
CPU double模型对照。CPU参考使用独立按segment和因果索引构造的显式4D mask，不复用
生产mask builder。关闭TF32仅用于该设备数值测试，生产不改全局精度开关。

- packed positions为[0,1,2,0,1,2]；完整输出、输入梯度及所有实际有梯度的参数均通过默认容差。
- 第二个序列的embedding整体改变后，第一个序列输出逐位不变。
- 改变未来token，之前token输出逐位不变。
- 普通序列先prefill3再带cache续写3，与整段causal forward对应输出一致，cache长度为6。
- 同一CPU double模型不传mask时产生明显差异（>0.001），证明这不是只在MUSA发生的掩码语义缺口。
- 单测验证embedding只执行一次、已有embeddings复用、原position_ids/cache及额外kwargs保留，
  builder错误原样传播且不重复执行。

原始BF16用例另行通过模型级padded/packed输出对照；FP32梯度验收不冒称全精度/分布式训练矩阵已完成。

成本：缺失mask的eager路径现在需要正确的4D mask，空间与batch×query×key成正比。
这是恢复causal/packed语义的必要成本；未测吞吐，不宣称提速。没有新CPU数据回退或RNG操作。

## 多版本审计

| HF版本 | commit |
| --- | --- |
| v5.15.1 | `550d7b3834670483a4df436541272c055dc364bf` |
| v5.16.0 | `93d1bcfbd2af5798e2f66bf7955e31a537902b64` |
| v5.16.1 | `93c8b7b485963a10800c91f55304db6be211c2bd` |
| v5.17.0 | `856157a2f3e9594954310df18fdccc31ffddebe9` |

四版MoshiModel.forward和_preprocess_mask_arguments分别完全相同。
create_causal_mask在v5.17只移除了一个已弃用cache_position文档项，相关执行契约不变。
已确认packed检测要求mask和past_key_values均为None、4D mask原样返回。
运行gate仍仅HF5.16.1 / torch_musa2.7.1；源码一致不代替跨版本设备验收。
实际栈torch/torch_musa2.7.1、HF5.16.1、MTT S5000。

## Gemma4仍待修复：本轮新增证据

最初关闭全部adaptor的CPU尝试在conftest导入阶段失败（is_clearml_available），没有进入模型测试。
随后所谓“CPU对照”使用了错误环境变量TORCH_DEVICE，实际上仍使用默认加速器。
更正：Transformers读取TRANSFORMERS_TEST_DEVICE；原cpu-adaptor.xml不能作为CPU证据。
其中Moshi的skip仅说明那次随机dummy inputs没有padding，Gemma4失败仍为加速器结果。
新的同checkpoint/输入显式 `.to("cpu")` 重放通过且误差为0，详见
[后续最小反例记录](TRANSFORMERS_MUSA_GEMMA4_REPRO_2026-10-09.md)。
上述Moshi独立CPU double反例明确调用.cpu()，仍然有效。

保留签名的只读router hook在MUSA再次复现Gemma4原始失败，逐层有效token比较为：

| 层 | router输入最大差 | router概率最大差 | 专家集合变化行数 |
| --- | ---: | ---: | ---: |
| 0 | 0 | 0 | 0 |
| 1 | 0.03515625 | 4.9330e-5 | 0 |
| 2 | 0.0703125 | 6.0394e-5 | 0 |
| 3 | 0.15625 | 5.9605e-5 | 1 |

变化行在第3层的有效token40；该次各层top-k截断处均没有完全相等的概率。
因此不能直接归为topk等值排序问题，差异在第0层router之后已经开始累积。
下一步应对第0层dense MLP、experts、后置norm与PLE分别定位首个偏差，并与CPU参考比对；
不能只因提升router精度可能让测试变绿就直接注册全局/模型精度改写。
此项仍保留真实failed状态。本轮未修改Gemma4计算、关闭MoE或放宽容差。

## 复现与证据

在adaptor目录：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest \
  tests/test_moshi_mask.py tests/test_transformers_model_shapes.py tests/test_transformers_model_zero_gates.py -q
bash scripts/ci/quick-check.sh
python -m mypy src
```

相邻 `transformers-musa-report/development/20261009-eager-packed/`：

- `moshi-fixed/`：原始Moshi节点、冻结源码、manifest和JUnit。
- `unit.log`：140项最终回归，含增强后的CPU反例、完整模型梯度及cache检查。
- `moshi-smoke.log`：初次完整模型数值/梯度验收。
- `cpu-adaptor.xml` / `.log`：错误CPU环境变量下的加速器failed/skipped结果（已撤回CPU归因）；`cpu.log`是未进入测试的初始导入失败。
- `gemma-router-final.log` / `gemma-router-summary.json` / `gemma-router-tensors.pt`：未修改计算的Gemma4诊断。
  早期未保留签名的诊断被能力检查skip，只认final记录。
- `source-audit.json`及四版本函数：源码依据。

156节点子集的观测更新为80 passed / 74 failed / 2 collection-error；
其中1个failed为已记录的deferred_compile，active范围为80 passed / 73 failed / 2 collection-error。
这不是全量报告剩余数，完整目标仍在推进。
