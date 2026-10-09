# DiffusionGemma ZeRO resize 绑定修复（2026-10-09）

## 根因与修复

真实探针发现：请求99→109后，config.vocab_size变成109，但encoder/decoder/LM head
在gather后仍然只有99行。DiffusionGemma把decoder embedding作为canonical绑定源；
ZeRO resize替换encoder Parameter后，decoder仍引用旧Parameter，随后tie_weights又把
encoder和LM head绑回旧的99行分片。这是生产行为缺陷，不只是测试读取本地shape的问题。

上游HF注释明确要求resize创建非分片的新embedding，因为返回形状还要用于更新配置。
ZeRO下即使显式请求原尺寸，也会创建新Parameter。因此原测试先resize(99)再clone、
之后期待扩到109的形状断言有依据；不应修改测试或伪造旧分片的shape使它通过。

新增 `transformers.diffusion-gemma.zero3.resize-tied-embeddings`，目标为
DiffusionGemmaPreTrainedModel继承的_get_resized_embeddings。

- 只处理MUSA、ZeRO已启用、普通Parameter、未量化的DiffusionGemmaModel / ForBlockDiffusion
  输入embedding，且decoder必须是原ScaledWordEmbedding并在调用前共享同一个Parameter。
- 调用原resize后，把仍由旧Parameter持有的canonical decoder别名指向新Parameter；同步
  num_embeddings，并在缩容使decoder自己的padding_idx越界时清除该padding_idx。
- 保留原embedding模块、缩放buffer和resize前requires_grad。上游复用embedding对象后
  才读取requires_grad，Parameter替换可能丢失冻结状态，故在该边界恢复旧标志。
- LM head继续走原来的resize和最终tie流程，不提前替换它，从而保留原输入/输出两次
  初始化的顺序及RNG。没有复制原算法或自行生成新增行。
- 初始ZeRO参数尚分片时，resize(None, pad_to_multiple_of=N)从ds_shape读取逻辑词表
  数量，避免上游在gather前把本地shape[0]=0当成词表大小。校验及padding计算仍交原函数。

不强制绑定原本未共享的decoder，不改变CPU/非ZeRO/量化/未知模型路径，尊重原调用中
被其他写入者替换的decoder模块或Parameter。这里不为显式untied模型新增decoder词表
同步语义；其原行为继续委托。无参数的resize()仍是真正的no-op。

## 验证

环境：MTT S5000，torch/torch_musa2.7.1，DeepSpeed0.19.7，HF5.16.1。

- 原始test_resize_tokens_embeddings_with_deepspeed已通过，未改断言或添加skip。
- 局部gate/CPU透传与既有resize回归：14 passed。
- 普通非ZeRO tied/untied resize与模型前向：3 passed。
- 两rank覆盖两个真实模型×可训练/冻结参数；从初始分片开始，依次执行no-op、
  初始padding到112、显式同尺寸、扩到122、padding到128、缩到64。
- encoder/decoder/LM head权重与配置、模块元数据一致，旧行逐位保留，新增输入行与原
  helper的独立embedding参考逐位一致；以原输入helper及原LM-head helper构成参考链，
  两个模型每步CPU/MUSA RNG均一致，两rank权重一致。
- decoder模块和非默认缩放buffer保留，新词表末行可实际lookup，LM输出维度正确；
  requires_grad保持，越界decoder padding_idx清除而encoder自己的padding_idx不变。
- 全参数gather后将state_dict序列化到内存，再在非ZeRO CPU模型中恢复，验证权重和绑定。
  这是模型state_dict恢复，不是完整ZeRO optimizer checkpoint；也不声称恢复调用者临时
  修改的非持久buffer或冻结策略。
- 真实MUSA守卫验证量化对象、未共享decoder和第三方Parameter替换不被覆盖。

两rank脚本显式销毁process group，退出码0。本轮没有验证optimizer已经持有旧Parameter
后的运行中resize，也未完成完整生成/训练新进程恢复；测试按HF设计在zero.Init后、建立
训练engine前resize。新embedding非分片是上游行为，补丁不假造ds_id/ds_shape或关闭ZeRO。

## 源码审计

resize_token_embeddings、_resize_token_embeddings、_get_resized_embeddings，以及
DiffusionGemmaModel/DecoderModel/ForBlockDiffusion的绑定与构造定义在四版分别一致。

| HF tag | commit |
| --- | --- |
| v5.15.1 | 550d7b3834670483a4df436541272c055dc364bf |
| v5.16.0 | 93d1bcfbd2af5798e2f66bf7955e31a537902b64 |
| v5.16.1 | 93c8b7b485963a10800c91f55304db6be211c2bd |
| v5.17.0 | 856157a2f3e9594954310df18fdccc31ffddebe9 |

gate限定HF==5.16.1 / DS==0.19.7 / torch_musa==2.7.1，其他版本只有源码审计。
退役需禁用补丁验证真实词表和绑定，不只看config变化或本地shape。

## 证据与剩余项

相邻checkout `transformers-musa-report/development/20261009-diffusion-resize/`：

- probe.json / probe.log：修复前，config109而实际99；probe-fixed.json：修复后实际109。
- source-audit.json、逐版本源码：绑定方向与Parameter替换契约。
- accepted/：最终生产源码冻结、原始JUnit与退出码；fixed/保留早期错误类型守卫未命中的失败。
- two-rank-final.log：最终完整RNG参考链、扩缩容、冻结参数和恢复验收；two-rank-r2.log为
  前一版部分RNG检查；最初two-rank.log是测试把float赋给注册buffer的设置错误，不作通过证据。
- regression.log、ordinary.xml：单元及普通模型结果。

在adaptor目录：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest tests/test_diffusion_resize.py tests/test_transformers_resize_embeddings.py -q
# PYTHONPATH包含本包src、相邻transformers/src和transformers测试根目录
MUSA_VISIBLE_DEVICES=4,5 TORCH_DEVICE_BACKEND_AUTOLOAD=1 python -m torch.distributed.run --standalone --nproc_per_node=2 tests/diffusion_resize_smoke.py
```

本批40个ZeRO初始化/resize失败至此只剩CSM：测试类把test_resize_embeddings_untied设为
False，而继承的with_deepspeed包装把该布尔值当方法调用。原失败继续记录，建议上游将
能力开关和方法名称分离，并让包装器遵循同一能力契约；不在生产适配层伪造布尔可调用对象。
完整非compile目标还包含其他失败及未观察节点，不能把本批结论当作全量通过。

完整baseline-active最近观测为547 passed / 71 failed / 404未观察，属于跨轮次冻结
源码观测索引，不是当前源码全量通过率；本批40个ZeRO节点现为39通过、CSM1项失败。

质量检查：维护台账284 passed；整仓quick-check、mypy 55个源码文件及diff检查通过。
