# 检测模型 ZeRO-3 初始化修复（2026-10-09）

## 原始问题与结果

D-Fine、Deformable DETR、PP-DocLayoutV3、RT-DETR 的原始
`test_resize_embeddings_untied_with_deepspeed` 四个节点现均通过，子进程退出码均为0。
本轮依次修复两个初始化边界，没有复制上游模型或改变初始化公式。

1. ConvEncoder 在构造时把 BatchNorm2d 转换为 FrozenBatchNorm。
   ZeRO 已将 BN 的 affine Parameter 分片为空，本地复制到完整 buffer 报 shape 错误。
2. 转换通过后，父模块 `_init_weights` 写入 deformable attention 的 sampling_offsets.bias
   再次遇到空子参数。还有 projection、分类头、bbox末层、位置 embedding 等同类特殊分支，
   它们不由现有“当前模块直接参数”的通用 gather 覆盖。

## Patch 与所有权

四个模型各注册两个独立 ID，前缀为 `transformers.<model>.zero3`：

| model | 转换 ID 后缀 | 初始化 ID 后缀 |
| --- | --- | --- |
| d-fine | frozen-batch-norm | initialize-detector-children |
| deformable-detr | frozen-batch-norm | initialize-detector-children |
| pp-doclayout-v3 | frozen-batch-norm | initialize-detector-children |
| rt-detr | frozen-batch-norm | initialize-detector-children |

BN 转换只检查当前模块的直接 BatchNorm2d 子模块，去重其 ZeRO 参数，在所有rank上
用 `GatheredParameters(modifier_rank=None)` 只读 gather 后调用原函数。
原函数通过模块全局递归，下一层再次进入同一局部边界；不一次 gather 整个骨干网络。
普通 running_mean/running_var buffers 按原逻辑复制；非 ZeRO 直接委托。

父初始化器根据实际原类型和原分支，选择有限的 Linear/Embedding 叶节点及明确直接参数。
范围包括采样偏置/attention权重、适用模型的value/output投影、分类头、bbox最后一层、
D-Fine gate/LQE、learned position、reference points、query/denoising embedding 等。
使用 `modifier_rank=0` 的写 gather，执行完整原初始化器，再广播rank0修改并重新分片。
不重新实现正弦网格或随机初始化，不改变原HF初始化标志及RNG调用。

两种边界均排除已经由外层 GatheredParameters 持有的参数，保留外层所有权。
初始化涉及写入，外层调用者也应拥有对应写/broadcast上下文；验收覆盖 modifier_rank=0 的
外层写上下文，以及 BN 只读转换的外层只读上下文。异常按原样传播，由 context manager
清理本层 gather；不承诺回滚原函数在抛错前已做的模块替换。

这些 collective 只增加在构造/初始化阶段，未测大模型构造耗时和峰值显存，不宣称提速。

## 版本核查

运行 gate：HF==5.16.1 / DeepSpeed==0.19.7 / torch_musa==2.7.1；本机 torch2.7.1。
下列四版的每个 replace_batch_norm 和每个 _init_weights 分别逐字一致，ConvEncoder
调用方也已读取；固定源码与SHA256记录于 source-audit.json、initializer-audit.json。

| HF版本 | commit |
| --- | --- |
| v5.15.1 | 550d7b3834670483a4df436541272c055dc364bf |
| v5.16.0 | 93d1bcfbd2af5798e2f66bf7955e31a537902b64 |
| v5.16.1 | 93c8b7b485963a10800c91f55304db6be211c2bd |
| v5.17.0 | 856157a2f3e9594954310df18fdccc31ffddebe9 |

其他 HF 版本只做源码审计，未扩大运行范围。DeepSpeed gather/overlap-depth 所有权沿用
已有0.19.7适配契约及两rank实测，不将厂商版本门控当作任意后续版本兼容证明。

## 验收与限制

环境为 MTT S5000、torch/torch_musa2.7.1、DeepSpeed0.19.7、HF5.16.1。

- 四个原始 ZeRO 节点在显式单rank启动下全部通过；未新增skip或修改断言。
- 最终局部与既有 ZeRO 初始化/门控回归 210 passed；维护台账267 passed；普通模型及检测头8 passed。
- 真实两rank MCCL：四模型×是否由外层gather持有，BN复制值逐位一致，FrozenBN前向
  与独立 `F.batch_norm(training=False)` 参考接近，两个rank前向逐位一致。
- 同一两rank进程还验证四种真实 deformable attention 模块：二维采样射线/半径独立预期，
  sampling/attention零权重、value/output非零投影与零bias、跨rank参数逐位一致，
  外层写上下文以及退出后的所有原参数重新分片。无关Linear参数始终未被gather。
- 非ZeRO透传、共享参数去重、外层所有权、原异常及本层清理有单元测试。

两rank脚本显式 barrier 并 destroy_process_group，退出码0；不声称已解决既有默认
DeepSpeed退出顺序问题。本轮没有完整检测模型两rank训练、optimizer更新或checkpoint
恢复验收，四个初始化/resize通过不能替代这些场景。

在adaptor目录复现：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest tests/test_zero_frozen_bn.py tests/test_transformers_zero_init.py tests/test_transformers_model_zero_gates.py -q
# 环境 PYTHONPATH 应指向本包src和相邻transformers/src
MUSA_VISIBLE_DEVICES=4,5 TORCH_DEVICE_BACKEND_AUTOLOAD=1 python -m torch.distributed.run --standalone --nproc_per_node=2 tests/zero_frozen_bn_smoke.py
bash scripts/ci/quick-check.sh
python -m mypy src
```

## 证据与后续

相邻 checkout `transformers-musa-report/development/20261009-zero-frozen-bn/`：

- fixed/：第一步仅BN修复后暴露的父初始化错误，保留真实失败。
- children/：加入父初始化器后的四节点通过；accepted/：参数集合精确收紧后的最终源码、manifest与四节点通过。
- two-rank.log：BN阶段；two-rank-complete.log：BN+父初始化阶段；two-rank-final.log：最终源码两rank验收，32条rank场景记录且退出码0。
- unit.log / regression.log：开发阶段；regression-final.log与ledger.log：最终单元、门控及台账回归。
- ordinary.xml：普通模型/检测头回归；不把该结果扩展为训练通过。

完整09-29非compile目标继续。下一轮仍需复核其余父初始化及resize失败、启动器节点，
并把单rank通过与多rank训练/退出问题分别登记。compile延期约定保留在AGENTS.md第9节。

全量baseline-active最近观测更新为503 passed / 70 failed / 449未观察。这是跨轮次冻结运行
的索引，不是当前源码全量验收；完整目标仍保持活动，四个通过节点已同步至该索引。
