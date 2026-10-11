# SDPA 广播 mask 与 singleton stride 修复（2026-10-08）

## 实际根因与补丁

新增 `torch.ops.sdpa.materialize-broadcast-mask`，目标为
`torch.nn.functional.scaled_dot_product_attention`。

BLIP-2 的真实 decode 失败输入：Q/K/V `[4,4,1,8]`，FP32 bias `[1,4,1,1]`。
该 mask 符合 PyTorch 广播契约，MuDNN 却执行失败。展开到完整 `[B,H,L,S]` 后可运行。
进一步发现 batch=1 时 mask shape 已匹配，但 stride 是 `(4,1,4,4)`；它被 PyTorch 判为
contiguous，`.contiguous()` 不产生副本。显式 `clone(memory_format=torch.contiguous_format)`
才能得到 `(4,1,1,1)`，解除 pipeline 的剩余执行错误。

补丁仅处理 plain MUSA 四维 Tensor：Q/K/V batch 与 head 一致，mask 为 bool 或同 dtype，
mask 可广播到 attention-weight shape。已经具有完整 shape 和规范 stride 的 mask 原样透传。
其他 rank、tensor subclass、设备、dtype、不能广播的 shape 保留原实现；不捕获异常重试。

仅复制 mask 尚不足以通过半精度独立参考：原生 Math 的中间舍入及半精度广播梯度归约
产生超出 dtype 默认容差的差异。对需要物化的 mask，在 **Math 允许且 dropout=0** 时，
FP16/BF16 Q/K/V 与浮点 mask 临时提升为 FP32，输出还原原 dtype。
mask 的提升发生在 expand 之前，以便 ExpandBackward 的归约在 FP32 完成，最终再舍入一次。
所有参数值、mask 值、scale、causal 参数不改，显式 Flash-only 和非零 dropout 不提升 dtype。
不改全局 backend 设置；允许 Math 不等于必须执行 Flash。

## 源码与版本范围

运行 gate 固定 `torch ==2.7.1` / `torch_musa ==2.7.1`；本轮设备 MTT S5000。
Transformers 实际版本为 5.16.1，checkout `93c8b7b485963a10800c91f55304db6be211c2bd`。

| 本地源码版本 | commit | 审计内容 |
| --- | --- | --- |
| PyTorch v2.7.1 | e2d141dbde55c2a4370fac5165b0561b6af4798b | `torch/nn/functional.py` 明确 mask 可广播到 attention-weight shape |
| torch_musa kuae-release-v2.1.4 | 84708cc8fc1274df8a3cdbf0bc21ea9bd517f81e | SDP.cpp 接受 4D broadcast shape，随后只调用 contiguous |
| torch_musa kuae-release-v2.1.5 | d212062722ce0296690d69339f2e7e11ae5d1a55 | 相同广播分类及 mask 传递契约 |
| torch_musa kuae-release-v2.1.6-rc1 | 1569808b657caa95b9c109df88a6a9dac2cba461 | 相同契约；当前本地厂商 checkout |

读取了厂商 `ParseMaskType`、`CalMaskGrad` 及 MuDNN 前向的 mask 物化路径。
以上厂商内部 tag 不等同于 Python 包版本支持声明。仅当前 torch/torch_musa 2.7.1 完成设备验证。
本地 PyTorch 2.6.0/2.7.0/2.8.0 tag 不可用，没有把这些版本记为已核查或支持。
门控相邻版本、预发布及 vendor 后缀由实际引擎回归验证；不扩大到未经验证的新栈。

> 后续：下文三个 cache 断言已定位到 torchada 时钟采样覆盖，
> [采样 RNG 修复](TRANSFORMERS_MUSA_SAMPLING_RNG_2026-10-08.md)后同一50节点清单全部通过。
> 下表保留仅应用广播修复时的结果。

## 测试与原始节点结果

- 13 组 CPU FP64 独立参考：FP32/FP16/BF16，batch/head/query/多轴广播，
  输出及 Q/K/V/**mask** 梯度通过，未提高 dtype 默认容差。
  含非连续 bias 与既有 bool-mask 修复组合的全遮蔽行。
- 完整 shape 的 singleton stride：batch-1 decode 输出及梯度通过。
- dropout=0 不消耗 RNG；显式 Flash-only 与非零 dropout 的 dtype/参数保持；CPU 透传及异常不重试通过。
- 算子整组首次 35 passed，唯一失败是新增 ID 尚未写入独立注册预期；更新预期后，
  最终注册/广播/门控/设备专属回归 10 passed / 26 deselected。
- quick-check、在 adaptor 仓库读取配置的 mypy（52 源文件）、diff whitespace 检查通过。

对 09-29 清单中同类 50 个原始失败，用冻结源码回归：

| 模型 | passed | failed | skipped |
| --- | ---: | ---: | ---: |
| BLIP-2 | 8 | 0 | 0 |
| Pix2Struct | 20 | 0 | 0 |
| UMT5 | 5 | 0 | 0 |
| T5 | 5 | 1 | 0 |
| MT5 | 5 | 1 | 0 |
| UDOP | 4 | 1 | 0 |
| 合计 | 47 | 3 | 0 |

三个未关闭节点均为 `test_generate_with_past_key_values`，现在能执行到
`output_with_past_cache == output_without_past_cache` 的 token 一致性断言，但断言失败。
不能把 MuDNN 异常消失算作这三个节点通过；也不能据这50个节点宣称整份报告已通过。

## 成本与限制

FP32，5 次预热、20 次同步前后向重复，含 mask 梯度：

| Q/K/V shape | 前后向 µs | allocator 额外峰值 bytes |
| --- | ---: | ---: |
| [4,4,1,8] | 732.89 | 3072 |
| [2,8,512,64] | 704.62 | 46138368（约44 MiB） |

这是完整修复操作的绝对时间，不是相对不可用原路径的吞吐提升。
完整 mask 的元素数为 `B*H*L*S`，长序列的额外存储成本需容量评估；半精度 Math 分支还会有
FP32 Q/K/V 副本。没有主机数据扫描/复制或执行失败重试。
未宣称全形状、autocast、分布式或 graph capture 已验收。

## 证据与下一轮

证据需相邻 checkout：`../transformers-musa-report/development/20261008-blip-sdpa/`。
`capture-model.log` / `failed-input.pt` 为实际输入，`source-audit.txt` 为源码记录；
`related-canonical/` 为最终50节点冻结源码、manifest、JUnit与汇总；
`smoke-canonical.log`、`unit-final.log` 为设备/门控回归；`benchmark.py` / `.log` 为成本记录。
早期 `blip-fixed/` 和 `blip-final/` 均在 singleton stride 修复前，不是最终结果。

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest tests/test_torch_ops.py -q
MUSA_VISIBLE_DEVICES=0 TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  PYTHONPATH="$PWD/src" python tests/sdpa_broadcast_smoke.py
```

下一轮对 T5/MT5/UDOP 固定输入/参数种子，在同一权重下比较 cached 与 uncached 的首个
logits 分歧；记录 position bias、mask、KV cache 长度和实际 Q/K/V。
先用相同输入的独立 attention 参考区分 native 数值问题与 cache/模型状态问题，
不改 token 等价断言、不通过关闭 cache 避开失败。
厂商退役验证需同时覆盖广播 shape 和 singleton 非规范 stride，及所有 operand 梯度。
