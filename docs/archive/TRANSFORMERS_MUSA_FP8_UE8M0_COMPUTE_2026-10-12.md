# 动态 block FP8 的 UE8M0 scale 计算修复

本轮补齐动态 E4M3 block 线性层及专家计算对 UE8M0 scale 的消费能力。原补丁只接受 FP32 scale，
导致真实 MiniMax-M2 即使已经完成 UE8M0 权重量化，前向仍委托到没有 MUSA build 的 Hub kernel。
不修改上游源码或失败后重试；已有精确版本门控、provider 所有权检查、量化和归约公式保持不变。

## 实现与边界

扩展既有 `transformers.fp8.dynamic-block-musa` 和 `transformers.fp8.experts-block-musa`，
共享 block matmul 内先按字节解码 scale。普通编码构造 FP32 exponent 位，编码 0 对应
`0x00400000`（2^-127），255 对应原生 `0x7f800001` NaN；不通过 CPU 传输，不缓存 tensor，
不调用全局 UE8M0 Tensor.to/float 补丁。FP32 scale 直接返回原对象。

仅扩展现有动态 block E4M3 范围。static、tensor-wide、FP4、MXFP4、其它 dtype/layout/provider
仍按原门控委托；核心 backward 仍拒绝，路由权重梯度不新增支持。专家计算仍有 E×S 成本。
公开函数签名、配置 ID 和安装/撤销机制未改变。该设备端解码不代表全局 UE8M0 算术已支持。

## 验证

环境：torch/torch_musa 2.7.1，Transformers 5.16.1 commit
`93c8b7b485963a10800c91f55304db6be211c2bd`，kernels 0.16.2，MTT S5000。

- CPU 与 MUSA 对全部 256 编码逐位比较原生 CPU 解码；包含转置、切片、标量和空 tensor，
  检查输入版本和 RNG 不变。初版采用 quiet NaN，位比较发现与原生 signaling NaN 不同，已纠正。
- 线性层对照独立 CPU 激活量化/FP64 累加参考；两种专家模式对照已有逐 token/slot 独立参考。
  线性层、batched_mm、grouped_mm 均测试图捕获后修改 scale 字节再重放，保留核心反向拒绝。
- 新测试首次因测试参数初始化调用原生 UE8M0 copy_ 失败，改为明确的 uint8 数据填充后通过；
  未据此宣称 UE8M0 copy_ 已修复。计算测试 ONLY 为上述两个计算 ID，不依赖 UE8M0 编解码补丁。
- 既有契约/签名及新 CPU 回归为 136 passed；修正测试初始化后，新设备回归单独 1 passed。
  不把首次整体运行中的 1 failed 写成全绿，也不重复累计重叠测试。

本地 MiniMax-M2 使用 1 层、hidden/intermediate=64、4 专家/top-2、4 Q 头/2 KV 头、head_dim=16、
vocab=64、BF16、block=(32,32)、eager attention。真实 from_pretrained 在线量化后保留
4 个 FP8Linear 和 1 个 FP8Experts，dequantize=False。float/ue8m0 两种 scale × eager/batched_mm/
grouped_mm 三种专家模式均完成前向和 3 token greedy generate；该固定输入生成均为
`[1,4,7,9,60,16,45]`。UE8M0 模型的 scale 另用原生 CPU 解码为 FP32 后替换作参考，三种模式
的 logits 与生成 token 逐位相同。此参考不替代上面的独立算子数值参考。

这不是远程 MiniMax-M2-Tiny-FP8、受限 Llama 模型或量化训练验收。原 FP8QuantizerTest 的类级
初始化需要未缓存的 Llama checkpoint；不能通过跳过 setUpClass 把本地替代实验计为原用例通过。

## 首次发现的保存缺口

后续布局补丁已完成限定 MiniMax checkpoint 保存与新进程恢复，见[后续验收](TRANSFORMERS_MUSA_UE8M0_LAYOUT_2026-10-12.md)。以下保留首次失败及当时的边界。

扩大验证至 save_pretrained 后，float scale 的三个模式可保存/重载且 state_dict 字节与 logits
一致。UE8M0 三模式都在反向权重转换的 `Chunk.convert` 中调用非连续 scale 的 `.contiguous()`
时报 `SetMUTensorDType Unsupported tensor dtype: Float8_e8m0fnu`。
因此 **UE8M0 MiniMax checkpoint 保存/恢复未通过**；没有绕过转换、转成 FP32 保存或改写检查来关闭它。
下一轮应为真实非连续 UE8M0 contiguous 建立 alias/layout/错误/graph 契约复现，再评估字节复制 patch，
并继续检查重载路径；不要将本轮前向成功扩大为完整 checkpoint 支持。

## 源码审计与成本

固定 HF v5.15.1/v5.16.1/v5.17.0 的 FP8Experts 与 Fp8Quantize AST 一致，均有 UE8M0 scale
分配与编码分支；FP8Linear 在 5.15→5.16 有既有变动，不扩大版本门控。当前 Torch 安装头文件
`c10/util/Float8_e8m0fnu-inl.h` 的 operator float 明确定义上述位模式，已保存其 SHA256。
跨版本源码核查不等于多版本设备验收。

设备端解码独立微基准：10 次预热、100 次循环、前后同步。4 元素约 107.27µs，额外峰值
3072 字节；4096 元素约 106.91µs，额外峰值 69632 字节。统计包含 Python 调用与 kernel launch，
并保留循环中上次结果的存储；不代表纯 kernel 延迟或整模型性能提升。

证据需相邻报告 checkout：`development/20261012-minimax-fp8/`。修复前 `probe.py/log`、`result.json`；
扩大保存验收的失败在 `after/`；最终计算/参考验证在 `compute/`；`contracts.log` 保留首次测试失败，
`ue8m0-final.log` 为设备回归通过；`source-audit.json`、`decode-bench.json` 保存审计与成本。
测试代码为 `tests/fp8_ue8m0_smoke.py`、`tests/test_fp8_block.py`，既有专家独立参考只增加 CPU scale
解码，不改变原 FP32 参考数值。
