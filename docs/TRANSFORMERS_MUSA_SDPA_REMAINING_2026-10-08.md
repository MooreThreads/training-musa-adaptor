# SDPA 与 SynthID 剩余失败项（2026-10-08）

## EOMT 后续进展

早期 EOMT small-head padding 与手写 additive-mask 公式实验未通过，已撤回；
这些失败实验不能作为否定正确 SDPA 适配方案的证据。
最新定位为半精度 Q/K/V 配 FP32 有限 mask 的 dtype 不匹配，局部提升 Q/K/V 后，
EOMT 全部 16 个历史 SDPA 失败通过，详见[源码审计与验证](TRANSFORMERS_MUSA_EOMT_MASK_2026-10-08.md)。

此前将 `_sdpa_kernels` 后缀认作强制 Flash 的推断有误：原测试始终启用 Math，
后缀只代表额外允许 Flash/Efficient。真正 Flash-only（Math 禁用）仍须保留原后端契约。
后续 BLIP-2/T5 家族定位到独立广播与 singleton stride 问题；[算子修复](TRANSFORMERS_MUSA_SDPA_BROADCAST_2026-10-08.md)后50个相关原失败47通过，3个缓存生成一致性断言随后由[采样RNG修复](TRANSFORMERS_MUSA_SAMPLING_RNG_2026-10-08.md)关闭，最终50节点全部通过。其他模型继续按实际调用归类。

## SynthID 尚未关闭

SynthID 的局部 `update_scores` CPU float64 实验可以绕过内部 SoftMax，
但返回 MUSA float64 后，外部 softmax/where/multinomial 链路仍存在厂商算子缺口。
相关候选已撤回，不能把局部不报错记为全流程可用，也不能返回 CPU 破坏设备/RNG 契约。

用户已授权小算子 patch，全局算子修复并非被禁止；下一步可评估严格 MUSA float64 范围的
算子替代，但必须验证精度、梯度、调用方设备、MUSA generator 与采样分布/RNG 行为。
既往局部 processor 实验不足以否定这一方向。本轮已补齐公共 multinomial 的FP64采样路径及MUSA generator状态保持，softmax/where仍待单独验证。

这些项目属于 eager vendor kernel 范围，compile/inductor 排除不适用。

## 2026-10-09 续轮

剩余115个MuDNN SDPA历史失败已完成[布局与奇数head修复](TRANSFORMERS_MUSA_SDPA_LAYOUT_2026-10-09.md)后的最终回归，115通过、0失败、0跳过。此结果不代表其他eager失败类型或全量报告已关闭。

## 2026-10-09 FP64续轮

SynthID 三个原始统计失败已由[softmax/where/mean FP64修复](TRANSFORMERS_MUSA_DOUBLE_OPS_2026-10-09.md)关闭，整份logits processor文件46项通过。上文保留早期诊断历史，不再代表这些节点仍开放。
