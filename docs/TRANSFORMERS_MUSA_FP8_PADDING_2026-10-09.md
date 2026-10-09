# FP8 padding 位复制修复与全量范围复核（2026-10-09）

## 修复的问题

原始 `DeepGemmForwardTest::test_fp8_experts_kernel_inputs_sm90` 在
`_pad_for_deepgemm` 的 `padded[sorted_to_padded] = x` 失败：
MUSA2.7.1 的 IndexPut 不支持 Float8_e4m3fn。这一步仅路由量化 payload，没有加法或量化计算。

新增 `transformers.deepgemm.fp8-padding-bytes`，目标为
`transformers.integrations.deepgemm:_pad_for_deepgemm`。
仅对 plain MUSA、requires_grad=False 的 e4m3fn/e5m2 输入，先取连续 uint8 视图，
调用原 padding helper，再把输出视图恢复原 FP8 dtype。没有经过 FP16/FP32 数值转换。
因此 NaN 编码、正负零和所有其余 payload 位模式均保留，indices 与总行数原样传入。
原 helper 未初始化的 padding 区域仍保持未定义，不擅自清零。

CPU、Parameter/tensor subclass、requires_grad=True、其他 dtype 走原路径。
原始量化布局辅助函数没有提供可用的 FP8 训练梯度，本补丁也不新增该能力。
不改能力探测、硬件架构、加载器、量化 scale 或 GEMM 实现；不宣称 CUDA DeepGEMM
kernel 能在 MUSA 执行。原始集成测试 mock 了架构相关 kernel，真实执行的是框架数据路由。

连续输入的 dtype view 不复制数据；非连续输入新增一次连续化。没有 CPU 搬运或数值扫描。
未测端到端吞吐，不宣称加速。

## 验证

环境：torch2.7.1 / torch_musa2.7.1、HF5.16.1
（93c8b7b485963a10800c91f55304db6be211c2bd）、MTT S5000。

- 原始 FP8 experts dispatch 节点修复后通过；最终冻结源码运行保存在 accepted/。
- 专用检查 10 passed，无 skip，包括九个应用/拒绝门控场景和设备 smoke。
- 设备 smoke 独立使用 CPU 字节 oracle，覆盖两种 FP8 的全部 256 种位模式、连续、
  非连续、空输入、非顺序索引、输入不变、输出不共享存储及六组布局检查。
- CPU/普通 dtype/FP8 grad leaf/Parameter 均验证原对象透传。
- DeepGemmForwardTest 扩大回归 7 passed / 5 failed；不能据单个 FP8 路由通过宣布整组支持。
  四项失败是 e8m0fnu dtype 缺口，另一项是未触发预期 FutureWarning；禁用本轮patch后五项
  失败节点及错误消息相同，见 failure-comparison.json。保留独立跟踪。
- 同模块、专用测试与台账回归 277 passed；格式检查、mypy 54个源码文件与diff检查通过。

在 adaptor 目录运行：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest tests/test_fp8_padding.py -q
bash scripts/ci/quick-check.sh
python -m mypy src
```

## 多版本源码

| HF tag | commit | 目标与调用方 |
| --- | --- | --- |
| v5.15.1 | 550d7b3834670483a4df436541272c055dc364bf | padding helper 相同；experts 读取权重时经过 to_local |
| v5.16.0 | 93d1bcfbd2af5798e2f66bf7955e31a537902b64 | padding helper 相同；调用方移除 to_local 权重访问 |
| v5.16.1 | 93c8b7b485963a10800c91f55304db6be211c2bd | 两目标与 5.16.0 相同；实际设备验收 |
| v5.17.0 | 856157a2f3e9594954310df18fdccc31ffddebe9 | 两目标与 5.16.0 相同；仅源码审计 |

运行门控 HF==5.16.1 / torch==2.7.1 / torch_musa==2.7.1，其他版本为保守未验收边界。
移除补丁须在原生 FP8 indexed assignment 下重验所有位模式、布局和原始 dispatch 节点。

## 全量范围复核与下一轮

本轮不再仅查看 156 节点子集。扫描近期 selected-v2 冻结运行的 manifest 与原始 JUnit，
按 manifest.created 为每个 09-29 baseline 节点记录最近一次观测；不使用旧 09-28 基线代替。
首次扫描 66 份 manifest：1022 个 baseline-active 节点中，470 passed、70 failed、
482 无该类冻结运行观测。无观测不等于失败，也不等于从未手动测试。
这些跨源码快照的观测不构成当前源码全量验收；没有覆盖的节点继续留在完整目标内。

随后补跑 33 个未观察的 vendor/确定性节点：IBERT18、OneFormer4、Zaya6 共28项通过，
FP8 IndexPut1项本轮修复，四个检测模型仍失败。
四个检测模型是 D-Fine、Deformable DETR、PP-DocLayoutV3、RT-DETR；普通启动与明确
单 rank ZeRO 环境分别保留证据，不能把运行模式混为一谈。
已定位 D-Fine 的 `replace_batch_norm` 把 ZeRO 分片后的空 BN weight/bias 复制到完整
FrozenBatchNorm buffer。这不在已有 `_initialize_weights` gather 边界中。
下一轮应审计四个转换函数，只 gather 被转换 BN 的参数，保留各 rank 协议与状态，
验证原 BN 数值复制、无 ZeRO 路径、嵌套 gather 所有权及两 rank 初始化后 forward。
不递归 gather 整个模型，不用空权重跳过复制来绕过错误。

补测后的 baseline-active 最近观测为 499 passed / 74 failed / 449 未观察。
这仍是跨轮次、跨源码快照的索引，不能当作当前版本全量通过率；case passed 也不覆盖
同文件其他节点或进程退出阶段。collection-error 等不能从 testcase 得到的结果仍需单独核查。

## 证据位置

相邻 checkout（长日志与模型不随源码提交）：

- transformers-musa-report/development/20261009-fp8-padding/：原节点、固定源码、
  source-audit.json、逐版本源码、unit.log、forward.xml、禁用补丁对照。
- transformers-musa-report/development/20261009-full-scope-audit/：audit.py、observations.jsonl、
  audit.log、vendor-current/、detector-zero/，全范围观测与四个 ZeRO 失败。

完整目标仍未完成。torch.compile/inductor 延期规则已保存在 AGENTS.md 第9节，保持不变。
