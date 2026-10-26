# ms-swift P01–P04 与 NeXTVideo 训练修复记录

本轮目标是完成 P01–P04，并验证 `examples/ms_swift` 的全部 12 个训练脚本。
这是本轮最终实施记录。当前 dense attention 路由为 D128 原生 SDK、D256 原生 MATE；
12 个默认训练脚本及最终组合回归均已完成。

## 环境与证据目录

- ms-swift 4.5.3 / `faed594ce`；adaptor HEAD `255f324`，保留已有暂存修改。
- torch / torch_musa 2.9.0.post1；torchada 0.1.97；Transformers 5.16.1；
  Megatron-Core 0.16.1；mcore-bridge 1.6.5。
- MT-TE `2.13.0+213a232e`，源码 `/home/TransformerEngine`，
  HEAD `213a232e768165fc65923f888f36ba53681361b4`。
- 8 × MTT S5000；运行开始时 8 卡空闲。所有任务的详细日志、初始 diff/hash、
  子进程结果均在 `/home/mount/sam.chen/runs/swift-nextvideo-fix-20261020/`。
- 不升级 vendor 依赖，不修改上游源码/测试，不降低训练精度、关闭梯度检查或过滤 NaN。

## 当前实现范围

后续诊断章节保留过渡方案及失败记录；下表列出当前代码实际采用的实现。

| 项目 | 实现位置 | 当前行为与边界 |
|---|---|---|
| P01 | [Trainer optimizer](../../src/training_musa_adaptor/patches/transformers/trainer_optimizer.py) | 复用已有 MUSA FusedAdamW 选择，保留 CPU/offload/自定义 optimizer |
| P02 | [Torch optimizer](../../src/training_musa_adaptor/patches/torch/optimizer.py) | 仅在加载合法 fused、非 capturable MUSA optimizer step 时恢复 CPU 存储 |
| P03 | [Megatron MoE](../../src/training_musa_adaptor/patches/megatron/moe.py) | 移除导入期 FP64 topk 设备探测，保留版本限定的 FP64 参考路径与梯度 |
| P04 | [Swift control collectives](../../src/training_musa_adaptor/patches/ms_swift/control_collectives.py) | 仅 Swift safe_ddp_context 的主机排序 barrier 使用 Gloo |
| RMSNorm 数值 | [TE normalization](../../src/training_musa_adaptor/patches/transformer_engine.py)（2026-10-21 起为 `transformer_engine.rmsnorm.zero-centered-gamma`） | 修复指定 MUSA TE build 遗漏的 zero-centered gamma 前反向 |
| FlashAttention 路由 | [FlashAttention](../../src/training_musa_adaptor/patches/flash_attn.py) | D256 dense GQA 使用 MATE，D128 保留原生 SDK；D256 packed full-causal window 等价规范化 |
| MATE 编译兼容 | `patches/mate_tilelang.py`（2026-10-26 已删除，见 [MATE 0.2.8 / FA post2 核查](MATE028_FA_POST2_RECHECK_2026-10-26.md)） | 指定版本缺失 tvm.tir 的两个真实构造器兼容；私有 barrier-copy 转 native tma_copy |
| Pipeline 控制 | [Pipeline control](../../src/training_musa_adaptor/patches/megatron/pipeline_control.py) | 仅同步、PP==WORLD 的 MCCL pipeline 通过 Gloo 传形状；原 tensor payload 保留 MCCL |

## 12 脚本验收矩阵

| 模型 | 视频 full SFT | 文本 CPT | 文本 DPO |
|---|---|---|---|
| Qwen3.5-9B | 4/4 步、checkpoint、退出 0；760 个 tensors 有限，早晚语言/视觉/merger 更新抽查通过 | 96 步/3 epochs、退出 0；760 个 checkpoint tensors 有限，语言更新/冻结视觉抽查通过 | r2 93 步/3 epochs、退出 0；760 个 tensors 有限，语言更新/冻结视觉抽查通过；r1 保存失败保留 |
| Qwen3.5-35B-A3B | final 4/4 步、checkpoint、退出 0；早/晚语言层、视觉/merger、expert 0/7/100 更新抽查通过；31,556 chunks 全部有限 | final 32 步、checkpoint-32、退出 0；语言/专家更新、冻结视觉抽查及 31,556 chunks 全部有限通过 | r3 原生 MATE 路径完成 31 步、checkpoint-31、退出 0；31,556 chunks 全部有限，语言/专家更新与冻结视觉抽查通过 |
| Qwen3-VL-32B | final 4/4 步、checkpoint、退出 0；语言/视觉/merger 更新抽查通过；930 chunks 全部有限 | r1 32 步、checkpoint、退出 0；930 chunks 全部有限，语言更新/视觉冻结抽查通过 | r3 31 步、checkpoint-31、退出 0；930 chunks 全部有限，语言更新/视觉冻结抽查通过；final 独立复跑同样完成 31 步并退出 0 |
| Qwen3.8-27B | final 4/4 步、checkpoint、退出 0；语言/视觉/merger 更新抽查通过；1,008 chunks 全部有限 | r1 32 步、checkpoint-32、退出 0；1,008 chunks 全部有限，语言更新/视觉冻结抽查通过 | r1 32 步、checkpoint-32、退出 0；1,008 chunks 全部有限，语言更新/视觉冻结抽查通过 |

每项均登记了实际脚本/参数、指标、退出码、checkpoint 全量有限值和参数更新；最终汇总见
`/home/mount/sam.chen/runs/swift-nextvideo-fix-20261020/FINAL_VALIDATION.json`。
2026-10-21 review 按该汇总纠正了前表的 run 名称和 SFT 视觉冻结误写：
视频 full SFT 的视觉/merger 抽样参数有更新，只有文本 CPT/DPO 配置冻结视觉。
下文按诊断先后保留历史方案；其中阶段性“待验收/复跑中”描述不替代本表的最终状态。

## P01：复用 Trainer FusedAdamW 选择

复用 `transformers.trainer.fused-adamw.musa`，未新增全局 AdamW 构造函数降级。
`p01-device-v2.log` 已验证 CPU 参考、两个参数组、AMSGrad/maximize、AMP 溢出跳步。
原始 `tests/train/test_cls.py::test_llm` 完成 248 步训练与推理，1 passed，545.88 秒，退出码 0。

## P02：加载 checkpoint 时恢复 CPU step

新增 `torch-musa.optim.fused-adamw.cpu-step-load`：目标为 vendor
`FusedAdamW._process_value_according_to_param_policy`。仅在已审计 fused、非 capturable
MUSA 参数组的合法单元素 FP32 MUSA step 结果上执行一次 CPU 拷贝。
原加载策略先运行，moments、参数匹配、hooks 与输入 state 不变；kernel 前的非法状态检查保留。

`p02-baseline.log` 记录 device map_location 后 step 留在 MUSA、更新前被原保护拒绝。
`p02-device-resume.log` 已通过新进程 `map_location=musa` 的参数、moments、step 与 scheduler
连续性比较，且输入 checkpoint 的 step 设备未被原地改动。
普通 SP=2 原始 resume 节点已通过：初始训练 10 步，从 checkpoint-5 恢复至 10 步，
两 rank 的原始 loss 比较均为 `diff: 0.0`，torchrun 退出码 0。日志中的未显式销毁 WORLD
警告是原测试清理行为，不影响本次退出结果；不能把这一结果扩大到全部恢复拓扑。

源码审计：`_process_value_according_to_param_policy`、`load_state_dict`、`step` 在
torch_musa v2.7.1 `5ee0a647`、v2.9.0 `0680da10`、v2.9.1 `a18d871c`、vendor `08d66e77`
各自 AST 一致。仅启用当前 2.9.0 系列；2.9.1 是未验证硬件边界。

## P03：导入期不执行 FP64 topk 探测

移除 `_fp64_topk_works_on_musa` 的设备分配、kernel 调用与宽泛异常捕获。
已有 `megatron.moe.topk.fp64-reference` 限定有历史证据的 MUSA 2.7.1；新增独立
`.torch29` 变体覆盖已复现拒绝 DOUBLE 的 2.9.0 系列。未知发行元数据主动拒绝。
应用时不初始化设备、不消耗 RNG；运行时保留 FP64 CPU indices + 原 tensor gather 的梯度契约。

核对 core_v0.12.0 到 core_v0.19.0 的 moe_utils：FP64 router_gating_linear 从 0.13 开始，
后续 topk 调用仍通过 module-local torch；不改普通 FP32 router、非 MUSA 或 `out=` 行为。
删除的 probe 单测已替换为无设备执行/RNG 不变与不重叠 vendor gate 检查。

## P04：主机 I/O 控制 barrier

新增 suite `ms_swift` 与两个独立 ID：

- `ms-swift.safe-ddp.host-barrier-proxy`：仅代理 `swift.utils.torch_utils:dist`。
- `ms-swift.safe-ddp.host-barrier-context`：在所有 rank 共同进入原上下文、尚未分支前，
  为 MCCL WORLD 创建/复用 Gloo group；只路由原 `safe_ddp_context` 的无参数 barrier。

训练 tensor collectives、其他调用者、显式 barrier、文件锁、禁用标志及生成器异常语义保持。
ContextVar 支持嵌套/异常恢复；缓存以 WORLD 身份区分。创建出的通信组由 distributed teardown
回收；卸载 Python patch 不会进行有死锁风险的跨 rank group 销毁。

`p04-baseline.log`：两 rank 正确绑定设备并通过前置 all-reduce 后，主 rank 等待 245 秒，
另一 rank 在 device barrier 触发 launch timeout。没有模型 kernel，确认慢主机操作足以触发。
`p04-fixed.log`：相同条件通过，等待结束后的 MCCL all-reduce 也通过，两 rank 正常退出。
原始 Megatron embedding 节点完成 109 步、评估和保存，1 passed，597.88 秒，torchrun 退出码 0。

Swift v4.4.0 `0bf4560c`、v4.5.0 `074cacc1`、v4.5.1 `7aebb021`、v4.5.2 `ff512877`、
v4.5.3 `faed594c` 的 safe_ddp_context/init_process_group/disable context AST 各自一致。
初始仅启用 4.5.0–4.5.3 与 Torch/MUSA 2.9.0 系列；未来版本未验证。

## NeXTVideo NaN：MT-TE zero-centered RMSNorm

设备独立诊断发现：TE 2.13 的普通 RMSNorm 正常，但 `zero_centered_gamma=True` 时
前向、输入梯度和权重梯度相对误差接近 1。Qwen3.5 Megatron 明确使用此配置。
`/home/TransformerEngine/transformer_engine/pytorch/csrc/extensions/normalization.cpp`
的 MUSA `FusedRMSNormForwardOut`/`FusedRMSNormBackward` 分支均未处理 gamma+1，
CUDA 分支正确转交了 zero-centered 标志。此处是 vendor 能力缺口，不能直接推广原 TE 2.0
norm fallback 的版本范围。

新增 `patches/te_normalization.py`，精确限定 vendor `2.13.0+213a232e` 与 Torch/MUSA 2.9.0：
以 FP32 实现 plain MUSA zero-centered RMSNorm 的前向及解析梯度，保留输出 dtype、out identity、
inverse-RMS、TE autograd/重算/参数布局；不修改权重或修剪 nonfinite。量化/其他布局/普通模式保留原调用。

四个 ID 分别覆盖 fused 模块和 standalone 模块的 forward/backward：

- `transformer_engine.rmsnorm.zero-centered-forward.musa`
- `transformer_engine.rmsnorm.zero-centered-backward.musa`
- `transformer_engine.rmsnorm.zero-centered-forward.musa.standalone`
- `transformer_engine.rmsnorm.zero-centered-backward.musa.standalone`

重要导入边界：TE 通过 `spec.loader.exec_module` 直接加载 binary，绕过 finder。
对 `transformer_engine_torch` 注册 AttrPatch 的首轮实验保持 pending；正式实现改为
两个真实 Python 消费者 `transformer_engine.pytorch.cpp_extensions` 与
`transformer_engine.pytorch.ops.basic.rmsnorm`，不修改引擎或 binary 模块。

> 2026-10-21 更正：LayerNormLinear / LayerNormMLP 的反向直接调用 `transformer_engine_torch.rmsnorm_bwd`，
> 不经过上述两个消费者，RC5 实测输入梯度相对 fp32 参考误差 0.88 / 0.89。四个 ID 已移除，由
> `transformer_engine.rmsnorm.zero-centered-gamma` 取代（[逐 ID 台账](../PATCH_LEDGER.md)）。

`te-norm-fixed-v2.log` 已通过 FP32/FP16/BF16 × 128/2048/5120 × 普通/zero-centered
的独立 CPU FP64 值/梯度对比，零 gamma 与预分配 out 检查，fused LayerNormLinear 前反向。
只修此项的 `35b-sft-r1` 仍在首步反向出现 NaN，说明存在独立的 attention backward 缺陷。
不能将独立 norm 数值检查扩大为训练已经修复。

## NeXTVideo NaN：dense FlashAttention GQA backward

`35b-trace-r2` 在层边界定位到最早的非有限梯度来自第 8 层 full attention 的 K 分支。
`35b-attn-r3` 进一步保存真实 Q/K/V 和上游 dO：dO 与 Q 梯度有限，K/V 梯度先出现 NaN。
激活形状为 S=1114、Q heads=16、KV heads=2、head dim=256，BF16。前向是有限的。

`flash-buffer-probe.log` 证明仅清零 backward 目标缓冲不能建立正确性；部分运行虽然梯度有限，
数值仍随分配内容改变。`flash-gqa-repeat-probe.log` 对照 CPU FP64 oracle：原 dense GQA 的
dQ 相对误差约 1，dK/dV 有 NaN 或极大误差；显式重复 K/V head 后仍调用同一 native flash
kernel，三次运行稳定，四类输出相对误差约 0.2%–0.4%。

新增 `flash-attn.dense-gqa.explicit-heads.musa`，仅启用 MUSA fork `flash-attn==2.8.3.post1`
与 Torch/MUSA 2.9.0，并检查 MUSA dispatcher 源码指纹。适用于 plain BF16 dense、等序列长度、
head dim 128/256、整数 GQA 比例、无 dropout/softcap/alibi/aux 输出；保留 causal、scale、
deterministic 和标准 causal window 参数。K/V 只展开激活，不改变参数或模型 head 配置；
autograd 将梯度加回原 K/V。不试跑失败后重试，也不将 NaN 置零。

代价是 GQA 比例倍数的 K/V 激活存储；保持 flash 内核，没有换成二次方 attention 矩阵实现。
不因 checkpoint 初次 forward 处于 no_grad 而选择另一实现。

源码对照 `flash-source-audit.json` 保存上游 [v2.7.4.post1](https://github.com/Dao-AILab/flash-attention/blob/v2.7.4.post1/flash_attn/flash_attn_interface.py)、
[v2.8.2](https://github.com/Dao-AILab/flash-attention/blob/v2.8.2/flash_attn/flash_attn_interface.py)、
[v2.8.3](https://github.com/Dao-AILab/flash-attention/blob/v2.8.3/flash_attn/flash_attn_interface.py)
文件 SHA256 与一致的公共参数声明；厂商实现另核对 `backends/musa.py` 与 dense C++ 边界。
公共签名一致不表示其他 vendor 版本 kernel 适用，所以不扩大生产 gate。

数值验收保留两轮证据：`flash-gqa-fixed.log` 的随机输入通过，但固定 `atol=.002/rtol=.03`
在真实大幅度/相消 BF16 激活上失败（前向最大绝对差约 0.0243）。这是新测试的固定容差假设，
并非被修改的上游断言。正式比较使用上游 FlashAttention 测试的独立 low-precision PyTorch
ordering 作为量化误差基线：forward 最大误差 ≤ 2×基线，grad 最大误差 ≤ 3×基线，另保留
2% relative-L2 上限；不根据本 patch 的输出反推参考容差。记录在
`flash-gqa-fixed-reference.log`：随机 causal/noncausal、batch/tail/head-group 案例及真实
layer8 QKV/dO 均连续三次通过，真实数据的最大 relative-L2 为约 0.58%。

`flash-vendor-without-adaptor.log` 在关闭 adaptor、显式导入 torch_musa 的新进程中再次复现
dense backward 对缓冲内容敏感、NaN 与错误有限梯度，最终确认 `ADAPTOR LOADED False`。
这项缺陷可独立于已有 Python adaptor patches 复现，不将其归因于某次未审计的 patch commit。

## Padding-free CPT 的 MATE/TileLang 接口边界

默认 micro-batch=1 的部分 Megatron CPT 脚本使用 padding-free。单独检查发现 128-wide
varlen 路径可正常反向，而 256-wide 路由 MATE 0.2.4 后，在 backward 导入
`mate.flash_attention.tilelang._flash_attention_bwd_common` 时因缺 `tvm.tir` 失败。
`flash-varlen-preflight.log` 保留该错误。

早期实验曾将单序列 THD 等价表达为 dense flash，相关数值检查记录保留在
`flash-varlen-fixed.log`。在定位原生编译器接口后，该临时单序列绕行的生产 ID、实现和
专属测试已移除；最终采用下述原生 MATE 修复，保留真正的 varlen 路径及多序列边界，
不引入读取 offsets 的主机同步。

## MATE 0.2.4 的临时编译器接口补丁

用户与 MATE 团队确认当前先通过 patch 解决，保持已安装依赖不变。直接补上旧 TIR
导入的实验在真实 backward JIT 中继续报 `copy() got an unexpected keyword argument
'barrier'`（`mate-tir-probe.log`），因此不能只把导入成功作为验收。

`patches/mate_tilelang.py` 提供两个层次的修复，限定 MATE 0.2.4、
TileLang MUSA `0.1.12+musa.2`、Torch/MUSA 2.9.0 系列，并要求元数据与源码指纹已知：

- `mate.tilelang.backward-tir-import` 在 common backward 模块执行前建立缺失的
  `tvm.tir` 属性，仅暴露真正的 `tirx.Cast` / `tirx.call_extern`。不替换已有 TIR，
  不将整个 tirx 模块冒充旧 TIR，不创建假的 IR 类型。MATE 只用两个位置参数的 Cast，
  不依赖旧版第三个 span 参数的位置契约。此 Hook 为一次性导入兼容，已经导入的引用与
  编译缓存会保留，关闭后须新进程验证；不宣称运行中卸载能撤销编译器初始化。
- `mate.tilelang.backward-copy-barrier.{split,split_dq,split_dkdv,unsplit,unsplit_dq,unsplit_dkdv}`
  为六个实际 kernel 模块各自的 `T` 建立独立 AttrPatch。带 barrier 的旧 `copy`
  转发到原生 `tma_copy`，普通 copy 与其他属性照常委派；保留同一个 barrier、选项和错误。
  不覆盖全局 `tilelang.language.copy`，也不省略 producer/consumer 同步。
  common 模块及其他 DSL 用户保持原绑定，每个 kernel 模块的绑定可由引擎独立恢复。

源码比较保存在证据目录 `source-audit-tir/`：
[MATE v0.2.4](https://github.com/MooreThreads/mate/blob/v0.2.4/mate/flash_attention/tilelang/_flash_attention_bwd_split.py)
的 10 处带 barrier copy，在
[v0.2.6](https://github.com/MooreThreads/mate/blob/v0.2.6/mate/flash_attention/tilelang/_flash_attention_bwd_split.py)
改为 10 处 tma_copy；后者也移除 common 中旧 tir 导入。TVM v0.18.0/v0.20.0 的
call_extern、v0.20.0 Cast、旧 TileLang v0.1.7 copy 与本机真实构建对照，不能据此扩大
到其他发行版。manifest 记录 URL/SHA256，installed.json 记录本机源码 SHA256。

`mate-tir-copy-probe.log` 中直接实验已通过 256-wide 多序列 GQA、单序列 GQA、
noncausal MHA 的前反向独立 FP64 比较，每例三次。正式注册版本的
`mate-tir-device.log` / `.status.json` 已通过独立新缓存 JIT：256-wide 多序列 GQA、
Qwen27B 的 Q24/KV4、noncausal MHA、deterministic split separate，128-wide GQA
unsplit separate、FP16 MHA unsplit，以及不等长 `[0,65,192]` packed 边界，退出 0。
全局 TileLang copy 签名保持不变；`mate-tir-disabled.log` 的新进程在禁用 Hook 后仍报
原始 ImportError。编译器的 data-race 分析警告原样保留，不关闭该检查；有限组数值
验证不构成任意 shape 的普遍正确性证明。

`mate-tir-contracts-v2.xml` 153 passed（包含本轮相关签名与 P04），新增 source mypy 通过。
首轮单元发现引擎只重绑函数/类的别名，不重绑 module-valued `T`，因此改为六个显式
模块目标，没有扩展通用引擎。原生路径完成上述验收后，已移除早期单序列绕行。

P04 补充验证：Torch 2.9 的通用 WORLD 没有 `.options`，实现已改从实际 MCCL backend
读取已配置超时。`p04-lifecycle-idle.log` 通过两个完整 WORLD 创建/销毁周期、每周期的
控制 barrier 与 tensor all-reduce，以及主 rank 异常导致对端有界退出。早期两次 lifecycle
探针与 9B DPO 共用设备，失败日志保留；不得把这两次环境干扰下的结果当作回归结论。
之后通信探针与完整训练串行执行。

## TE 的完整因果 window 与 MATE 分支选择

`35b-cpt-r1.console.log` 在首个 forward 报 muDNN 不支持 head dim 256，尚未进入 backward。
TE `check_set_window_size` 将 padding_causal 规范为 `(-1,0)`，而厂商 FA2 的
`should_use_mate_varlen` 仅接受 `(-1,-1)`。这与前面的 TIR 问题独立。

新增 `flash-attn.varlen-causal-window.musa`：只在 plain MUSA 半精度、256-wide THD、
`causal=True`、无 dropout/softcap/alibi/aux/block-table 时，把 `(-1,0)` 规范为
等价的 `(-1,-1)` 后调用原 public varlen。因 causal 已屏蔽未来 token，二者 mask 相同；
真实滑窗、非因果、其他设备/精度或附加功能不变。保留 cu_seqlens 和原生 MATE 路径，
不读 offsets、不将 varlen 转成 dense，也不更改重新计算配置。

`flash-varlen-window.log` 通过两个序列的独立 CPU FP64 前向/梯度比较，显式 no_grad
forward 与 reentrant checkpoint forward 一致，backward 也通过，连续三次。
`flash-window-contracts.xml` 150 passed；新增 source mypy 通过。35B CPT 的 r2 已完整通过 32 步并保存，退出 0。

## 当前验证结果

| 证据 | 当前结果 |
|---|---|
| `p01-p03-unit.xml` | 124 passed |
| `p04-unit-v2.log` | 16 passed，包含实际 backend timeout 读取 |
| `norm-p02-p04-signatures-v2.xml` | 201 passed；首轮发现新 proxy variadic 未登记，已补明调用契约与理由 |
| `gdn-baseline.log` | GDN core 前反向/参考/switch-off smoke 通过；该脚本 bridge-binding 为 pending/skip，不能据此宣称 bridge 覆盖 |
| `p01-device-v2.log` / `p02-device-resume.log` | 优化器更新、AMP 跳步、新进程恢复通过 |
| `p04-baseline.log` / `p04-fixed.log` | 慢 I/O watchdog 复现，host 控制同步修复验证通过 |
| `te-norm-probe.log` / `te-norm-fixed-v2.log` | zero-centered 数值缺陷复现；窄修复的独立数值验收通过 |
| `flash-gqa-contracts.xml` | 137 passed，含新包装调用契约、版本边界和其他补丁签名 |
| `final-contracts.xml` | 移除临时 varlen 绕行后，P02/P03/P04、norm、flash、MATE 与签名共 276 passed |
| `registry-final.log` | 注册/suite/activation 573 passed（移除临时 ID 前）；最后注册/suite 566 passed (`registry-window-final.log`) |
| `registry.xml` / `ledger-v2.log` | 首轮文档有一个重复 ID；删除重复行后 534 个台账检查通过；suite/CLI 其余检查首轮通过 |
| `mypy-targeted.log` | 本轮 P02/P03/P04/norm 四个 source 文件通过；全量 mypy 的其他已有文件错误单独保留 |
| `9b-sft-r1/` | 原视频 full SFT 默认配置 4/4 步、checkpoint、退出码 0；四步 loss/grad_norm 有限 |
| `9b-sft-weight-check.json` | 语言 in_proj_qkv、视觉 patch embedding、merger 抽样权重均有限且有变化 |

## 本轮质量检查边界

- `quality-final-ruff.log` 与文档检查通过；本轮修改的 8 个 source 文件通过 mypy
  (`mypy-task-final.log`)，修改文件的 Black 检查通过 (`black-task.log`)。
- 全库 mypy 仍有 55 个错误、涉及 10 个文件；全库 Black 有 12 个文件需格式化。
  `mypy-baseline-comparison.json` / `black-baseline-comparison.json` 逐文件 SHA256 确认
  这些文件与本轮开始时内容相同。没有将它们归为本轮修复通过，也未格式化无关修改。
- 初始全库 isort 同样有既有文件差异；本轮涉及文件的差异已局部修正。
- 原始 ms-swift 全套测试没有重跑；按授权检查 P01–P04 的代表性原失败节点，以及全部
  12 个实际训练入口。更大数据量、长时收敛、其他并行拓扑与完整训练状态恢复不在
  12 个默认示例的覆盖范围内；P02 的原始 SP=2 恢复检查单独记录。

运行参数补充：12 个 shell 脚本与初始快照逐文件 SHA256 相同。本轮读取源码确认
35B DPO 的 `TORCHDYNAMO_DISABLE=1` 已是注释，保持该状态；27B 三脚本的 eager export
则仍生效。示例 README 的旧说明已按实际源码校正，未通过修改这些开关取得通过结果。
35B CPT 的 r2 冷启动在各 pipeline stage 逐一调优卷积，首个 backward 约在开始训练
11 分钟后进入；连续栈快照显示 rank 逐步推进，不把一次 synchronize 快照判为死锁。

35B CPT r2 最终完成 32/32 步，记录的 loss/grad_norm 全部有限，峰值 57.49 GiB，
训练加保存约 45 分钟（首步冷启动约 32 分钟，后续稳定区间约 17–20 秒/步；这些是
本轮观测值，不是独立性能基准）。原脚本采用默认版本子目录，checkpoint 位于
`checkpoints/v0-20261020-202247/checkpoint-32/`。外部统计 helper 最初只查直接子目录，
在训练退出 0 后报“no model checkpoint”；已将 helper 改为递归查找并重新验证实际保存文件，
未修改训练输出或脚本。此 helper 错误不计作模型训练失败。

`p03-device-gradient.log` 在空闲设备上通过 FP64 MUSA topk 前向及带低于 FP32 精度增量
的显式梯度与独立 CPU 参考比较，1 passed，8.16 秒；补在既有 MUSA 正例内，没有新增
重复的镜像测试。

## Pipeline 形状控制消息（DPO 超时修复）

35B DPO r1 完成 policy/reference 加载，但首步在 pipeline 通信同步报 MUSA launch timeout，
尚无完整 optimizer step 指标。原栈明确经过 `P2PCommunicator._communicate_shapes`；
`padding_free=false` 并不意味着框架不交换动态形状，不能根据该参数推断未走此路径。

`pipeline-shapes-baseline.log` 已独立复现：两 rank 正确绑定设备，先通过 MCCL all-reduce，
没有模型 kernel，仅令发送端主机等待 245 秒。接收端原 `_communicate_shapes` 的设备同步
报错，随后本次失败进程由外部 360 秒超时清理（退出 124）；不能计为正常退出。

候选 `patches/megatron/pipeline_control.py` 包含：

- `megatron.pipeline.host-shape-init`：在所有 rank 构造 communicator 时为 PP==WORLD、
  非交错、同步 batched MCCL pipeline 创建/复用 Gloo group，继承实际 PP backend 的超时；
  WORLD 重建清理缓存，group 由 distributed teardown 管理。先完成主机 barrier，再由
  全 rank 初始化 MCCL 数据组，之后才允许 pipeline 子集开始 P2P。
- `megatron.pipeline.host-shape-exchange`：仅把三个 int64 形状字段放在 CPU 上，保持
  send-prev、recv-prev、send-next、recv-next 的协议、global peer rank 及返回 list。
  激活和梯度仍由原 `_communicate` 的 MCCL 分支传输；不关闭编译、重算或改变并行计划。
  其他拓扑、ring、overlap、virtual pipeline、MTP、CUDA graph 模式保留原路径；运行时
  配置转到未覆盖模式也恢复原 shape 方法。

审计 core_v0.15.0 / 0.16.0 / 0.16.1 / 0.17.0：构造函数一致；形状及数据通信方法在
0.16.0、0.16.1、0.17.0 的 AST 一致。生产 gate 限定 0.16 系列与 Torch/MUSA 2.9.0，
源码 URL/SHA256/AST 摘要保存在 `source-audit-pipeline/manifest.json`。
`pipeline-control-unit-v2.xml` 138 passed，涵盖 topology/timeout/cache、四向消息顺序、
CPU tensor 与 Gloo group identity、异常传播和签名；source mypy 通过。
`pipeline-shapes-fixed.log` 的相同 245 秒等待已通过：两 rank 的前向/反向及不同 shape 的
双向交换值正确，原 MCCL payload 仍在设备上，退出 0。

8-rank 回归保留了两个前置失败：初版 TransformerConfig 需显式设置 alltoall dispatcher
才能接受 variable_seq_lengths；修正 fixture 后，v2 暴露了候选实现缺少 MCCL 初次全组
初始化的问题。PyTorch `batch_isend_irecv` 的契约要求 group 的首次 collective 必须由
所有成员参与。原 GPU shape 通信承担了这个初始化作用；形状改用 Gloo 后不能直接跳到
部分 rank 的 MCCL payload。已在 communicator 构造边界补齐“Gloo 主机就绪 barrier →
全 rank MCCL barrier”的一次性初始化，不是试跑 kernel 选择后端，也不在失败后重试。

`pipeline-schedule-eight-v3.log`：原生 8-rank 1F1B、12 个变长 microbatch 的 warmup/
steady/drain 全部通过，每个 stage 的梯度均符合解析值 1024，SGD 更新正确，退出 0。
`pipeline-final-contracts.log` 709 passed，附加运行时 scope 变化检查 14 passed。
完整 35B DPO r2 越过首步超时点，首步 loss 0.740419、grad_norm 170.895798；
完成 5 步后在下一步出现 grad norm NaN，退出 1，没有计为通过。受通信改动影响的三个视频 SFT 和 35B CPT 已安排使用最终组合补跑。

## DPO 后续数值诊断（历史记录）

35B DPO r2 的首步及第 5 步指标有限，第 6 步各 rank 的原始梯度检查拒绝 NaN。
仅从第 6 步启动数值观察的 `35b-dpo-trace` 又在第 2 步失败，未取得根因捕获；步数变化
保留为数值/内存行为线索，不能据此归因于某个尚未验证的算子。

`dense-batch2-probe.log` 用独立 CPU FP64 参考复查 B=2、Q16/KV2、D256、长度
127/129/1024：现有 muDNN MHA 等价路径和 MATE dense 路径均连续三次通过。
该次检查时尚未切换生产 dense 路径；该结果只覆盖当次测试输入。
`35b-dpo-trace2` 的观察插件从第 1 步记录 GDN、conv、L2 norm、gated norm、full attention、
最终交叉熵和 DPO loss 边界。它不修改算子输出或梯度，保存有限上游梯度进入算子后
产生非有限输入梯度的案例，以及标签有效 token 计数；诊断任务不计作默认脚本验收。

PP 控制组超时读取已限定为实际 PP backend（可以与 WORLD 配置不同）；相应独立
边界用例纳入原测试文件，`pipeline-pp-timeout-unit.log` 15 passed。

`35b-dpo-trace2` 捕获 rank 0 / layer 4 的真实 full-attention backward：
Q `(997,2,16,256)`，K/V `(997,2,2,256)`，BF16；Q/K/V、output、dO 有限，
返回 dK/dV 非有限。下游 GDN/conv/norm 的观察点收到的 dO 已非有限，因此尚无证据
将此轮首次异常归因于这些算子或开源 DPO loss；当步各 microbatch 的有效标签计数均为正。

`replay-dpo-attention.log` 用该捕获独立回放当前 MHA 等价路径与 MATE dense，各三次
对照 CPU FP64 通过；MHA 原始梯度及 repeat 的 head 归并在回放中也有限。
这不等于真实训练问题已经修复：训练调用条件、布局、缓存与分配历史仍须进一步定位。
捕获的 attention mask 包含 padding，与纯 causal 矩阵不同；该回放只验证 causal 内核，
没有证明整个框架 mask 处理。未修改模型或 loss 来消除失败。

`probe-dense-buffers.log` 进一步采用 TE 的连续 BSHD 输入，并分别预填 backward 输出
缓冲为 0、1、NaN：原生 GQA 再次出现异常，当前等 head MHA 在这些检查中均有限。
预填输出不能充分解释原生 GQA 的问题，也尚不能解释完整 DPO 中的失败。
`35b-dpo-dense-trace` 在实际 vendor `dense_bwd` 边界记录 head 数与参数，并在第一次
非有限输出时保存输入/输出/LSE/梯度后主动终止；这是诊断运行，不计入默认脚本验收。

## Dense GQA 最终候选：原生 MATE（历史诊断，最终结果见文末）

`35b-dpo-dense-trace` 在第 2 步 rank 7 / native backward 第 21 次调用捕获失败：
`dense-boundary-captures/r7-c21.pt`，B=2、S=865、Q/K/V 均为 16 heads、D=256，
Q/K/V/dO/out/LSE 有限，native 返回 dK/dV 非有限。异常已经出现在 head 归并之前，
证明早期 explicit-heads 原型不足以修复真实训练。`replay-dense-boundary-v2.log` 在新
进程复用捕获的 LSE/out，以及重新计算 LSE/out，均三次得到有限梯度；因此分配/执行
历史仍是厂商内核定位线索，不将新进程偶然通过解释为原失败消失。

`probe-mate-dpo-root.log` 从捕获展开 tensor 无损取回原始两组 K/V（逐元素验证重复
关系），对 MATE dense GQA 前向和所有梯度独立 CPU FP64 参考比较，三次通过；此前
layer 4 / S=997 捕获也三次通过。源码限定当前 MATE 0.2.4 的原生 TileLang backward。

本轮未发布原型 `flash-attn.dense-gqa.explicit-heads.musa` 已移除，替换为独立语义的
`flash-attn.dense-gqa.native-mate.musa`；不复用旧 ID，也不保留两条活跃 workaround。
公共 FlashAttention 参数声明不变，仅 plain BF16 MUSA、等长 dense、D128/256、整数
GQA、无 dropout/真实 sliding-window/softcap/alibi/aux 输出时执行原生 MATE。
`causal=True, window=(-1,0)` 规范化为等价 `(-1,-1)`；保留 scale、deterministic、
no_grad/recompute、原生梯度。其它调用委托捕获的原函数；MATE 初始化/JIT/执行错误
直接传播，不根据运行结果更换后端。没有修改模型/loss、过滤 NaN 或扩大容差。

源码审计存于 `source-audit-dense-mate/manifest.json`，含 tag、commit、URL、SHA256、
公共函数签名；安装副本另有 `installed.json`：

| MATE | 源码变化 | 门控决策 |
|---|---|---|
| v0.2.3 / `df7e50c1f6499100f5868adc50c535cfc5b9581f` | 公共入口一致；TileLang backward 仅 D256，未透传 deterministic | 不覆盖本补丁 D128/256 + deterministic 契约，排除 |
| v0.2.4 / `fa657bada34d8ee22234d758d8f3359f4a2a9d96` | 增加 D128，要求 Q/V 等宽，透传 deterministic；dense BSHD 不必构造 packed offsets | 当前安装/设备验证版本，精确纳入 |
| v0.2.5–v0.2.6 | 公共参数一致，但 backward 与加载实现有变化 | 本轮未在这些 build 上做设备验收，保守排除；不宣称已证实不兼容 |

当前镜像的 MATE 仍依赖本记录前述 tvm.tir 和 copy/barrier 编译兼容补丁；这些补丁可
独立选择，未隐藏导入失败或修改安装包。先前七个默认脚本成功记录保留为当时版本证据，
受新 dense 选择影响的最终组合需重新验收，不能直接继承其通过结论。

候选实现的 `dense-mate-device.log` 已通过六组随机典型形状及原始 SFT layer 8 捕获，
每组分别三次 CPU 高精度前向/全梯度对照；`dense-mate-recompute.log` 追加 D128/D256、
B=2、S=129、非默认 scale、deterministic=True、reentrant checkpoint 初始 no_grad
前向与重算 backward，均三次通过。TileLang 的原始编译警告保留，未禁用检查。
`dense-mate-final-contracts-v2.xml` 726 passed，包含调用契约、门控拒绝、未支持路径、
错误不重试、注册台账与 CLI；源码 mypy、Ruff、文档链接检查通过。
原始 `35b-dpo-r3` 已启动，未使用观察插件、未改 shell/参数，等待完整结果后才计验收。

最终静态复查：`mypy-task-final-v2.log` 的 9 个本轮 source 文件通过；全库 Ruff 发现
pipeline 控制补丁为兼容 Torch stubs 使用的二参数 getattr 触发 B009，随后改用局部
`Any` 类型别名进行等价属性访问。`quality-final-v3-ruff.log` 全库通过，修改后的单文件
mypy 和局部 Black 亦通过；不改变通信协议或运行参数。r3 启动时使用前一等价写法，
后续任务使用该仅类型表达变更。12 个 shell 的 SHA256 仍与任务开始快照完全一致，
证据为 `example-script-hashes-final.json`。

35B DPO r3 已完成 31/31 optimizer steps；第 1/5/10/15/20/25/30 步的记录均有限，
第 30 步 loss 0.80127585、grad_norm 260.93466187，峰值 73.84 GiB。保存和 checkpoint
当时检查尚未完成；随后已完成最终检查。首步约 9 分钟，栈证明 GDN TileLang backward 编译；
第 27 步约 5 分钟，采样时部分 rank 在 host shape wait、末端 rank 在 norm 归约，随后
自动恢复并完成后续步骤。原因尚未独立复现，保留 `dpo-r3-step27-*.txt` 与 native 栈；
未按一次等待快照判断死锁或追加未经证明的通信改动。
原脚本保留 Dynamo，日志出现其自身 recompile_limit 回退提示；本包未增加关闭编译开关，
因此这里验证的是原脚本实际行为，不宣称整个训练图保持编译或 fullgraph 支持。

35B DPO r3 最终退出码 0，checkpoint-31 保存完成；`.updates.json` 验证早/晚语言层与
expert 0/7/100 有实际更新，冻结视觉/merger 不变；`.finite.json` 扫描 31,556 个 chunks、
35,107,181,936 个元素全部有限，完整验收通过。任务跨日至 2026-10-21，后续完成时间
按实际记录，不将跨日任务误写为 10 月 20 日完成。

## 32B CPT 通过及 DPO 异步错误诊断

32B CPT r1 完成默认 32 步并保存 checkpoint-32，退出码 0；最后记录 loss 2.14018798、
grad_norm 6.95832729，峰值 56.39 GiB。`.updates.json` 确认早/晚语言层实际更新、
视觉/merger 保持冻结；`.finite.json` 验证 930 chunks、33,357,390,064 个元素全部有限。

32B DPO r1 在首步 rank 0 的 pipeline payload 同步处报告 `MUSA error: unknown error`。
驱动日志 `32b-dpo-driver-window.log` 对应 PID 1723652 / device 0 的 MP_EXCEPTION，
不能据异步同步点直接归因于通信或某个 attention kernel；其它 rank 的 Gloo 断连是退出后的结果。
未出现明确 NaN 或显存不足错误。原始失败日志和退出码 1 保留。

`32b-dpo-blocking` 仅用 `MUSA_LAUNCH_BLOCKING=1` 作诊断，仍运行原脚本/参数；它已经
越过原失败点，不能替代默认异步模式验收，也没有将该开关加入生产 patch 或脚本。
正在核对 MATE/TileLang 的 stream 与生命周期，并准备连续异步调用、非默认 stream
及显存压力的最小回放；当时尚未证实具体根因，因此没有凭单次同步运行通过增加全局同步修复。最终采用 D128 原生 SDK 后默认训练通过。

32B 同步诊断最终完成 31 步、保存并退出 0；该结果仍不计为默认异步验收。
`mate-async-{default,stream,pressure,strided}.log` 四组独立新进程每组连续 48 次调用：
B=2、Q64/KV8、D128、S=129/423/997/2017，无逐次主机同步；覆盖默认 stream、
非默认 stream、双 stream + 60 GiB 预占显存，以及训练式非连续 dO。192 次前反向
均完成，末尾检查输出/梯度有限；这是异步执行压力检查，不代替前述独立 CPU 数值参考。
当前安装 FFI 确实加载 `libtorch_c_dlpack_addon_torch29-musa.so`，源码有 MUSA current
stream 对接，但这也不能证明所有训练交互无缺陷。

未复现时不增加推测性的同步补丁：实现保持不变，默认异步 `32b-dpo-r2` 正在重跑，
最终队列追加一次独立 `32b-dpo-final` 检查重复性。首次 MP_EXCEPTION 的根因仍未定位，
须作为未关闭的运行风险保留；不能用同步运行或单算子回放将其改记为“已修复”。

## 按 head dimension 收窄 dense 路由（2026-10-21）

默认异步 32B DPO r2 再次在首步出现 MP_EXCEPTION / MUSA unknown error（本次 rank 4），
故不能将 r1 归为偶发事件。同步诊断和四组异步单算子回放均不能覆盖完整训练交互。
没有设置生产同步开关，也不根据运行错误重试或切换后端。

曾尝试恢复 D128 的等 head 原型（166 项契约检查通过），随后补充原生 SDK 基线发现
D128 无须该补丁：`dense128-native-baseline.log` 与 `dense128-native-baseline-extended.log`
直接 unwrap 原始 FA 函数，B=2、Q64/KV8、D128、S=127/997/129，大幅值 Q/K、deterministic
与 reentrant checkpoint 条件各三次通过独立 CPU FP64 前向/全梯度对照。
`dense-dim-split-device.log` 的等 head 路径也通过，但不能因此保留不必要的展开。

最终候选只保留 `flash-attn.dense-gqa.native-mate.musa` 的 **D256** 范围；D128 直接
委托捕获的原始 SDK 函数，保持 tensor identity/参数，不新增 128-wide patch，不展开 K/V。
本轮未发布的 `flash-attn.dense-gqa.explicit-heads.musa` 不再注册。D256 已证明原生 GQA
及其等 head MHA 均会在真实训练产生 NaN，因此继续保持已通过 35B DPO 的 MATE 路径。

这一收窄避免把 D256 的故障证据扩展到 D128。MATE 128-wide 与完整异步训练的交互根因
仍未定位；当前通过不选择该新路线规避，实际默认 32B DPO 仍须重新验收。

收窄后的 `dense256-final-contracts.xml` 为 727 passed，`dense256-final-device.log` 包含
典型形状、原始 SFT 捕获和 deterministic/reentrant checkpoint 数值检查，全部通过；
`dense256-final-mypy.log` 通过。32B DPO r3 使用默认异步、原生 D128 SDK 完成31步，
退出码0并保存checkpoint-31；记录的loss/grad_norm均有限，最后记录1.01382518 / 127.64134216。
`.updates.json`确认语言更新/冻结视觉，`.finite.json`确认930 chunks、33,357,390,064个
元素全部有限。最终另排一次默认独立复跑；早期MATE128失败及其诊断证据继续保留。

27B CPT r1 完成默认32步、保存checkpoint-32、退出码0；32条逐步loss/grad_norm记录均有限，
最后一步1.90752721 / 8.41457367，峰值53.04GiB。冷启动主要为GDN h48/hg48的prefill/
backward布局推导，编译完成后步时约8–9秒；这些是本轮运行观测，不是性能对照基准。
完整checkpoint有限值及参数更新检查仍在CPU上进行，27B DPO已开始。

27B CPT 后续完整检查通过：1,008 chunks、27,356,728,560 个参数元素全部有限；早/晚语言
层有实际更新，视觉/merger 无变化（原文本脚本冻结）。证据为 `27b-cpt-r1.finite.json`
及 `.updates.json`。

27B DPO r1 完成默认32步、checkpoint-32、退出码0；最后一步loss3.96356606、grad_norm
69.99847412，峰值69.83GiB。`.updates.json`确认语言层更新、视觉/merger冻结，`.finite.json`
确认1,008 chunks、27,356,728,560个元素全部有限。三个大模型文本CPT/DPO当前均已
取得默认脚本训练、保存、参数更新和全量有限值证据。

## 最终交付结论（2026-10-21）

P01–P04、TE RMSNorm、FlashAttention D256 路由、MATE `tvm.tir`/barrier-copy 兼容和
pipeline host-shape 控制均已实现并登记；12 个默认脚本均完成原始训练入口、有效 optimizer
steps、保存、checkpoint 全量有限值和参数更新检查。最终汇总文件为
`/home/mount/sam.chen/runs/swift-nextvideo-fix-20261020/FINAL_VALIDATION.json`，其断言
包括 12/12、12 个 shell 与初始快照字节一致、预先存在的 staged diff 未改变。

最终脚本覆盖：9B SFT/CPT/DPO；35B SFT/CPT/DPO；32B SFT/CPT/DPO；27B SFT/CPT/DPO。
35B/32B/27B 的文本任务均使用默认 TP=1、PP=8 配置；32B DPO 在早期 MATE D128 路由
下两次发生 MP_EXCEPTION/MUSA unknown error，后改为 D128 原生 SDK 后默认 r3 完成31步，
并额外执行 `32b-dpo-final` 独立默认异步复跑完成31步。该早期失败的驱动 MP_EXCEPTION、
同步诊断和异步算子压力证据均保留；没有加入全局同步或隐藏错误的生产 patch。

训练正确性检查的边界：本轮证明默认样本与步数内的有限 loss/grad_norm、真实参数更新、
冻结参数、checkpoint 全量 tensor 有限和进程退出；不证明长程收敛、吞吐、所有并行拓扑、
完整 optimizer/RNG 状态恢复或全图 compile/fullgraph 支持。DPO 中数据预处理对少量坏拒答
记录保留 Swift 原始拒绝日志，过滤行为来自原脚本，不由 adaptor 改写。

最终质量：本轮 source mypy 通过，Ruff、局部 Black、文档检查通过；全库既有 mypy/Black
问题仍由基线 hash 证明与本轮无关，未顺手修改。原始 ms-swift 全量测试未重跑；P01–P04
按报告失败节点和必要代表性回归验收。所有日志、JUnit、源码审计、驱动窗口、coredump
搬移清单和训练状态均在任务证据目录。
