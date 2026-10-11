# Transformers MUSA 适配开发记录（2026-09-28）

本轮依照 [开发指导](TRANSFORMERS_MUSA_ADAPTATION_GUIDE_2026-09-28.md) 实施；原始基线是相邻报告目录的 `runs/20260928T124209_dc3106771f6fbb3a`。修改从适配器 `c380483` 开始，保留原有未跟踪指导文档，未修改上游测试或 site-packages，未升级 vendor 栈，未提交代码。

这是 **eager 适配的一轮增量交付**。torch_musa 2.7.1 的 torch.compile/inductor 不在目标内；新增补丁不提供编译支持。逐 ID 支持状态以 [PATCH_LEDGER](../PATCH_LEDGER.md) 为准，不将本轮局部验收推广成完整 Transformers/DeepSpeed 兼容。

## 1. 环境与证据

- 8×MTT S5000，单卡 80 GB；本轮开始时设备无运行进程。
- Python `/usr/bin/python3`；torch 2.7.1、torch_musa 2.7.1、torchada 0.1.86、Transformers 5.16.1（`93c8b7b485963a10800c91f55304db6be211c2bd`）、DeepSpeed 0.19.7。
- 运行时 torch 报告 git `e2d141dbde55c2a4370fac5165b0561b6af4798b`，torch_musa 实际为 `2.7.1+1569808`。本地 `/home/pytorch` checkout HEAD 与运行时 git 不同，不能当作 binary build 身份；逐目标 Python 文件的内容对照保存在 runtime-build.json：device_mesh/placement_types 一致，c10d 整文件不一致；后者以实际安装源码和真实两 rank 结果为准，不把 checkout hash 当作其身份。
- 驱动 3.3.5-server，mthreads-gmi 2.3.2；算子日志报告 muDNN v3107。
- kernels 0.16.2、huggingface_hub 1.31.0、httpx 0.28.1、h11 0.16.0；保持现有环境。
- 开发/验证产物位于 `/tmp/tma-round-20260928/`；最终归档索引与逐节点结果在相邻报告目录 `development/20260928/`。源文件内容摘要、实际 import 路径、命令、设备、端口、JUnit 与分阶段事件随各轮保留。

定点运行器先复制适配器 `src` 到该轮 source 快照，然后以快照和相邻 Transformers checkout 执行。因此不同修复阶段的结果分别绑定自己的源码；未将它们冒充同一最终快照的全量 sweep。最终增加原先通过用例的回归和独立数值/训练验收。

## 2. 实现及边界

| 任务 | 本轮实现 | 关键边界 |
|---|---|---|
| T00 | 修复旧 sweep 覆盖 stdout/stderr 的错误；新增 `run_selected.py` 和 `evidence_plugin.py` | 新输出目录禁止复用；固定源码、逐 node 选择、进程组回收、显式单 rank ZeRO 环境、合作式端口锁、collection/timeout 区分。没有重写原全量 sweep 的全部调度逻辑；旧 `--use-last` 仍不用于本轮验收 |
| T01 | FA loader 失败恢复全部七个缓存字段；kernels 空 User-Agent 规范化为 None | 不改凭证、trust 参数或请求的 attention 实现；外部 kernel 注册不保证回滚。两个真实 FA2 节点已从 header/callable 错误推进到“无匹配构建变体”，功能仍未通过 |
| T02 | half bool-mask 修复；Q/K 宽于 V 时零填充 V；显式 Flash 小 head 梯度修复（填充到 64） | 保留 scale、dtype、有效 mask、梯度与 backend 要求。小 head Flash 仅 fp16/bf16、4/8/16/32 宽、等 batch/head、dropout=0、无/bool mask、非 causal 或方形 causal，且 math 禁用；未改变用户要求为 math |
| T03 | 七个模型的无梯度位置常量使用原 CPU fp64 算法，再转移最终 dtype；pp_doclayout_v2 重新初始化 inv_freq 时保留原 MUSA device | 不支持一般 fp64 运算；保留现有有界缓存，不在训练步搬运训练 tensor；捕获期间要求提前生成常量 |
| T04 | HF 初始化边界 gather 直接 ZeRO 参数，所有 rank 执行同一协议，rank 0 修改广播后重新分片；增加漏过 modeling_utils 时的 partitioner 触发点 | 不按本地 numel 或初始化标志跳过 collective，不伪造已初始化状态，不给非法 batch 配置补默认 1 |
| T05 | 两个 Shard 方法使用旧 helper 的 `return_offset=True`；HF 读取分片时用局部 view 区分 strided shard | 两个缺失名称分别安装；不全局改 torch Placement.is_shard，不覆盖已有方法；撤销检查对象所有权 |
| T06 | c10d 构造器显式 NCCL/复合 backend 映射；CPU world mesh 保留 Gloo；DeepSpeed 提前激活设备层 | 仅已验证的 MUSA-only build；CPU/未知 backend 保留；共享设备层的既有 torchada 副作用不承诺卸载 |
| T07 | 二维 Long position IDs 右 replicate pad 使用 expand + cat | 不转 float，不支持任意维度/负 padding/其他模式的泛化；integer log 全局包装方案因 TorchScript 导入冲突已撤回，没有留下注册或死实现 |
| T08 | Inkling CPU 配置规划限定 CPU context；两个 GraniteSpeech projector 对每个音频窗口扩展 query batch，按“窗口数 × 每窗口 query 数”恢复长度 | 不实体化整个 meta 模型，不补零/截断来迎合 reshape；保留非 MUSA 路径与原模型子模块 |

所有普通修复使用显式 AttrPatch/必要的 HookPatch；没有修改 `_engine.py` 或 `_imports.py`，没有引入新的配置系统或运行时依赖。新增 ID 可以通过既有 ONLY/DISABLE 和 report 接口独立检查。

## 3. 版本源码核查

机器可读身份与内容摘要见 [源码审计](TRANSFORMERS_SOURCE_AUDIT_2026-09-28.json)。源码核查与硬件验证是不同范围。

- **位置编码**：本地 tag v5.8.1 的目标仍为模型方法；`c9de1097ee` 后自 v5.9.0 起出现统一模块函数。检查 v5.9.0–v5.17.0 各稳定 patch release 的七个目标及调用者。v5.16 增加 MPS compute_dtype 分支，CPU 原算法仍保持 fp64。门控 `>=5.9,<5.18`；5.18 是未核查上界，硬件只测 5.16.1。
- **FA loader**：v5.3.0 缺 kvcache 状态；v5.4.0 起有本补丁管理的七个字段。检查至 v5.17.0 各稳定发布；v5.12 增加无 varlen 的 sparse 分支，本补丁原样委托成功结果。门控 `>=5.4,<5.18`，不把 mutex/cache wrapper 宣称为 compile-compatible。
- **HF Shard 消费者**：v5.13.1 尚无 distributed/sharding_utils；v5.14.0 引入，检查 v5.14–v5.17 的模块和调用路径。PyTorch 2.7 的 `_local_shard_size_on_dim` 默认 offset=-1；2.8 的新方法总返回真实 offset。对照 [官方 2.6](https://raw.githubusercontent.com/pytorch/pytorch/v2.6.0/torch/distributed/tensor/placement_types.py)、[官方 2.8](https://raw.githubusercontent.com/pytorch/pytorch/v2.8.0/torch/distributed/tensor/placement_types.py) 与本机 vendor 源码；新 helper 兼容不代表整个 DTensor 跨版本支持。
- **分布式**：对照 PyTorch 2.6/2.7/2.8 的 c10d、DeviceMesh 与 vendor 2.7.1。生产补丁仅启用 `torch==2.7.1, torch_musa==2.7.1`，因为 MCCL、设备别名及 world mesh 分支取决于 vendor build。
- **kernels header**：检查 v0.15.2/v0.16.0/v0.16.1/v0.16.2 `_get_hf_api`，均会在关闭 telemetry 时传空字符串；后续 v0.17 的文件布局已改变。本轮只启用复现过的 kernels 0.16.2 × Hub 1.31.0；不是对其他组合不兼容的断言。
- **HF 初始化和模型 shape**：核对 v5.15.1/v5.16.0/v5.16.1/v5.17.0 的目标与调用方；生产启用范围先固定为本次目标 5.16.1。Inkling planner 和 GraniteSpeech projector 在这些 tag 中实现一致；没有将源码一致当成跨版本设备验收。
- **DeepSpeed**：读取社区版 0.19.0/0.19.6/0.19.7 sdist 中的根导入、real_accelerator、partition_parameters，保存 PyPI SHA256；本轮仅部署/验证 0.19.7，不引用 `/home/DeepSpeed` 厂商 fork 作为此包的版本证明。

## 4. 本轮验证结果

**去重复测 1,811 个原始失败节点：1,498 passed、307 failed、6 skipped。** 另有 1,338 个范围内原始失败/错误节点本轮未复测，三个缺 JUnit 文件仍单列；477 个 compile/inductor 失败继续暂缓。

原先通过的 BERT/Arcee/deimv2 **481 个节点全部通过**；最终 Flash 候选变更后另外复跑其中 16 个显式 kernel 节点，也全部通过，重复节点不累加为新的覆盖数。

| 原始症状 | 本轮复测 | passed | failed | skipped |
|---|---:|---:|---:|---:|
| `device_mesh_backend` | 6 | 6 | 0 | 0 |
| `dtensor_shard_api` | 17 | 17 | 0 | 0 |
| `fa_hub_http_header` | 1 | 0 | 1 | 0 |
| `fa_loader_callable` | 1 | 0 | 1 | 0 |
| `fp64` | 281 | 281 | 0 | 0 |
| `granite_projector_shape` | 79 | 79 | 0 | 0 |
| `long_replicate_pad` | 28 | 28 | 0 | 0 |
| `meta_device_mismatch` | 92 | 70 | 20 | 2 |
| `numeric_nonfinite` | 443 | 404 | 39 | 0 |
| `sdpa_flash_kernel` | 100 | 0 | 100 | 0 |
| `sdpa_math_kernel` | 534 | 443 | 87 | 4 |
| `zero_partition_init` | 229 | 170 | 59 | 0 |

本轮模型 shape 组是 149 passed / 20 failed / 2 skipped（GraniteSpeech 两个模型 79 条全过；Inkling 70 passed / 20 个 Flash kernel failure / 2 skipped）。早期按“总数减 failure”得到的 151 不能称为 passed；这里按逐 case outcome 更正。

独立设备验收：六组 SDPA dtype/宽度的 CPU fp64 输出和梯度参考、float32 dropout/checkpoint/optimizer 等价、八组显式 Flash 小 head 输出和梯度、七个模型 42 组精确位置常量、Long pad 精确值均通过。禁用新 Flash 小 head 补丁的对照在 fp16 width=4、query length=3/key length=7 的梯度比较失败（最大绝对差约 0.00190），不是仅验证替代路径能执行。

两 rank ZeRO 初始化、增减词表、torch Adam 训练、checkpoint 保存，以及全新进程恢复后的 loss/参数/RNG 对照均通过。公开 API 的复合 backend、MCCL 子组、CPU/MUSA collective 也在两 rank 通过并以 rc=0 退出；退出时仍有 vendor `ProcessGroup.hasHooks` 告警，未宣称消除了此告警。

质量门禁最终通过：`pre-push.sh` 的 lint/black/isort/mypy 全绿，完整 tests **927 passed / 13 skipped**；运行器回归 **6 passed**；新增门控与 CPU fixture 复核 **55 passed**。13 个 skip 为已有集成前提和 graph 版本条件，未计为通过。

首次无卡门禁暴露了旧 checkpoint 桩 fixture 未模拟 MUSA，以及真实导入测试需要设备的前提；已修正纯桩 fixture，并在空闲卡上执行完整门禁。另修正了新 CPU/meta 单测继承其他硬件测试厂商 factory 包装的隔离问题，未改生产断言或上游测试。


独立硬件验收入口：

```bash
# 单卡；实际使用空闲卡，不与已有训练争用设备。
MUSA_VISIBLE_DEVICES=7 TORCH_DEVICE_BACKEND_AUTOLOAD=1 \
  python3 tests/transformers_eager_smoke.py

# 两次命令是两个全新的 torchrun 进程；端口先确认空闲。
TMA_ZERO_ACCEPTANCE="$(mktemp -d /tmp/tma-zero-checkpoint.XXXXXX)"
MUSA_VISIBLE_DEVICES=0,1 TORCH_DEVICE_BACKEND_AUTOLOAD=1 \
  python3 -m torch.distributed.run --nproc_per_node=2 --master_port=31382 \
  tests/transformers_zero_smoke.py --mode save --output "$TMA_ZERO_ACCEPTANCE"
MUSA_VISIBLE_DEVICES=0,1 TORCH_DEVICE_BACKEND_AUTOLOAD=1 \
  python3 -m torch.distributed.run --nproc_per_node=2 --master_port=31383 \
  tests/transformers_zero_smoke.py --mode resume --output "$TMA_ZERO_ACCEPTANCE"
```

这些命令从本仓库根目录执行。ZeRO 验收显式选择 torch Adam，验证的是初始化、resize、训练和恢复协议；没有把原先要求 fused_adam 的失败用例换优化器来计为通过。该脚本用 `mean_resizing=False` 做受控训练状态验证；原始 untied resize 节点保留其原有默认参数另行复测。

数值参考中关闭 TF32，保留原始半精度输入量化后在 CPU fp64 上计算参考。DeepSeek 捕获输入的 fp32 SDPA 最大绝对误差在 TF32 开启时约 `2.10e-4`，关闭后约 `1.97e-8`；生产补丁不改用户精度开关。半精度、完整模型和硬件测试没有放宽上游断言。

## 5. 代价与限制

- 位置编码在 cache miss 时执行 CPU fp64 并 H2D 传输最终常量；新逻辑不新增无界缓存。16×16、dim=256、fp32 的本地观察：首次调用约 9.27 ms，100 次缓存命中平均约 0.00737 ms，输出共享同一 storage。此数值是常量生成开销，不是模型吞吐基准；现有模型缓存命中后复用常量，不是一般训练 tensor 的 CPU fallback。
- V 零填充增加临时 tensor 和输出切片/连续化成本；显式小 head Flash 可将 head 宽从 4 增到 64，临时 Q/K/V 存储最多放大 16 倍。真实大模型吞吐未做前后基准，不声称加速。
- ZeRO 按模块 gather 有启动通信/显存成本；为了保持各 rank 协议，不能用本地初始化标志决定跳过 collective。没有声称支持任意 rank-dependent 模型构造。
- regular AttrPatch 未赶上正在执行的模型模块时，直接 modeling-first 仍有既有激活限制。ZeRO 增加了经过验证的更晚边界，其他模型属性补丁不以此假装自动覆盖。需要检查实际 report，或在部署入口按现有显式 install 流程处理已加载目标。
- 源码快照回归中途发现的无效尝试、收集错误和候选失败也保留。撤回 integer-log 方案后重新执行了受影响导入；没有将中途失败目录计为最终结果。

## 6. 尚未关闭的工作项

1. **FA2 内核供应**：BERT/Bark 已到 build lookup，仓库 `kernels-community/flash-attn2` revision `81fb77c12b2ad5d69380669b46739d5868614502` 无匹配本栈的构建。header/loader 修复不等于 FA2 功能可用；FA3 请求保持原路径。
2. **ZeRO batch 配置**：原空分片组修复后有 47 条暴露 stage-only 配置不满足 DS batch 校验，另一个原 batch_config 家族仍需独立处理。没有自动补 batch=1。余下 resize bias、空分片索引、integer log、初始化参数问题逐节点保留。
3. **算子和数值**：仍有单 token Math SDPA、非有限/数值超差、显式 Flash 未覆盖输入。单 token分解候选不能通过 NaN/Inf 对照，未投入生产。参考、最小输入及完整日志保留，不假设 eager 一定正确。
4. **环境/工具链**：timm fastvit_mci3、PNG/JPEG 构建、FLA/KDA constexpr JIT、DeepSpeed fused_adam 构建与 fp16 probe、warmup=0，以及两个量化 collection error 未通过环境升级来隐藏。
5. **其他**：确定性 histc、IBERT Round、fp64 Sort、timm meta item、FSDP 字符串假设、剩余 needs_triage 与三个无 JUnit 文件的覆盖仍沿用开发指导逐项推进。
6. **compile/inductor**：继续单列暂缓，eager FLA JIT 不归入该暂缓类别。

证据入口：[归档索引](../../../transformers-musa-report/development/20260928/ARTIFACTS.md)、[统计](../../../transformers-musa-report/development/20260928/round-summary.json)、[剩余 1,651 个范围内节点](../../../transformers-musa-report/development/20260928/remaining-in-scope.nodes)。剩余清单需按原 inventory 家族拆分单 rank/多 rank/普通通道，不能用一套 rank 环境直接混跑。

最终统计只关闭真实复测通过的节点。剩余失败清单和本轮覆盖清单可作为下一轮输入；未覆盖、skip、外部能力未满足与功能通过保持区分。
