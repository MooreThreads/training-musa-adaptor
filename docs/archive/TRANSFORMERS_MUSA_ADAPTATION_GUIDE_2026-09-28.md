# Transformers MUSA 下一阶段适配指导（2026-09-28）

> 实施进展与真实验收结果见 [本轮开发记录](TRANSFORMERS_ADAPTATION_ROUND_2026-09-28.md)；本文保留为任务规划，不作为支持状态表。

本文供 coding agent 按任务实施和验收。目标是在当前 vendor 栈上补齐 **eager 推理、训练、加载和分布式** 的真实缺口；本文是开发任务书，不是新增支持声明，也不代表下列方案已在设备上通过。

基于 [REPORT.md](../../../transformers-musa-report/REPORT.md)、[指定运行](../../../transformers-musa-report/runs/20260928T124209_dc3106771f6fbb3a/manifest.json)、该轮原始 JUnit，以及当前适配器和 Transformers 源码。执行前必须遵守 [AGENTS.md](../../AGENTS.md)、[CONTRIBUTING.md](../../CONTRIBUTING.md)；补丁验收状态只更新 [PATCH_LEDGER.md](../PATCH_LEDGER.md)。仓库外链接需要本工作区的相邻 checkout。

## 1. 范围与证据口径

### 1.1 固定基线，不把历史结果当成当前 HEAD 验收

| 项目 | 本轮证据 |
|---|---|
| 硬件 | REPORT 记录 8×MTT S5000，80 GB；manifest 未保存设备详情，下一轮需补采 |
| 栈 | torch 2.7.1 / torch_musa 2.7.1 / torchada 0.1.86；Transformers 5.16.1；accelerate 1.12.0；DeepSpeed 0.19.7；kernels 0.16.2；pytest 8.4.2 |
| 测试源码 | Transformers `93c8b7b485963a10800c91f55304db6be211c2bd` |
| 运行时适配器 | manifest：`6b0ec40` + diff 摘要 `dc3106771f6fbb3a`，另有两个未跟踪文件 |
| 本次审阅源码 | training-musa-adaptor `c380483`，开始审阅时工作区干净；包括此前 R1–R6 修复的后续提交 |
| 安装路径 | 日志主要来自 `/usr/local/lib/python3.10/dist-packages/transformers`；本次抽查 modeling_utils、modeling_flash_attention_utils、distributed/sharding_utils、deimv2 文件与相邻 checkout 字节一致。不能推广到所有文件或历史安装快照 |

原 manifest 的 `upstream_tag=6b0ec40` 实际由适配器目录的 `git describe` 产生，不能作为 Transformers tag。`adaptor_diff_sha` 也没有覆盖 staged diff 和未跟踪文件内容，不能仅靠它证明代码完全一致。

本次用现有 [build_inventory.py](../../../transformers-musa-report/adaptation-plan/build_inventory.py) 从原始 XML 重新生成到 `/tmp`，结果与已有 [summary.json](../../../transformers-musa-report/adaptation-plan/summary.json) 一致；证据摘要为 `cd7f9492b5bb562b4e012bf327e621fd894bd346f12cab9b8b57ba55edd41aa2`。该摘要覆盖脚本读到的 results JSON 和 JUnit，不是环境、源码或所有日志的 hash。

| 统计 | 数量 | 正确解释 |
|---|---:|---|
| 执行文件 | 1,058 | ok 607 / rc1 449 / rc2 2；ok 不保证有用例或有通过用例 |
| JUnit 条目 | 161,002 | passed 78,622 / failed 3,624 / error 2 / skipped 78,754 |
| failed + error | 3,626 | 清单中 pytest 节点唯一；collection error 用文件名代表节点 |
| 本轮暂缓 compile | 477 | 473 条明确名称 + 4 条终端 Inductor 异常；涉及 170 文件 |
| 继续处理 | **3,149** | 3,147 条 failed + 2 条 collection error；不是已证明的 3,149 个独立 bug |
| 另行补证 | 3 个 rc1 文件缺 JUnit | 不在上述逐用例失败清单内，不得漏掉 |

分类是**互斥的可观察症状**，同一根因可能落入多组；修复首因后也可能暴露下一层失败。数量只能表示这轮受影响节点，不能当作预期修复收益。

### 1.2 torch.compile / inductor 明确不作为本轮开发目标

按用户给定前提，torch_musa 2.7.1 不支持 torch.compile/inductor，因此：

- 使用 [deferred_compile_nodeids.txt](../../../transformers-musa-report/adaptation-plan/deferred_compile_nodeids.txt) 单独登记本轮暂缓节点；原始失败证据保留。下一轮新增节点重新审核范围，不能只依赖旧名单。
- 不实现 MUSA Inductor backend，不追逐 Dynamo graph break、重编译次数、fullgraph、编译导出或依赖 Inductor 的 flex-attention 失败；不为此升级 torch/vendor 栈。
- 不删除既有 truthful `is_built` 修复，不增加假 CUDA allocator、伪造设备能力或全局把 `torch.compile` 改成 no-op。
- **eager 模型中的 Triton JIT 仍在范围内**。GLM5-Next 的 FLA/KDA `constexpr.bit_length` 失败属于 eager kernel 工具链问题；堆栈含 `torch._dynamo/eval_frame.py` 不足以排除它。meta、checkpoint、FA loader 也不能因调用栈出现 Dynamo 就整体排除。
- 477 是失败/错误中的范围排除数，不是全部 compile 测试的总数。旧聚合器用 `KeyError`、`dynamo` 等宽泛正则得出的 529 不能用于本轮排期。CI 保留的轻量 marker/导入契约测试无需删除。

### 1.3 对 REPORT 的必要纠正

1. **两个 rc2 是收集错误**：`quantization/finegrained_fp8/test_fp8.py` 比较设备属性 `None < int`；`quantization/ggml/test_ggml.py` 解析版本 `'N/A'` 失败。它们不是报告所称两个挂起文件。
2. `generation/test_continuous_batching.py` 实际 rc1，129 条中 71 passed / 4 failed / 54 skipped。`pipelines/test_pipelines_image_text_to_text.py` 为 rc1 且缺 JUnit；不能从运行时长断言挂起。
3. 全部 1,058 份 stdout 和 stderr 都是空文件。`sweep.py::run_one` 将输出直接写文件，随后又把 `communicate()` 返回的 `None` 转为空字节覆盖文件。现存 XML 是主要证据；缺失控制台内容无法凭空恢复。
4. ZeRO 名称下存在 **292 条端口冲突、122 条 batch 配置错误、229 条分片初始化索引错误**。不能把名字含 `with_deepspeed` 的节点全部判为相同 ZeRO bug。
5. FA hub 组的 **191 条**完整异常链都包含 `Illegal header value`。publisher trust 报错是外层包装，当前证据不能证明均缺少 MUSA build。
6. DDP 的 16 条 skip 原因是 **`test is slow`**。`test_trainer_distributed.py` 是公共常量/抽象辅助类模块，零条用例不等于 launcher 错误。
7. fp64 明确拒绝有 281 条；Math SDPA 534 条；Flash SDPA 100 条；非有限比较指标 443 条；不能沿用报告中按节点名优先归类的规模与根因定性。
8. “非有限比较指标”不等于已证明 SDPA 输出 NaN：两侧输出、差值计算、分母和被比较的有效 token 均需检查。该组 443 条中仅 419 条名称含 `eager_matches_sdpa`。

## 2. 优先级和交付顺序

先完成 T00 的证据修复和小范围新基线，然后逐任务验证。下表可作为独立工作项拆分，但跨任务共用注册表、公共算子和分布式入口的变更应按依赖顺序集成。

| 任务 | 优先级 | 当前影响节点 | 主要交付 / 前置 |
|---|---|---:|---|
| T00 运行器与覆盖 | P0 | 292 端口 + 2 collection + 3 文件无证据 | 日志/快照/端口/终态修复；为全部后续任务提供可信复测 |
| T01 FA hub 与 loader 状态 | P1 | 191 + 16 | HTTP 首因诊断、loader 失败后状态恢复；先不承诺 kernel 可用 |
| T02 SDPA 数值与 kernel | P1 | 534 + 100 + 443 + 9 | 分层最小例、正确的执行前选路或 vendor 复现包 |
| T03 fp64 常量生成 | P1 | 281 | 先 deimv2，再核对其他六个模块；不等同于任意 fp64 支持 |
| T04 ZeRO 初始化与配置 | P1 | 229 + 122 | T00 后单 rank → 两 rank；完整初始化、resize、恢复 |
| T05 Shard API | P1 | 17 | 两个缺失方法分别兼容；先本地切片，再真实 DTensor |
| T06 DeviceMesh/backend | P1 | 6，另有待分类相关项 | 按值绑定与复合 backend；两 rank → PP |
| T07 离散算子 | P2 | 77 + 28 + 25 + 18 + 13 | MoE histc、Long pad、fp64 sort、IBERT Round、integer log |
| T08 meta 与 GraniteSpeech | P2 | 92 + 12 + 79 | 配置计算/meta 契约、projector shape；需 CPU 同版本对照 |
| T09 DeepSpeed 训练链 | P2 | 18 + 18 + 5 | fused_adam、fp16 能力、warmup=0；依赖 T00/T06 |
| T10 eager FLA/JIT 与其他 kernel | P2 | 76 + 23 | 保留 eager kernel 开发目标；最小工具链复现与数值验收 |
| T11 环境与剩余分类 | P1/P2 | 131 + 117 + 9 + 164 + 2 | codec/timm 前置修复；剩余逐节点定责；FSDP 独立验收 |

T00 完成后优先 T03、T05 这些边界明确的局部任务，同时推进 T02 的诊断。T04/T09 的训练验收不能在端口污染和算子失败尚未排除时下结论。compile 不构成任何任务的完成门槛。

## 3. T00：修复证据链和测试调度

**修改位置**：相邻报告目录的 [sweep.py](../../../transformers-musa-report/sweep.py)、[aggregate_v2.py](../../../transformers-musa-report/aggregate_v2.py)。这是测试设施任务，不放进生产补丁。

### 3.1 日志、身份和终态

- 保留 `Popen` 直接重定向文件方案，使用上下文管理器关闭句柄，删除完成后 `write_bytes(out_b/err_b)` 的覆盖。若需要 console fallback，从落盘文件读取。大规模 sweep 不把所有输出长期存内存。
- `returncode`、signal、runner deadline、pytest-timeout、collection failure、usage、无选中用例分别记录；rc2 只能是原始退出码，必须结合 collection event 定性。JUnit 缺失/损坏必须形成 `evidence_missing`，不得算通过。
- 增加 pytest 插件记录原始 `item.nodeid`、collection、setup/call/teardown、wasxfail、skip 原因、rank 和 duration。当前 JSON 只留失败文本末尾 2,000 字，不能替代完整 XML；没有 `wasxfail` 时不要宣称 xfail/xpass 已完整分离。
- manifest 记录解释器、完整命令/cwd、实际 `__file__`、发行版/build、设备、驱动/SDK、选中节点、配置、有效子进程 env 和源码身份。环境仅按允许名单采集，不记录 token/代理凭证或完整 Authorization header。
- 分别记录适配器和上游的完整 HEAD、staged/unstaged diff 摘要、相关未跟踪源码内容摘要、runner 本身的 hash；保留可重建的源码快照。不要将所有大日志/core dump 加入源码摘要。
- 当前 `--use-last` 不验证 manifest，`--force` 会覆盖旧证据；新增显式 run-dir 与一致性检查后才复用。修复后写新 run，指定基线目录保持只读。
- 聚合器改为先精确标记 compile 范围，再按终端异常/完整因果链分组；不要让 `eager_matches_sdpa`、`with_deepspeed`、`KeyError` 覆盖真实首因。无法判断的节点保留待分类。

**设施验收**：用微型 pytest fixture 分别输出 stdout/stderr、通过、失败、收集错误、skip/xfail/xpass、超时和启动错误；确认非空输出保留，异常终态不丢失，超时整个进程组退出，旧 run 未覆盖。这是运行器变更需要的行为回归，不必启动模型训练。

### 3.2 端口首因与单 rank DeepSpeed 通道

日志显示结果文件记录的 slot 端口与实际报错端口 29500 不一致。已安装 `deepspeed/comm/comm.py::init_distributed` 检查 `RANK/WORLD_SIZE/MASTER_ADDR/MASTER_PORT/LOCAL_RANK`；缺少任一值就可能进入 `mpi_discovery()`，后者把 `MASTER_PORT` 写成参数默认值。runner 恰好清洗了 rank 变量后只补回地址/端口。该路径与日志吻合；下一步在最小例记录调用前后 env 和 MPI discovery 是否发生，确认它是本轮实际首因。

实施顺序：

1. 新建明确的单 rank ZeRO 测试通道：每个 pytest 进程只见一张卡，独占预留端口，设置 `RANK=0/WORLD_SIZE=1/LOCAL_RANK=0/LOCAL_WORLD_SIZE=1` 及地址/端口。它只用于确定的单 rank ZeRO 节点，不能灌入所有普通测试或自带 spawn 的套件。
2. 先串行建立基线，再并行运行两个不同文件的 ZeRO 节点，记录实际 TCPStore 端口、PID、rank 和退出后的资源回收。端口分配器需考虑不同 runner 进程，不把“bind 到 0 后立即释放”当作无竞争保证。
3. 多 rank 场景交给 torchrun/accelerate 或测试自带 spawn 创建 rank 环境；父进程清洗和子进程生成 rank 分开。不要修改 DeepSpeed 生产通信逻辑来补偿 runner 的错误环境。
4. 当前 `--serial` 分支会把全部 8 张卡暴露给测试，**不等于单卡串行**。修 runner 时将并发度与设备可见性拆开，避免不经意启用多卡测试。

**关闭标准**：原 292 条逐节点在新轮有结果，端口冲突消失或另有可复现首因；不是只把 `MASTER_PORT` 换一个值。

### 3.3 无证据文件与多卡覆盖

先定点补跑这三个缺 JUnit 的 rc1 文件：

- `tests/models/granitemoehybrid/test_modeling_granitemoehybrid.py`
- `tests/pipelines/test_pipelines_image_text_to_text.py`
- `tests/test_pipeline_mixin.py`

对 helper/mixin 文件核对实际 collection；零节点必须标明“辅助模块/无可执行节点”，不能计作全绿模型。quantization 两个 collection error 见 T11。

建立 1/2/8 张可见设备的 collection 清单，记录 nodeid、marker、是否要求 slow、需要的设备数及实际 skip 原因。仅 `--collect-only` 不会执行所有运行期 skip 判断，因此还需受控执行或检查测试装饰器。把散落在模型文件中的 `_multi_gpu`、TP、FSDP、PP 等节点纳入，不只依赖六个 EXCLUSIVE 文件。

DDP 用 `RUN_SLOW=1` 激活；入口是 `test_trainer_distributed_ddp.py`。它内部启动 torchrun/accelerate，PP 内部使用 spawn，**外层不要再给 pytest 套 torchrun**。8 卡测试按实际节点要求执行，并不要求所有模型盲目放大到 8 rank。

## 4. T01：FA2 网络首因与 loader 失败状态

**证据**：`fa_hub_http_header=191`、`fa_loader_callable=16`；Bark 的代表节点 `BarkCoarseModelTest::test_flash_attention_2_continue_generate_with_position_ids` 在 `_flash_attention_forward` 中对 `process_flash_kwargs_fn=None` 调用 `partial`。

**现状**：[flash_attention_probes.py](../../src/training_musa_adaptor/patches/transformers/flash_attention_probes.py) 已完成 FA2 可调用能力检查和坏依赖/ABI 异常传播；FA3 rebind 已移除。不要重复实现旧 R4/R5，也不要把 FA3 可加载推广为 FA2 等价替代。

实施拆为两个提交：

1. **网络/环境诊断**：在相同解释器检查 Hub 请求构造，只记录哪个 header 含 CR/LF、非 ASCII 或非法控制字符，不输出凭证值。追踪用户代理元数据、环境 origin、自定义 headers 和 token 来源；不要预设非法字段一定是 User-Agent。runner 已设 `HF_HUB_DISABLE_TELEMETRY=1`，再次设置它不足以证明修复。环境值异常修环境；若确认发行元数据构造问题，才在窄边界修 header 生成并保留异常来源。
2. **loader 状态原子性**：`modeling_flash_attention_utils.lazy_import_flash_attention` 在 `_lazy_imports` 成功前就写 `_loaded_implementation`。首次异常可能留下名称已加载而函数仍为 None 的状态；另有 `implementation=None` 的消费路径。以“首次 loader 异常 → 同实现再调用 → 另一实现/None 调用”最小例确认 16 条是否属于级联。

若需适配器修复，新增拟议模块 `patches/transformers/flash_attention_loader.py`，在 `lazy_import_flash_attention` 边界管理这组状态：只有所有返回句柄和处理函数符合**所选实现**契约才提交状态；异常恢复完整旧状态并原样抛出，不自动重跑或换 kernel。block-sparse 分支本来可能没有 varlen，不能强制所有实现都满足 FA2 的五个 callable。保留 `attention_wrapper`、`allow_all_kernels` 和显式实现选择；确认同实现的不同 wrapper 是否需要单独绑定。

**验收**：扩展现有 `tests/test_flash_attention_probes.py` 的入口回归，必要时新增 loader 契约测试；覆盖首次失败/重复调用、FA2/FA3、torch-first/transformers-first/modeling-first、坏 ABI、正常缓存与撤销。随后复跑一个 BERT FA2 节点、Bark 上述节点和 continuous batching 代表节点。网络恢复后逐层记录 publisher 校验、build variant 选择、加载、前后向；只有实际到达 build 选择且拒绝，才列为 MUSA kernel 供应缺口。禁止以 `trust_remote_code=True` 绕过 header 首因或把显式 FA2 请求改为 FA3/SDPA。

## 5. T02：SDPA 三类问题分别处理

**优先入口**：Arcee/AimV2 的半精度左 padding；DeepSeek V3/AXK1 的 Math kernel；EOMT/SAM 的 Flash kernel。原始节点由 §13 清单查询获得，不依赖报告的旧缩写。

**已有补丁边界**：[torch_ops.py](../../src/training_musa_adaptor/patches/torch/ops.py) 的 `torch.ops.sdpa.fp32-bool-mask` 只处理 MUSA fp32 + bool mask，保持位置参数并精确清零全遮蔽输出。它不承诺 fp16/bf16、浮点 mask、任意溢出输入均正确；不能将其无条件推广。

### 5.1 先建立独立参考与首个差异位置

- 固定 seed、输入、权重与执行模式，记录原始 nodeid/异常和补丁 report；分别运行 eager 与 SDPA，不假定 eager 是参考真值。
- 在 SDPA 输入边界保存小尺寸 Q/K/V：shape、stride、dtype/device、head 数、QK/V head dim、连续性、`requires_grad`、mask 类型与广播形状、有效/全遮蔽行、`dropout_p/is_causal/scale/enable_gqa`、autocast、显式 SDPBackend 上下文。诊断可以同步；生产路径不能每步读值/拷 CPU。
- 比较 eager、MUSA SDPA、CPU fp64/明确数学参考；同时检查输入、中间 logits/softmax、最终输出和误差指标是否有限。相对误差分母为零与输出 NaN 是不同问题。
- 先分 `numeric_nonfinite`、`numeric_finite_mismatch`、Math kernel 拒绝、Flash kernel 拒绝四类，再按最小触发条件聚类。记录实际 tolerances；本轮有 0.005/0.01，禁止统一描述成 1e-4 舍入误差。

### 5.2 仅在完整契约可保留时做替代

优先落点是 Transformers 的 `integrations/sdpa_attention.py::sdpa_attention_forward` 或已存在的 SDPA wrapper，按实际首因选择**一个最小共享边界**。不要为每个模型复制整段 attention。

- 在执行前用 dtype/shape/stride/backend 约束选择已验证实现，保留普通输入和非 MUSA 路径。kernel 抛错后不可 try/except 换实现重跑。
- 数学路径须保留 additive/bool mask、causal 对齐、GQA、QK/V 不等维、dropout/RNG、scale、输出 dtype、梯度和 tensor subclass 行为。只把 softmax 提到 fp32 未必足够，QK matmul 可能更早溢出。
- 全遮蔽行需要参考定义的输出与梯度；仅事后乘零不能解决内部 NaN 的 backward。不要用 `nan_to_num` 抹平数值错误。
- [ops/attention.py](../../src/training_musa_adaptor/ops/attention.py) 面向现有 TE/Megatron 契约；MATE 不支持 dropout/任意 bias，MuDNN 有 head dim/backward 限制，`torch_sdpa_math` slot 当前关闭。不能直接把这些实现视作通用 PyTorch SDPA 替身。
- 测试显式要求 Flash backend 时，换 Math 通过只能证明另一个路径可运行，该 Flash 用例仍是能力缺口。不得静默关闭用户的 backend、mask 或 dropout。

**验收矩阵**：fp32/fp16/bf16；无 mask/bool/additive；左/右 padding和全遮蔽行；QK=V 与不等维；GQA；非连续；causal 且 Q/K 长度不同；dropout=0 与训练非零；前向、Q/K/V 梯度、至少一个模型 optimizer step、checkpoint 重算/RNG。选择代表边界组合，不做盲目的全笛卡尔积。保留上游容差，测运行耗时和峰值显存；正确但高成本路径需量化代价。

若无法保持契约，提交最小输入、命令、预期/实得、版本/build、首次失败算子给 vendor，并在台账保持缺口。可执行复现包是交付，不能登记为功能已修复。

## 6. T03：无梯度位置编码的 CPU fp64 生成

**证据规模**：d_fine 43、deimv2 85、pp_doclayout_v2 34、pp_doclayout_v3 33、rt_detr 43、rt_detr_v2 42、vit_mae 1，共 281。分别检查堆栈后才纳入同一修复；ViTMAE 的 Sort 25 条在 T07，不计入这里。

**建议新增文件**：`src/training_musa_adaptor/patches/transformers/position_embeddings.py`、`tests/test_transformers_position_embeddings.py`。先只实现已复现的 deimv2，再逐模块扩展显式 AttrPatch 注册。

目标函数为各模型模块的 `build_2d_sinusoidal_position_embedding`。已读 deimv2 签名为 `height, width, embed_dim=256, temperature=10000.0, cls_token=False, device=None, dtype=torch.float32`；频率、网格、sin/cos 使用 fp64，最后才转输出 dtype。调用方已有 `maxsize=32` 缓存。

实施要求：

1. 仅命中有效目标设备为 MUSA、输入仅为配置常量的路径。解析位置/关键字参数，不破坏原异常行为；`device=None`、字符串设备、默认设备上下文、meta 都需单独核对，不能盲目调用全局 `get_default_device()` 判定。
2. 捕获 original，以显式 CPU device 调原算法，保留其 fp64 中间计算和最终 dtype 转换，再把最终结果拷至目标 MUSA。若原函数内部有默认设备工厂，核实显式 CPU 上下文是否必要。不要把全局 double 改成 fp32，不把训练 tensor 拷至 CPU。
3. 复用调用方已有缓存，确认 cache key 包含全部配置/目标设备/dtype；没有真实收益先不加第二层缓存。缓存不能保存带计算图的 tensor，unapply 后缓存的历史值/副作用需明确处理。
4. pp_doclayout/RT-DETR/ViTMAE 的生成文件各有符号，不能只改 modular 源文件或只给 deimv2 加一个符号就声称七类均覆盖。每个目标独立 patch ID、源码契约核查和节点复测。

**验收**：CPU 原算法输出作为独立参考；矩形/非方形网格、CLS 开关、embed_dim 不可整除时的错误、排列 `[sin_h|cos_h|sin_w|cos_w]`、height/width 顺序、fp32/fp16/bf16、CPU/meta/non-MUSA 透传、默认设备上下文、缓存命中/不同设备不串用。确认前向输出及一轮模型训练无额外梯度路径；明确只覆盖普通 eager 常量生成，未验证 graph capture 不作承诺。

## 7. T04：ZeRO-3 初始化与 batch 配置分开修

**依赖**：T00 单 rank ZeRO 通道通过。`deepspeed.zero.grad-norm.fp32` 已存在，它只处理范数 dtype，不解决这里的问题。

### 7.1 空分片初始化（229 条）

代表：`tests/models/albert/test_modeling_albert.py::AlbertModelTest::test_resize_tokens_embeddings_with_deepspeed`，以及 BERT 同名节点。堆栈在模型构造/初始化阶段，尚不能概括为 resize 内部拷贝失败：`PreTrainedModel._init_weights` 对零长 `Embedding.weight[padding_idx]` 索引。

定位链：`PreTrainedModel._from_config` → `deepspeed.zero.Init` → `post_init/initialize_weights/_initialize_weights/_init_weights` → 模型自定义初始化。核对参数的 `ds_id/ds_status/ds_shape`、模块和参数 `_is_hf_initialized`、GatheredParameters 生命周期与嵌套 Init。不要只看 `weight.numel()`。

若确认初始化在未 gather 的分片上执行，选取最小初始化边界 gather 必要参数，按 DeepSpeed 已验证协议在指定 rank 初始化并同步，然后重新分片。**所有参与 rank 必须进入一致的 collective 协议**；共享参数和嵌套初始化去重，不能各 rank 根据本地空 tensor 独立决定是否 gather。不要以 `numel()==0: return`、伪造初始化标志或跳过 padding row 隐藏错误。

建议模块 `patches/transformers/zero_init.py`，优先包住适当 HF 初始化边界；只有证明首因在 DeepSpeed 本身才改 `patches/deepspeed.py`。禁止复制整个 modeling_utils 或给全部 `_init_weights` 加宽泛异常捕获。

**验收**：单 rank 与两 rank；padding_idx=None/0/非零；tied/untied；增/减词表；新旧 embedding、padding row、新增参数分布；已有权重不被二次初始化；optimizer step；保存和新进程加载继续一步的参数/optimizer/RNG 等价。获取同版本 NVIDIA 对照用于定责，拿不到则明确“上游组合/厂商归因未定”。

### 7.2 batch 配置（122 条）

代表 AudioFlamingo3 的 `test_resize_tokens_embeddings_with_deepspeed`：复合模型的子模型 `_from_config` 再次进入 `zero.Init(config_dict_or_path=deepspeed_config())`，DeepSpeed 要求 train batch 或 micro batch。上游测试 `_deepspeed_zero3` 只注册带 stage/offload 的 HfDeepSpeedConfig，未提供 batch 字段。

先对照：最小 stage-only 配置、合法显式 batch 配置、普通单体/复合模型、CPU/NVIDIA 同版本。确认是测试与新 DeepSpeed 的兼容缺口、嵌套 Init 语义，还是实际训练配置丢失。保持 `train_batch_size = micro_batch × accumulation × world_size`；不要给所有用户配置默默补 `1`，也不要关闭 DeepSpeed 校验。

若属于上游测试假设失效，保留原始失败并提供独立合法配置复现和上游修复建议；不能通过修改上游测试来宣布适配器通过。真实配置传递问题才在已证明丢失的边界修复，并测试错误配置仍报错。

## 8. T05/T06：Shard API 与 DeviceMesh 通信

### 8.1 T05：两个缺失 API，17 条

- `tests/tensor_parallel/test_tensor_parallel.py` 的 6 条直接调用 `Shard._local_shard_size_and_offset`。
- `tests/utils/test_distributed_sharding_utils.py` 的 11 条经 `transformers.distributed.sharding_utils` 调用 `Shard.local_shard_size_and_offset`。
- 当前 torch 2.7.1 只有静态方法 `_local_shard_size_on_dim(size_on_dim, num_chunks, rank, return_offset=False)`。默认返回 offset=-1；**简单赋值别名会产生错误切片**。上游 Transformers 仅在带下划线的新方法已存在时创建无下划线别名，无法补齐本栈。

候选兼容函数应以旧 helper 的 `return_offset=True` 返回 `(size, offset)`；仍需读取新/旧版本目标和调用方源码确认签名、空 shard 和 uneven 语义，不把当前源码检查写成跨版本完成。例：N=10、P=3 应为 `(4,0)/(4,4)/(2,8)`；N=2、P=4 应为 `(1,0)/(1,1)/(0,2)/(0,2)`。N=0、P=1、多维 mesh、负 dim、`_StridedShard` 继承/分块必须另验。

**实现边界**：拟新增 `patches/transformers/dtensor_compat.py`。缺失属性无法直接作为普通 AttrPatch 目标；可用有 undo 的 Hook 在 placement_types 已执行、消费者开始执行前安装缺失静态方法，两个名称分别探测，不覆盖已有实现。不要把 Hook 挂到尚未定义 Shard 的模块 pre-exec 后假定类已存在。检查 Transformers 自行生成的别名生命周期、第三方后写和 unapply；不能为了两个 alias 修改通用引擎。先证明覆盖了两个真实消费者的导入顺序。

**验收**：原 17 节点、本地切片与独立公式对照；两 rank 的 distribute/full_tensor/redistribute、TP 前反向和保存/加载；现有真实方法保留；重复 install 无叠加、unapply 恢复缺失状态或如实报告未撤销效果。

### 8.2 T06：backend 和按值绑定，6 条明确失败

代表：`tests/pipeline_parallel/test_pipeline_parallel.py::TestPipelineParallelLoadReport::test_pp_loading_report_table_0`。测试先建 Gloo，再创建 DeviceMesh；已安装 `torch.distributed.device_mesh` 从 c10d 按值导入 `new_group`，在特定分支使用 `cpu:gloo,cuda:nccl`。torchada 当前只包装公开 `dist.new_group/init_process_group`，只映射完整字符串 `nccl`。

**方案**：拟新增局部 distributed 兼容模块，沿调用链检查公开 dist、c10d 和 device_mesh 已绑定句柄。用 AttrPatch 的最小 `rebind_prefixes` 或经证明必要的显式目标修正别名，不能扫描整个 sys.modules。对于复合 backend 逐项解析 device/backend，保留 CPU Gloo、timeout/ranks/pg_options/device_id 等契约。

在 MUSA device type 路径，候选映射为 `cpu:gloo,musa:mccl`；若当前 caller 使用 CUDA 拼写，必须同时证明 mesh/device/backend key 的一致映射。不能仅做 `.replace('nccl','mccl')` 后保留不匹配的设备 key，也不能把所有进程组强制 MCCL。未知 backend、CPU-only、真实 CUDA 输入保留原语义。

**验收**：位置/关键字 backend、纯 nccl/已是 mccl/复合 backend、CPU Gloo、torch-first/device_mesh-first、已绑定别名、两 rank all_reduce/broadcast/all_gather、组销毁、单 rank 报错后的同伴退出和超时回收。再跑六个 PP 节点及实际 PP 前后向；当前加载报告测试通过不等于 PP 训练完成。

## 9. T07：离散算子局部适配

优先选择模型或 integration 内最窄调用点；确有跨框架共享契约再放 `patches/torch_ops.py`。每项先取得原始输入和 CPU 参考，不能只按报错字符串替换。

| 子任务 | 证据 / 位置 | 实施方向与限制 | 最小验收 |
|---|---|---|---|
| MoE deterministic histc（77） | NemotronH → `integrations/moe.py::grouped_mm_experts_forward` | 输入是离散 expert IDs。可研究确定性整数计数或已验证 bincount；先验证 MUSA 确定性和 dtype，不关闭 deterministic、不全局替换 histc。大规模 one-hot/逐专家扫描需要显存与耗时证明 | 空 expert、重复路由、top-k、多 expert；offset 精确、输出和 hidden/weight 梯度；重复运行确定性；grouped_mm 后续失败另登记 |
| Long replicate pad（28） | GLM-Image `get_rope_index` 对 `[3,L]` position IDs 右侧复制填充 | 在已验证的二维、非负右 padding、Long MUSA 范围可研究切末列→expand→cat；复制的是位置 ID，禁止转 float 丢大整数。其他维度/模式/负 padding 透传或维持原拒绝语义 | pad=0/1/大值、L=0/1、非连续、超过 2^24 的 ID；CPU 精确相等，异常与 dtype/device 保留 |
| ViTMAE sort（25） | `ViTMAEEmbeddings.random_masking` 对传入 fp64 noise argsort | 日志 noise 确实 float64。不得转 fp32，接近值会合并并改变排列。若考虑仅固定测试噪声 CPU 排序，明确每步搬运代价与产品范围；更普遍路径需要 vendor fp64 sort | 相邻 fp64 值、重复值、排序/tie 行为、ids_restore、mask 与 RNG，原始节点及训练梯度 |
| IBERT Round（18） | `UnaryCall ... Run Round`，从 IBERT quantization 调用链提取 dtype | 先确定拒绝 dtype/范围。若是整数 round 可证明 identity 的窄情形才修；浮点替代必须 ties-to-even，不能简单 floor(x+0.5) | 正负半整数、边界、signed zero/NaN/Inf（按实际 dtype）、量化尺度和 STE 梯度 |
| integer log（13） | Bamba/Mamba 等初始化 `torch.log(torch.arange(...))`；torchada 拒绝整型 | 按 PyTorch integer→默认浮点提升契约修局部常量构造，或给有充分共享证据的算子做独立 patch。不可改全局默认 dtype | bool/int32/int64、默认 dtype、0/负数、out 参数/函数式与方法式适用范围；CPU/non-MUSA；初始化值、保存加载一致 |

histc 和 Round 不能通过关闭确定性、移除量化或改断言通过。每项独立 patch ID、逐节点记录；Sort 与 SynthID 的运行期 fp64 问题不属于 T03 常量生成补丁。

## 10. T08：meta、配置计算和 GraniteSpeech shape

### 10.1 Inkling meta-device mismatch（92）与 meta item（12）

Inkling 堆栈进入 `modeling_inkling.py::plan_out_scales` 后在 stack/cat 混用 CPU/meta。该函数由 patch size、层数等配置规划离散尺寸；先查明哪些工厂被默认设备/torchada/TE 包装重定向。timm EVA 的 meta item 栈则明确是 `torch.linspace(...).item()` 构造 drop-path 列表，不能一律归于 MUSA kernel。

最小诊断要比较：正常 CPU 初始化、CPU meta 初始化、MUSA 默认设备上下文、from_pretrained 的 meta 加载、禁用本库后的同一案例。仅配置决定的数值规划可局部在显式 CPU 上计算，再按真实消费者要求转换；参数和 buffer 仍遵循 meta/加载契约。不要给 `Tensor.item` 伪造返回值，也不要把整个 meta 模型改成实体 CPU 模型。

**验收**：参数/buffer 注册、from_config/from_pretrained、low-memory 加载、默认设备上下文、非 MUSA 保持、保存加载结果相等；meta 路径不意外分配完整模型实存。timm 依赖修复先验证版本组合，不把升级后未触发初始化当成设备验收。

### 10.2 GraniteSpeech projector shape（79）

这组来自 granite_speech 和 granite_speech_plus，不是报告暗示的 Long Pad。已读 `GraniteSpeechEncoderProjector.forward`：计算 `nblocks`，把音频变成 `[batch*nblocks, window, dim]`，传 `self.query` 给 QFormer，然后 reshape 为 `[batch, nblocks*window_size//downsample_rate, -1]`。代表报错为 `[3,27,-1]` 与 96 元素不符。

先记录 QFormer 输入/输出 batch、`num_queries=window_size//downsample_rate`、窗口和下采样值，分别验证 query batch 的广播，以及 `nblocks*(window_size//rate)` 与 `(nblocks*window_size)//rate` 是否相等。当前证据只定位到 shape，不足以认定 kernel 错误。用同配置 CPU 前向确认上游问题或配置边界，再决定局部 projector patch/上游修复。

**验收**：batch=1/>1；单/多窗口；非整除长度与 window/rate；输出 token 数、audio/text 对齐、梯度和保存加载。禁止用额外截断/补零强行匹配 reshape。

## 11. T09/T10/T11：训练链、工具链与环境收尾

### 11.1 T09：DeepSpeed 训练的三条独立链

入口均在 `tests/trainer/distributed/test_trainer_distributed_deepspeed.py`：

- **fused_adam 18 条**：`Unknown CUDA arch (3.1+PTX)` 或缺 `.so`。记录实际 accelerator、op builder、编译命令、MUSA SDK/ABI/torch build、JIT cache 身份。选择已支持的 MUSA builder/扩展源码构建，修构建路由，不伪造 NVIDIA arch。新环境/cache 路径隔离，不清理用户共享缓存。比较 optimizer step、state、save/resume；不能把要求 fused optimizer 的测试换成另一个优化器。
- **fp16 18 条**：`Type fp16 is not supported on your device` 是能力探针拒绝，先定位选中的 accelerator 和探针条件。对照设备 fp16/autocast/GradScaler、溢出跳步/恢复、梯度裁剪和 ZeRO 协议，再修真实探针；不能只令返回 True，也不能把原请求改 bf16。
- **warmup 5 条**：`warmup_num_steps ... got 0` 是 scheduler 配置/版本契约问题。检查 HF auto 参数替换与 DS scheduler 类型；确定零 warmup 是本应支持的边界还是配置错误。不得把 0 改 1，因为会改变学习率曲线。验收逐步 LR 序列、参数更新、新进程 checkpoint 恢复一致。

扩展 [tests/test_deepspeed.py](../../tests/test_deepspeed.py) 的独立工厂/配置契约；真实多 rank optimizer 验收另存硬件报告，不能用 stub 通过替代。

### 11.2 T10：GLM5-Next FLA/KDA eager JIT（76）与其他 kernel（23）

GLM5-Next 的首次明确失败在已安装 `fla/ops/kda/chunk_intra_token_parallel.py`，`BK: tl.constexpr = triton.next_power_of_2(K)` 触发 `constexpr` 无 `bit_length`。这是 eager FLA kernel JIT，继续处理。

提取无模型的最小 JIT 重现；记录 FLA、Triton/MUSA fork 的版本/源码 SHA 和 K/H/HV/BT/BC。验证 constexpr 的编译期 API，优先使用经核实的工具链兼容组合或最小局部 kernel 修复；不全局 monkeypatch `next_power_of_2`，不把全部 FLA 替换为普通 attention。独立确认 chunk/recurrent、变长、初始/最终 state、GQA（若该算子支持）、训练梯度和 checkpoint；线性注意力状态语义不能套用 SDPA。

其他 23 条包括 SynthID SoftMax 等。按首个算子、dtype/shape 分开导出 vendor 最小例；不要因含 “MUDNN” 就合并成一个补丁。对真实 fp64 运行期契约不降精度；选择 CPU 参考只是诊断，不自动成为生产回退。

### 11.3 T11：环境、collection、FSDP 与剩余 164 条

| 问题 | 已知事实 | 下一步与完成依据 |
|---|---|---|
| PNG/JPEG（131） | torchvision codec 构建缺失 | 在隔离环境找到与 torch/MUSA ABI 一致且含 libPNG/JPEG 的构建，固定 artifact/hash；先解码本地小图，再跑 processor 原节点。不能直接 `pip install -U torchvision` 拉入另一套 torch |
| fast_vlm（117） | timm 1.0.16 不含 fastvit_mci3 | 查模型注册和依赖源码，选择并锁定已核实版本；先验证离线构造/meta，再原节点。本文未指定未经核实的替代版本 |
| finegrained_fp8 collection | 属性返回 None 与 NVIDIA SM 数字比较 | 单独修准确的 capability 判断/测试平台假设；不返回假的 CUDA compute capability，不以能收集证明 FP8 支持 |
| ggml collection | gguf 版本为 `'N/A'` | 核对发行元数据与模块来源；修安装/合法元数据或上游 probe 契约，不伪造可用版本字符串 |
| 远程账号/网络（9） | gated repo、账号或连接条件 | 有本地合法缓存则用明确 revision 的缓存复现；其他标记外部条件未满足，不能算通过。sacremoses/num2words 已在旧轮补装，不盲目重复 |
| FSDP（2） | 断言 `'cuda:0'` 出现在 `'musa:0'` 中失败 | 原测试保留为平台字符串假设不符；另做真实 shard/参数/optimizer/RNG/恢复设备验收。不能改 Tensor.device 或伪造打印骗过断言 |
| needs_triage（164） | 自动分类无法确认首因 | 每个节点补首因、归属、复现、下一步；不直接写 vendor |

164 条中优先处理影响训练正确性的 checkpoint metadata mismatch、保存/加载前向不一致、非预期 CPU/MUSA 混放；再处理 offload/device-map、量化设备路由、空序列/shape、异常类型等。已看到的签名包括全模型 offload 到磁盘（16）、`max() arg is an empty sequence`（15）、保存/加载前向不一致（8）、checkpoint 重算 metadata 不一致（3）。这些是签名频次，不是新的互斥总数。

checkpoint 诊断需记录 forward/recompute 的 autocast dtype/device、缓存/state 与 RNG，并检查 TE 导入对 `is_autocast_enabled/get_default_device` 的影响；不能关 checkpoint 或忽略 mismatch。环境/测试自身假设与真实适配器回归分别归档。

## 12. coding agent 的实现规则与提交边界

本轮任务不授权通过改上游断言、删除测试、批量新增 skip/xfail 或扩大版本门控来获得绿色结果。生产修复集中在 training-musa-adaptor；runner 修复在报告目录；环境构建单独交付可重现清单。未要求提交时保留 diff，不自行 commit/push。

### 12.1 新补丁的具体接入步骤

1. 先取一个真实失败节点，保存完整异常，建立能区分正确/错误行为的最小回归。明确这是 CPU 契约测试、MUSA 数值测试还是多 rank 验收。
2. 新文件只依赖标准库和本包轻量定义；工厂/安全边界才 import torch、框架、kernel。采用现有 `AttrPatch` / 必要的 `HookPatch`，不新造调度引擎/注册协议。
3. 普通 patch 显式填写 `id/target/replace/version_gates/rationale/strategy/upstream/remove_when`。AttrPatch 工厂不直接写目标，主动拒绝返回 None、异常传播；Hook 拒绝返回 False，失败清理部分副作用，undo 检查所有权。
4. 将模块接入 [patches/transformers/__init__.py](../../src/training_musa_adaptor/patches/transformers/__init__.py)（适用时）和 [patches/__init__.py](../../src/training_musa_adaptor/patches/__init__.py) 的 import、`MODULES`、`SUITES`；`PATCHES/PATCH_SUITES` 由现有机制生成。只 import 文件不代表已经注册。
5. 计算问题不要塞入 `backends/torch_cuda.py` 的设备 Hook；独立 ID 便于禁用与归因。同目标补丁顺序保留语义；不 import 兄弟补丁私有状态建立隐式依赖。
6. 对新目标和版本范围核对上游固定 tag/SHA 的目标及调用方：拟下界、相邻更早版本、区间内发布线、最新拟支持、变化边界两侧。分别记录“源码已核对”和“硬件已测”。当前 `transformers >=5.16,<5.17` / `torch_musa >=2.7,<2.8` 是已有补丁的核查边界，**不能自动复制给所有新补丁**。
7. 为 torch-first、transformers-first、直接 modeling-first 建立实际导入回归。现有 platform 文档已说明直接 modeling-first 可能错过该模型 AttrPatch 时机；新增模型 patch 必须检测实际 `is_applied/report`，不能只证明设备层激活。若边界未覆盖，按导入机制规则解决或明确未支持，不用全局 eager import 扫描补洞。
8. 扩展已有测试，覆盖非 MUSA 透传、位置/关键字参数、错误传播、元数据门控、重复 install/unapply、第三方后写；影响训练时增加真实前后向/optimizer/RNG/恢复验收。
9. 在台账逐 ID 记录维护字段、版本源码证据、设备验收和限制；对用户可见的配置/行为同步 README 与英文入口。本文中的拟议文件名不是已实现 API，也不是最终 patch ID。

### 12.2 每个任务的可审查交付模板

```text
任务：Txx / 具体子项
基线：run、pytest nodeid、XML + case_index、源码/build、实际 import 路径
首因：已确认事实；假设与尚缺的对照单列
修改：文件、目标符号、patch ID、MUSA 触发条件、非 MUSA 行为
版本：tag/SHA → 目标/调用方 → 纳入/排除依据
验证：命令、配置、设备/rank、退出码、完整日志、新 run
结果：passed / failed / collection error / timeout / signal /
      evidence_missing / skipped / deferred_compile / 外部条件未满足
正确性：输出、梯度、optimizer、RNG、checkpoint（适用项）
代价：耗时、显存、CPU 拷贝/同步、首轮 JIT（适用项）
未完成：下一层失败、待厂商项、未覆盖环境和后续复测节点
```

测试已写、mock 通过、全部 skip、最小例可复现、vendor 包已交付是不同里程碑；只有目标行为真实验收通过才能关闭功能项。每次修复前置首因后重新分类原节点，不能用消失的报错签名代替通过。

## 13. 复现与取证命令

以下是供下一轮执行的模板，**本次文档任务没有执行硬件测试或安装/升级包**。设备号、解释器应按实际资源调整；先确认设备可用性。所有 pytest 路径相对 `transformers/`，不要在 `transformers-musa-report/` 下直接运行 `tests/...`。

### 13.1 工作区和静态清单

```bash
export TMA_WORKSPACE=/home/mount/sam.chen/projects/new_ms-swift
export TMA_PY=/usr/bin/python3
cd "$TMA_WORKSPACE"
git -C training-musa-adaptor status --short
git -C training-musa-adaptor log -3 --oneline

# 输出到新分析目录，不覆盖历史 run 或已有 inventory。
export TMA_AUDIT_DIR="$(mktemp -d /tmp/tma-inventory.XXXXXX)"
"$TMA_PY" transformers-musa-report/adaptation-plan/build_inventory.py \
  --output "$TMA_AUDIT_DIR"
```

清单中 `pytest_nodeid` 是可以交给 pytest 的路径形式；原 runner 的 `cases[].nodeid` 是 JUnit classname 形式，不应直接复制运行。`case_index` 为 XML testcase 的从零计数位置，可直接找到完整堆栈。`message` 是摘要，首因分析应读 XML。

按症状精确列出节点，例如提取 fp64：

```bash
cd "$TMA_WORKSPACE"
"$TMA_PY" - fp64 <<'PY'
import json
import sys
from pathlib import Path
wanted = set(sys.argv[1:])
path = Path('transformers-musa-report/adaptation-plan/inventory.jsonl')
for line in path.read_text().splitlines():
    row = json.loads(line)
    if row['group'] in wanted:
        print(row['pytest_nodeid'])
PY
```

读取第一个指定家族的完整失败证据（不要把含凭证的日志全文转发外部）：

```bash
cd "$TMA_WORKSPACE"
"$TMA_PY" - zero_partition_init <<'PY'
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
base = Path('transformers-musa-report')
for line in (base / 'adaptation-plan/inventory.jsonl').read_text().splitlines():
    row = json.loads(line)
    if row['group'] != sys.argv[1]:
        continue
    tc = list(ET.parse(base / row['xml']).iter('testcase'))[row['case_index']]
    exc = tc.find('failure')
    if exc is None:
        exc = tc.find('error')
    print(row['pytest_nodeid'])
    print(exc.text or '')
    break
else:
    raise SystemExit('No matching case')
PY
```

### 13.2 固定实际导入副本

下面命令显式选择相邻 checkout，适配器须已按项目流程安装以提供 backend autoload entry point；仅设置 PYTHONPATH 不能替代 entry point 安装。历史轮主要加载 site-packages，因此新轮先记录来源，不把不同副本的结果混为完全相同基线。

```bash
export PYTHONPATH="$TMA_WORKSPACE/transformers/src:$TMA_WORKSPACE/training-musa-adaptor/src${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_DEVICE_BACKEND_AUTOLOAD=1
export TRAINING_MUSA_ADAPTOR_ENABLED=1
export TRAINING_MUSA_ADAPTOR_AUTOLOAD=1
export TRAINING_MUSA_ADAPTOR_ONLY=
export TRAINING_MUSA_ADAPTOR_DISABLE=
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
cd "$TMA_WORKSPACE/transformers"
MUSA_VISIBLE_DEVICES=0 "$TMA_PY" - <<'PY'
import importlib
import importlib.metadata as md
import sys
print('python:', sys.executable)
for name in ('torch', 'torch_musa', 'torchada', 'transformers', 'training_musa_adaptor'):
    mod = importlib.import_module(name)
    print(name, md.version(name.replace('_', '-')), mod.__file__)
import training_musa_adaptor as tma
print(tma.report())
PY
```

`report()` 在相关目标尚未 import 时可能显示 pending；执行代表模型后再保存一次，并核实预期 patch ID 实际 applied。新补丁 A/B 可在新进程设置 `TRAINING_MUSA_ADAPTOR_DISABLE=<准确ID>`；总开关 `ENABLED=0` 会同时撤掉其他必要修复，不适合默认当作单补丁归因实验。

### 13.3 单节点和单 rank ZeRO

此例选择 deimv2 的非 compile 节点，独立保存日志和退出码。GNU timeout 给人工定点复现设置外层时限；正式批量验收仍用完成 T00 的运行器记录进程组/超时终态。

```bash
cd "$TMA_WORKSPACE/transformers"
export TMA_REPRO_DIR="$(mktemp -d /tmp/tma-deimv2.XXXXXX)"
env -u RANK -u WORLD_SIZE -u LOCAL_RANK -u LOCAL_WORLD_SIZE \
  -u MASTER_ADDR -u MASTER_PORT MUSA_VISIBLE_DEVICES=0 \
  timeout --signal=TERM --kill-after=30s 900s "$TMA_PY" -m pytest \
  tests/models/deimv2/test_modeling_deimv2.py::Deimv2ModelTest::test_all_tensors_are_parameter_or_buffer \
  -q -rA -p no:cacheprovider --timeout=600 --timeout-method=thread \
  --junitxml="$TMA_REPRO_DIR/report.xml" \
  >"$TMA_REPRO_DIR/stdout.log" 2>"$TMA_REPRO_DIR/stderr.log"
TMA_REPRO_RC=$?
printf '%s\n' "$TMA_REPRO_RC" > "$TMA_REPRO_DIR/returncode.txt"
```

下面 **29651 是示例**；实际执行前由 T00 的分配器预留空闲端口，限定一个单 rank ZeRO 用例，不能直接拿它启动多 rank 套件：

```bash
cd "$TMA_WORKSPACE/transformers"
export TMA_ZERO_DIR="$(mktemp -d /tmp/tma-zero.XXXXXX)"
MUSA_VISIBLE_DEVICES=0 RANK=0 WORLD_SIZE=1 LOCAL_RANK=0 LOCAL_WORLD_SIZE=1 \
  MASTER_ADDR=127.0.0.1 MASTER_PORT=29651 \
  timeout --signal=TERM --kill-after=30s 900s "$TMA_PY" -m pytest \
  tests/models/albert/test_modeling_albert.py::AlbertModelTest::test_resize_tokens_embeddings_with_deepspeed \
  -q -rA -p no:cacheprovider --timeout=600 --timeout-method=thread \
  --junitxml="$TMA_ZERO_DIR/report.xml" \
  >"$TMA_ZERO_DIR/stdout.log" 2>"$TMA_ZERO_DIR/stderr.log"
TMA_ZERO_RC=$?
printf '%s\n' "$TMA_ZERO_RC" > "$TMA_ZERO_DIR/returncode.txt"
```

先跑修复前后同一节点，再从 inventory 导出同组其他节点；不要一开始重新跑 161,002 条。上例没有强行筛掉其他隐含根因：首因变了就重新登记。

### 13.4 多卡与适配器回归

DDP 示例由测试自己启动子进程；依赖 T00 的资源隔离和 T06 的 backend 验证。先两卡，按已建立的节点覆盖矩阵再扩到八卡。

```bash
cd "$TMA_WORKSPACE/transformers"
export TMA_DDP_DIR="$(mktemp -d /tmp/tma-ddp.XXXXXX)"
env -u RANK -u WORLD_SIZE -u LOCAL_RANK -u LOCAL_WORLD_SIZE \
  -u MASTER_ADDR -u MASTER_PORT MUSA_VISIBLE_DEVICES=0,1 RUN_SLOW=1 \
  timeout --signal=TERM --kill-after=30s 7500s "$TMA_PY" -m pytest \
  tests/trainer/distributed/test_trainer_distributed_ddp.py \
  -q -rA -p no:cacheprovider --timeout=1800 --timeout-method=thread \
  --junitxml="$TMA_DDP_DIR/report.xml" \
  >"$TMA_DDP_DIR/stdout.log" 2>"$TMA_DDP_DIR/stderr.log"
TMA_DDP_RC=$?
printf '%s\n' "$TMA_DDP_RC" > "$TMA_DDP_DIR/returncode.txt"
```

适配器开发用以下既有入口，并加上本任务新增/受影响测试。纯文档改动只核对链接和命令，不需要执行这些测试：

```bash
cd "$TMA_WORKSPACE/training-musa-adaptor"
TORCH_DEVICE_BACKEND_AUTOLOAD=0 "$TMA_PY" -m pytest \
  tests/test_torch_ops.py tests/test_flash_attention_probes.py \
  tests/test_deepspeed.py tests/test_ledger.py \
  -q -p no:cacheprovider
bash scripts/ci/quick-check.sh
git diff --check
```

这些测试中可能存在设备路径，不凭文件名认为全部 CPU；先读 fixture 与环境条件。修改公共引擎/导入/配置才按 AGENTS 扩大对应机制测试。代码交付执行适用的 `scripts/ci/pre-push.sh`，它会 lint + 收集整个 tests，并不保证只是轻量单元测试。硬件资源和长测范围须如实登记。

最终全量要在 T00 修复后的新 run 上执行：先单节点 → 同根因节点/相关已通过节点 → 单卡文件 → 相关 2/8 卡节点 → 固定快照汇总。暂缓的 compile 节点在 selection manifest 单列，不通过临时修改上游测试跳过；不能直接照搬旧 `sweep.py --use-last`。

## 14. 原始症状索引

下表与 `inventory.jsonl` 的 `group` 字段一一对应，便于 agent 批量取节点。除 `deferred_compile` 外各行合计 3,149；跨行文件数有重叠，不能相加当独立文件数。

| group | 节点 | 文件 | 任务 |
|---|---:|---:|---|
| `sdpa_math_kernel` | 534 | 16 | T02 |
| `deferred_compile` | 477 | 170 | 暂缓 |
| `numeric_nonfinite` | 443 | 164 | T02 |
| `rendezvous_port` | 292 | 148 | T00 |
| `fp64` | 281 | 7 | T03 |
| `zero_partition_init` | 229 | 107 | T04 |
| `fa_hub_http_header` | 191 | 187 | T01 |
| `needs_triage` | 164 | 79 | T11 |
| `image_codec_build` | 131 | 42 | T11 |
| `zero_batch_config` | 122 | 61 | T04 |
| `timm_fastvit` | 117 | 1 | T11 |
| `sdpa_flash_kernel` | 100 | 9 | T02 |
| `meta_device_mismatch` | 92 | 1 | T08 |
| `granite_projector_shape` | 79 | 2 | T08 |
| `moe_deterministic_histc` | 77 | 1 | T07 |
| `fla_kda_jit` | 76 | 1 | T10 |
| `long_replicate_pad` | 28 | 1 | T07 |
| `vit_mae_sort` | 25 | 1 | T07 |
| `other_device_kernel` | 23 | 9 | T10 |
| `ibert_round` | 18 | 1 | T07 |
| `deepspeed_extension_build` | 18 | 1 | T09 |
| `deepspeed_fp16_probe` | 18 | 1 | T09 |
| `dtensor_shard_api` | 17 | 2 | T05 |
| `fa_loader_callable` | 16 | 14 | T01 |
| `integer_log_promotion` | 13 | 6 | T07 |
| `meta_item` | 12 | 4 | T08 |
| `environment_other` | 9 | 5 | T11 |
| `numeric_finite_mismatch` | 9 | 9 | T02 |
| `device_mesh_backend` | 6 | 1 | T06 |
| `deepspeed_warmup` | 5 | 1 | T09 |
| `collection_quantization` | 2 | 2 | T00/T11 |
| `fsdp_device_assertion` | 2 | 1 | T11 |

## 15. 本次文档工作的验证边界

本次执行了只读日志重聚合、JUnit/JSON 计数对账、失败节点唯一性检查、代表性完整堆栈与源码调用链核对，并抽查关键安装源码与 checkout 的一致性。现有分析资产未覆盖，原始 run 未修改。没有运行新的 MUSA 算子/训练/多卡测试，没有安装或升级环境，没有实现本文拟议生产补丁。文中的修复方向须按对应任务先建立回归，再实施和验收。
