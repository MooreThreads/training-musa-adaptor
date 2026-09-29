# Transformers MUSA 下一轮适配修复规划（2026-09-29）

本计划基于上一轮 [模型/ZeRO 续轮](TRANSFORMERS_MODEL_ZERO_ROUND_2026-09-28.md) 的最终证据，以及 [本地 kernel 评估](TRANSFORMERS_LOCAL_KERNEL_ASSESSMENT_2026-09-28.md)。

当前基线：Transformers 5.16.1、torch 2.7.1、torch_musa 2.7.1、DeepSpeed 0.19.7、8×MTT S5000。torch.compile/inductor 的 477 个节点继续暂缓。上一轮覆盖 562 个待关闭节点，477 通过、84 失败、1 上游 skip；范围内累计关闭 2,230，剩余 919（542 未复测、359 失败、17 skip、1 timeout）。当前工作区保留未提交修改，下一轮不得 reset、clean 或覆盖已有证据。

## 1. 目标和排序

优先级按“能否用一个可审计的局部契约关闭真实失败、验证是否可控、是否会影响训练正确性”排序：

| 阶段 | 目标 | 预计关闭量 | 是否立即写生产 patch |
| --- | --- | ---: | --- |
| P0 | resize bias/tied 状态、嵌套 gather 唯一所有权、无外层 Init 的配置分类 | 约 20–35 | 是，先做源码审计和最小复现 |
| P1 | Math/Flash attention 的首处分歧和 TE unfused 完整 mask 语义 | 约 10–30 | 只对契约明确的 singleton/shape 写 patch |
| P2 | meta.item、IBERT Round、剩余 fp64/非有限模型算子 | 约 20–40 | 每个模型一个独立 ID，不做全局算子替换 |
| P3 | KDA backward 编译候选、FA2 cache/Hub、FusedAdam/fp16/warmup | 能力型工作项 | 先工具链和候选实验，再决定生产 patch |
| E | timm、图像 codec、GGUF/FP8、外部凭证 | 环境/依赖节点 | 不通过适配 patch 虚构能力 |

每个阶段都必须保留：输入 shape/dtype/stride/device、源码 tag/SHA、patch 前后异常、CPU/独立参考、前后向和 checkpoint 结果。一个模型通过不代表同组全关闭。

## 2. P0：ZeRO resize 和初始化协议

### P0.1 先修 resize bias/tied 状态

剩余 7 条明确是 `new_lm_head.bias` 与旧 bias 分片 shape 不一致（Longformer 109/99、Albert 42/32 等），另有 DiffusionGemma 的新词表数量断言。调用链是：

`PreTrainedModel.resize_token_embeddings` → `_resize_token_embeddings` → `_get_resized_lm_head` → `_copy_lm_head_original_to_resized` → `_tie_or_clone_weights/_adjust_bias` → DeepSpeed 参数元数据。

先建立只读诊断：在每次 resize 前后记录 `weight.shape`、`bias.shape`、`ds_shape`、`ds_numel`、`ds_id`、`ds_status`、`data_ptr`、tied 参数名称和 `num_embeddings/out_features`。比较：

1. 第一次扩容；
2. `pad_to_multiple_of` 扩容；
3. 再缩小；
4. untied output head；
5. tied input/output head；
6. 两 rank gather 后的值和分片状态。

候选 patch 只能放在 `_copy_lm_head_original_to_resized` 或 `_adjust_bias` 的 MUSA+ZeRO 边界：

- 新 bias 必须按新 head 的真实行数创建/重建，并同步 DS 元数据；
- 复制旧 bias 只按实际旧行数复制，新增行由原始初始化语义生成；
- 所有 tied references 在 weight/bias 更新后重新绑定；
- 保留 CPU、非 ZeRO、量化模型和参数 subclass 原路径。

禁止用 `min(old,new)` 截断复制来隐藏状态不同步，禁止给 bias 填零后跳过初始化，禁止修改上游 resize 断言。

最低验收：Longformer、Albert、Data2Vec、Jina、DiffusionGemma 各一条原始节点；扩容/缩容连续操作；bias/weight 数值；两 rank；optimizer state；新进程 checkpoint 恢复。

### P0.2 处理嵌套 GatheredParameters 重叠

SEW、PatchTST、HuBERT 等 4 条失败说明模型自己的 `_init_weights` 已经 gather 参数，而通用 `_initialize_weights` 又对相同参数进入 `GatheredParameters`。DeepSpeed 明确禁止嵌套重叠。

不要通过本地 `ds_status` 或 `numel()==0` 跳过 collective。候选方案按优先顺序：

1. 在进入通用 gather 前检测参数的 DeepSpeed gathered-context depth；若参数已经在当前 rank 的外层 gather 中，只把它从本次 gather 列表排除；
2. 保留模块中其他尚未 gather 的参数，按参数 ID 去重；
3. 如果 DS 版本没有稳定公开 depth 属性，则把模型自有 gather 识别为“协议所有者”，为该模型方法建立独立 patch，而不是读取私有状态猜测。

每个 rank 必须得到相同的参数集合和 context 顺序。需要对照 DS 0.19.0/0.19.6/0.19.7 的 `GatheredParameters.__enter__` 重叠检查，不扩大到任意未来版本。

最低验收：SEW、PatchTST、HuBERT 原始节点；异常退出后所有参数回到 `NOT_AVAILABLE`/正确 partition；两 rank 初始化、前向、反向、checkpoint。

### P0.3 区分“外层 Init 缺失”和“stage-only 检测配置”

剩余 17 条 batch assertion 主要来自 CohereASR/Idefics3 等测试自身没有进入外层 `zero.Init`，而不是嵌套 AutoModel。当前 patch 已正确复用真实外层 Init；下一轮不能把所有 stage-only 配置都自动放行。

增加只读分类探针：

- `partition_parameters.zero_init_context`；
- `top_level_context` 是否存在以及 device；
- HF `_is_ds_init_called`；
- `HfDeepSpeedConfig` 是否只是测试检测对象；
- 调用栈是否来自 `AutoModel.from_config` 嵌套构造；
- config 是否包含 batch 三元组。

只有“外层 Init 已激活 + 嵌套模型构造”才可复用外层。没有外层 Init 的 stage-only 测试继续让 DeepSpeed 原始 batch 校验失败，并在报告中归为配置/测试前置。这样可以关闭真正嵌套错误，同时不伪造训练配置。

### P0.4 处理空 shape/fan-in/fan-out 子参数

剩余约 29 条 `fan_in/fan_out` 和多个空 shape 错误不能再加通用 gather。按实际父模块读取的字段建立模型局部变体：

- 先捕获父 initializer 读取的属性路径；
- gather 这些明确子参数，委托原函数；
- 若原函数已有自己的 gather，走 P0.2 的唯一所有权逻辑；
- 保存原始 dtype、bias、padding row、RNG 和 parameter identity。

优先顺序：Cohere2Vision、T5Gemma2、DAB-DETR、Mamba、RT-DETR、PP-DocLayout、Mask2Former、OneFormer、Lw-DETR。每两个模型形成一个独立 ID，不建立按异常字符串路由的通用补丁。

## 3. P1：attention 数值和 mask

### P1.1 Math SDPA 59 个 MuDNN 错误

先选 BLIP2、AXK1、DeepSeek V3 三个代表。记录 Q/K/V shape、head dim、mask dtype/stride、`is_causal`、dropout、scale、backend flags、全屏蔽行和非有限值。

TE unfused 已验证单 token、decode、dropout；全屏蔽行仍与 SDPA 零输出不一致。因此候选 patch 只允许在以下条件同时成立时接管：

- plain MUSA Tensor；
- Math backend 明确被请求/选择；
- mask 能规范化为 TE 的 True=blocked 语义；
- causal 对齐方向已证明；
- 全屏蔽行显式置零；
- dropout/RNG、GQA、NaN/Inf 和 backward 逐项对照通过。

不把 explicit Flash 或用户 force 改成 unfused，不在 kernel 异常后重跑另一实现，不全局禁用 muDNN Math。

最低验收：独立 CPU fp64 输出/梯度、TE unfused 对照、全屏蔽和非有限输入、checkpoint/dropout、至少3个原始模型节点。

### P1.2 Flash 100 和 FA2 剩余 11

分组处理：

- head dim 不在 MATE 窗口：先测 mixed QK/V、补零 scale 和 backward；没有独立证据不扩大 4/8/16/32/64/128 窗口；
- Bark：只处理 BHSD cache 存储和 decode 拼接，不能在 DynamicCache 全局改维度；
- Kosmos2.5：保存 cached continue 与 full forward 的首个 Q/K/V/mask 分歧，不提高 tolerance；
- GraniteSWA/GPT-OSS：FA3 Hub build/trust 问题仍是外部 kernel 供应，不由普通 FA2 bridge 截获；
- NemotronH：使用已验证 deterministic MoE counts，重新运行其 FA2 节点。

每个分组都要单独记录实现 slot、cache/page table、dropout/window/sink 参数，不能把 MATE 的 dense 通过推广为 paged 或 FA3 支持。

### P1.3 Numeric nonfinite/finites

Parakeet、PE AudioVideo、Qwen4Exp、DeepSeek V3、LightGlue 逐项做首处分歧捕获：

1. 输入是否已经含 NaN/Inf；
2. mask 是否全屏蔽；
3. softmax 前 logits；
4. norm/exp 后；
5. cache/position ids；
6. CPU fp64、MUSA fp32、半精度三路对照。

只有确认是单一 MUSA operator 契约时才写 patch；不得 `nan_to_num`、降低精度、关闭 determinism 或改上游容差。

## 4. P2：局部模型算子

按成本从低到高：

1. **IBERT Round 18**：固定 `FixedPointMul` 的 no-grad round 路径；CPU double 参考仅用于验证，长期需 MUSA integer/double kernel。保留 STE backward、identity 分支和 scaling factor 设备。
2. **meta.item 12**：只修 timm EVA 的 drop-path 常量日程，在 CPU/Python 生成 `.item()`，不把整个 EVA 构造放 CPU。
3. **other_device_kernel 23**：Zaya mask、OneFormer exp、SynthID softmax、PatchTST BN backward，各自捕获 layout/stride/dtype；先写独立参考，不共享一个“算子失败 fallback”。
4. **needs_triage 161**：优先 checkpoint metadata mismatch、RoPE device、明确的 load/offload shape；NVIDIA FP8/DeepGEMM、MXFP4/NVFP4、torch.export 前置保持单独分类。

每个模型只增加一个 patch ID 和一个最小回归；若只是依赖/测试缺失，不写生产 patch。

## 5. P3：工具链和环境

### P3.1 KDA backward

当前只剩6条：5条 index 修复后的旧快照节点、1条在 `chunk_kda_bwd_kernel_wy_dqkg_fused` autotune/MUSA codegen 600s timeout。下一步：

- 冻结一个失败输入和 autotune metadata；
- 导出 IR，分别测试 BK/BV、warps、stages 候选；
- 给每个候选单独编译超时和 `MUBIN_SAVE_PATH`；
- 先证明前向/反向数值与 state/gate/beta 梯度，再考虑 MUSA-specific config；
- 不把反向替换为前向、不禁用梯度、不归到 compile/inductor 暂缓。

### P3.2 DeepSpeed

- fused_adam：独立 MUSA builder、ABI/cache identity、master weights、Adam moments、offload；不能把 torch Adam 当成 fused_adam 通过。
- fp16 probe：只修 MUSA accelerator capability 查询，随后验证 loss scaling、overflow/skip、checkpoint；放行 probe 不等于 kernel 构建成功。
- warmup=0：定义零 warmup 的 state/resume 数学语义；不能把0改成1/2。

### P3.3 timm/codec/metadata

- `fastvit_mci3`：维护真实架构/权重映射或升级依赖，不能别名到另一模型。
- PNG/JPEG：优先修 torchvision 构建；若后备解码，逐项对照 RGB/RGBA/灰度/16bit、EXIF、CHW/dtype 和错误。
- GGUF `N/A`：先修发行元数据；未知版本不猜成足够新。
- FP8 collection：返回真实 MUSA capability，不伪造 SM89/SM90。

## 6. 每个 patch 的固定交付模板

1. 原始 nodeid、第一处异常和最小复现；
2. 目标函数/调用者、Transformers/DS tag 和 SHA；
3. patch ID、触发 metadata、非触发路径；
4. CPU/独立参考与前反向契约；
5. exception/rollback/第三方所有权；
6. 单元门控和 ONLY/DISABLE 测试；
7. 单卡真实模型节点；
8. 两 rank/新进程 checkpoint（涉及参数、通信或 RNG 时）；
9. 性能代价和未测范围；
10. PATCH_LEDGER、英文入口和日期归档同步。

下一轮推荐执行顺序：**P0.1 resize bias → P0.2 nested gather → P0.3 stage-only 分类 → P1.1 TE Math singleton → P2 IBERT/meta.item → P3 KDA/DeepSpeed builder**。每完成一条路线后先生成新 source snapshot 和节点结果，再开始下一条，避免把不同快照的通过数混为同一轮。
