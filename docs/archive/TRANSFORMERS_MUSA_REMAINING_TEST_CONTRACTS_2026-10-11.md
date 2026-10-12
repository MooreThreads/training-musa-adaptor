# 剩余 kernel 测试契约复审

本轮核对 2026-09-29 原失败清单中的三个 kernel 节点。它们在当前源码的 CPU 上、未启用 kernel 计算补丁时仍以相同断言失败，因此不能通过新增 MUSA 计算 patch 来关闭。原 JUnit 仍记 failed，不改成 passed 或 skip。

| 原测试 | 当前源码与失败原因 | 修复归属 |
|---|---|---|
| `TestKernelUtilities.test_lazy_load_kernel_success_and_cache` | 请求 `causal-conv1d`，但 `_HUB_KERNEL_MAPPING` 已没有该键。上游先返回 None，不调用测试替换的 get_kernel；当前 adaptor 未包装 lazy_load_kernel。 | 测试应选当前存在的注册项或显式构造其测试映射；不能向生产映射加入过时仓库来满足断言。 |
| `FinegrainedFp8ForwardTest.test_linear_forwards_activation_scale_and_ignores_deprecated_output_dtype` | 装饰器配置 `version="v5.16"`，默认 `warn_if_greater_or_equal_version=False`；当前 5.16.1 已停止发出该 FutureWarning。 | 测试的版本期望需与装饰器策略一致；不在 MUSA patch 中伪造警告。 |
| `DeepGemmForwardTest.test_linear_adds_bias_and_ignores_deprecated_output_dtype` | 同一 output_dtype 弃用警告策略；CPU 上也不触发 FutureWarning。 | 同上，不能作为 vendor GEMM 缺失的证据。 |

## 实际验证与限制

固定源码 `transformers@93c8b7b485963a10800c91f55304db6be211c2bd`，显式 PYTHONPATH 指向相邻 `transformers/src`、`TRANSFORMERS_TEST_DEVICE=cpu`。最终 pytest 退出码 1，三个节点均 failed，错误与先前 MUSA 观察相同。

完全关闭 adaptor 的首次测试没有完成收集：首次误选已安装副本，指定源码后仍遇到 vendor TransformerEngine 的 `RuntimeError: dictionary changed size during iteration`，经 LazyModule 包装为 `is_clearml_available` 导入错误。这两个退出码 4 的尝试不能计作原测试复现。

最终对照只允许 `TRAINING_MUSA_ADAPTOR_ONLY=torch.cuda.compat-layer,megatron.te.utils-module.safe-seed`，用于平台别名和已知 TE 导入保护，未启用 FP8、DeepGEMM padding、Hub User-Agent 或任何其它计算补丁。因此这是“保留最小导入保护的 CPU 对照”，不是“完全无适配器环境”的证据。

原始日志、JUnit、运行条件与源码 SHA256 位于相邻报告仓库 `development/20261011-stale-kernel-tests/`：`cpu-import-only.log`、`cpu-import-only.xml`、`evidence.json`。测试源码未修改，未添加 skip/xfail 或更改断言。

## 其它待复核项

CSM 的 `test_resize_embeddings_untied=False` 遮蔽了基类同名方法；RoPE 部分测试在 CPU 构造参考，却将运行输入或比较式的另一个操作数放到 `torch_device`。这些目前仅有源码与历史 JUnit 证据，本轮没有完成新的独立设备复跑，不能扩大为“全部剩余失败都是测试问题”。

当前跨轮观察清单仍有 100 failed、915 passed、3 skipped、1 not-observed；该统计是不同源码快照的最近观察，不是当前提交完整验收。本次仅细化三个节点的修复归属，不改变其结果或缩减全量适配目标。真实模型数值失败、grouped/batched FP8 和其它未验证项继续保留。

## 当前提交上的两个模型节点复跑

冻结当前适配源码后，原始 ESM packing 和 Kosmos2.5 续算节点各执行一次，均 failed（0 skipped）。证据在相邻报告 `development/20261011-model-numerics/current/`，runner 正常结束不代表子测试通过。

- ESM 原测试使用 `config.attn_implementation = "flash_attention_2"`，而模型实际读取 `_attn_implementation`。构造探针实测 public 属性仍为 FA2、内部值从 None 变为 `sdpa`；同样的配置赋值并未选择 FA2。原测试的 95/96 元素不匹配、最大差 1.421875，不能直接归因于 FA2 kernel。
- Kosmos 原测试手动 forward 传入 `arange(length)` 的零基位置；模型的默认 PositionEmbedding 从 `padding_idx + 1` 开始计算并处理 padding。`prepare_inputs_for_generation` 明确移除 position_ids，交给位置层按缓存长度重算。两条被比较的路径采用不同位置契约；本轮原节点最大差 0.31005859375，537/594 元素不匹配。当前证据是源码与原始失败复跑，尚未对齐位置约定做独立全模型验证，不能将其记作数值修复完成。

没有为此将任意 public config 属性强制别名到内部 backend，也没有覆盖用户手动传入的位置。这些修改会改变模型行为，不能仅为满足旧测试而引入。

独立 ESM 探针 `development/20261011-model-numerics/esm_explicit_fa2.py` 通过 `EsmConfig(..., attn_implementation="flash_attention_2")` 正确设置后端，使用固定 3/4 token 两序列、BF16、2 层/4 头/hidden=32，实测内部 backend 为 FA2，batched/packed 最大差为 0、原 1e-5 容差通过。退出码 0，日志 `esm_explicit_fa2.log`。这是单个固定输入配置的独立验证，不替代原失败节点，也不代表其它 ESM 配置或训练均通过。

本轮没有新增生产补丁；保留所有原失败结果，避免以改写 backend、警告或位置语义掩盖测试契约差异。Kosmos 的独立位置对齐结果见下一节；真正缺失的 vendor 算子与 grouped/batched 专家路径仍需继续处理。

## Kosmos 独立位置对齐验证

后续 `kosmos_aligned_positions.py` 在同一固定模型权重上比较无 padding、左 padding、内部 padding 三种输入。实际 text backend 为 `flash_attention_2`，dtype=BF16，batch=6、prompt=7、hidden=32、2 层/4 头；模型 pad_token_id=1，沿用原测试的两步 greedy generate 参数和 BF16 epsilon 容差。

每种输入各比较三条手动路径：原测试的零基位置、按模型 `create_position_ids_from_input_ids` 生成的位置、完全不传位置让模型自行生成。对齐位置与隐式位置的 6 个比较，logits 最大绝对误差均为 0，首 token 相同；零基位置的 3 个比较均失败，最大误差分别为 0.212890625、0.2216796875、0.2216796875，首 token 也不同。

这补齐了“原两路使用不同位置约定”的独立数值证据。没有改写原测试、生成逻辑或用户 position_ids；原节点仍保持 failed。该验证不涵盖带图像输入、所有尺寸和训练。

首次探针用 expand 生成非连续位置，触发上游 position_ids.view 的布局错误；已改为原测试同样的 repeat 连续布局后完成实验，未据此增加旁路补丁。证据为相邻报告 `development/20261011-model-numerics/kosmos_aligned_positions-r2.log`、`kosmos-aligned-result.json`；首次失败日志保留。

## QKV / RoPE / FP8 转换节点复审（2026-10-12）

在 adaptor `7ea86b7`、Transformers `93c8b7b485963a10800c91f55304db6be211c2bd` 上冻结源码复跑
`tests/utils/test_core_model_loading.py::TestConvertAndLoadStateDict::test_qkv_chunk_rope_permute_with_fp8_quantization`：
**1 failed，0 skipped**。没有修改上游测试、转换参数或断言。最外层缺失四个权重键的断言隐藏了
`loading_info.conversion_errors` 中真正的首个异常：`PermuteForRope()` 的
`permute_layer_names=None` 被当前 `convert()` 直接迭代，触发 `TypeError`，整组转换随后被跳过。
该错误发生在 FP8 量化前，不能归因于 MUSA FP8 kernel 缺失。

保留最小导入兼容的 CPU 对照（ONLY 为 `torch.cuda.compat-layer,megatron.te.utils-module.safe-seed`）
复现同一首个异常；不是完全关闭 adaptor 的基线。独立调用 Fp8Quantize 还确认测试桩的
`SimpleNamespace(weight_block_size=...)` 缺少当前必需的 `scale_fmt`，在 CPU/MUSA 均抛
AttributeError；正式 `FineGrainedFP8Config` 默认 `scale_fmt="float"`，相同输入两端可量化。
源码还显示原测试使用旧的 `Fp8Dequantize(block_size=...)` 和带 `model.` 前缀的 state_dict 键；
这些后续语句尚未被原测试执行，不能声称已逐项动态验证。

独立 `valid_contract.py` 使用当前 API，显式指定仅 Q/K 做 RoPE，V 保持原值，采用 2 头、
每头 4 维、输入维度 4、块大小 (4,4)、FP32、固定 arange 输入。CPU/MUSA 的 QKV 拆分与
RoPE 输出通过手写行索引参考；FP8 权重原始字节、FP32 scale、反量化结果两端逐位相同；
反量化另与解码权重乘独立扩展的 scale 网格零容差比较通过。脚本退出码 0。
这是局部转换契约对照，不是原用例通过、完整模型加载或训练验收。

修复归属：上游测试需明确 RoPE 目标层，使用完整量化配置、当前反量化 API 和实际模型键名；
生产 PermuteForRope 的可选参数默认值与实现不一致也应由上游明确语义，不能在 MUSA patch 中
猜测 None 表示全部层或仅 Q/K。本轮不为使旧测试变绿而注入默认字段或改写权重键。

证据位于相邻报告 checkout `development/20261012-fp8-conversion-contract/`：冻结复跑的
`current/`、`diagnose.py` / `diagnose.log`、`minimal.log`、`valid_contract.py` /
`valid_contract.log`、含源码哈希的 `evidence.json`。原节点仍保持 failed，整体目标未完成。

## 十一个原始节点复测与数值定位（2026-10-12）

在 adaptor `7ea86b7` 冻结源码上，针对尚未关闭的 generation heuristic、GPT-OSS flash 自动选择、
TipsV2-DPT missing keys、TVP 后端一致性，以及 audio classification / fill-mask / image feature
extraction / image segmentation / keypoint matching（两个）/ zero-shot detection 共 11 个原节点复跑：
**11 failed，0 skipped**。这不是全量验收；没有修改原测试和容差，也不能说明所有数值失败同源。
日志和逐节点错误已保存到相邻报告 `development/20261012-numerical-recheck/current/` 与
`original-results.json`。

### CPU 对照的有效性限制

- 首次 `cpu-reference/` 虽设置 `TRANSFORMERS_TEST_DEVICE=cpu`，但原 pipeline 不传 device 时仍自动
  选择可用 MUSA；`run_selected.py` 还清除了传入的 ONLY。该轮不能称为最小补丁 CPU 基线。
- 之后设置 `MUSA_VISIBLE_DEVICES=-1`，已验证 device_count=0，Transformers MUSA/CUDA available
  均为 False。直接 pytest 与 torch-first 两次均在 conftest 收集时报错，退出码 4。
- 显式导入追踪确认根因：PEFT 可选 TE 探测导入厂商 TransformerEngine，后者的
  `transformer_engine.musa.patch_after_import_torch()` 直接调用 `torch.musa.current_device()`，
  因无卡抛 `RuntimeError: No MUSA GPUs are available`。因此两次收集失败没有证明原测试的 CPU 结果。
- 有效独立对照最终采用公开的 `pipeline(..., device="cpu")` 与 `device="musa:0"`，同时检查
  pipeline.device 和模型参数实际设备；保留可见 MUSA 以满足本环境 TE 的导入要求。
  这不是完全无 adaptor 环境，也不是原测试入口通过。

### Audio classification：常量输入的 CPU 残差被放大

模型 `anton-l/wav2vec2-random-tiny-classifier`，checkpoint revision
`2838dc51b12ea6e9fb854049d46137561ebf0c03`，原输入 `np.ones(8000)`。
显式 CPU pipeline 的前四名及四位小数分数符合原测试的 PT2 预期；MUSA 返回均匀的 1/12 概率。
按标签对齐后的最大概率差为 0.0011661499738693237，不能仅据此认定 vendor 算子错误。

用同一已加载模型先 CPU 后 MUSA、同一预处理输入逐叶模块记录：第一处分歧为
`wav2vec2.feature_extractor.conv_layers.0.layer_norm`，类型 GroupNorm，shape=(1,32,25)。
卷积输出两端逐位相同，每通道空间范围为零。独立 FP64 中心化、方差和 affine 公式结果为精确零；
MUSA 也为零，而 CPU GroupNorm 最大残差为 2.9651244403794408e-5。该残差经过多层归一化后放大，
最终 CPU logits 最大绝对值约 0.0167，MUSA logits 为零。

同一层另测斜坡与正弦两种非恒定输入，CPU/MUSA 卷积仍逐位相同；GroupNorm 相对独立 FP64 参考：

| 输入 | CPU 最大误差 | MUSA 最大误差 |
|---|---:|---:|
| 常量 | 2.9651e-5 | 0 |
| 斜坡 | 2.0783e-7 | 2.4613e-7 |
| 正弦 | 1.4349e-7 | 2.3747e-7 |

因此本例不应通过 MUSA patch 复制 CPU 的退化输入残差。原用例仍 failed；后续应向上游建议用
非恒定音频及独立参考检验模型，不修改当前测试制造通过。上述三输入局部前向验证不证明所有
GroupNorm 形状、梯度或完整音频模型均兼容。此前进度中“真实 MUSA 数值问题”的初步判断，
由这次独立参考证据修正为“真实跨设备输出差异，首处分歧不支持 MUSA 算子错误归因”。

证据：`explicit_cpu_musa.py/json/log`、`audio_trace.py`、`audio-trace.json/log`、
`audio_groupnorm.py`、`audio-groupnorm.json/log`，三程序均退出码 0。

### Keypoint matching：固定首项坐标在 CPU 上也已不成立

使用原数据集前两张图、threshold=0，以及模型 `magic-leap-community/superglue_outdoor` revision
`f4041f88aa6789c46558efaafc98316c6b58a382`。CPU 和 MUSA 都输出 272 组匹配，坐标集合完全相同；
两端第一组均为 (592,387) → (357,366)，分数均为 0.9905539155006409。原测试期待的
(698,469) → (434,440) 当前在两端均排第二，分数均为 0.990545928478241。

完整列表有 4 个排名位置不同，按坐标对齐的最大分数差为 0.00017815828323364258。
不能称为整个输出逐位相同；但原始“首项 x=698”的失败并非 MUSA 特有。这里只验证了第一对图像，
不能据此关闭 multiple_pairs 的其它图像对。证据：`keypoint-comparison.json` 和完整显式设备对照输出。

### 其它节点的下一步

GPT-OSS 测试在直接调用 `kernels.get_kernel(expected_kernel)` 时即因未提供 version/revision 失败，
尚未进入模型自动修正；不能随意选择 revision 或将无 sinks 能力的实现注册为 vLLM FA3。
TipsV2-DPT 的新加载日志显示主干 hidden_size 从 checkpoint 的 16 变成默认 768：测试保存的是
base_model 的 vision 配置，再按 DPT 复合配置读取，需进一步核对配置转换契约与上游多版本实现，
不能用 ignore_mismatched_sizes 丢弃权重。其余本轮原节点继续保留失败，不据局部对照扩大归因。

## TipsV2-DPT：裸主干 checkpoint 与复合配置（2026-10-12）

进一步核查上一节的 hidden_size 16→768 问题：原测试调用 `model.base_model.save_pretrained`，
实际保存 `tipsv2_vision_model` 配置，含 hidden_size=16，但不含 DPT 的 backbone_config、neck_hidden_sizes
或各任务头配置。随后 `Tipsv2DptConfig.from_pretrained` 读取该裸配置，并不会自动把根配置包进
backbone_config；`consolidate_backbone_kwargs_to_config` 据此创建默认的 768 维、12 层主干。
因此不应把该失败当成权重传输或 MUSA kernel 错误，也不能用 ignore_mismatched_sizes 丢弃权重。

核对本地固定 tags v5.15.1、v5.16.0、v5.16.1、v5.17.0，Tipsv2DptConfig、Tipsv2VisionConfig、
consolidate_backbone_kwargs_to_config、load_backbone 和 PreTrainedConfig.from_pretrained 的对应 AST
分别在四版一致。具体 commit 和源码 SHA256 见相邻报告
`development/20261012-tipsv2-loading/source-audit.json`。这证明所审计版本没有不同的配置装载逻辑，
不代表四个版本均做了设备测试。

独立程序 `probe.py` 使用与原测试相同的小模型配置，在 `/dev/shm` 自有临时目录保存裸主干，
然后显式调用 `ModelClass.from_pretrained(path, config=完整DPT配置, output_loading_info=True)`。
四类模型都确认实际 hidden_size 保持 16；每类 44 个主干张量与保存前逐位相同，unexpected_keys
和 mismatched_keys 为空，missing_keys 仅包含新建的任务头参数。没有修改原测试或生产加载器。

| 模型 | 新建头缺失键数 | CPU/MUSA 输出最大绝对误差 |
|---|---:|---|
| Tipsv2DptForDensePrediction | 84 | depth 1.0109e-4；normals 3.0518e-5；segmentation 3.4332e-5 |
| Tipsv2DptForDepthEstimation | 28 | depth 8.5831e-6 |
| Tipsv2DptForNormalEstimation | 28 | normals 2.6703e-5 |
| Tipsv2DptForSemanticSegmentation | 28 | logits 2.3842e-5 |

数值验证使用同一模型先 CPU 后 MUSA、eval/no_grad、FP32、固定 linspace 输入 (4,3,28,28)，
hidden_size=16、2 层/4 头、neck=[4,8]、fusion=8。六组输出均通过预先指定的
`torch.testing.assert_close(atol=1e-4, rtol=1e-4)`；DensePrediction depth 的最大绝对误差略大于
atol，仍满足含相对项的逐元素界限，不能写成所有绝对误差小于 1e-4。
程序退出码 0，详情见同目录 `probe.log`、`result.json`。这不是训练、新进程恢复或全部输入验证。

结论与下一步：对于从裸主干初始化 DPT 任务模型，应由调用者提供完整的 DPT 配置；测试若要验证
missing_keys，可保留完整配置并确认缺失项只属于新任务头。原始节点仍 failed，本轮未新增生产
patch，不在适配器中猜测无法从裸主干 checkpoint 恢复的 neck/head 结构。继续处理其它未验证失败。

## DepthAnything pipeline 多 worker 节点复审

当前冻结源码复跑 `DepthEstimationPipelineTests.test_multiprocess` 仍为 **1 failed、0 skipped**。
错误发生在 pipeline 构造的 from_pretrained 阶段，尚未创建 DataLoader workers。底层是
backbone.embeddings.patch_embeddings.projection.weight 的形状不匹配：checkpoint 为 (4,3,16,16)，
模型为 (4,3,14,14)，不是外层 ValueError 所暗示的类映射或多进程设备初始化失败。

固定 checkpoint `hf-internal-testing/tiny-random-DepthAnythingForDepthEstimation` revision
`f6d73358169f18e87fcbe73d4cbff260f127ddef`：config.json 顶层 patch_size=16，但 backbone_config
内没有 patch_size。当前 Dinov2Config 默认14；相邻 HF v5.15.1、v5.16.1、v5.17.0 的 Dinov2 和
DepthAnything 配置源码分别一致，均默认14。上层字段并不会自动覆盖嵌套主干配置。

独立诊断由调用者显式设置 `config.backbone_config.patch_size=config.patch_size`，不改 Hub 文件、
原测试或生产默认值，也不使用 ignore_mismatched_sizes。按该配置加载真实 checkpoint 后，
missing/unexpected/mismatched keys 均为空。使用原 COCO 图片两次、同一模型在 CPU/MUSA 上
分别比较 num_workers=0 与2，输出 predicted_depth shape=(480,640)，各设备的 worker 数差异
比较均为零容差通过。跨 CPU/MUSA 输出最大绝对误差 6.261657858885883e-14，通过预设
rtol=1e-3、atol=1e-4。该 checkpoint 为 tiny random 模型；此小误差不代表实际深度质量或
其它真实 checkpoint 的精度保障，也不覆盖 GPU 子进程训练。

首次 local_files_only 实验因预处理配置未缓存而失败，尚未验证 workers；随后正常读取固定
checkpoint 的官方 processor 配置才完成上述验证，退出码0。两次日志保留，未替换图片处理参数。
原始节点仍 failed，不能将显式补齐配置的诊断替代原测试通过。

修复归属：checkpoint 发布方需补齐主干 patch_size，或调用者在已知架构时提供正确配置；
适配器不应按模型名猜测并改写配置，也不应重初始化尺寸不符的权重。该节点本轮不新增生产 patch。
证据在相邻报告 `development/20261012-depth-pipeline/`：`original/`、`source-audit.json`、
`checkpoint-metadata.json`、`probe.log`（缓存不完整的失败）、`probe_online.py`、`online.log`、
`online-result.json`（真实数值/worker 对照）。整体适配继续保留未完成状态。

## Token classification 的“无 offset”测试契约

`test_no_offset_tokenizer` 用 `AutoTokenizer.from_pretrained(..., use_fast=False)`，但固定
HF5.15.1/5.16.1/5.17.0 的 AutoTokenizer 源码均显式 pop 并忽略 use_fast，BertTokenizer 均继承
TokenizersBackend。因此其 CUDA 分支期待 start/end=None 的前提已不成立；不应在适配器中删除
有效 offset 或伪造 slow tokenizer。

独立真实 pipeline 对照：`hf-internal-testing/tiny-bert-for-token-classification`、文本
`This is a test !`，use_fast=False/True 各在 CPU 与 musa:0 上执行。两种设置均得到 BertTokenizer、
is_fast=True；四次输出的实体、词、index 与 offset 相同，this 对应[0,4]、is 对应[5,7]。
本次两实体的分数在四次调用均为0.1147453784942627，程序的预设分数容差为1e-5，没有改变原测试。
这是一个固定输入的独立对照，不是原测试通过、所有文本/聚合策略或模型均等价。

诊断前两次因 local_files_only 在当前 pipeline 参数传播中的位置不匹配失败，分别为重复参数和
_sanitize_parameters 未知参数；未计为数值验证。最终先用 AutoModelForTokenClassification 的
正式 local_files_only 参数加载模型对象再构造 pipeline，完成对照、退出码0。未为诊断参数错误
新增生产补丁。证据在相邻报告 `development/20261012-token-offset/`，source-audit.json 保存三版
源码指纹，probe_r3.py / probe-r3.log / result-r3.json 为有效结果；前两次失败日志保留。

## BEiT 语义分割配置错误

当前冻结复跑 `ImageSegmentationPipelineTests.test_small_model_pt_semantic` 仍为1 failed。
缓存 checkpoint `hf-internal-testing/tiny-random-beit-pipeline` revision
`2c1f7ac7d33f3ad4f7b9f06aa045175423689ee2` 的 config.json 确实保存 `vocab_size: {}`，
不是加载器把整数变成字典。固定 HF5.15.1/5.16.1/5.17.0 的 BeitConfig 均声明 vocab_size:int=8192；
该字段在 BeitForMaskedImageModeling 的 lm_head 输出维度中实际使用，不能全局忽略其类型。

这与图像 mean/std 的无损整数→float 兼容不同：空字典没有可恢复的词表数值语义。修复应来自
checkpoint 发布方的合法配置，或已了解模型架构的调用者显式指定；不在 MUSA adaptor 中按模型名
替换字段、猜测词表大小或放宽所有 strict 配置验证。本轮没有新增生产补丁。

独立诊断尝试仅在调用方内使用合法默认值构造配置，随后真实权重加载因本地没有
pytorch_model.bin/model.safetensors 而停止；未进行数值比较。两次官方只读元数据查询（第二次
固定 revision、20秒超时）遇到 TLS UNEXPECTED_EOF/ConnectError，不能计为模型不可访问或
gated 权限证明，也不能计为模型验证通过。未以随机权重替代原 checkpoint 验收。

证据在相邻报告 `development/20261012-beit-config/`：`original/` 为冻结原始失败，`audit.json`
为三版类型声明与源码指纹，`probe.py/log` 为未完成的真实权重实验，`hub-info.log` 为固定revision
查询失败，`final-result.json` 明确记录未完成范围。该单项需要外部权重获取后才能继续完整模型对照；
整体目标仍可推进其它工作，未标记完成或整体阻塞。

## RoPE 跨设备断言的实际复审

冻结当前适配源码复跑五个原始 RoPE 节点，仍为 **5 failed、0 skipped**。动态嵌套测试在 CPU
构造 Gemma3RotaryEmbedding 并 clone 原始频率，再把输入/position_ids 放到 MUSA；原生动态
重置明确把 original_inv_freq.to(device) 注册回 buffer，以便后续在输入设备计算。测试末尾直接
比较 MUSA buffer 与旧 CPU clone，assert_close 的设备检查失败。把生产 buffer 强制搬回 CPU
会违背原更新逻辑，因此不作该类 patch。

三项 longrope 测试没有传 device，默认频率和参考均在 CPU，却只把 short/long_factor 除数移到
测试设备，导致参考表达式本身跨 CPU/MUSA 相除失败。这里还没有形成一个设备一致的数值参考。
本轮没有修改原测试、关闭设备检查或新增 skip；五个 failed 结果保留。

独立 probe.py 对相同嵌套参数策略验证三种动态场景（相同RoPE的full/sliding两种层，以及混合
策略的full层），依次执行长度32和4。CPU/MUSA cos/sin 与频率比较通过预设容差，重置后的
max_seq_len_cached=8，频率搬到 CPU 比较时与初始化值逐位相同，真实 buffer 保持 musa:0。
这些搬运只发生在独立参考比较中，不是生产补丁。

另用 hidden=16、heads=2、max_position=8 的 Llama 配置，在 CPU/MUSA 显式指定 device，
分别检查 seq_len=0/9 的 longrope。四种情况均与 FP64 显式公式
`1 / (10000 ** (arange(0,8,2)/8)) / factor`（short=2、long=4）一致，rtol=1e-6、atol=1e-8。
该公式对照覆盖非嵌套 longrope；嵌套 longrope 的全部原数值列表尚未独立重算，不能扩大声明。

证据在相邻报告 `development/20261012-rope-devices/`：current/ 保存冻结原始五节点，probe.py/log
及result.json保存独立3个动态、4个longrope场景，程序退出码0。原始pytest退出码1。
这补齐了此前仅有源码/历史JUnit的部分设备归因，未新增生产补丁，也不将独立实验计作原测试通过。

## DynamicCache export 的有界动态提示 API

当前冻结复跑 `CacheExportIntegrationTest.test_dynamic_cache_exportability_multiple_run` 仍为
1 failed、0 skipped，失败在测试调用 `torch.export.Dim.DYNAMIC(max=512)`，异常为
`TypeError: '_DimHint' object is not callable`。没有仅凭 export 名称归入 compile/Inductor 延期。

本机 torch2.7.1 的 _DimHint 是 Enum，只有 AUTO/STATIC/DYNAMIC 成员，不携带 min/max；
固定 PyTorch2.8.0 的实现已是带 type/min/max 的 dataclass，并提供 __call__ 创建有界提示。
固定源码对照为 2.7.1 `e2d141dbde55c2a4370fac5165b0561b6af4798b` 与
2.8.0 `ba56102387ef21a3b04b357e5b183d48f0afefc7`；[2.8 源码](https://github.com/pytorch/pytorch/blob/ba56102387ef21a3b04b357e5b183d48f0afefc7/torch/export/dynamic_shapes.py)
说明动态提示允许推导维度关系，命名 Dim 则显式指定关系。不能把该差异简化成给旧对象增加一个返回自身的调用方法。

独立 CPU 实验关闭 Torch backend autoload 与 adaptor autoload：同样复现不可调用错误。
对两个独立输入分别使用同一个无界 DYNAMIC 提示，初始长度3/5可导出，导出图又接受7/9。
改用同一个 `Dim('shared', max=512)` 时，导出会要求两个长度相等，以3!=5抛 UserError。
因此将 DYNAMIC(max=512) 简单替换成共享命名 Dim 会增加本来没有的等式约束；直接返回旧
DYNAMIC 又会丢掉 max 上界。两种方式都不作为生产补丁。

完整兼容需要移植并验证有界提示对象、动态形状校验、约束生成及其消费路径，或使用具备该API的
Torch栈；本轮不升级厂商运行时、不修改原测试、不丢弃范围/关系约束。该项保持 active 未关闭，
也不把它与另一个明确要求 torch>=2.11 的 DynamoExporter 用例混为同一版本门槛。

证据在相邻报告 `development/20261012-export-dim/`：original/ 为冻结原节点；probe.py/log、
result.json 为无适配器 CPU 实验（退出码0，预期异常被明确检查）；audit.json 和固定版本源码
保存 API 差异与哈希。原节点 pytest 退出码1，本轮没有新增生产补丁。

## ViT image-feature 固定小数预期

在整数归一化参数补丁完成后，另一个原始 `test_small_model_pt` 仍是独立的固定特征数值失败。
使用缓存 `hf-internal-testing/tiny-random-vit` revision
`96e253fe90cfcededfa8edf8b7e6f230f87a63a1` 与原 COCO PNG（SHA256
cf6f3c4befa148732c7453e0de5afab00f682427435fead2d88b07a9615cdac2）做同一权重的 CPU/MUSA 对照。

同一原生预处理输入的完整 last_hidden_state shape=(1,226,32)，直接模型和公开 pipeline 两条
路径的 CPU/MUSA 最大绝对误差均为1.4975666999816895e-6，通过预设 rtol=1e-4、atol=1e-5。
首token特征保留三位小数后，两端完全相同；都在索引1、7、9、14、19、25六处不同于原测试
固定列表，例如当前CPU/MUSA均为-0.391，旧预期-0.392。这证明当前失败并非MUSA独有，
但不证明未固定的历史processor/model版本为何产生旧值，也不代表全部ViT输入或训练已验收。

没有修改测试列表、放宽原断言或为这六个位置添加数值偏移。原始节点保留failed，本轮不新增
生产patch。证据在相邻报告 `development/20261012-vit-numerics/`：original/冻结原节点，
probe.py/log、result.json记录完整特征对照、模型revision、图片哈希及六处旧预期差异。
独立程序退出码0，不代替原始pytest结果。

## Pipeline 缓存请求计数器

`CustomPipelineTest.test_cached_pipeline_has_minimum_calls_to_head` 当前冻结复跑仍失败，HEAD计数
为0而预期1。当前上游RequestCounter通过替换urllib3.connectionpool.log.debug统计请求；实际
huggingface_hub.get_session()返回httpx.Client。不能把该0直接解释为缓存行为正确或异常。

无外部网络的最小验证使用httpx.MockTransport接收一个HEAD请求，handler实际观察到['HEAD']，
但原RequestCounter的HEAD与total均为0。这证明当前计数器不会观察该HTTP客户端，而不证明真实
pipeline只发一个HEAD或完全没有GET。修复归属是上游测试的HTTP客户端观测方式，不能在生产
加载路径多发一次urllib3请求来凑预期，也不应伪造日志计数。本轮未修改生产网络行为。

证据在相邻报告 `development/20261012-pipeline-common/`：current/为两节点冻结复跑，其中
pipeline_no_device已passed、缓存计数仍failed；counter_probe.py/log、counter-result.json保存
客户端类型、计数器源码哈希与MockTransport反例，退出码0且未访问外部网络。
