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
