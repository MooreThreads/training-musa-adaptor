# DeepSeek/Kimi 路由 topk 修复（2026-10-08）

## 根因与实现

新增 `transformers.deepseek-v3.router.valid-topk-indices`，目标
`transformers.models.deepseek_v3.modeling_deepseek_v3:DeepseekV3TopkRouter.forward`。
Kimi-K2.5 经 `AutoModel.from_config(config.text_config)` 使用同一 DeepSeek text router。

逐层捕获显示手动续写与 `generate` 的 router logits 相同，但返回权重不同，首次分歧就在
`model.layers.1.mlp.gate`。组选择把部分专家 score 设为 `-inf`，测试配置随后请求全部 8 个专家。
原生 MUSA `topk` 对选中的 `-inf` 返回索引 255，而不是范围内的真实索引。
随后的 `gather` 读取非法位置，产生随内存内容变化的权重；不是正常舍入误差。

最小输入 `[1,2,3,4,-inf,-inf,-inf,-inf]`：

| 操作 | 原生返回索引 | 修复策略结果 |
| --- | --- | --- |
| topk(k=4) | 3,2,1,0 | 合法 |
| topk(k=5) | 3,2,1,0,255 | sort + slice 保留第五个真实索引 |
| topk(k=8) | 3,2,1,0,255,255,255,255 | 每个专家索引恰好出现一次 |

补丁用 `TorchFunctionMode` 仅拦截被包装 router 中最终的 `torch.topk`：
plain MUSA FP32 二维 score、专家数 1..256、原调用 `k=self.top_k, dim=-1, sorted=False`。
以降序设备端 `sort` 加连续切片返回原 `torch.return_types.topk` 结构。
原始 logits、组选择、mask、gather、归一化、缩放、参数及其梯度不变。
CPU、tensor subclass、超过 256 专家和不匹配调用保持原路径；异常直接传播。
不扫描输入值、不复制到 CPU、不修改全局 `torch.topk`，不调整精度或模型配置。

`sorted=False` 允许返回已排序结果；相等值对应索引本来没有稳定排序保证。
不宣称与其他设备在被截断的相等 score 上选中完全相同的专家。

## 版本与源码证据

运行 gate：Transformers ==5.16.1、torch_musa ==2.7.1。
本轮实际环境为 torch 2.7.1 / torch_musa 2.7.1 / MTT S5000；FA2 仍使用 MATE 0.2.6。
Transformers 来自相邻 checkout `src`，不是另一份 site-packages 源码。

| tag | commit | router 与调用方核查 |
| --- | --- | --- |
| v5.15.1 | 550d7b3834670483a4df436541272c055dc364bf | 相同的组 mask → topk → gather → normalize 契约 |
| v5.16.0 | 93d1bcfbd2af5798e2f66bf7955e31a537902b64 | 同上 |
| v5.16.1 | 93c8b7b485963a10800c91f55304db6be211c2bd | 同上；本轮设备验收版本 |
| v5.17.0 | 856157a2f3e9594954310df18fdccc31ffddebe9 | router 仅新增 config 类型标注，调用契约相同 |

前三个版本完整 router 文本 SHA256 为
`14633b798b207a3fb89866fb3dfb249ba8c5982cad056085c907c75039237b03`。
核查 `models/deepseek_v3/modeling_deepseek_v3.py` 中 router 和 MoE caller，
以及当前 Kimi text model 的构造入口。源码一致不等于其他依赖组合已验收，故 gate 不扩大；
5.17 不是已证实的破坏边界。上下界、预发布和 vendor 后缀有实际引擎门控单测。

## 验证结果

- 相关模型 shape 与门控测试：84 passed，退出码 0，包含新硬件子进程测试。
- 独立 CPU 参考：8/64/256 专家 × FP32/FP16/BF16 输入 × 全选/半选共 18 组。
  将返回权重恢复为稠密专家权重，比较独立 sigmoid、组选择和归一化公式；
  输入与 router 参数梯度通过。grad-enabled / no-grad 权重及索引完全一致。
- 全遮蔽行、相等值、NaN/Inf：索引合法且不重复，value 与 gather 一致，
  返回类型、选择梯度、全局函数所有权通过。
- 上游 DeepSeek/Kimi 的 `test_flash_attention_2_continue_generate_with_position_ids`：2 passed。
  三个新进程固定种子 17、891、20261008，共 6 个原始节点全部通过。
  固定了测试工具的 `global_rng`、Python、CPU 和 MUSA RNG，没有修改原始断言。
- 扩大至两模型 30 个历史 eager 失败（排除独立 DeepSpeed launcher 节点）：
  DeepSeek 16/16 passed，Kimi 13/14 passed，总计 29 passed / 1 failed / 0 skipped。
  包含 determinism、feed-forward chunking、保存加载、CPU/disk offload、padding 与生成一致性。
  证据 `related-fixed/` 保存冻结源码、manifest、每进程命令、JUnit 和结果 JSON。
- quick-check 通过；mypy 52 个源文件通过。

独立 FP32 参考使用与上游测试相同的 `torch.backends.mudnn.allow_tf32=False`；
第一次未对齐该测试设置的尝试有 FP32 数值偏差，日志保留，未放宽容差。
生产补丁不修改 TF32 设置。

## 成本

同设备、91 tokens、hidden=32、无梯度，10 次预热后 100 次重复，设备同步计时。
对照配置选中所有组，避免拿原生越界行为做性能比较。

| 专家数 | 原 router 前向 µs | 补丁前向 µs |
| --- | ---: | ---: |
| 8 | 263.05 | 404.42 |
| 64 | 261.06 | 429.44 |
| 256 | 258.19 | 391.39 |

这是小 router 正确性修复，存在完整排序与 Python mode 的成本，不是吞吐优化。
未测整模型吞吐、反向性能、峰值显存；没有新增主机同步或数据回退。

## 复现与后续范围

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest \
  tests/test_transformers_model_shapes.py tests/test_transformers_model_zero_gates.py -q
MUSA_VISIBLE_DEVICES=0 TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  PYTHONPATH="$PWD/src:$PWD/../transformers/src" python tests/deepseek_router_smoke.py
```

证据需相邻 report checkout：
`../transformers-musa-report/development/20261008-mla-stages/`。
包含原始逐层 `probe.log` / `frames.pt`、`topk_probe.log`、`router-smoke-final.log`、
冻结源码的 `models-fixed/`、三个种子的 JUnit/日志、`unit.log`、`benchmark.log`。

大于 256 专家、其他模型 router、distributed MoE 不计为本补丁验证范围。
后续应由 vendor 修复 topk 原生索引契约，不能在 gather 处 clamp 255 或丢弃专家来掩盖错误。
禁用本 patch 后原生 topk 对部分/全遮蔽行恢复合法且唯一索引，并通过路由梯度和模型节点，才可退役。
全量报告的其他 eager 失败仍需继续处理，compile/inductor 继续按既定规则排除。


## 唯一剩余相关节点的下一步

> 后续已完成：下述 Kimi 半精度位置 embedding_bag 已有局部 patch，原节点及独立梯度通过。
> 见[位置插值修复记录](TRANSFORMERS_MUSA_KIMI_POSITION_2026-10-08.md)。以下保留当时诊断。

`Kimi_K25ModelTest::test_generate_with_static_cache` 现停在 vision position embedding，
不是 router，也不是 compile：`modeling_kimi_k25.py:163` 调用
`F.embedding_bag(interp_indices, table, per_sample_weights=interp_weights.to(table.dtype), mode="sum")`。
MUSA table 为 FP16，内部 `torch.embedding_bag` 报 `Unsupported output data type`。
原始输入是二维每行 16 个插值邻点，`offsets=None`，dense sum，无 max_norm/padding_idx。

下一轮先复现该固定 bag 的输出与 table/插值权重梯度；评估局部 gather + 加权求和，
明确累加 dtype 与最终舍入，以 CPU embedding_bag 为独立参考。保持输入输出 FP16，
不更改全局 embedding_bag、不把权重持久转换为 FP32。核对其他 kwargs 和不同布局后再决定
patch 输入边界；完成后重跑该原始节点和 vision 前后向。若后续出现 SDPA 错误，单独记录，
不把第一处异常消失视为整个 static-cache 节点通过。
