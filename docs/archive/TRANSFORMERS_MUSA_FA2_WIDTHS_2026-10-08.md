# FA2 窄 head 补充适配与剩余诊断（2026-10-08）

> 后续进展：下文保留宽度修复当时的结果。DeepSeek/Kimi 的剩余差异已定位到原生 topk 越界索引，
> 独立 router patch 后原节点及三个固定种子通过，见[后续验证](TRANSFORMERS_MUSA_ROUTER_TOPK_2026-10-08.md)。

## 本轮结果

`transformers.flash-attention.fa2-local-mate` 增加等宽 Q/K/V 的 12、48 维输入。
复用原有补零到 64 维的 MATE 路径；默认 scale 按原宽度计算，显式 scale 原样传递，
输出裁回原宽度。未修改 kernel、dtype、causal/window、dropout、版本门控或上游断言。

实际捕获 DeepSeek 输入 `[13,7,4,48]`（stride `[1344,48,336,1]`），
Longcat 输入 `[2,7,8,12]`（stride `[672,12,84,1]`），均为 BF16。
HF integration 已将 V 补齐到 QK 宽度；这两个错误不是直接的 QK/V 混合宽度 kernel 缺失。
只加入有证据的 12/48，未放开任意宽度。

## 环境与源码核查

设备 MTT S5000；torch / torch_musa 2.7.1，MATE 0.2.6，Transformers 5.16.1。
实际运行相邻 Transformers checkout `src`，commit
`93c8b7b485963a10800c91f55304db6be211c2bd`，模型回归使用 runner 冻结的 adaptor 源码。

| Transformers tag | commit | 核查结论 |
| --- | --- | --- |
| v5.15.1 | 550d7b3834670483a4df436541272c055dc364bf | DeepSeek 传 `self.scaling`；FA integration 将 V 补齐并裁回输出 |
| v5.16.0 | 93d1bcfbd2af5798e2f66bf7955e31a537902b64 | 同上 |
| v5.16.1 | 93c8b7b485963a10800c91f55304db6be211c2bd | 同上；本次实际设备验收版本 |
| v5.17.0 | 856157a2f3e9594954310df18fdccc31ffddebe9 | 同上；未扩大运行门控 |

核查文件为 `models/deepseek_v3/modeling_deepseek_v3.py` 与
`integrations/flash_attention.py`。原 loader 多版本审计见
[本地 kernel 评估](TRANSFORMERS_LOCAL_KERNEL_ASSESSMENT_2026-09-28.md)。
运行门控仍为 Transformers ==5.16.1 / torch_musa ==2.7.1 / mate ==0.2.6；
其他版本仅有上述源码证据，不宣称设备兼容。

## 验证

- 工厂、透传、拒绝、门控及 CPU padding 梯度单测：20 passed，退出码 0。
- 设备数值：42 项通过（FP16/BF16），其中新增 12/48 维共 20 项。
  用量化后的相同输入建立 CPU FP64 独立 attention 参考，检查输出、Q/K/V 梯度和确定性重复反向。
  包含非连续布局、默认及显式 scale、GQA、decode、非等长 packed、bottom-right causal 的全遮蔽行；
  原 window/softcap、空成员等覆盖保留。未改变原有容差。
  全部项目最大输出绝对误差 FP16 0.00129076、BF16 0.00938279（各项目按原组合容差验收）。
- 8/12/48 维分别执行三步 Adam：普通执行与 checkpoint 的参数、loss、MUSA RNG 完全一致；
  不支持的 dropout 在执行前拒绝且不消耗 RNG。退出码 0。
- quick-check 通过；mypy 52 个源文件通过。

原始模型节点均为 `test_flash_attention_2_continue_generate_with_position_ids`：

| 模型 | 最终 12/48 维修复回归 | 状态 |
| --- | --- | --- |
| AXK1 | 1 passed | 本节点关闭 |
| LongcatFlash | 1 passed | 本节点关闭 |
| DeepseekV3 | 1 failed，logits 差异 | 宽度异常已解决，模型节点未关闭 |
| Kimi-K2.5 | 1 failed，logits 差异 | 前一轮仅放行 48 维时曾通过；不计稳定关闭 |

最终共 2 passed / 2 failed / 0 skipped，不能将四个宽度异常消失计为四个模型通过。
DeepSeek 的独立 CPU FP64 attention 诊断同样失败（最大 logits 绝对差 0.1474609375）；
该诊断只在临时脚本替换 `_run_mate`，未进入生产代码，也不算原模型通过。
这证明绕开 MATE 仍能复现差异，尚不能确定剩余根因。

## 复现与证据

需要相邻 `transformers-musa-report` 和 `transformers` checkout。
证据目录：`../transformers-musa-report/development/20261008-fa-width/`。

- `baseline.log`、`longcat-baseline.log`：原宽度异常及实际输入。
- `models-width12-48/`：最终冻结源码、manifest、每个进程命令、退出码、JUnit 和结果 JSON。
- `smoke-width12-48.log`：42 项前后向；`checkpoint-all-widths.log`：三种宽度训练重算。
- `deepseek-cpu-oracle.py` / `.log`：独立参考诊断；不得作为生产 fallback 使用。

在 adaptor 仓库运行：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest tests/test_transformers_local_flash_attention.py -q
MUSA_VISIBLE_DEVICES=0 TORCH_DEVICE_BACKEND_AUTOLOAD=1 \
  PYTHONPATH="$PWD/src:$PWD/../transformers/src" \
  python tests/transformers_local_flash_smoke.py
bash scripts/ci/quick-check.sh
python -m mypy src
```

未测吞吐与峰值显存，不宣称性能提升。12/48 都有补零张量与输出 contiguous 拷贝成本；
无新增 CPU 数据回退。非零 dropout、paged KV、分布式及未验证宽度仍保持原边界。

## 下一步可执行规划

1. 对 DeepSeek 与 Kimi 固定 Python / CPU / MUSA 随机种子，记录模型参数摘要与 prompt。
   当前多轮数值波动不能仅用重复跑到通过来关闭。
2. 同权重同输入分别捕获手动 prefill/decode 与 `generate` 的 position IDs、mask、cache 长度、
   每层输入输出；定位第一个差异。记录 grad-enabled 与 no-grad 路径，检查 MoE 路由索引及权重。
3. 在第一个不同的算子上，用相同输入比较原始 MUSA、独立 CPU 参考和候选局部 patch。
   CPU attention 诊断已排除“只换 MATE 即可修复”的方案；尚未排除模型其他算子或 cache 状态问题。
4. 仅在能证明根因后新增局部 patch；验证独立数值/梯度，再回归上述两个原始节点及多个固定种子。
   不调高原测试容差、不改生成配置、不切换显式 FA2 为数学后端。
