# TE autocast-dtype 版本门控扩展 2.13 全线（2026-11-12）

环境：MTT S5000 80GiB（GPU 0/1）；torch / torch_musa 2.9.0.post1、torchada
0.1.105；安装 build **TE 2.13.0+2f2df9fb**（vendor fork，参考 checkout
`/home/TransformerEngine` 处于同一 commit）。

## 结论

`te.musa.autocast-dtype.te2134d33` 的 vendor gate 由精确 pin
`transformer-engine==2.13.0+4d33acc2` 扩展为
`transformer-engine>=2.13,<2.14`（[patches/transformer_engine.py](../../src/training_musa_adaptor/patches/transformer_engine.py)）。
补丁实现（工厂 `replace_musa_autocast_dtype`、替换体、rebind 前缀）不变。
同补丁组的 runtime-state probes **不随 gate 扩展**：其修复对象（TE 根模块对
torch 设备查询的 clobber）已在厂商上游移除，扩展反而会把"无事可修"记成"已适配"。

## 1. 版本来源与核查

### 1.1 版本来源

| Build/commit | 日期 | 说明 |
|---|---|---|
| `1fa7f46e`、`816c5998` | 2026-10-30 前的 vendor build | 早轮审计：helper 签名与 AST 未变（见 10-30 档案） |
| `4d33acc2` | 2026-10-30 轮审计 HEAD | 原补丁建立时的安装 build，gate 曾精确 pin |
| `2f2df9fb` | 2026-11-05 | 当前安装 build，本轮**活体**审计对象 |

提交链 `4d33acc2..2f2df9fb`（参考 checkout `git log`，共五提交，均为 MUSA 栈维护，
无一触及被补丁 helper）：

```text
d54687f9 2026-10-29 Fix MUSA checkpoint RNG saving
b2c1dd5c 2026-10-29 Remove checkpoint RNG test from the change
75cb237b 2026-11-03 fix(musa): allow FlashAttention-2 for head_dim in (192, 256] on MUSA
9f27388f 2026-11-04 [MUSA] Consolidate CUDA compatibility in torchada and remove redundant TE global patches
2f2df9fb 2026-11-05 fix: avoid _get_available_device_type return "cuda" when torch.musa.is_available
```

### 1.2 两层对照法

1. **源码层**：`git diff 4d33acc2 2f2df9fb -- transformer_engine/pytorch/utils.py`
   为空（零 diff）——被补丁 helper `torch_get_autocast_gpu_dtype` 在整个已审计
   区间字节级相同。
2. **活体层**：工厂 AST 比对是逐 build 适用性证明。原 exact pin 曾拒绝
   AST-identical 的 2f2df9fb，证明 pin 严于契约；工厂接受 helper AST 匹配的任意
   build，拒绝 body 漂移或签名扩宽的变体（§4 拒绝路径）。

### 1.3 调用方矩阵（两 build `git grep` 结果一致）

| 位置 | 内容 |
|---|---|
| `pytorch/utils.py:692` | `def torch_get_autocast_gpu_dtype() -> torch.dtype`（补丁目标） |
| `pytorch/module/base.py:50` | import；`:930` `fast_setattr("activation_dtype", torch_get_autocast_gpu_dtype())` |
| `pytorch/transformer.py:27` | import；`:824` `cast_if_needed(hidden_states, torch_get_autocast_gpu_dtype())` |

`rebind_prefixes=("transformer_engine.pytorch",)` 覆盖两个调用方模块，行为与
4d33acc2 轮审计一致。

## 2. runtime-state probes 不扩展的独立证据

- 根 `__init__.py` 在 2f2df9fb 仅剩 `patch_after_import_torch`（:49 def、:65
  调用）；`torch.get_default_device` / `torch.is_autocast_enabled` /
  `torch.is_current_stream_capturing` 三处查询 clobber 已不存在。
- 对应上游提交：9f27388f（把 CUDA 兼容收敛进 torchada、移除冗余 TE 全局补丁）与
  2f2df9fb（`_get_available_device_type` 不再在 `torch.musa.is_available` 时返回
  "cuda"）——原问题（TE 把 MUSA 环境查询固定为 CUDA 答案）已在上游消失。
- `tests/te_runtime_smoke.py` 的 build→probe 映射据此断言：2f2df9fb 上两
  runtime probes **not applied** 而 autocast-dtype **applied**；扩展 probes 的
  gate 只会把"已无事可修"记成"已适配"，故保持 gated out。

## 3. 边界汇总

- 下界 `>=2.13`：vendor build 均为 `2.13.0+SHA` 形式，落在 2.13 release 线；
  helper 与调用方在 4d33acc2、2f2df9fb 两端核实一致。更早 release（如 2.12.x）
  未获取源码，不声称核实，排除。
- 上界 `<2.14`：**保守核查边界**——2.14 源码未获取，此边界不是已证实的不兼容点。
  区间内未知后续 vendor build 由版本门放行、由工厂 AST 比对逐 build 裁决：
  helper 一致则应用，漂移/扩宽则工厂返回 `None` 并 declined。

## 4. 实际测试

- 门控单测：`python3 -m pytest tests/test_te_runtime_probes.py -q` →
  **39 passed in 1.47s，exit=0**。autocast gate 参数化显式独立预期：
  in-range True（`2.13.0+4d33acc2`、`2.13.0+2f2df9fb`、`2.13.0`、未知 in-range
  假想 build `2.13.0+aaaabbbb`）；out False（`2.12.1`、`2.14.0`、torch `2.8.0`/
  `2.9.1`、torch-musa `2.8.0`）。拒绝路径：helper body 漂移
  （`torch_version() >= (2,6,0)` 变体）与签名扩宽（新增 `device_type` 参数）→
  工厂 `None` → declined，且断言准确状态与原因。行为：`inspect.signature(
  follow_wrapped=False)` 相等、MUSA 上返回 bfloat16、有参调用 TypeError、
  原生异常传播。
- 四导入序冒烟：`python3 tests/te_runtime_smoke.py` → orders tma / te /
  transformers / torch_musa 全 PASS，逐序 exit=0。每序 autocast-dtype applied、
  runtime-state 两 probes not applied（2f2df9fb 映射）、设备上下文 / autocast
  嵌套 / MUSAGraph capture-replay 通过。
- 活体验证：mcore GDN compile 冒烟 `--autocast`（GPU 1）exit=0，三长度
  MCORE_GDN_COMPILE_PASS（autocast: true），日志记录实际 import
  `te=2.13.0+2f2df9fb`——gate 扩展后真实 BF16 autocast 训练路径在新 build 上
  数值通过。

## 5. 范围分别交付

- 源码核查范围：utils.py 零 diff（4d33acc2→2f2df9fb）、根 `__init__.py` clobber
  移除、五提交链、两 build 调用方矩阵——证据定位到上文 commit SHA。
- 硬件验证范围：单卡 MTT S5000，tiny GDN（hidden=128），BF16，长度 64/65/128，
  单进程与 mcore rank-0。
- 完整训练范围：未验收。HF/mcore GDN compile 完整训练/恢复仍在开发（台账既有
  ⚠️ 记录维持）；本扩展只声明 autocast dtype 查询适配与上列验证范围。

相关：[QWEN35_GDN_COMPILE_2026-10-30.md](QWEN35_GDN_COMPILE_2026-10-30.md)
（补丁建立、4d33acc2 全审计与 exact pin 依据）、台账
`te.musa.autocast-dtype.te2134d33` 行、
[QWEN35_GDN_KERNEL_ROUTE_2026-11-12.md](QWEN35_GDN_KERNEL_ROUTE_2026-11-12.md)
（同日 mcore --autocast 重跑与 HF 冒烟断言修正）。
