# torchada multinomial 门控扩展至 0.1.105 与五项单元失败分诊（2026-11-12）

## 环境与背景

- 设备：8×MUSA（MTT S5000 80GiB）。
- 软件栈：Python 3.12、torch/torch_musa 2.9.0.post1、torchada 0.1.105（安装版
  wheel）、transformers 5.16.1、accelerate 1.15.0、megatron-core 0.19.2、
  mcore_bridge 1.6.5、TransformerEngine 2.13.0+2f2df9fb（vendor build，2026-11-05
  安装，含 commit 9f27388f "Consolidate CUDA compatibility in torchada"）。
- 仓库：detached HEAD 1d94ecc（master 线）。
- 全量单元 sweep 对照：2026-11-11 17:32 共 19 failed；其中 15 个已在本轮更早的
  修复中闭合。本轮隔离复跑（`/tmp/tma-unit-retry-20261112.log`）确认剩余
  5 failed——②③④⑤ 为全量轮留存项，① 为 accelerate 门控扩展引入、不在全量轮
  清单中的新回归。本档案记录这 5 个失败的分诊与处置。

## 分诊结论（AGENTS §5.3 三分法）

| # | 用例 | 分类 | 根因 | 处置 |
|---|---|---|---|---|
| ① | `tests/test_accelerate_ddp.py::test_gate_binding[5.16.1-1.13.0-2.9.0-False]` | 本轮回归 | 2026-11-11 accelerate 门控扩展（[ACCELERATE_GATE_EXTENSION_2026-11-11.md](ACCELERATE_GATE_EXTENSION_2026-11-11.md)）将 gate 扩至 `accelerate >=1.1,<1.16`，该参数化行的旧期望（1.13.0 被拒）未同步 | 行更新 + 补上下界两行 |
| ② | `tests/test_ledger.py::test_documented_patch_ids_cover_the_registry` | 既有问题（台账格式） | 台账合并行用 `` `ID` / `.后缀` `` 简写，不匹配测试逐行 regex | 拆为 7 个逐 ID 行 |
| ③ | `tests/test_torch_cuda.py::test_native_factory_device_contexts_subprocess` | 外部条件 | TE vendor build 在根包无条件 `import torchada`，测试旧前提"屏蔽 torchada 后 TE 可导入"失效 | 两段式重写 |
| ④ | `tests/test_torch_cuda.py::test_native_rng_megatron_tracker_and_te_initialization` | 外部条件 | 同上，且 megatron 经 TE 导入失败降级 MagicMock | 两段式重写 |
| ⑤ | `tests/test_torchada_sampling.py::test_sampling_device_contract[torchada_sampling_smoke.py-SAMPLING:]` | 门控范围缺口 | tma gate `torchada <0.1.104` 未覆盖安装版 0.1.105，补丁被拒 → torchada 时钟采样 multinomial 覆盖生效 → RNG state 不推进 | gate 扩展（本文主体） |

修复批首轮全量验证又暴露 3 个新失败（同轮处置，见下文专节）：**A** 门控
回归——`0.1.104rc1` 被首轮 gate `!=0.1.104` 误放行；**B** 真实缺陷——
backend 把 class `torch.amp.autocast` 换成普通函数，torchada 导入即崩；
**C** 重写回归——④ 丢失显式 `torch_cuda.apply()`，纯 autoload 不映射
`torch.cuda.random`。

---

## ⑤ torchada multinomial 门控扩展：`>=0.1.86,<0.1.104` → `>=0.1.86,<0.1.106,!=0.1.104.*`

### 现象与最小复现

`torchada_sampling_smoke.py` 在 0.1.105 + torch_musa 2.9.0.post1 上失败于
`assert not torch.equal(state, after)`：`torch.multinomial` 调用后 MUSA RNG
state 不推进。日志 warning 证实 PrivateUse1 override 已注册——即 tma 的
`torchada.multinomial.preserve-native-rng` 补丁因 gate 不匹配被拒
（`skipped: torchada does not match >=0.1.86,<0.1.104`），torchada 自身的
时钟采样覆盖 kernel 接管了 `torch.multinomial`。

补丁目标 `torchada._cpp_ops:load_cpp_ops` 与工厂前置检查
（`namespace["_cpp_ops_module"] is not None` → 主动拒绝）在 0.1.105 上行为
不变，失败仅源于版本范围。

### 0.1.105 活体审计（安装版 `/usr/local/lib/python3.12/site-packages/torchada`）

与已审计的 0.1.97–0.1.103 契约（2026-10-27 扩展轮，见台账 multinomial 行）
逐点对照：

| 契约点 | 0.1.105 证据 | 与已审计范围一致 |
|---|---|---|
| loader 模块全局名 | `_cpp_ops.py:27` `_cpp_ops_module: Optional[object] = None` | ✓ |
| 导入时加载 | `__init__.py:44` 导入 `load_cpp_ops`、`:93` 导入时调用 | ✓ |
| loader 自禁阈值 | 仅 `version_of(musa_module) >= "2.11.0.post2"` 才对 multinomial/log/log_ 置 `TORCHADA_DISABLE_OP_OVERRIDE_*`（`_cpp_ops.py` 自禁段） | ✓ 本栈 torch_musa 2.9.0.post1 不自禁 |
| per-op env flag | `_cpp_ops.py` 读取 flag；`csrc/ops.h:47-48` `is_override_enabled` | ✓ |
| 覆盖 kernel | `csrc/musa_ops.mu:77` counter、`:121` kernel、`:146` `atomicAdd(&multinomial_counter, 1ull)`、`:148` `splitmix64(seed_base ^ counter ^ clock64())` | ✓ 时钟/计数器混入 seed 的缺陷原样存在 |
| impl 不推进 RNG state | `:217-270`：seed_base 取 `generator.current_seed()`（或无 generator 时 clock），不调用 state 推进接口 | ✓ |
| 注册条件 | `:354-356` 仅 `is_override_enabled("multinomial")` 时 `m.impl("multinomial", ...)` | ✓ |

结论：0.1.105 缺陷语义与已核实区间完全一致，补丁的包装策略（显式配置保留、
首次 C++ 加载时禁用时钟采样覆盖）原样适用。

### 0.1.104 源码不可得（显式排除，不记已核实）

按 AGENTS §3.3"不把未获取源码的版本记为已核实；中间例外明确排除"：

- `pip download torchada==0.1.104`（走代理 `127.0.0.1:17890`）：connection
  refused。
- 去代理走 tsinghua 镜像：`versions: none`（镜像不可达该版本）。
- 本地（/root、/tmp、/var、pip cache）无 torchada 0.1.104 wheel。

gate 需显式排除整条未核实 0.1.104 线。首轮写作 `!=0.1.104` 是错的——修复批
复跑证实 `0.1.104rc1` 被误放行（下文 A 节）：tma `_specifier_set`
（`_engine/compat.py:232-246`）显式以 `prereleases=True` 构造 specifier，
`check_version_gate`（:276）亦以 `prereleases=True` 检查（厂商 rc/dev 构建
必须落在声明范围内才算核实通过），预发布从不默认排除。旧 gate 拒绝 rc1 的
真实机制是 packaging `<` 运算符的同 base 规则（spec 非预发布、候选是预发布
且 base 相同 → False）；上界放宽为 `<0.1.106` 后 base 不同、该规则不再触发，
而 `!=0.1.104` 是等值比较、不匹配 rc/dev/post 后缀。修法：`!=0.1.104.*`
通配排除整条 release 线（测试行 `("0.1.104rc1", False)` 维持，新增
`("0.1.104.post1", False)`）。

### 边界理由

- 下界 `>=0.1.86`：既有审计（2026-10-08
  [TRANSFORMERS_MUSA_SAMPLING_RNG](TRANSFORMERS_MUSA_SAMPLING_RNG_2026-10-08.md)、
  2026-10-27 台账注记），未变更。
- 上界 `<0.1.106`：保守核查边界。0.1.106 未获取（未发布/不可达），**不是已证
  不兼容点**；后续获取源码后按契约重核。
- `!=0.1.104.*`：有说明的整线排除（含 rc/dev/post 后缀），理由见上节与下文 A 节。
- torch 线 `torch >=2.7.1,<2.9.1,!=2.8.*` 与 torch_musa 线不变（本补丁只改
  torchada 范围）。

### 测试同步

- `tests/test_torchada_sampling.py`（torch/torch-musa 桩 2.7.1）：参数化补
  `("0.1.105", True)`、`("0.1.106", False)`；applied 分支断言 status==
  `"applied"`、factory 以 old 调用一次、target 已换新；skipped 分支断言
  status=="skipped"、detail 含 "does not match"、target 保持 old、factory
  未调用（AGENTS §5.1 拒绝侧显式预期）。
- `tests/test_image_version_gates.py`（torch/torch-musa 桩 2.9.0.post1）：
  同补 `0.1.104.post1` False 行；既有 `0.1.104rc1` False 行按通配整线排除
  机制维持（首轮 `!=0.1.104` 等值排除对 rc1 失效，见下文 A 节）。
- rationale/upstream 字段：范围更新至 0.1.105 并记录活体审计与排除理由
  （`src/training_musa_adaptor/patches/torch/ops.py`）。
- 台账 `torchada.multinomial.preserve-native-rng` 行追加 **2026-11-12** 注记，
  镜像既有 **2026-10-27** 模式。

---

## ③④ TE/torchada vendor 契约变更与测试重写（外部条件）

### 变更证据

- TE vendor build 2f2df9fb 根包 `/usr/local/lib/python3.12/site-packages/
  transformer_engine/__init__.py:12`：**无条件** `import torchada`（来自
  vendor commit 9f27388f "Consolidate CUDA compatibility in torchada"，
  2026-11-05 安装）。
- `megatron/core/extensions/transformer_engine.py:68-85`：`try: import
  transformer_engine ... except ImportError: from unittest.mock import
  MagicMock; te = MagicMock(); HAVE_TE = False`。

旧测试前提是"屏蔽 torchada（`sys.modules['torchada'] = None`）后 TE 仍可
导入"——这是旧 TE build 的行为。新 vendor 栈下：屏蔽 torchada → TE 导入
失败 → megatron 拿到 MagicMock → tma megatron capability-dispatch 取
`TEDotProductAttention.forward` 报 `PatchTargetMissing`（③ 的 traceback 亦
显示失败点在 `import transformer_engine`，而 `import torch` 在
`TORCH_DEVICE_BACKEND_AUTOLOAD=1` 下不加载 torchada——这证明解禁后是真
fresh import，不是已被污染的模块缓存）。

### 处置：两段式重写（AGENTS §5.3(5)）

旧断言违背的契约已不存在（vendor 不再支持"torchada 缺席下使用 TE"），测试
改为在同一子进程内分两阶段验证两个真实契约，全部既有断言保留：

- **Phase A（torchada 屏蔽期）**：`sys.modules['torchada'] = None` 后验证
  tma 自身映射——③ 验证工厂缓存清空后 meta 嵌套/like 语义/默认设备/
  `cuda:0`→musa 映射；④ 验证 `torch.cuda.random` 映射、get/set_rng_state、
  manual_seed 契约。
- **Phase B（解禁 vendor 栈）**：`del sys.modules['torchada']` 后真载
  torchada（同时使 multinomial preserve 补丁在真实导入路径生效），再导入
  megatron/TE——③ 断言工厂映射在 TE 的第二层 wrapper 下仍成立；④ 验证
  `CudaRNGStatesTracker` fork/restore（含异常路径恢复）与 TE
  `LayerNormLinear` 初始化两轮逐参相等。

docstring 同步更新为实际契约；测试级 megatron.core/transformer_engine 存在
性 skip 前提保留。

---

## ① accelerate gate binding 行同步（本轮回归）

2026-11-11 的 ACCELERATE_GATE_EXTENSION_2026-11-11.md 审计已核实
accelerate 1.12.0–1.14.0（PyPI wheel RECORD hashes matched）与安装版
1.15.0（class-identical），gate 扩至 `accelerate >=1.1,<1.16`；但
`test_gate_binding` 参数化表中旧行仍期望 `1.13.0` 被拒——与已审计契约矛盾。

处置（参数化三行，覆盖边界两侧）：

- `("5.16.1", "1.13.0", "2.9.0", True)`——原拒绝期望改回已审计的接受。
- `("5.16.1", "1.15.0", "2.9.0", True)`——上界内沿（安装版）。
- `("5.16.1", "1.16.0", "2.9.0", False)`——新拒绝边界。

skipped 分支既有断言（status/detail/factory.assert_not_called/
`cls._build_accelerator_args is original`）即满足拒绝侧显式预期，无放宽。

## ② 台账合并行拆分（既有问题）

`test_documented_patch_ids_cover_the_registry` 的 regex
`^\| \`([^\`]+)\` \|`（MULTILINE）要求每行 ID 列恰为一个完整反引号组；台账
中 `megatron.bridge.modelopt-optional.*` 的合并行（`` `ID` / `.后缀` / ... ``
简写 + 括注修订说明）不被匹配，导致 7 个 ID 全部报 missing。合并行本身是
2026-11-11 修订时写入的（原记录 ID
`megatron.bridge.modelopt-optional.lazy-import` 在源码任何提交中不存在），
内容有效但格式不满足机器校验契约。

处置：拆为 7 个独立逐 ID 行，描述/验证内容不变，修订注记保留在首行描述列；
同批恢复 `mcore_bridge.qwen35.mrope-rope-fusion` 行（3607f82 重写台账时误删，
补丁仍注册且有单测，见台账行注记）。拆分后独立 regex 校验：425 个 ID，
missing 为空。

---

## 修复批暴露的三个后续失败（同轮处置）

修复批首轮全量验证（`/tmp/tma-fix-verify-20261112.log`：3 failed / 762
passed / 2 skipped，129.28s）暴露三个新失败，按 §5.3 分诊处置。

### A. 门控回归：`0.1.104rc1` 被首轮 gate 误放行（本轮回归）

`test_torchada_loader_gate_precedes_factory[0.1.104rc1-False]` 期望 skipped
实际 applied——上文"0.1.104rc1 由 packaging 预发布默认排除"的说法事实错误，
修正如下：

- tma `_specifier_set`（`_engine/compat.py:232-246`）显式
  `SpecifierSet(specifier, prereleases=True)`，`check_version_gate`（:276）
  亦以 `prereleases=True` 检查——预发布从不默认排除。
- 旧 gate `<0.1.104` 拒绝 rc1 靠 packaging `<` 的同 base 预发布规则（spec
  非预发布、候选是预发布且 base 相同 → False）；上界放宽为 `<0.1.106` 后
  base 不同不再触发，而 `!=0.1.104` 是等值比较、不匹配 rc/dev/post 后缀。
- packaging 探针矩阵（gate `>=0.1.86,<0.1.106,!=0.1.104.*`）：0.1.85 F /
  0.1.86 T / 0.1.103 T / 0.1.104rc0 F / 0.1.104rc1 F / 0.1.104 F /
  0.1.104.post1 F / 0.1.104.dev1 F / 0.1.1045 F / 0.1.105 T / 0.1.105rc1 T /
  0.1.106 F；旧 gate `!=0.1.104` 对 rc1 返回 True（误放行）确认。

处置：gate 改 `!=0.1.104.*` 整线通配排除（覆盖 rc/dev/post 及未来后缀
变体）；`tests/test_image_version_gates.py` 补 `("0.1.104.post1", False)`
行；ops.py upstream 字段与台账注记同步修正（含上文机制句更正）。

### B. 真实缺陷：backend 将 class `torch.amp.autocast` 换成普通函数

`test_native_factory_device_contexts_subprocess` Phase B（`import torchada`）
`TypeError: function() argument 'code' must be code, not str`——torchada
`_patch.py:1837` `class PatchedAutocast(original_autocast)` 以 FunctionType
为基类崩溃。根因在 tma backend 自身：`torch_cuda.py` 旧实现用
`functools.wraps` 把 class 替换成普通函数，违反 §3.2 保留继承。探针排除
torch_musa（vanilla 下 `torch.amp.autocast` 保持 class）与纯 autoload（不
显式 apply 时不崩）两种来源；触发序为"显式 `torch_cuda.apply()` → 后续
torchada 导入"，即 TE vendor 栈（根包无条件 `import torchada`）在 backend
已 apply 的进程里必然走到——真实生产顺序缺陷，非测试伪影。

处置：`torch_cuda.py` 改子类化替换——`isinstance(autocast, type)` 分支定义
`autocast_musa(autocast)`，`__init__` 翻译 'cuda'→'musa' 后 `super().__init__`
透传。透传理由与适用范围（写入源码注释）：覆盖两个已核实基类——torch
2.9.0.post1 原类（签名 `(self, device_type: str, dtype=None, enabled=True,
cache_enabled=None)`，实例有 `.device` 属性）与 torchada 0.1.105
`PatchedAutocast`（`_patch.py:1838-1842`，翻译后 `super().__init__`）；两个
导入序均稳健——apply→torchada 时 torchada 子类化我们的类，torchada→apply
时我们子类化 torchada 未标记的类、翻译幂等。原签名仍经 `super().__init__`
校验拒绝非法调用。非 class 保底保留原函数包装分支。③ 测试在 apply 后与
`import torchada` 后各补 `isinstance(torch.amp.autocast, type)` 与
`torch.amp.autocast('cuda', enabled=False).device == 'musa'` 断言
（§5.1 应用侧显式预期；torch 2.9 autocast 实例的 `.device` 是字符串属性，
断言写作等值比较——首轮复跑曾误写 `.device.type` 立即暴露并修正）。

### C. ④ 丢失显式 backend apply（本轮重写回归）

`test_native_rng_megatron_tracker_and_te_initialization` Phase A line 13
AssertionError。探针 C 证明纯 autoload 下 `torch.cuda.random` 完全未映射
（`torch.cuda.device_count()` 为 0、`len(get_rng_state_all())` 为 0、模块
仍是原 torch/cuda/random.py）——autoload 只激活 backend 选择，不 apply
映射。`git show HEAD` 证实 HEAD 版 ④ 同样没有 `torch_cuda.apply()`：旧版
死于更早的 megatron 导入、Phase A 断言从未执行，重写版首次让断言真正运行
并暴露缺口。修复：④ code 顶部补 `from training_musa_adaptor.backends
import torch_cuda` + 显式 `torch_cuda.apply()`（映射是 backend 行为，测试
目的即验证它）；不加 unapply——Phase B 的 megatron `tracker.fork` 内部调
`torch.cuda.get_rng_state`，映射必须保持；docstring 同步注明。

---

## 验证

- 隔离复跑（分诊输入）：5 failed——②③④⑤ 与全量轮签名一致，① 为全量轮未含
  的 accelerate 门控参数化行回归（`/tmp/tma-unit-retry-20261112.log`）。
- 修复批首轮（①–⑤ 落盘后，命令见下节"修复批验证"）：3 failed / 762 passed /
  2 skipped，129.28s（`/tmp/tma-fix-verify-20261112.log`）——暴露 A/B/C。
- 修复批第二轮（A/B/C 首版落盘后，含 test_torch_cuda 全文件）：1 failed /
  141 passed / 1 skipped，121.13s（`/tmp/tma-fixbatch2-20261112.log`）——唯一
  失败为 B 节断言误写 `.device.type`（torch 2.9 autocast 实例 `.device` 为
  字符串属性，首轮复跑即暴露并修正）；正面信号：`isinstance(torch.amp.autocast,
  type)` 通过（B 子类化已消除 torchada 导入崩溃）、④（C 修复）全绿、
  `0.1.104rc1`/`0.1.104.post1` 参数化行 skipped（A 通配排除生效）。
- 修复批第三轮（断言修正后）：**142 passed / 1 skipped（FP8 已知项），EXIT=0，
  128.18s**（`/tmp/tma-fixbatch3-20261112.log`）——A/B/C 与 ③④ 全绿；覆盖
  tests/test_image_version_gates.py + tests/test_torchada_sampling.py +
  tests/test_torch_cuda.py 全文件（前两文件收集合计 46 项，含新边界行）。
- 未标记门控对（硬件执行证据：显式点名 + `TMA_RUN_INTEGRATION=1`）：
  `test_gdn_hardware_smoke` + `test_aten_rope_matches_megatron_reference_on_musa`
  2 passed，89.04s（`/tmp/tma-gated-pair-20261112.log`）。注意：`unit-tests.sh`
  全量收集包含这两例，但未设 `TMA_RUN_INTEGRATION=1` 时按条件 SKIPPED（本轮
  sweep 中即为 skip，原因 "set TMA_RUN_INTEGRATION=1 with a working
  Megatron/MUSA stack"）——全量轮的 green 不含这两例的硬件执行，点名轮才是
  硬件证据。
- lint（ruff/black/isort/mypy/check_docs，判定看最终退出码）：首轮与次轮均止步
  mypy（post：2 errors 变量作基类 `/tmp/tma-lint-20261112-post.log`；post2：
  1 error `Unsupported dynamic base class "cast"`——mypy 无法静态检查动态基类
  表达式 `/tmp/tma-lint-20261112-post2.log`）；第三轮以定点
  `type: ignore[misc]`（mypy 动态基类静态限制 mypy#1080，运行时零变更，
  fixbatch3 已在同一运行时行为上全绿）复跑：**LINT_EXIT=0**，mypy 129 files
  无错误、check_docs 171 files 通过（`/tmp/tma-lint-20261112-post3.log`）。
- 全量 unit sweep（`unit-tests.sh` 全收集）：**4704 passed / 75 skipped /
  0 failed，SWEEP_EXIT=0，1940.15s（32:20）**（`/tmp/tma-unit-full-20261112.log`）。
  75 个 skip 全部为既有条件门：`TMA_RUN_INTEGRATION=1` 集成门（megatron/
  swift/mcore_gdn_compile/qwen35_gdn_compile/moe_host_ready/control_collectives/
  accelerate_ddp/vision_rope/triton_bench/qwen_vision/rope/ssm 等）、FP8 硬件
  暂不支持（文档化 skip：docs/testing.md#fp8-硬件测试）、Megatron-Bridge 不可
  导入、能力性依赖缺失（moe fused router、TE fork、fla kernels、frozen_linear
  版本界）；无本轮新增 skip、无 xfail、无失败。

## 命令

```bash
# 隔离复跑（分诊输入）
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
NUMEXPR_NUM_THREADS=8 VECLIB_MAXIMUM_THREADS=8 \
python3 -m pytest tests -q   # 5 failed（/tmp/tma-unit-retry-20261112.log）

# 修复批验证
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
NUMEXPR_NUM_THREADS=8 VECLIB_MAXIMUM_THREADS=8 \
python3 -m pytest tests/test_accelerate_ddp.py tests/test_ledger.py \
  tests/test_torchada_sampling.py tests/test_image_version_gates.py \
  tests/test_torch_ops.py \
  tests/test_torch_cuda.py::test_native_factory_device_contexts_subprocess \
  tests/test_torch_cuda.py::test_native_rng_megatron_tracker_and_te_initialization \
  -q

# 后续失败 A/B/C 修复后验证（test_torch_cuda 全文件回归 backend 变更）
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
NUMEXPR_NUM_THREADS=8 VECLIB_MAXIMUM_THREADS=8 \
python3 -m pytest tests/test_image_version_gates.py \
  tests/test_torchada_sampling.py tests/test_torch_cuda.py -q

# lint 终检（ruff + black + isort + mypy + check_docs；判定看最终退出码）
bash scripts/ci/lint.sh

# 全量 unit sweep（unit-tests.sh 全收集，含两个未标记门控用例；
# 线程预算经调用者 OMP_NUM_THREADS=8 传入，不注入 TMA_UT_THREADS）
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
NUMEXPR_NUM_THREADS=8 VECLIB_MAXIMUM_THREADS=8 \
bash scripts/ci/unit-tests.sh
```

## 同日二次放宽：上界 `<0.1.106` → `<0.2.0`（维护决策）

当天下午维护者指示：torchada 由另一团队高频刷新，窄 review 上界迫使 adaptor 频繁
追改 gate。据此把 `torchada.multinomial.preserve-native-rng` 的版本门控放宽为
`torchada >=0.1.86,<0.2.0,!=0.1.104.*`（唯一 gate 点 `patches/torch/ops.py`，
`_GROUP_GATES` 不涉 torchada）。性质与边界说明：

- 0.1.106–0.1.x 的源码未核对（两轮网络不可达：代理 127.0.0.1:17890 拒连，0.1.104
  与 0.1.106+ 源码均未获取；多数版本尚未发行）。放宽窗口是**声明的维护边界**，
  不是这些版本的契约证据；`<0.2.0` 也不是已证实的不兼容点。
- `!=0.1.104.*` 通配保留：该线源码两轮均未获取，整条线维持排除。
- 设备验收范围不变：仍仅 0.1.105 + torch/torch_musa 2.9.0.post1。

### 边界语义（真实求值器探针矩阵）

在独立进程将 `_engine.compat.distribution_version` 打桩为被测版本后调用
`check_version_gate`（`SpecifierSet.contains(prereleases=True)`），对放宽后的 gate
逐一探测：

| 版本 | 结果 | 依据 |
| --- | --- | --- |
| 0.1.85、0.1.86rc1 | skip | 下界；`<` 对同 base 预发布候选特判拒 rc |
| 0.1.86、0.1.97+vendor、0.1.103、0.1.105 | APPLY | 窗口内 |
| 0.1.104、0.1.104rc1、0.1.104.dev5、0.1.104.post1 | skip | `!=0.1.104.*` 通配（等值 `!=0.1.104` 挡不住后缀） |
| 0.1.106、0.1.106rc1、0.1.200 | APPLY | 声明窗口内放行（未源码核对） |
| 0.2.0.dev1、0.2.0rc1、0.2.0、0.2.0.post1、0.2.1 | skip | `<0.2.0` 上界 |

packaging 的 `<` 运算符仅在“边界与候选同 base 且候选为预发布”时拒绝预发布候选，
因此 `<0.2.0` 无需额外排除项即自动拒绝 0.2.0 整条预发布线（dev/rc）——与上午
`<0.1.104` 拒 0.1.104rc1 同一机制；窗口内 0.1.x 预发布（如 0.1.106rc1）放行属
维护决策的既定语义。

### 测试同步与验证

- 参数表同步：`test_torchada_sampling.py::test_loader_version_gate` 与
  `test_image_version_gates.py::test_torchada_loader_gate_precedes_factory` 各追加
  `("0.1.106", True)`、`("0.2.0rc1", False)`、`("0.2.0", False)`；后者以真实引擎
  断言 skip 分支（`status == "skipped"`、detail 含 "does not match"、工厂未被调用、
  目标属性未被改写）。
- 定向回归（torchada 0.1.105 + torch/torch_musa 2.9.0.post1，8×MTT S5000；
  `test_torchada_sampling.py + test_image_version_gates.py + test_torch_ops.py +
  test_ledger.py`）：run 2、run 3 同命令连续全绿 **749 passed，EXIT=0**
  （119.32s / 116.72s；日志 `/tmp/tma-gate-order1.log`、`/tmp/tma-gate-order3.log`）。
- run 1（同命令首轮）6 failed / 743 passed：sdpa 设备用例 2 个
  （`test_sdpa_layout_device_gradients_and_autocast`、
  `test_empty_additive_rows_device_reference`）、test_ledger 纯 AST 静态检查 2 个
  （accelerate 套件模块）及 2 个未能记录名。当时日志仅经 `tail -5` 截断保存
  （操作失误，如实记录），traceback 已丢失；静态内容用例在文件未变更时不可能翻面，
  设备用例时长差异（run 1 仅 71s vs 绿跑 116–119s）与设备用例中途出错提前退出一致。
  两次同序重跑未复现，按 AGENTS §5.3(3) 记为未定界一次性异常，与本轮 diff 零接触面
  （gate 改动不触及 sdpa/accelerate 路径）。

```bash
# 探针/回归复跑（线程预算经环境变量传入，不注入 TMA_UT_THREADS）
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
NUMEXPR_NUM_THREADS=8 VECLIB_MAXIMUM_THREADS=8 \
python3 -m pytest tests/test_torchada_sampling.py \
  tests/test_image_version_gates.py tests/test_torch_ops.py \
  tests/test_ledger.py -q
```
