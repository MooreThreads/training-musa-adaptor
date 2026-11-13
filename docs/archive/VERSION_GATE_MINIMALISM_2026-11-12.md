# version-gates 声明形式收敛：最少相关子句与发行线区间（2026-11-12）

## 0. 环境与任务来源

| 项 | 值 |
|---|---|
| 设备 | 8× MUSA（MTT S5000 80GiB）；本轮 CI 侧 CPU 排除 `0,1,32,33,64,65,96,97` |
| 软件 | Linux 5.15；Python 3.12.13；pytest 7.2.2 |
| 栈 | torch 2.9.0.post1（build 树 `/home/pytorch`）；torch_musa 2.9.0.post1（build 树 `/home/torch_musa`）；torchvision 0.22.1+6b25dcc；torchada 0.1.105；transformer-engine 2.13.0+2f2df9fb；transformers 5.16.1；accelerate 1.15.0；megatron-core 0.19.2；deepspeed 0.19.7 |

任务（用户指示，2026-11-12，五条意见）：

1. 很多 patches 的 version-gate 与 torch/torch_musa 没有强相关性，不必把 torch/torch_musa
   列在每个 patch 的 version-gates 中；
2. 即使需要约束 torch/torch_musa，只约束一个就够（两个包版本一定配套）；
3. 不要约束到 git-hash 的程度，`.post*` 等后缀也没必要，`x.x.x` 版本号判断足够；
4. 尽量不用 `==` 约束（环境轻微变化就会导致 patch 失效）；
5. 每个 patch 的 version-gates 约束数量不要太多，仅保留直接相关的。

意图：避免 adaptor 频繁刷新 version-gates，避免用户使用过程中 patch 偶然失效；
可以稍微牺牲 gate 严谨性换取泛化能力。授权链：用户显式维护决策（AGENTS §3.3
“不能为消除失败随意扩大范围”的例外须有维护决策来源，本记录即该来源）。

## 1. 五条意见的逐条评估与采纳

| 意见 | 评估 | 处置 |
|---|---|---|
| 1. torch/torch_musa 不必列在每个 gate | 成立。审查确认大量 torch/torch_musa 子句是环境快照式复制：补丁目标在 transformers/deepspeed/megatron 等，vendor 栈子句与补丁契约无直接关系 | **删 torch 子句 108 处**（终态 0）；**删 torch_musa 代理子句 168 处**，仅保留直接作用于 torch_musa 自身行为的 109 处（torch-musa.optim、tls、streams、device、distributed 等 torch 目标族） |
| 2. torch/torch_musa 只约束其一 | 成立。vendor 镜像中两者配套构建发布（镜像核查表同版本号），并列约束是冗余且双倍失效面 | 采纳：并列处一律删 torch 留 torch_musa（gate 语义上 torch 目标补丁以 torch_musa 行为为契约锚点）。终态无任何补丁同时约束两者 |
| 3. 不约束到 git-hash / `.postN` | 成立。`+hash`/`.postN`/`.dev` 子句在同事重建包（同号换 build）时逐次失效，正是"频繁刷新 gate"的主因 | 采纳：`==` 点锁全部改发行线区间（§2 PIN 表）；子句内不再出现 `.postN`/`+hash`/`.dev`。`x.y.z` patch 号保留为下界/上界（如 `>=2.7.1,<2.7.2` 窄组 13 处保留——上界编码 2.7.1 行缺陷适用性，见 TORCH_MUSA_WINDOW_EXTENSION_2026-11-12 §1） |
| 4. 尽量不用 `==` | 成立。`==` 对 rc/dev/post 变体全拒绝，是"偶然失效"的直接来源 | 采纳：51 处 `==` 全部消除（49 处转区间/整条删除 + 2 处随 torch twin 删除）。**例外保留 `!=` 3 处**（排除已证实坏版本，语义与 `==` 相反，不属失效面）：`torchada !=0.1.104.*`（ops.py，0.1.104 源码两轮不可得，整线排除）、`flash-attn-3`/`mate` `!=0.2.7`（sdpa_flash.py，已知坏版本） |
| 5. 约束数量不要太多 | 成立。多子句 AND 每多一项就多一个失效面 | 采纳：gate 长度分布 `{0:9, 1:117, 2:154, 3:103, 4:20, 5:6, 6:1}` → `{0:9, 1:246, 2:141, 3:12, 4:1, 5:1}`；3 子句以上从 130 处降至 14 处。9 个空 gate 为既有无条件补丁（本轮前即空，非误清空，见 §5 校验） |

**严谨性换泛化的边界**：区间不写成兼容承诺——上界沿用"有说明的保守核查边界"语义
（AGENTS §6.3）；精确构建/源码指纹约束**不删除而是移入工厂探针**（§3），环境快照
精度由探针在导入时活体核对，gate 只承担发行线粗筛。

## 2. 变更范围（census 与 mapping）

- 规模：410 补丁 / 103 模块不变；**248 个补丁的 gate 变更**（mapping 248 条），
  覆盖 70 个模块文件；其余 162 补丁 gate 未动。
- 子句计数（before → after）：torch **108 → 0**、torch_musa **277 → 109**、
  sglang 2 → 1；其余发行版（transformers 191、megatron-core 75、deepspeed 66、
  megatron-bridge 36、triton 8、kernels 8、mate 9、torchvision 6、ms-swift 5、
  flash-attn-3 5、fla-core 4、flash-attn 3、timm 3、apex 3、accelerate 12、av 1、
  gguf 1、peft 1、huggingface-hub 1、torchada 1、transformer-engine 21、
  mcore-bridge 3）计数不变——`==` 原位换区间，条数不变。
- vendor 形态（after）：301 补丁不含 torch/torch_musa 子句 + 109 补丁仅含 torch_musa 子句。

mapping 变更类别聚合（248 条）：

| 类别 | 条数 |
|---|---|
| 删 torch_musa 代理子句（合计，含与下列组合） | 168 |
| 删 torch twin 子句（合计） | 108 |
| `triton ==3.2.0` → `>=3.2,<3.3` | 8 |
| `kernels ==0.16.2` → `>=0.16,<0.17` | 8 |
| `torchvision ==0.22.1+6b25dcc` → `>=0.22,<0.23` | 6 |
| `torch_musa ==2.9.0.post1` → `>=2.9.0,<2.10.0` | 5 |
| `fla-core ==0.5.2` → `>=0.5,<0.6` | 4 |
| `flash-attn ==2.8.3.post2` → `>=2.8.3,<2.9` | 3 |
| `timm ==1.0.16` → `>=1.0.16,<1.0.17` | 3 |
| `apex ==0.1` → `>=0.1,<0.2` | 3 |
| `accelerate ==1.12.0` → `>=1.12,<1.13` | 2 |
| `mate ==0.2.8` → `>=0.2.8,<0.2.9` / `megatron-core ==0.19.2` → `>=0.19,<0.20` / `sglang ==0.5.6.post2` → `>=0.5.5,<0.6` / `gguf ==0.19.0` → `>=0.19,<0.20` / `av ==17.1.0` → `>=17.1,<17.2` / `deepspeed ==0.19.3+d9080f7f` → `>=0.19.3,<0.20` | 各 1 |
| `sglang ==0.0.0.dev13011+gfba6600cd.d20261017` 整条删除（工厂快照检查承担精确性） | 1 |

构建规则（build_mapping.py）：torch 子句一律删；torch_musa 子句按形态分流——
WIDE（上轮放宽到 `<2.10.0` 的宽形）一律删，LOWER29（`>=2.9.0,<2.10.0` 形）仅
DROP_MUSA_LOWER29 白名单 37 id 删（megatron pipeline 家族、qwen3-vl/3_5 vision
窗口修复、accelerate 窗口修复、timm/mate 变体选择器、torchvision codec 家族、
flash-attn SHA 指纹族、deepspeed 双 build 族——均以主发行包子句或工厂指纹为实际
选择器），NARROW/窄组保留；`==` 走 PIN_MAP 逐条映射，未映射 pin 报错；
`distinguishable()` 对变体族检查新旧 gate 仍可区分（防空洞/重叠），仅
LAYERED_PAIR_BASES（diffusion-gemma.rope.fp32-outer-product 分层对）豁免不重叠要求。

## 3. 精确性归属：工厂探针

gate 放宽后，"只对当前审计 build 生效"的精确性由工厂探针承担（导入时活体核对，
环境快照变化即拒绝），gate 只做发行线粗筛：

- `torch/tls.py`：`torch.version.git_version != _BUILD` 精确 build 检查（tls.py:67）；
- `transformers/fa2_unequal.py`：`_BACKEND_SHA` vendor musa.py SHA 指纹（fa2_unequal.py:93）；
- `torch/triton_bench.py`：`inspect.signature` 逐参核对 vendor do_bench 协议（triton_bench.py:86-89）；
- `flash_attn.py`：flash-attn 源码指纹 + 已知元数据双检；
- `torch/triton.py`：`replace_vendor_sglang_next_power` 的
  `distribution_version("sglang") == "0.5.6 快照"` 精确比对（快照检查在工厂内，
  gate 只留 `>=0.5.5,<0.6` 发行线）；
- `torch/optimizer.py`：`_INIT_SHA`/`_SETSTATE_SHA` AST digest + 逐字段 bytecode 比对。

以上探针在 gate 放宽后行为不变；`sglang ==0.0.0.dev...` 子句删除后，
vendor-20261017 变体的精确性完全落在其工厂快照检查上。

## 4. 与旧 gate 直接矛盾的措辞更新（10 处）

gate-claim 句（新 gate 下为假）改写为精确性归属工厂探针/证据范围表述；证据范围句
（"hardware evidence is limited to..."类，仍真）保留：

| 位置 | 旧 → 新（要点） |
|---|---|
| tls.py:130 | "Do not generalize ... by widening version gates" → "exact-build precision stays in the factory git-version probe" |
| flash_attn.py:129 | "only installed 0.2.8 is enabled" → "the 0.2.8 release line is gate-enabled, with factory source fingerprints and known metadata required" |
| fa2_unequal.py:524 | "The gate is exact to this vendor source" → "The factory SHA check is exact ..., not a claim about all FA2 providers" |
| optimizer.py:231 | "Only the current 2.9.0 vendor build is enabled; 2.9.1 is ..." → "Hardware validation is the current 2.9.0 vendor build; the gate spans the audited 2.9 line, and <2.10 is a conservative unvalidated boundary ..." |
| optimizer.py:241 | 同上模式 |
| optimizer.py:251 | 同上模式 |
| triton_bench.py:101 | "only the installed vendor signature and Torch/MUSA 2.9.0.post1 enabled" → "the factory signature check selects the installed vendor build, hardware evidence is Torch/MUSA 2.9.0.post1" |
| triton.py:231 | "2.9.1 is an unverified conservative boundary" → "<2.10 is an unverified conservative boundary, not a proven incompatibility" |
| accelerate/data_loader.py:26-27 | "Torch-MUSA is limited to the validated 2.9.0 line; 2.9.1 and later..." → "Device validation covers the Torch-MUSA 2.9.0 line only; later stacks need separate device checks" |
| accelerate/data_loader.py:108-110 | "the 2.9.1 upper bound conservatively excludes..." → "the factory bounds applicability to the audited Torch APIs; later vendor stacks are unvalidated ..." |

保留未动（新 gate 下仍准确）：streams.py:56、ddp.py:152、model_shapes.py:154
（musaa 2.7.1 窄窗口未变）、fa2-features 上界句、peft.py:16、silu.py:67 及全部
"hardware evidence/device validation is limited to..." 证据范围句。

## 5. 工具链与执行记录

| 步骤 | 工具 | 结果 |
|---|---|---|
| 前置 census | runs/gate_policy_20261112/census.py | 410 补丁/103 模块快照（census.json） |
| mapping 构建 | build_mapping.py（PIN_MAP/DROP_MUSA_LOWER29/LAYERED_PAIR_BASES/distinguishable） | 248 条，0 未映射 pin，0 区分性违例（mapping.json/mapping.md） |
| 落盘 | apply_mapping.py（per-patch id 锚点，inline 元组/模块级常量双形态，候选一致性强校验） | 161 blocks / 70 files / 248 matched，0 abort |
| 终态校验 | verify_after.py（逐行相等 + hygiene：无裸 torch 子句、无 `==`/`~=`/`+local`/`.postN` 子句（`!=` 3 处白名单例外）+ 前后分布统计） | **ALL CHECKS PASSED: final registry state matches mapping.json**（census_after.json/log） |

既有 9 个空 gate 补丁（census 前后均空，非本轮清空）：torch.cuda.compat-layer
（base/megatron-late-boundary/transformers/transformers-late-boundary ×4）、
megatron.te.quantized-model-init.delayed-compat、megatron.te.grouped-linear.mem-monitor-compat、
megatron.te.factory-shim.torchscript-compat、megatron.te.utils-module.safe-seed、
mcore_bridge.ssm.gated-delta-rule.tilelang。

## 6. 测试同步与验收

**期望值重算方法（AGENTS §6 步骤 4）**：全部门控测试期望按新 gate 机械重算，基准是
真实引擎语义实测——monkeypatch `distribution_version` 后逐 (gate, version) 调
`check_version_gate` 建立边界表。实测确认预发布接受规则为 **base_version 严格落在
区间内部才接受**：下界 rc 拒（2.9.0rc1 对 `>=2.9.0`、5.16.0rc1 对 `>=5.16.0,<5.17`），
上界 rc 拒（2.10.0rc1 对 `<2.10.0`、5.17.0rc1 对 `<5.17`），区间内部 rc 收
（0.19.2rc1 对 `>=0.19,<0.20`、2.9.1rc1 对 `>=2.9.0,<2.10.0`）；`.postN` 随 base
放行（`>=X` 收 X.postN）；`+local` 段忽略。删除行仅限新 gate 下恒真/恒假触达不了的
死行，保留行全部有实测表条目对应，无手工放宽断言。

**三轮同步与 sweep 对账**：

| 轮次 | 范围 | 结果 |
|---|---|---|
| 首轮 sweep（测试同步前） | 全量 | 309 failed = 253（第一轮覆盖修复）+ 2 + 54（inventory 盲区） |
| 第一轮同步 | inventory 内 61 文件中的 14 个门控文件 + 台账契约 | 定向复跑 838 passed |
| 二轮 sweep | 全量 4424 项 | 4293 passed, 56 failed, 75 skipped |
| 第二轮同步 | 12 个文件：10 个从未入 inventory（54 处）+ tied_disk_index / offload_fallback 各 1 处漏修 | 定向复跑 249 passed, 3 skipped（均为 TMA_RUN_INTEGRATION 门控集成用例），139.92s |
| 终 sweep | 全量 4387 项 | **4312 passed, 75 skipped, 0 failed**，2295.17s |

收集数对账：4424 → 4387（-37）恰等于第二轮 12 文件净删参数行（删 45 / 增 8，
torch_tls 5→5 不变）；skip 集合与改动前 sweep 逐行 diff 完全一致（51 行 SKIPPED
摘要，仅编辑文件内 skip 装饰器行号漂移），无 gate 变化引入的新增 skip。inventory
只收集当时已知文件是其结构性盲区，本轮暴露后门控验收一律以全量 sweep 为准。

**lint**：第一轮编辑后 black --check 对换行偏差失败一次 → black 写模式重排 28 个
文件（仅格式，无语义变化）→ lint.sh 全绿（2026-11-12 23:26）；第二轮 12 文件编辑
后终态 lint.sh 全绿（ruff / black --check / isort / mypy 130 源文件 / check_docs
173 文档，exit 0），black 未再改动任何文件。

**sdpa 窄组复核**：`torch.ops.sdpa` 族 `>=2.7.1,<2.7.2` 窄组保留（§2、§8）——上界
编码 2.7.1 行缺陷修复的适用性，非未核查维护边界；test_torch_ops.py 的 admits_2_8
参数化（窄/宽分组显式断言）在终 sweep 全绿。

## 7. 文档与台账同步

- AGENTS.md §3.3 新增 gate 声明形式 bullet（最少直接相关子句；torch/torch_musa
  只约束其一；发行线区间，不用 `==`/hash/`.postN`；精确性归工厂探针；坏版本 `!=`）；
  §6 步骤 3 补声明形式引用、步骤 4 补"按新边界机械重算既有门控测试期望，不手工放宽断言"。
- CONTRIBUTING.md §4 新增"gate 声明形式"段（同上要点，指向本节方法）。
- docs/PATCH_LEDGER.md 新增 2026-11-12 节（见台账）。

## 8. 未完成验收与限制

- 区间内未获取源码的版本仍记为**未核实**：放宽是维护决策下的保守核查边界 +
  工厂探针活体拒绝的组合，不是整个区间的兼容承诺（AGENTS §6.3、§1）。
- `!=` 3 处例外保留（torchada 0.1.104 线、flash-attn-3/mate 0.2.7）——已知坏版本
  证据排除，语义是"排除坏版本"而非"锁定好版本"，不属本轮消除对象。
- 窄组（`>=2.7.1,<2.7.2`×13、`>=2.7,<2.8`×1 等）保留：上界编码补丁适用性
  （2.7.1 行缺陷修复目标），非未核查维护边界，不属"最少相关"可删对象。
- sglang vendor-20261017 变体的精确性完全依赖工厂快照检查；工厂拒绝路径已有测试，
  但 metadata 缺失场景下的"gate 放行 + 工厂拒绝"组合行为以既有测试为准。
