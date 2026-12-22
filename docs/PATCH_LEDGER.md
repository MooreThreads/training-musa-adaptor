# 补丁台账（逐 ID）

[文档导航](README.md) · [能力边界](compatibility.md) · [证据归档](archive/README.md)

本表是唯一权威状态表：每个补丁 ID 的实现与验证状态逐条维护，不用通配符
代替；能力在通过相应检查前不进入"已验证"列。

门控策略：megatron 补丁全部声明 `megatron-core` 门控；上界按
core_v0.17/0.18/0.19 分支逐目标校准（接口在边界处明显变化的拆分为独立
变体补丁，目标被移除/改名的封在移除线；0.17 变体边界写作 `0.17.0rc0`，
因上游 `core_v0.17.0` tag 报告该版本号），策略见
[patches/megatron/__init__.py](../src/training_musa_adaptor/patches/megatron/__init__.py)。

目录重组不改变补丁 ID、版本门控、注册顺序或 suite 选择。Torch 实现在 `patches/torch/`，
引擎在 `_engine/`；以下记录描述各自运行时的验证范围，不因整理文档升级为新的验收结论。

## 2026-11-13 muon/Checkpoint 补丁 gate 对齐 §3.3 声明形式

远程合入的 muon 系列（8 模块 21 补丁）与 checkpoint_validation（2 补丁）沿用 `==`
点锁与 torch/torch_musa 并列旧形式，与 AGENTS §3.3 及 2026-11-12 收敛轮
（[记录](archive/VERSION_GATE_MINIMALISM_2026-11-12.md)）不一致，本轮对齐；
旧行为见 2026-11-11 两节，本节登记终态。

| Patch ID | 变更 | 验证 |
|---|---|---|
| muon 系列 21 补丁的 gate（8 个 `muon_*.py` 模块，含 `megatron.bridge.python310.typing-self`） | `("megatron-bridge ==0.6.2",)` → `("megatron-bridge >=0.6.2,<0.6.3",)`。下界=已审计 v0.6.2（16/16 目标体匹配）；上界 `<0.6.3` 为未核查版本的保守边界，非证实不兼容点（0.6 线仅 0.6.0/0.6.2，0.6.3 未发布；v0.6.0 有 1 处目标体不同，故下界不外扩）。精确构建与 fork 漂移由工厂 `backends.bridge.replacement(source_sha256(...))` 及 `OPTIMIZER_CONFIG_SHA` 探针承担 | ✅单元：test_bridge_muon `test_bridge_gate` 期望按引擎实测边界表机械重算——既有 6 行不变（0.5.1/0.6.0/0.6.2rc1 拒、0.6.2/0.6.2+vendor 收、0.6.3 拒），新增 0.6.2.post1 收、0.6.3rc1 上界 rc 拒 |
| `torch.checkpoint.fast-shard-validation` / `.fast-plan-validation`（`_GATES` 常量） | `("torch ==2.9.0.post1", "torch_musa ==2.9.0.post1")` → `("torch_musa >=2.9.0,<2.10.0",)`。删 torch twin（vendor 配套只约束其一，优先 torch_musa）；`.postN` 点锁转 2.9 发行线区间（与 2026-11-12 PIN_MAP 同映射）。源码审计跨 v2.8.0/v2.9.0/v2.9.1（v2.9.1 契约保留，见 [checkpoint 校验](CHECKPOINT_VALIDATION.md)）；精确构建由 `_SHARDS_SHA`/`_PLAN_SHA` 工厂探针承担 | ✅单元：test_checkpoint_validation `test_version_scope` 重算（torch 列不再受约束，原拒绝行转放行）并补 musa 窗口边界行（2.8.0/2.9.0rc1 拒、2.9.0 及 `.postN`/2.9.1rc1 收、2.10.0rc1/2.10.0 拒）；`test_engine_rejects_other_build` 更名 `test_engine_rejects_out_of_line_version`，窗外锚点 2.9.1→2.10.0（2.9.1 已入窗）并断言拒绝原因 |

muon 源文件无其他 gate-claim 措辞（仅 `upstream=` 证据范围句，保留）；
BRIDGE_MUON.md / CHECKPOINT_VALIDATION.md 的 gate 表述同步为发行线+探针归属。
期望重算基准为引擎实测边界表（预发布仅 base 严格落区间内部才接受、`.postN` 随
base 放行），与本轮 gate 变更同批验证。

同轮 lint 收口（无 gate 语义变化）：lint.sh 此前终止于 `black --check --quiet`
的静默失败（`--quiet` 吞掉违规列表后零输出退出，后续步骤未运行），r4 复跑 exit=0。
10 个文件在 HEAD 即违反 CI 锁定的 black 26.5.1（7 个 muon 源文件、
test_bridge_muon.py、两个 smoke 脚本；2026-11-11 历史节自述"Black 检查通过"与
实测不符，历史记录不改写，以本节为准），按 §5.3.3 必要同范围机械格式化——探针
哈希对象是上游目标源码，不受本方文件格式化影响。mypy 首次真正运行暴露两处既有
报错并同范围修复：`backends/bridge.py` 改提前 return（行为等价，d532274 带入）；
`muon_compat.py` 动态 TypedDict 基类子类化加 `# type: ignore[call-arg]`
（循 layer_norm.py 先例，运行时结构不动）。

## 2026-11-12 version-gates 声明形式收敛（最少相关子句与发行线区间）

五条维护意见（不必把 torch/torch_musa 列入每个 gate、两者只约束其一、不约束到
git-hash/`.postN` 精度、尽量不用 `==`、只保留直接相关子句）经逐条评估采纳为声明
形式约束（AGENTS §3.3）。本轮 248 个补丁的 gate 重写：删 torch 子句 108 处（终态 0）
与 torch_musa 代理子句 168 处（终态 109，仅直接作用于 vendor 栈行为的补丁保留，无任何
补丁同时约束两者）；51 处 `==` 点锁全部转发行线区间，子句不再出现 git hash / `.postN` /
`.dev` 后缀（`!=` 坏版本排除 3 处例外保留）；3 子句以上 gate 从 130 降至 14 处。
精确构建与源码指纹约束不删除、移入工厂探针（行为不变），gate 只承担发行线粗筛；
放宽后的范围是维护决策下有说明的保守核查边界，不是整个区间的兼容承诺。逐条评估、
census/mapping/verify 工具链、10 处措辞同步、窄组保留理由与两轮测试对账见
[声明形式收敛记录](archive/VERSION_GATE_MINIMALISM_2026-11-12.md)。

| Patch ID | 变更 | 验证 |
|---|---|---|
| 248 个补丁的 version_gates（70 个模块文件） | 见上文与记录 §2：torch 子句全删；torch_musa 仅留直接目标族；`==` 按 PIN 表逐条转区间；WIDE 形删 / LOWER29 白名单 37 id 删 / 窄组保留；变体族 distinguishable() 空洞/重叠校验通过 | ✅单元：终态 registry 与 mapping.json 逐行相等 + hygiene 检查（无裸 torch 子句、无 `==`/`~=`/`+local`/`.postN` 子句）；第一轮 14 + 第二轮 12 个门控测试文件期望按真实引擎实测语义机械重算（预发布仅 base 严格入区间才接受，`.postN`/`+local` 后缀随 base 处理）；两轮定向复跑 838 与 249 passed；终 sweep 4312 passed / 75 skipped（skip 集合与改动前逐行一致）/ 0 failed |
| sdpa 窄组 13 处（`torch.ops.sdpa` 族 `>=2.7.1,<2.7.2` 等） | 复核后保留：上界编码 2.7.1 行缺陷修复的适用性（非未核查维护边界），不属"最少相关"可删对象 | ✅单元：test_torch_ops.py 的 admits_2_8 参数化（窄/宽分组显式断言）在终 sweep 全绿 |

## 2026-11-12 torch_musa 版本窗口放宽与 TE hash 解耦（维护决策）

torch_musa 与 transformer-engine 由同事维护、频繁重建（TE 2.13.0 多个 build 同号共存）。
经维护决策，这两个包的 version-gate 按例外规则处理，不按外部开源包逐发行 tag 严格
校准：torch_musa 上界统一放宽到 `<2.10.0` 族；TE gate 与 build hash 解耦，按
`>=2.13,<2.14` 发行线 + 工厂逐 build 活探针裁决。`<2.10.0` / `<2.14` 是有说明的保守
核查边界（未获取源码的后续版本记为未核实，非已证实不兼容点）。census、门控探针矩阵、
hash 解耦证据与本轮连带的测试修复见
[窗口放宽记录](archive/TORCH_MUSA_WINDOW_EXTENSION_2026-11-12.md)。

| Patch ID | 变更 | 验证 |
|---|---|---|
| 142 处 `torch_musa` gate 字符串（下界逐一保留） | 上界 `<2.9.1` 族（含 `!=2.8.*` 排除）→ `<2.10.0` 族；放宽后全量存量：`>=2.7.1,<2.10.0`×101、`>=2.9.0,<2.10.0`×38、`>=2.7.0,<2.10.0`×1、`>=2.7,<2.10.0`×1、拼写变体 `<2.10`（无 .0）×7；原 `!=2.8.*` 随之取消（torch_musa 无 2.8 发行线，未来出现 2.8.x 按声明维护边界放行） | ✅单元：门控探针矩阵 88 格——窗口内（2.7.1/2.9.0.post1 及同基后缀）放行、上界线整条拒绝（2.10.0rc1/dev1/post1）、低于下界拒绝、packaging 预发布规则逐格断言；✅硬件：点名两用例 2 passed（88.50s）；58 文件复跑与全量结果见记录 §验收 |
| 18 处保留窄 gate | `>=2.7.1,<2.7.2`×13、`==2.9.0.post1`×4、`>=2.7,<2.8`×1（ops.py SDPA）。上界编码补丁适用性/精确审计而非未核查维护边界：2.7.1 行缺陷修复（upstream 记录 2.7.1 特有目标）不因窗口放宽而宣称对新版本仍必要；`==2.9.0.post1` 与 `torch ==2.9.0.post1`/`triton ==3.2.0`/`megatron-core ==0.19.2` 并列为单 build 审计 | 逐条文件与理由见记录 §census；`torch.ops.sdpa` 组的窄/宽分组由 test_torch_ops.py `admits_2_8` 参数化显式断言（35 passed） |
| `te.musa.runtime-state-probes`（合并 `.te2134d33` 变体） | gate `transformer-engine==2.13.0+213a232e` → `>=2.13,<2.14`；torch_musa `<2.9.1` → `<2.10.0`；变体注册块删除（旧 ID 配置影响见 2026-10-30 节退役行） | ✅单元：TE 边界探针——2.14.0rc1/2.14.0/2.15.0 拒、2.13.x 任意 +hash 后缀放行（hash 解耦）、companion torch `>=2.9.0,<2.9.1` 不变；装机 2.13.0+2f2df9fb 上游已移除查询 clobber、工厂 live probe 主动拒绝（upstream 字段保留三 build 审计链 651a47b7/213a232e/4d33acc2） |
| `te.musa.autocast-dtype.te2134d33`（torch_musa 子句放宽） | torch_musa gate `<2.9.1` → `<2.10.0`（TE gate 前一轮已至 `>=2.13,<2.14`） | 探针矩阵同上；三导入序冒烟不受影响，见记录 §验收 |

连带修复（非补丁）：58 文件子集复跑暴露 torchvision（CUDA 构建）先于 torch_musa 导入
破坏 PrivateUse1 设备注册的厂商栈 import-order 问题（§5.3 定性既有问题，非本轮回归），
tests/test_image_codecs.py 增加模块级顺序保护；纯库级最小复现与调查链全文见记录
§污染调查。本轮台账不因此新增支持声明。



对照外部官方开源 modelscope/ms-swift 的 29 个发行 tag 源码（tag/SHA 对照表、逐函数
AST 证据与 v3.x 排除分析见[审计记录](archive/MS_SWIFT_GATE_EXTENSION_2026-11-11.md)），
5 个 ms-swift 补丁 ID 的 version_gates 从 `ms-swift >=4.5.0,<4.5.4` +
torch/torch_musa `>=2.9.0,<2.9.1` 改为仅 `ms-swift >=4.0.0,<4.6.1`。
验证记号：✅硬件 = 真实 MUSA 栈验证；✅单元 = 单元/桩测试通过；⚠️ = 已知限制。

| Patch ID | 变更 | 验证 |
|---|---|---|
| `ms-swift.safe-ddp.host-barrier-proxy` / `.host-barrier-context` | ms-swift 下界降至 v4.0.0（契约首次成立），上界 `<4.6.1` 为保守核查边界；移除 torch/torch_musa 门控（行为由运行时探针决定，非发行版版本） | ✅单元：11 组门控边界（v3 尾 3.12.6 拒绝、下界 4.0.0 放行、4.6.1 拒绝、预发布/local 后缀、torch 2.8.0/3.1.0 与 torch-musa 2.7.1 放行）经真实引擎 register/install/uninstall，拒绝分支断言未替换与原因；✅硬件：既有双 rank 主机等待与 109 步训练结论不受影响（本轮行为代码未改，栈 ms-swift 4.5.3 在新区间内）。源码证据：v4.0.0–v4.5.3 三个契约函数 AST 逐 tag 一致，v4.6.0 仅 `init_process_group` 增 mccl 默认后端分支（经代理 dist 透传，非包装目标）；v4 全线 `safe_ddp_context` 调用方全部在 rebind 前缀内 |
| `ms-swift.{sft,pt,rlhf}.cli-mccl-cleanup` | 同上门控变更；`swift.pipelines.train` 入口在 25 个 v4 tag 全部存在，cli/pt.py、cli/rlhf.py 全线字节一致，cli/sft.py 仅 try_init_ray import 变化（v4.3.0 处），调用路由不变 | ✅单元：同一 11 组门控边界 + 契约回归；✅硬件：4 个 musa 双卡 CLI lifecycle 子进程用例（真实 torch/torch_musa 2.9.0.post1 栈，sft/pt/rlhf 三路由 + rank 错误传播）通过；既有 2026-10-21 双 rank CLI 验收不受影响 |

上下界与排除理由：下界 v4.0.0 = `swift.pipelines.train` 入口 + CLI 模块体调用路由 +
torch_utils 契约 + safe_ddp_context 调用方全部落入 rebind 前缀的首次同时成立；
v3.9.3–v3.12.6 的目标函数 AST 与 v4 相同，排除依据是**调用方拓扑**（swift.llm.\*/
swift.megatron.\* 在前缀外，stale from-import 保住未包装上下文）与
`swift.pipelines` 不存在，非函数契约差异；v3.0.0 另缺契约本身。`<4.6.1` 是
v4.6.0 审计纳入后、4.6.x 后续未获取源码的有说明保守边界，**不是已证实的
不兼容点**。源码审计范围 ≠ 硬件验证范围：本轮除 v4.5.3（本机栈）外未做逐版本
硬件验证。⚠️ 首轮 12 个测试失败系 site-packages 旧拷贝（非 editable 安装残留）
导入被测模块，按 AGENTS §5.2 重装 editable 后 59 项全部通过（含 4 个 musa
双卡 lifecycle），教训记入审计记录 §8。
## 2026-11-11 Checkpoint 元数据校验迁移

从 SFT 工作区 `hook/` 迁入 `torch_ops` suite；精确门控 torch / torch_musa
2.9.0.post1，并检查目标源码。源码审计、输入边界及 CPU 微基准见
[checkpoint 校验](CHECKPOINT_VALIDATION.md)。

| Patch ID | 行为 | 验证状态 |
|---|---|---|
| `torch.checkpoint.fast-shard-validation` | 多维 shard 元数据分块比较，保留一维排序、零尺寸语义及原始异常；修复两个调用方别名 | 真实 PyTorch 元数据对照、随机输入、分块边界、签名、版本门控及撤销所有权；多 rank 保存/续训未验收。 |
| `torch.checkpoint.fast-plan-validation` | chunk bounds/overlap 向量化，保留单/多 plan 填充规则、Python 整数体积及原始诊断 | 真实 PyTorch 元数据结果和日志对照、CPU DCP roundtrip、Bridge 自动激活；多 rank 保存/续训未验收。 |

## 2026-11-11 Bridge 0.6.2 patch 系列迁移

仅覆盖提供的 0001–0003 patch；精确版本门控与函数源码摘要双重检查。
实现、源码对照及验收边界见 [Bridge Muon](BRIDGE_MUON.md)。

| Patch ID | 行为 | 本轮验证状态 |
|---|---|---|
| `megatron.bridge.python310.typing-self` | `megatron.bridge` | 单元与真实未修改源码 import/config smoke；多 rank 更新、保存恢复及性能未验收。 |
| `megatron.bridge.muon.model-kwargs` | `models/model_provider:GetModelKwargs` | 源码摘要、TypedDict 可选字段及真实 import smoke；完整训练未验收。 |
| `megatron.bridge.muon.optimizer-config` | `megatron.bridge.training.config:OptimizerConfig` | 单元与真实未修改源码 import/config smoke；多 rank 更新、保存恢复及性能未验收。 |
| `megatron.bridge.muon.container-optimizer-annotation` | `megatron.bridge.training.config:ConfigContainer.__annotations__` | 单元与真实未修改源码 import/config smoke；多 rank 更新、保存恢复及性能未验收。 |
| `megatron.bridge.muon.container-optimizer-field` | `megatron.bridge.training.config:ConfigContainer.__dataclass_fields__` | 单元与真实未修改源码 import/config smoke；多 rank 更新、保存恢复及性能未验收。 |
| `megatron.bridge.muon.config.checkpoint-config.finalize` | `megatron.bridge.training.config:CheckpointConfig.finalize` | 单元与真实未修改源码 import/config smoke；多 rank 更新、保存恢复及性能未验收。 |
| `megatron.bridge.muon.config.container.validate` | `megatron.bridge.training.config:ConfigContainer.validate` | 单元与真实未修改源码 import/config smoke；多 rank 更新、保存恢复及性能未验收。 |
| `megatron.bridge.muon.config.validate-and-sync-distributed-optimizer-settings` | `megatron.bridge.training.config:_validate_and_sync_distributed_optimizer_settings` | 单元与真实未修改源码 import/config smoke；多 rank 更新、保存恢复及性能未验收。 |
| `megatron.bridge.muon.model_provider.model-provider.provide-distributed-model` | `megatron.bridge.models.model_provider:ModelProviderMixin.provide_distributed_model` | 单元与真实未修改源码 import/config smoke；多 rank 更新、保存恢复及性能未验收。 |
| `megatron.bridge.muon.model_provider.get-model` | `megatron.bridge.models.model_provider:get_model` | 单元与真实未修改源码 import/config smoke；多 rank 更新、保存恢复及性能未验收。 |
| `megatron.bridge.muon.optim.setup-optimizer` | `megatron.bridge.training.optim:setup_optimizer` | 单元与真实未修改源码 import/config smoke；多 rank 更新、保存恢复及性能未验收。 |
| `megatron.bridge.muon.optim.optimizer-state-is-fp32-adam` | `megatron.bridge.training.optim:_optimizer_state_is_fp32_adam` | 单元与真实未修改源码 import/config smoke；多 rank 更新、保存恢复及性能未验收。 |
| `megatron.bridge.muon.optim.memory-efficient-fp32-optimizer-state-loading` | `megatron.bridge.training.optim:memory_efficient_fp32_optimizer_state_loading` | 单元与真实未修改源码 import/config smoke；多 rank 更新、保存恢复及性能未验收。 |
| `megatron.bridge.muon.checkpointing.save-checkpoint` | `megatron.bridge.training.checkpointing:save_checkpoint`；NVRX 符号仅在受保护的 FSDP async 分支导入 | 真实源码保存分派回归：缺 NVRX 的 mcore/torch_dist、FSDP fallback、NVRX FSDP 分支；后端写盘/collective 被拦截，多 rank 保存恢复未验收。见 [记录](BRIDGE_MUON.md#2026-11-11-保存入口回归修复)。 |
| `megatron.bridge.muon.checkpointing.load-checkpoint-from-path` | `megatron.bridge.training.checkpointing:_load_checkpoint_from_path` | 单元与真实未修改源码 import/config smoke；多 rank 更新、保存恢复及性能未验收。 |
| `megatron.bridge.muon.comm_overlap.config.setup` | `megatron.bridge.training.comm_overlap:CommOverlapConfig.setup` | 单元与真实未修改源码 import/config smoke；多 rank 更新、保存恢复及性能未验收。 |
| `megatron.bridge.muon.setup.setup` | `megatron.bridge.training.setup:setup` | 单元与真实未修改源码 import/config smoke；多 rank 更新、保存恢复及性能未验收。 |
| `megatron.bridge.muon.setup.build-distributed-model` | `megatron.bridge.training.setup:_build_distributed_model` | 单元与真实未修改源码 import/config smoke；多 rank 更新、保存恢复及性能未验收。 |
| `megatron.bridge.muon.train.train` | `megatron.bridge.training.train:train`；可选 CUDA graph/paged stashing 类型在各自条件分支导入 | 原 import/config smoke；补充缺可选类型时的真实函数入口回归，完整分布式训练未验收。 |
| `megatron.bridge.muon.train.force-param-sync` | `megatron.bridge.training.train:force_param_sync` | 单元与真实未修改源码 import/config smoke；多 rank 更新、保存恢复及性能未验收。 |
| `megatron.bridge.muon.train.save-checkpoint-and-time` | `megatron.bridge.training.train:save_checkpoint_and_time` | 单元与真实未修改源码 import/config smoke；多 rank 更新、保存恢复及性能未验收。 |

## 2026-10-29 ms-swift-adapted 性能迁移审计

[实施指导](archive/MS_SWIFT_ADAPTED_OPTIMIZATION_MIGRATION_2026-10-29.md)记录了对
`../ms-swift-adapted`（基于 ms-swift v4.0.2）的后续 Vision、DDP 与 GDN compile patch
开发目标、版本/调用链核对方法和验收矩阵。本节是迁移计划，不把
其中的开发目标登记为已实现或已验证。

验证记号：✅硬件 = 真实 MUSA 栈验证；✅单元 = CPU/桩单元测试通过；
⚠️ = 已知限制或缺口。

## 2026-10-30 TE 4d33acc2 运行时状态查询

| Patch ID | 实现与范围 | 验证 |
|---|---|---|
| `te.musa.runtime-state-probes.te2134d33`（2026-11-12 退役） | 曾为 TE 2.13.0+4d33acc2 增加独立精确 build 变体。2026-11-12 并入基础 ID：厂商 TE 同号频繁重建，gate 不再绑定 build hash，基础 `te.musa.runtime-state-probes` 的 gate 改为 `transformer-engine >=2.13,<2.14` + 工厂逐 build 活探针裁决。旧变体 ID 已从注册表移除，**配置影响**：`TRAINING_MUSA_ADAPTOR_ONLY` / `_DISABLE` 列表中仍写旧 ID 的部署将按未知 ID 报错，需改用基础 ID | 历史：188 项契约/注册/门控回归通过；torch-first、TE-first、Transformers-first 三种新进程的设备上下文、AMP 嵌套和 graph capture/replay 均通过。原 AMP checkpoint 元数据失败消失；单卡 AMP 检查通过；更新后的八卡状态比较仍失败，原生重复也超限。[证据](archive/QWEN35_GDN_COMPILE_2026-10-30.md)；退役与 hash 解耦核查见[窗口放宽记录](archive/TORCH_MUSA_WINDOW_EXTENSION_2026-11-12.md) |
| `te.musa.autocast-dtype.te2134d33` | 在 TE 的 GPU dtype helper 及最小 pytorch 别名范围查询 MUSA dtype，避免 BF16 上下文错误采用 CUDA 默认 FP16；vendor gate `>=2.13,<2.14`，区间内未知 build 由工厂 AST 比对逐 build 裁决 | 真实 dtype 反例已复现；修复后查询/别名与 AMP GDN 三个 sequence 的两种重算通过。新进程导入顺序及完整定向回归见[记录](archive/QWEN35_GDN_COMPILE_2026-10-30.md)。2026-11-12：gate 由 `==2.13.0+4d33acc2` 扩展至 `>=2.13,<2.14`——utils.py 4d33acc2→2f2df9fb 零 diff、五提交链、两 build 调用方矩阵一致；runtime-state probes 因上游已移除查询 clobber 不随扩展；39 项门控单测、四导入序冒烟及 TE 2.13.0+2f2df9fb 活体 mcore autocast 三长度通过，见[TE 门控扩展核查](archive/TE_AUTOCAST_GATE_EXTENSION_2026-11-12.md)。同日 torch_musa gate 由 `>=2.9.0,<2.9.1` 放宽至 `>=2.9.0,<2.10.0`（同事维护包窗口规则），见[窗口放宽记录](archive/TORCH_MUSA_WINDOW_EXTENSION_2026-11-12.md) |

## 2026-10-29 后续性能 patch 开发

| Patch ID | 状态 | 验证 |
|---|---|---|
| `mcore_bridge.qwen35.gdn.compile-helpers` | 默认注册，条件命中才应用。QKV/GQA/decay 合并编译，Q/K 合并调用原生 L2；内部原生 L2/softplus 前反向边界保留数值与 backend 选择；当前 compile scope 限定 pipeline/expert parallelism=1，PP/EP 走上游路径 | ✅硬件：单模块、单卡/TP=2 FP32 master optimizer 新进程恢复、tiny dense/MoE 语言模型更新、HF/mcore compile smoke、autocast 三长度、两种 checkpoint 重算均通过；默认注册后的 mcore 单卡三组 smoke、dense/MoE master-optimizer worker、world=1/2 新进程恢复均通过；真实 Qwen3.5 shape 的单层 warm benchmark：9B H4096/T4096 约 1.0% 更快、T8192 约 9.2% 更快、35B-A3B H2048/T4096 约 2.9% 更快。新的 8 卡 TP2/PP2/EP2+SP upstream-path 回归 1 passed，严格状态对照通过且无挂起。⚠️ 放行 PP/EP 的实际编译探针仍失败：1260 项 tensor 中 44 项超出原状态误差阈值；关闭 precision simulation 后仍有 8 项超限，且单卡正式 smoke 的 dt_bias 梯度超限，均未写入生产实现。PP/EP 仍走上游路径，HF compile 继续未默认注册；详见[记录](archive/QWEN35_GDN_COMPILE_2026-10-30.md)。 |
| `transformers.qwen35.gdn.compile-norm` / `.compile-helpers`；`transformers.qwen35-moe.gdn.compile-norm` / `.compile-helpers`（开发模块，未默认注册） | HF selective compile 原型保留 kernel/模块 hook/Accelerate decorator；性能尚未达标，继续开发，不能用全局 ONLY 选择这些未注册 ID | ✅硬件：HF dense/MoE GDN、BF16、sequence 64/65/128 的前反向/两次 SGD 更新及 hook；三调用版相关 165 项，当前两调用版专用 24 项通过；hidden=2048/T=1024 复测也完成。2026-11-12：安装 torch_musa_op_extension 0.1.0 激活既有 tilelang 派发（S=65/128；S=64 仍 FLA），冒烟因跨长度持久模型自更新复利在 S=128 越过 0.025 阈值，按 §5.3 定性外部条件；修正断言结构为每长度重建 reference/candidate（阈值与全部指标不变），两模型三长度复跑通过（最大 second_gradients 0.01606，约为阈值 64%；65 点新实测 0.00925），单测包装器 27 passed，qwen3_5_moe 分支首次实际执行。⚠️ 固定小 GDN 两调用 15.06→16.51 ms，hidden=2048/T=1024 为 15.066→16.952 ms，均为回退；HF 完整训练/恢复仍未完成。[记录](archive/QWEN35_GDN_COMPILE_2026-10-30.md)；2026-11-12 定性与分解证据见[tilelang 路由激活记录](archive/QWEN35_GDN_KERNEL_ROUTE_2026-11-12.md) |
| `accelerate.ddp.gradient-as-bucket-view.musa` | 开发中：在 HF Trainer 创建缺省 DDP handler 的局部调用处补充 True；保留显式 False 和直接 Accelerate 行为，不改 to_kwargs 默认值 | ✅单元：签名/拒绝/门控/撤销；✅硬件：2/8 rank 的原生与 bucket view 不间断更新状态逐值相同，双卡新进程恢复逐值相同；✅Swift tiny 两卡 full SFT 两步、enabled/disabled 选择、视觉梯度和 49 个参数逐值对照；✅Swift LoRA 2/8 rank 的实际 bucket view=False、冻结参数不变及全部参数/optimizer/RNG 逐值对照；✅Swift tiny 单卡和两卡 full SFT checkpoint 新进程续训逐 rank 逐值恢复。⚠️ 两卡 Swift checkpoint 验收关闭 activation gradient checkpointing；启用时当前栈触发上游重算张量数不一致；八卡原生恢复自身与不间断训练存在约 7.45e-9 差异；跨栈/长程和大模型性能验收未完成。[证据](archive/ACCELERATE_DDP_BUCKET_VIEW_2026-10-30.md)。2026-11-11：accelerate 门控由 >=1.1,<1.13 扩展至 >=1.1,<1.16（1.12.0–1.15.0 源码逐版本核查与上下界边界测试见[accelerate 门控扩展核查](archive/ACCELERATE_GATE_EXTENSION_2026-11-11.md)） |
| `megatron.te.attention.capability-dispatch`（既有 ID 的 Qwen3.5 调用链验收） | 两种 GDN loader 的真实 full-attention spec 已命中 MATE，无需重复新增 head256 路由 ID | ✅硬件：HF dense/MoE 配置的 D=256 MHA/GQA、selective recompute、参数更新，两种 loader 的单卡与 TP=2 对独立 FP64 attention 参考；⚠️ 完整 SFT/DPO、恢复与性能未验收。[记录](archive/QWEN35_MCORE_HEAD256_2026-10-29.md) |
| `mcore_bridge.qwen35.dense-mlp-builder` | 修复 HF fallback loader 在 Core callable MLP builder 上的构造失败；gate 为 bridge >=1.0,<1.7、Core >=0.18,<0.20 | ✅单元：实际签名、旧 spec、builder/kwargs、拒绝/门控/撤销；✅硬件：bridge 1.6.5 + Core 0.19.2 的实际 MLP 对 FP64 前反向，以及 HF fallback attention 单卡/TP=2；⚠️ 其余发行线仅源码核查，完整训练未验收。[逐版本证据](archive/QWEN_MLP_BUILDER_2026-10-29.md) |
| `transformers.qwen3-vl.vision.patch-embed.linear` | 开发中：保留模块 hook 与第三方 projection forward；Swift 4.5.3 入口保留其已有 GEMM，不能算作本包新增加速。版本范围推导及其余训练/分布式验收未完成 | ✅单元（CPU fallback、工厂拒绝、门控/所有权、签名）；✅硬件（2.9.0.post1 + HF 5.16.1、四类 PatchEmbed 前反向与 hook、四类 tiny ViT 梯度/SGD 更新/state dict）；✅当前 Swift 4.5.3 单卡两步回归：第三方 GEMM 所有权保留，视觉梯度/更新通过；固定 BF16 单算子前反向约 4.38×，不代表训练吞吐。[证据与缺口](archive/QWEN_VISION_PATCH_EMBED_2026-10-29.md) |
| `transformers.qwen3-vl-moe.vision.patch-embed.linear` | 同上 | 同上 |
| `transformers.qwen3_5.vision.patch-embed.linear` | 同上 | 同上 |
| `transformers.qwen3_5-moe.vision.patch-embed.linear` | 同上 | 同上 |
| `transformers.qwen3-vl.vision.shape-cache` | 开发中：限定四类 VisionModel、一次 grid host read、有界常量 cache；同 entry companion wrapper 缓存 rotary frequency table；替换未发布的全局 helper 原型 ID | ✅硬件：四类 BF16 tiny ViT 单独 cache / cache+RoPE 的输出、输入和参数梯度、hit/miss、显式 kwargs；加入 temporal grid `t=4`；✅单元：容量、mutation、弱引用、签名和注册顺序；✅真实 Swift 单卡两步图像 SFT、4 步/2 步保存后新进程续训，参数/optimizer/scheduler/RNG 逐值一致。⚠️ 长视频吞吐/多卡恢复和版本范围外验收待完成。[证据与缺口](archive/QWEN_VISION_SHAPE_CACHE_2026-10-29.md) |
| `transformers.qwen3-vl-moe.vision.shape-cache` | 同上 | 同上 |
| `transformers.qwen3_5.vision.shape-cache` | 同上 | 同上 |
| `transformers.qwen3_5-moe.vision.shape-cache` | 同上 | 同上 |
| `transformers.qwen3-vl.vision.shape-cache.rotary` | 同一 shape-cache entry 持有 position-id 对应的 rotary frequency table；独立 rotary 调用和显式 position_ids 不拦截 | 单元/真实四塔视觉前反向与 cache hit/miss 回归；graph owner 仍持有该常量，见[shape-cache 记录](archive/QWEN_VISION_SHAPE_CACHE_2026-10-29.md) |
| `transformers.qwen3-vl-moe.vision.shape-cache.rotary` | 同上 | 同上 |
| `transformers.qwen3_5.vision.shape-cache.rotary` | 同上 | 同上 |
| `transformers.qwen3_5-moe.vision.shape-cache.rotary` | 同上 | 同上 |
| `transformers.qwen3-vl.vision.shape-cache.attention` | 仅替换已核对的 `lengths.tolist()` capture host-read；active shape entry 提供 Python segment lengths，standalone attention 与未知源码委派原方法 | 四类来源契约/签名回归；Qwen3-VL depth=1 MUSA graph capture/replay、LRU eviction 和 uninstall replay 通过，见[shape-cache 记录](archive/QWEN_VISION_SHAPE_CACHE_2026-10-29.md) |
| `transformers.qwen3-vl-moe.vision.shape-cache.attention` | 同上 | 同上 |
| `transformers.qwen3_5.vision.shape-cache.attention` | 同上 | 同上 |
| `transformers.qwen3_5-moe.vision.shape-cache.attention` | 同上 | 同上 |
| `transformers.qwen-vision.shape-cache.graph-enter` | 开发中：由 MUSAGraph 持有捕获使用的常量，使其生命周期不受 LRU/uninstall 控制；exit 显式依赖 enter | ✅单元：单独 enter 不登记 owner、退出失败清理上下文；✅硬件：预热后 depth=1 完整 attention metadata consumer capture/replay、train-mode graph backward、像素更新与 uninstall。长视频/多 rank 仍未验收。[记录](archive/QWEN_VISION_SHAPE_CACHE_2026-10-29.md) |
| `transformers.qwen-vision.shape-cache.graph-exit` | 同上 | 同上 |

## 2026-10-27 不再支持 Python 3.10

RC5 更新版镜像为 Python 3.12，旧版 Python 3.10 镜像不再支持。只为 3.10 补齐 3.11 / 3.12 typing 功能的
`python_compat` suite 整体删除；3.12 上这些补丁原本就因目标名称已存在而自动拒绝。

| 本轮变更 | Patch ID | 证据 |
|---|---|---|
| **已删除** | `python.typing.override.backport` 及 `.megatron-training` 变体 | Python 3.12 标准库提供 `typing.override` |
| **已删除** | `python.typing.concatenate.ellipsis` | Python 3.12 的 `Concatenate[ParamsT, ...]` 可直接求值 |

## 2026-10-26 新镜像 MATE 0.2.8 / flash-attn 2.8.3.post2 核查

新镜像：Python 3.12、MATE 0.2.8、flash-attn 2.8.3.post2、flash-attn-3 0.2.8+musa、tilelang-musa
0.1.12+musa.4、TE 2.13.0+4d33acc2（RC5 更新版）；RC5 旧版（2026-10-16 镜像）不再支持。源码差异、原生复现与设备数值见 [MATE 0.2.8 / FA post2 核查](archive/MATE028_FA_POST2_RECHECK_2026-10-26.md)。

| 本轮变更 | Patch ID | 证据 |
|---|---|---|
| **已删除** | `flash-attn.varlen-causal-window.musa` | post2 `should_use_mate_varlen` 原生接受 causal (-1,0)；原 smoke 关闭补丁后通过（含 no_grad / checkpoint） |
| **已删除** | `mate.tilelang.backward-tir-import` 及 6 个 `mate.tilelang.backward-copy-barrier.*` | MATE 0.2.8 不再导入 `tvm.tir`、直接用 `T.tma_copy`；清缓存后多 head dim 前反向通过 |
| 门控 post2 / MATE 0.2.8，MATE 指纹更新，显式 mutlass + tilelang | `flash-attn.dense-gqa.native-mate.musa` | post2 D256 GQA 反向仍错（dQ 1.04、dK 40.5）；smoke 通过 |
| 门控 post2，`_BACKEND_SHA` a65b91d2 | `transformers.flash-attention.fa2-dense-unequal.musa` | post2 原生覆盖 8 倍数宽度，4/12 宽度仍拒绝；HF 5.16.1 smoke 见记录 |
| 门控 post2 | `transformers.flash-attention.fa2-features.musa` | 功能矩阵 6 项拒绝未变；HF 5.16.1 smoke 见记录 |
| flash-attn-3 / MATE `>=0.2.4,<0.2.9,!=0.2.7` | `torch.ops.sdpa.flash-head256-local-fa3` | 原生 Flash-only D256 仍拒绝；`test_real_flash256`（含 graph）通过 |
| mate D256 范围加入 0.2.8，144–192 反向 `<0.2.9`，0.2.8 显式 mutlass + tilelang | `megatron.te.attention.capability-dispatch`（`ops/attention.py`） | MUBIN `kernel_map.json` 404；`test_real_te_attention_with_head_dim_256_runs_on_mate` 通过 |
| 门控收窄为 `<0.2.8` | `mate.attention.learnable-sink-gradient` | 0.2.8 签名新增参数 |
| **新增**变体 | `mate.attention.learnable-sink-gradient.mate028` | 0.2.8 sink 梯度仍为 None；`mate_sink_smoke.py` 5 组通过 |

## 2026-10-26 Accelerate 1.12 sampler generator

| 补丁 ID | 行为与门控 | 验证 |
|---|---|---|
| `accelerate.seedable-random-sampler.cpu-generator-musa` | 仅探针报告 MUSA、实际 sampler 工厂为 CPU 且 generator 缺失时创建 CPU generator，保留 seed/epoch、显式 generator 和非 MUSA 行为；注册于 `accelerate` suite。Accelerate >=1.12,<1.16，Torch-MUSA >=2.9.0,<2.9.1（2026-11-11：上界由 <1.13 扩展至 <1.16，见[accelerate 门控扩展核查](archive/ACCELERATE_GATE_EXTENSION_2026-11-11.md)） | 最新候选 253 项定向测试通过，含 native/Torch-only/Accelerate-only/组合/vendor-getter 五种模式的 32 个真实设备子场景；Qwen2-1.5B 八卡 SDPA SFT 三步，八 rank 参数更新/有限梯度审计通过 |

`torch.random-sampler.musa-cpu-generator` 在 Torch-MUSA 2.9 增加实际工厂检查：
CPU 工厂继续归一化 generator，真实 MUSA 工厂保留原 MUSA generator；2.7 逻辑保持不变。
两处检查调用 sampler 实际使用的零长度 `randperm`/`randint` 查询真实工厂设备，避免 generic
`torch.empty(0)` 与 TE getter/工厂包装不一致产生误判；不消耗 RNG，
仅在缺失 generator 或既有 MUSA generator 的迭代入口执行，不逐样本分配。

源码固定版本：[v1.11.0 / 9a81156b](https://github.com/huggingface/accelerate/blob/9a81156b4b46943fa64d098701c48c98c5f20243/src/accelerate/data_loader.py)、
[v1.12.0 / 61ff8339](https://github.com/huggingface/accelerate/blob/61ff83394592db1052be9e64ab46beb21d794d69/src/accelerate/data_loader.py)。
两版整个 data_loader.py SHA256 相同：`8debfb20c6ae58eff3a466cfd67244a12cc8b8d3de00316a6c1d54b0310ee6ca`。
`__iter__` AST SHA256 为 `70cc251aae5bb43244fa4ead3dfc0e43b1d89bda20231278761dd3e60ec9bcfd`。
1.12 下界跟随当前验证栈；1.13 和 Torch-MUSA 2.9.1 是未验证栈的保守上界，不是已知 API 破坏。

本轮运行栈：Python 3.10、Torch/Torch-MUSA 2.9.0.post1、Accelerate 1.12.0、
Transformers 4.57.0、DeepSpeed 0.19.3+d9080f7f、8×S5000。候选在独立 venv 中验证，
未替换服务器原安装。`tests/sampler_device_smoke.py` 覆盖无补丁控制、Torch-only、
Accelerate-only、两者组合和 vendor-getter；每种模式检查 CPU/MUSA 工厂、替换/非替换、两个 epoch。
CPU 工厂与 CPU 参考一致，真实 MUSA 工厂与 MUSA 原生参考一致，不比较跨设备 RNG 序列。
原始 CPU 工厂 + MUSA getter 的 generator 错配作为预期反例保留。

定向命令：`python -m pytest -q tests/test_accelerate_sampler.py tests/test_patch_signatures.py
 tests/test_config_suites.py tests/test_config_sample.py tests/test_activation.py`，另包含
`test_torch_ops.py` 的五个 sampler 节点。Qwen2 通过独立应用 profile 运行原生 Trainer/ZeRO-3，
BF16、micro batch=1、gradient accumulation=1、cutoff=512、global batch=8，
显式非 fused AdamW。该检查只验证 sampler 与普通 SDPA 路径，不恢复已退役的旧 MATE/FA2
支持，也不宣称长程收敛、CP 或恢复验证。本 MR 不包含新增 FusedAdamW 4.57 路由。


## 2026-10-22 冻结线性层梯度 OOM

| 补丁 ID | 本轮状态 | 边界 |
|---|---|---|
| `megatron.tensor-parallel.frozen-linear.singleton-grad-stride` | 22 项定向回归、168 项签名/门控回归、三 dtype 数值/梯度与双卡 MCCL 通过；客户 4 卡 EP=4 配置完成 4 步、保存 checkpoint、退出 0；抽查视觉参数更新及冻结参数不变 | 仅普通 MUSA 非空连续 `[S,1,V]` 梯度的特殊单例 stride；Core >=0.4,<0.19，Torch/MUSA 2.9；不改变 AMP、冻结语义、collective 或返回槽位。见[源码审计与验收](archive/FROZEN_LINEAR_SINGLETON_GRAD_2026-10-22.md) |

## 2026-10-21 未提交改动 review

[本轮 review 与重构记录](archive/REVIEW_REFACTOR_2026-10-21.md)：148 个 MUSA gate
恢复到既有逐 ID 审计边界；恢复原精确 SGLang 厂商变体；修复公共 FlashAttention 包装与
HF provider 识别的组合问题。核心契约 882 项、定向补丁 242 项及真实设备组合检查通过。
这些轮次有重叠，不替代完整模型验收；全仓类型/格式基线限制见记录。

## 2026-10-19 新镜像版本核查

当前栈为 torch/torch_musa 2.9.0.post1、TE 2.13.0、MATE/FA3 0.2.4、torchada 0.1.97、
DeepSpeed 0.19.3+d9080f7f、SGLang fba6600cd；用户更新后的 Transformers 为 **5.16.1**。
原 289 个 ID 中 151 个按独立契约扩展、138 个保留，新增一个精确 SGLang 厂商变体。
[完整逐 ID 决策、固定源码、实际验证及限制](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)
单独区分源码门控与设备/训练验收。历史表格的旧硬件结论不自动升级为新栈结论。

| 补丁 ID | 本轮状态 | 边界 |
|---|---|---|
| `triton.sglang.next-power-of-two.constexpr.vendor-20261017` | 已实现；真实 SGLang 导入、constexpr 解包与 Triton alias 检查通过；单元验证所有权撤销 | 仅 SGLang `0.0.0.dev13011+gfba6600cd.d20261017`、Triton 3.2.0、torch_musa 2.9.0.post1；未知/缺失 SGLang 版本拒绝；不替代完整 SGLang/FLA 训练验收 |

## 2026-10-19 全量失败定点修复（持续实施）

完整目标与逐项状态见[实施记录](archive/HF29_PATCH_IMPLEMENTATION_2026-10-19.md)。
未完成的计划保持待验收；以下仅列本批实际改动，不替代历史验证边界。

2026-10-20 补齐通用 in-flight 属性完成边界：标准 framework-first 导入不再遗漏已经开始
执行的 AttrPatch 目标，Hook 不补跑；机制、异常/撤销限制与 265 项核心回归见实施记录
“P14 后续”及[生命周期](design.md)。没有为此新增模型 patch ID。

P20 已完成原生弃用策略复核：`transformers.fp8.dynamic-block-musa`、
`transformers.fp8.static-block-musa`、`transformers.fp8.tensor-scale-musa` 的受支持
调用契约通过；不新增已被上游关闭的 output_dtype 警告。原两个 warning 断言在禁用
adaptor 的 CPU 基线也失败，保留 failed。详见实施记录 P20。

| Patch ID | 本批改动 | 验证 |
|---|---|---|
| `torch.inductor.baddbmm.musa-singleton-strides` | 仅修复原生 Python extern 的 unused singleton stride；保留 alpha/beta/broadcast/out，与 BMM 独立启用和撤销 | GPTNeoXJapanese 原节点通过；4 组 FP32 CPU 值/梯度/out 与 graph 验收通过；12 组三 dtype 原生路径逐位一致；FP16/BF16 的既有 CPU 精度差异保留，未放宽容差 |
| `transformers.zaya.qk-norm.precise-musa.torch29` | 独立 2.9 变体：融合 FP64 累加的一阶 Q/K norm；设备 foreach 可微规则保留高阶梯度/JVP/vmap，Inductor 使用可追踪表达式 | 原 6 个训练/checkpoint 节点、6 组 dtype/layout、10 组边界、三阶梯度/函数变换、算子级三 dtype fullgraph 与真实 graph replay 通过；137 项契约通过。Inductor D2H=0，debug eager backend 有 vendor CPU 回退；单次未复现的诊断等待与验证边界见实施记录 |
| `torch.compiler.musa-step-marker` | 将已审查的 CUDA 名称公共 step marker 映射到原生 MUSA graph counter；CUDA/HIP 与未知公共实现不改 | 正式入口六次双函数有状态 graph replay、CUDA/MUSA 计数器隔离通过；DiffusionGemma 原节点通过；不复制输出或重置 graph 状态 |
| `transformers.diffusion-gemma.rope.fp32-outer-product.torch29` | 2.9 独立变体，仅将审查过的 K=1 外积改为广播乘法，保留原 no_grad/dynamic-RoPE 闭包和 subclass matmul | default/linear/dynamic、两种 layer、三 dtype、增长/回退长度及 autocast 的 CPU FP64 参考通过；原 static-cache fullgraph 节点通过；HF >=5.19 排除 |
| `transformers.qwen3_vl.vision-rope.musa-fused` | Qwen3-VL/Qwen3.5 HF ViT attention 使用 MUSA `torch.rope`；只保留原始角度的单次 forward 传递，非 MUSA/编译/异常路径委派上游 | 已实现；Transformers 5.16.0–5.16.x、Torch/MUSA 2.9.0.post1；CPU/门控/签名单元通过，真实 BF16 ViT 前反向待空闲 MUSA 卡验收，见 [记录](archive/VISION_ROPE_2026-10-29.md) |
| `transformers.qwen3_vl.vision-rope.angles` | 同上 | 同上 |
| `transformers.qwen3_vl_moe.vision-rope.musa-fused` | 同上 | 同上 |
| `transformers.qwen3_vl_moe.vision-rope.angles` | 同上 | 同上 |
| `transformers.qwen3_5.vision-rope.musa-fused` | 同上 | 同上 |
| `transformers.qwen3_5.vision-rope.angles` | 同上 | 同上 |
| `transformers.qwen3_5_moe.vision-rope.musa-fused` | 同上 | 同上 |
| `transformers.qwen3_5_moe.vision-rope.angles` | 同上 | 同上 |
| `transformers.cache.minimax-index.musa-static-input` | MiniMax 模型局部 index cache 首次更新后沿用受支持的 MUSA 静态输入策略，取消对象身份绑定 | 原 fullgraph 节点通过；CPU/MUSA 标记边界、独立缓存、更新/reset/reorder 通过；三 cache 的一编译/三图重录与复用回归通过 |
| `torch-musa.optim.fused-adamw.cpu-step` | 精确AST/字节码/参数契约核对；新step显式CPU，每组更新内核前校验CPU float32单元素strided计数器，非法checkpoint状态报错而不隐式迁移 | 202项契约/注册检查；六类非法状态实际在更新内核前拒绝；local/global默认设备更新及新进程恢复通过，双rank ZeRO-2/3×FP16/BF16四组合保存/恢复再验通过；详见[持续记录](archive/HF29_PATCH_IMPLEMENTATION_2026-10-19.md) |
| `torch-musa.optim.fused-adamw.cpu-step-restore` | 保留原生旧格式检测/float转换，仅显式指定CPU分配；精确核对源码并保留原__class__ cell以维持super和子类行为 | 旧整数计数器在local/global MUSA默认设备下恢复、hooks顺序与后续权重/动量更新通过；不替tensor格式checkpoint执行自动设备迁移；范围为Torch/MUSA2.9.0线，详见持续记录 |
| `transformers.flash-attention.fa2-dense-unequal.musa` | 已核对的 native MUSA FA2 将 unequal dense 转换为支持的 packed noncausal 或等长 causal 布局，保留原始 scale 与梯度 | FP16/BF16 共 20 组独立参考前向/梯度、checkpoint、重复执行与选择边界通过；128 项契约通过；原 97 节点 96 passed/1 failed（Kosmos2.5 位置编号契约，CPU eager 亦复现）。另16组正式 dense unequal 捕获、32次输入/上游梯度变化重放值及QKV梯度通过；softcap/window/真实 packed causal 由独立 feature 变体处理；整项回归仍进行中；详见实施记录 2026-10-26 门控与新镜像核查见 [MATE 0.2.8 / FA post2 核查](archive/MATE028_FA_POST2_RECHECK_2026-10-26.md)。 |
| `transformers.flash-attention.fa2-features.musa` | 已审计 native FA2 loader 上为 dense softcap/window 与 packed causal/softcap/window 提供分块在线 softmax 及确定性 GQA 后向，保持 unsupported/provider 委派 | 原三个 softcap 模型节点正式入口通过；50组内核、六组正式捕获/compile/checkpoint及双顺序数值通过；169项契约/独立性检查通过。最终64位地址计算50组及性能测量完成，97个原unequal节点回归进行中，详见持续实施记录；不扩展dropout/aux/KV-cache 2026-10-26 门控与新镜像核查见 [MATE 0.2.8 / FA post2 核查](archive/MATE028_FA_POST2_RECHECK_2026-10-26.md)。 |
| `torch.dynamo.native-type-binding` | 在重建方法缓存后保留 native TensorBase.type，复用原 lowering，公开 type wrapper 不变 | 176 项定点契约通过；MiMo/Nemotron 原节点通过；三导入顺序 CPU/MUSA 零容差返回转换/梯度及查询/overload 检查通过；扩大回归的两项独立失败见实施记录 |
| `torch.dynamo.type-mode-public-binding` | type 的 torch-function dispatcher 使用带 guard 的当前公开 callable；仅重绑已确认的 variables.torch 别名 | native/public 身份、冷/热 override 缓存、查询字符串、梯度、公开函数后续替换、别名与所有权撤销通过；不修改共享 tensor 属性快照 |
| `torch.inductor.flex-attention.musa-value-tail` | 仅修复已核对的 FlexDecoding Jinja accumulator reshape，保持原 tile/logical mask、注册表和 backward 路线 | 原四节点通过；八组 FP32 前向/梯度/复用、新进程持久缓存命中通过；126 项契约通过。FP16/BF16 虽与原生幂次路径逐位相同，严格精度参考仍失败，未计通过 |
| `torch.dynamo.musa-default-stream` | 仅为确切 native default_stream 返回值建立 StreamVariable，保留真实默认流、device 与 wait | 195 项联合契约通过；真实 FX 默认流/wait、Inductor 数值/梯度和调用者流恢复通过；Llama/Bart offload fullgraph 数值通过；CPU 图输入仍触发原生 musagraph skip，不宣称 offload graph replay |
| `transformers.cache.musa-prefetch-stream-context` | 编译中的 MUSA cache 预取使用受支持的 stream-context 形式；原层选择和 eager 路径保留 | 同上；层选择、回绕、无合法层、异常清理及 CPU/eager 透传通过；不扩展全局直接 Stream 上下文支持 |
| `transformers.bart.cross-cache.offload-reuse` | 为已更新的 offloaded cross-cache 补预取/wait/原 attention/finally 回传 | Bart 三次完整输出、旧 cache 不变性、容量内续用及 cross-cache 回传 CPU 通过；梯度/常驻/CPU/子类路径保留，其他模型未外推 |
| `transformers.generation.musa-graph-output-lifetime` | compiled-call 返回后复制请求的 MUSA attention/hidden 输出，保持 cache/logits 和重复 tensor 别名契约 | 195 项联合契约、6 个上游编译节点通过；Llama/Bart 普通/offload 三次完整生成、旧输出/cache 不变性及容量内续用通过；旧续用证据因容量前提不足撤回，详见最新实施记录 |
| `transformers.cache.kv.musa-static-input` | 新建缓存保留 static-address 标记，取消对象身份常量；只对支持指针重录的 MUSA 初始化生效 | 已实现、部分验收：Afmoe/Qwen4Exp 原节点 2 passed，DeepSeek/Kimi 编译节点 4 passed；联合契约 162 passed；graph 生命周期见实施记录；Llama/Bart offload 数值已通过，原生 CPU 输入 graph skip 仍在 |
| `transformers.cache.indexer.musa-static-input` | 新建缓存保留 static-address 标记，取消对象身份常量；只对支持指针重录的 MUSA 初始化生效 | 已实现、部分验收：Afmoe/Qwen4Exp 原节点 2 passed，DeepSeek/Kimi 编译节点 4 passed；联合契约 162 passed；graph 生命周期见实施记录；Llama/Bart offload 数值已通过，原生 CPU 输入 graph skip 仍在 |
| `transformers.cache.linear.musa-static-input` | 新建缓存保留 static-address 标记，取消对象身份常量；只对支持指针重录的 MUSA 初始化生效 | 已实现、部分验收：Afmoe/Qwen4Exp 原节点 2 passed，DeepSeek/Kimi 编译节点 4 passed；联合契约 162 passed；graph 生命周期见实施记录；Llama/Bart offload 数值已通过，原生 CPU 输入 graph skip 仍在 |
| `torch.inductor.bmm.musa-singleton-strides` | 仅在 Inductor native BMM Python extern 边界规范化 singleton stride；重叠输入真实物化 | 原 44 节点首轮 43 passed/1 cache-identity failed，后者经 static-input patch 后通过；17 原布局组及 21 组梯度/out/graph 验收通过；131 项契约通过，普通 torch.bmm 不变 |
| `transformers.images.cpu-codec-fallback` | 已确认缺 PNG/JPEG 的 vendor build，在 HF decode 别名提供 CPU RGB/UNCHANGED 兼容 | 120 条原 image-loader 失败通过；codec/能力/门控联合检查 199 项通过；保留 uint16、EXIF、URL 错误及公开 torchvision API |
| `transformers.detr.annotations.cpu-codec-fallback` | 只绑定本模型 annotation read_image 别名，共用已审 CPU decoder | 原 2 条 annotation 节点通过；保留 palette ID/颜色、位深、alpha 和后续 placement |
| `transformers.conditional_detr.annotations.cpu-codec-fallback` | 只绑定本模型 annotation read_image 别名，共用已审 CPU decoder | 原 2 条 annotation 节点通过；保留 palette ID/颜色、位深、alpha 和后续 placement |
| `transformers.deformable_detr.annotations.cpu-codec-fallback` | 只绑定本模型 annotation read_image 别名，共用已审 CPU decoder | 原 2 条 annotation 节点通过；保留 palette ID/颜色、位深、alpha 和后续 placement |
| `transformers.grounding_dino.annotations.cpu-codec-fallback` | 只绑定本模型 annotation read_image 别名，共用已审 CPU decoder | 原 1 条 annotation 节点通过；保留 palette ID/颜色、位深、alpha 和后续 placement |
| `transformers.yolos.annotations.cpu-codec-fallback` | 只绑定本模型 annotation read_image 别名，共用已审 CPU decoder | 原 2 条 annotation 节点通过；保留 palette ID/颜色、位深、alpha 和后续 placement |
| `transformers.lightglue.matching.max-layout.torch29` | 2.9 独立启用 singleton row-gapped matching max 输入物化 | 48 组值/索引/梯度通过，LightGlue 原 batching 通过；保持旧 2.7 gate |
| `transformers.superglue.matching.max-layout.torch29` | 同类修复独立作用于 SuperGlue matching | SuperGlue 原 batching 通过；两个 pipeline 坐标断言在无 adaptor CPU 也失败，保留 baseline failed，不改排序 |
| `transformers.eomt.query.offload-access` | 对 hooked meta query 的完整切片调用原 Embedding，让原 hook 按需加载/卸载 | 原 CPU/disk bin/safetensors 3 节点通过；三 dtype query 重复读取、无 offload 梯度及 143 项联合契约通过 |
| `transformers.videomt.query.offload-access` | 同一局部机制覆盖首帧和 propagated-query 路径 | 原 3 节点通过；真实三帧 VideoMT CPU/disk 重复推理和卸载状态通过；仅默认 Embedding 契约 |
| `torch.inductor.addmm-preserve-half-upcast` | 对 MUSA half addmm → FP32 cast 保留原生 addmm；按策略版本隔离 AOT/FX 缓存 | 完整 EomtAttention 两种 dtype/两种长度前后向通过，独立新进程 2 次 cache hit 正确；132 项契约/所有权检查通过，未测性能 |
| `transformers.eomt.sdpa.fp32-additive-mask.torch29` | 局部 FP32 opmath，关闭内部 autocast，保留有限 mask；旧 2.7 gate 不变 | 原 16 节点全通过；16 组数值/梯度、默认 Inductor SDPA 核心通过；完整 Attention FP16/BF16 默认 Inductor 前反向及持久缓存复用已通过（联合 addmm 舍入修复） |
| `torch.dynamo.native-contiguous-binding` | 补原生 contiguous descriptor 的方法身份，保留 UE8M0 公共 wrapper | 集合/缓存所有权和 gate 通过；EOMT fullgraph 越过 skipped builtin；相关 compiler 单元共 158 passed |
| `torch.dynamo.sdpa.native-override` | 恢复 native SDPA 的 mode dispatch 身份，避免编译静默省略 FP32 转换 | FX 图恢复转换及 autocast-disable；EOMT FX eager 整层和 Inductor SDPA 核心前反向通过，整层 Inductor 数值缺口已由独立 addmm 舍入修复关闭 |
| `torch.dynamo.autocast.native-probe` | 为捕获的原生 autocast C query 添加 fold 身份，保留 GlobalStateGuard | 真实 MUSA enabled/dtype 切换触发重编译，fullgraph/Inductor 输出与梯度通过；不固定 autocast 状态 |
| `torch.aot-autograd.musa-autocast-cache-key` | 缓存键纳入 MUSA autocast enabled/dtype/cache，避免 BF16 artifact 用于 FP16 | 新进程 3 次持久 AOT cache hit 且各 dtype/梯度正确；与原生 query 相关契约共 146 项通过 |
| `transformers.deepseek-v3.router.valid-topk-indices.torch29` | 单独启用 2.9 router masked-topk 索引修复，保留旧 2.7 gate | 18 组权重/梯度、28 组边界选择、18 项契约通过；原 46 节点 40 passed/6 failed；最终代码下这 40 条再次全部通过，剩余 FA2/cache 重编译；mode 类已移出 forward |
| `te.musa.runtime-state-probes` | 在 TE vendor patcher 执行后仅恢复已识别的真实设备/autocast/capture 查询；保留其他 shims | 三种导入顺序、实际 context/autocast/graph、Trainer fp16/bf16 通过；原 7 条 pipeline 全通过。2026-11-12 与 `.te2134d33` 变体合并：gate 由精确 build `==2.13.0+213a232e` 改为 `transformer-engine >=2.13,<2.14`（厂商同号重建，不绑 hash；区间内逐 build 由工厂活源码/身份探针裁决，已装机 2f2df9fb 上游已移除 clobber、工厂主动拒绝）、torch_musa 放宽至 `>=2.9.0,<2.10.0`；核查见[窗口放宽记录](archive/TORCH_MUSA_WINDOW_EXTENSION_2026-11-12.md) |
| `torch.default-device.none-context` | 修复 Torch 2.9 reset None context 后的空对象访问；其他状态保留原生查询 | 以 _torch_docs 已完成边界激活；三导入顺序的全局 reset/局部 CPU/MUSA/meta 通过，第三方 query 不替换 |
| `timm.eva.drop-path.cpu-plan` | 只重建 meta drop-path 标量规划；保持 constructor 签名和其余 meta 分配 | depth=0/1/5、原生/torchada factory、custom layer 隔离通过；联合契约 131 项；与 buffer 补丁联合通过原 12 节点 |
| `transformers.timm.rotary-cat.nonpersistent-init` | 用原生公式恢复旧 timm 固定 grid、非 pixel 的非持久 pos_embed | CPU/MUSA × 三种 dtype 六组逐位一致，保留身份/持久性；原 12 节点全通过；另修复 P08 后续 24 条数值失败；只启用 timm 1.0.16 |
| `transformers.videoprism.pool-query.contiguous` | 精确 pooling query expand 的 singleton 零 stride 输入物化 | 契约/门控/签名 127 项通过；普通/DS Linear 各 48 组设备数值/梯度/hooks 通过；VideoPrism 原 43 节点全部通过 |
| `timm.attention-pool.query.contiguous` | 同类修复独立锁定 timm 1.0.16，保留原 q module/hooks | 首轮 PE 76 节点：46 passed、30 failed；P16 后复跑后者：24 passed、6 failed（原生 CPU 规划亦复现预算假设问题）；可行预算下两模型 CPU/safetensors disk/bin disk 六组合全部输出及重复调用通过；无剩余 MmCall，未宣称本轮重跑全部 76 条 |
| `torch.ops.ue8m0.cat-bytes` / `torch.ops.ue8m0.stack-bytes` | 保留原生 axis/tensors 参数别名和非法重复参数解析 | UE8M0/签名 171 项通过（含真实设备字节与图重放）；报告中 54 条 axis 原失败节点全部通过 |
| `torch.ops.ue8m0.to-fp32-conversion` / `torch.ops.ue8m0.to-cpu-conversion` | 普通 dtype 提前委派，不追踪 UE8M0 eager parser | 61 项通过；目标 wrapper 的真实 Inductor 前后向与第二次调用通过；完整 HF compile 仍待验收 |
| `torch.ops.mean.double-cpu` / `torch.ops.mean.double-tensor-cpu` | 非 FP64 reduction 提前透传 | 既有 double 59 项及新增 fullgraph 单元 1 项通过；真实 Inductor 前后向通过 |
| `torch.ops.softmax.double-cpu` / `torch.ops.softmax.double-tensor-cpu` | 同上，保留显式 dtype 提升 | 同上；FP64 数值、梯度和 TorchScript 回归通过 |
| `torch.ops.where.double-cpu` / `torch.ops.where.double-tensor-cpu` | 普通 dtype 不调用 result_type；保留潜在 FP64 promotion 校验 | 同上；完整模型验收未完成 |
| `torch.ops.sdpa.unit-stride-operands` | 不适用 layout 不查询后端状态；去除热路径参数重组 | layout 4 项通过，含设备梯度/autocast；历史 2.7.1 记录：已实现；Inkling20/20通过；17组独立attention梯度/autocast及最终115节点回归通过；torch / torch_musa 2.7.1；Math允许时规范feature stride，零dropout半精度用FP32中间计算，恢复输出dtype。[边界与证据](archive/TRANSFORMERS_MUSA_SDPA_LAYOUT_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `torch.dynamo.sdp-probe.guards` | 新增四个原生 SDP probe 的返回值 guard | state-switch/版本/依赖单元通过；Torch/MUSA 2.9.0 线，完整模型待验收 |
| `torch.dynamo.sdp-probe.constant-fold` | 在 guard companion 应用后才登记 bool 常量求值 | 同上；不禁用 compile，不强制后端 |
| `torch.dynamo.native-reduction-bindings` | 为公开 wrapper 捕获的原生 mean/softmax/where 补齐 Dynamo 句柄映射 | 注册组合的真实 MUSA Inductor 前后向、第二次调用及状态切换通过；完整模型待验收 |
| `torch.tls.owned-reference.cuda-trees` | 在 CUDA graph 模块导入前修复 Torch TLS 原生引用所有权并隔离 MUSA 键；共享安装器 | 原生引用/GC、真实 MUSA worker 传播及 reset 通过；115 个原 get_container/TLS 失败节点全部通过；87 个文件级崩溃仍另待复验；仅 Torch 构建 `0fabc3ba` + 2.9.0.post1 |
| `torch.tls.owned-reference.musa-trees` | 相同修复的 MUSA-first 导入边界；先执行的 Hook 拥有撤销 | 两个边界只安装一次；主机 C++/Ninja 必需，编译产物在 Torch 扩展缓存；Afmoe static-cache 经独立静态输入修复后通过；原 TLS 115 节点精确集合回归全部通过，详见实施记录 |
| `transformers.trainer.fused-adamw.musa` | Trainer 的 native AdamW/fused 请求映射至 MUSA FusedAdamW，保留 CPU/offload/自定义选择 | 2026-10-20：报告中 72 个 fused AdamW 失败节点全部通过；CPU reference、参数组/AMSGrad/maximize、AMP 跳步、新进程 optimizer/scheduler 恢复通过；补充 Tensor/非法 betas 透传后 23 项选择检查通过；两 rank ZeRO-2/3 × FP16/BF16 保存/恢复通过，最终矩阵的 FP32 主权重、loss scaler 和逐 rank step 断言亦全部通过；固定 loss_scale=1、同 world size；显式 MUSA 默认上下文的初始化由独立 CPU-step ID 修复并验收，见实施记录 |
| `deepspeed.zero3.gather-ownership-depth` | 为现有 HF 嵌套 gather 过滤器发布真实外层所有权，保持原生通信/分片 | 2026-10-20：20 个原 None.wait 节点全部通过；两 rank world/subgroup、CPU offload/repartition、异常退出通过；仅 DS 0.19.3+d9080f7f/MUSA2.9 |
| `transformers.patchtst.batchnorm.contiguous-input.torch29` | 独立 2.9 变体，保留 2.7 原 gate；局部物化 FP32 BN 输入 | 原生 backward 失败，修复后 CPU 独立参考的输出/梯度/running stats 通过；定点 7 项通过，原 retain-grad、training 两节点均通过；framework-first 完成边界修复后，两种导入顺序真实绑定、值/梯度/statistics/hooks 通过，相关核心回归 265 passed |

## 2026-10-20/21 ms-swift 与 NeXTVideo 定向修复（已完成）

源码、复现和逐脚本状态见 [本轮记录](archive/SWIFT_NEXTVIDEO_FIX_2026-10-20.md)。
完整 12 脚本矩阵均完成默认步数、保存并退出 0，checkpoint 有限值及预期参数更新抽查通过；
此结论限定记录中的模型、配置与软件栈，不代表长程收敛或所有恢复拓扑。

| Patch ID | 本轮行为 | 已取得的证据 |
|---|---|---|
| `flash-attn.dense-gqa.native-mate.musa` | 仅 BF16 256-wide、等长 dense GQA 在执行前选择 MATE 原生前反向；D128 保留原生 SDK；保留 full causal、scale、deterministic 与重算 | 原生 muDNN GQA 及等 head MHA 均在真实训练异常；MATE 对真实捕获和 35B DPO 通过独立数值比较。D128 原生 SDK 长序列/大幅值/重算对照通过；12 个默认脚本及 32B DPO 独立复跑均完成，完整证据见实施记录 2026-10-26 门控与新镜像核查见 [MATE 0.2.8 / FA post2 核查](archive/MATE028_FA_POST2_RECHECK_2026-10-26.md)。 |
| `flash-attn.varlen-causal-window.musa` | 只将 full causal 的 (-1,0) 规范为等价 (-1,-1)，命中已有 MATE varlen 路由 | **2026-10-26 已删除**（RC5 更新版原生修复，RC5 旧版不再支持，见 [MATE 0.2.8 / FA post2 核查](archive/MATE028_FA_POST2_RECHECK_2026-10-26.md)）；原 35B CPT 错入 muDNN 已复现；独立前反向、no_grad/reentrant checkpoint 及契约通过；最终 35B CPT 完成 32 步、保存并退出 0，完整证据见实施记录 |
| `mate.tilelang.backward-tir-import` | 在旧 MATE backward 导入边界仅提供真实 tirx.Cast / call_extern；已有 TIR 不覆盖；一次性 Hook | **2026-10-26 已删除**（RC5 更新版原生修复，RC5 旧版不再支持，见 [MATE 0.2.8 / FA post2 核查](archive/MATE028_FA_POST2_RECHECK_2026-10-26.md)）；正式注册路径在新缓存下通过原生 JIT/值/梯度比较；禁用 Hook 新进程复现原错误；卸载不撤销已导入引用，禁用须新进程 |
| `mate.tilelang.backward-copy-barrier.split` | 仅代理对应 MATE kernel 模块的 T，将显式 barrier copy 转发到 native tma_copy | **2026-10-26 已删除**（RC5 更新版原生修复，RC5 旧版不再支持，见 [MATE 0.2.8 / FA post2 核查](archive/MATE028_FA_POST2_RECHECK_2026-10-26.md)）；契约/原绑定恢复/错误透传通过；对应 split/unsplit、统一/分离梯度计划的原生 JIT 与独立数值验收通过 |
| `mate.tilelang.backward-copy-barrier.split_dq` | 仅代理对应 MATE kernel 模块的 T，将显式 barrier copy 转发到 native tma_copy | **2026-10-26 已删除**（RC5 更新版原生修复，RC5 旧版不再支持，见 [MATE 0.2.8 / FA post2 核查](archive/MATE028_FA_POST2_RECHECK_2026-10-26.md)）；契约/原绑定恢复/错误透传通过；对应 split/unsplit、统一/分离梯度计划的原生 JIT 与独立数值验收通过 |
| `mate.tilelang.backward-copy-barrier.split_dkdv` | 仅代理对应 MATE kernel 模块的 T，将显式 barrier copy 转发到 native tma_copy | **2026-10-26 已删除**（RC5 更新版原生修复，RC5 旧版不再支持，见 [MATE 0.2.8 / FA post2 核查](archive/MATE028_FA_POST2_RECHECK_2026-10-26.md)）；契约/原绑定恢复/错误透传通过；对应 split/unsplit、统一/分离梯度计划的原生 JIT 与独立数值验收通过 |
| `mate.tilelang.backward-copy-barrier.unsplit` | 仅代理对应 MATE kernel 模块的 T，将显式 barrier copy 转发到 native tma_copy | **2026-10-26 已删除**（RC5 更新版原生修复，RC5 旧版不再支持，见 [MATE 0.2.8 / FA post2 核查](archive/MATE028_FA_POST2_RECHECK_2026-10-26.md)）；契约/原绑定恢复/错误透传通过；对应 split/unsplit、统一/分离梯度计划的原生 JIT 与独立数值验收通过 |
| `mate.tilelang.backward-copy-barrier.unsplit_dq` | 仅代理对应 MATE kernel 模块的 T，将显式 barrier copy 转发到 native tma_copy | **2026-10-26 已删除**（RC5 更新版原生修复，RC5 旧版不再支持，见 [MATE 0.2.8 / FA post2 核查](archive/MATE028_FA_POST2_RECHECK_2026-10-26.md)）；契约/原绑定恢复/错误透传通过；对应 split/unsplit、统一/分离梯度计划的原生 JIT 与独立数值验收通过 |
| `mate.tilelang.backward-copy-barrier.unsplit_dkdv` | 仅代理对应 MATE kernel 模块的 T，将显式 barrier copy 转发到 native tma_copy | **2026-10-26 已删除**（RC5 更新版原生修复，RC5 旧版不再支持，见 [MATE 0.2.8 / FA post2 核查](archive/MATE028_FA_POST2_RECHECK_2026-10-26.md)）；契约/原绑定恢复/错误透传通过；对应 split/unsplit、统一/分离梯度计划的原生 JIT 与独立数值验收通过 |
| `torch-musa.optim.fused-adamw.cpu-step-load` | device map_location 后仅在加载边界恢复 vendor CPU step，保留 moments/hooks/输入 state | 新进程参数、moments、step、scheduler 继续更新一致；原始 SP=2 恢复节点通过，两 rank loss 差异均为 0 |
| `megatron.moe.topk.fp64-reference.torch29` | 独立 2.9.0 变体；未知元数据拒绝 | 单元/实际 MUSA FP64 reference 与不重叠门控通过 |
| `megatron.pipeline.host-shape-init` | 限 PP>1 的同步、非交错 MCCL pipeline（含 PP<WORLD 子组），构造时准备 WORLD 域 Gloo 控制组 | 245 秒主机等待复现；修复后通过相同等待和 8-rank 1F1B 梯度/更新；补齐首次全组 MCCL 初始化；**2026-10-28 放宽到 PP<WORLD**：PP=2/8-rank（EP=4、DP=4、seq 8192、global 64）原先在首个 backward 的 `_communicate_shapes` → `torch.cuda.synchronize()` 报 `MUSA error: operation aborted`，放宽后同一配置（35B-A3B）完成 1 iteration；122B-A10B 同配置不再中止，在禁用 `megatron.ssm.gated-delta-rule.tilelang`（该分派在 122B 首个 backward 会挂起，独立问题）后完成 1 iteration（loss 12.9045、grad_norm 19.67、47.0 GiB）；30 步长跑待补（见 [记录](archive/QWEN35_122B_PP2_WORLD8_2026-10-28.md)） |
| `megatron.pipeline.host-shape-exchange` | 仅把形状字段移至 CPU/Gloo，保留原 MCCL 激活/梯度传输；peer 仍用全局 rank，故 PP<WORLD 同样成立 | 协议、group identity、缓存/异常/签名通过；245 秒延迟 peer、变长双向数据及 8-rank 解析梯度通过；**2026-10-28 子组回归**：单元新增 PP<WORLD 正例并把原“子组拒绝”改为 PP=1 拒绝；4-rank PP=2 与新 8-rank PP=2 主机交换均通过 |
| `ms-swift.safe-ddp.host-barrier-proxy` | Swift 模块局部 dist proxy，仅路由原 safe_ddp_context 无参数 barrier | 双 rank 主机等待 245 秒通过，前后 MCCL tensor all-reduce 正常 |
| `ms-swift.safe-ddp.host-barrier-context` | 全 rank 上下文入口创建 Gloo group，保留锁/禁用/两阶段顺序与异常语义 | 16 项定向契约、WORLD 重建/异常退出通过；原 embedding 完成 109 步、保存/评估并通过 |

## 2026-10-21 Trainer CLI 进程组清理

实现、版本源码核查与定向验证见 [CLI 清理记录](archive/SWIFT_CLI_CLEANUP_2026-10-21.md)。
仅处理正常返回、入口前无 WORLD、入口后为 MUSA/MCCL 的官方 CLI；保留外部进程组和普通 Python API。
不将之前 12 个训练脚本的结果视为本次新补丁的完整训练验收。

| Patch ID | 目标 | 验证范围 |
|---|---|---|
| `ms-swift.sft.cli-mccl-cleanup` | `swift.pipelines.train.sft:sft_main`；仅 `swift/cli/sft.py` 的直接主模块调用 | 契约、门控、双 rank CLI 小模型正常退出；完整 9B 训练未重跑 |
| `ms-swift.pt.cli-mccl-cleanup` | `swift.pipelines.train.pretrain:pretrain_main`；仅 `swift/cli/pt.py` 的直接主模块调用 | 契约、门控、双 rank 外部 WORLD 经 API/CLI 调用后可继续通信 |
| `ms-swift.rlhf.cli-mccl-cleanup` | `swift.pipelines.train.rlhf:rlhf_main`；仅 `swift/cli/rlhf.py` 的直接主模块调用 | 契约、门控、双 rank pipeline 异常原样传播且不擅自清理 |

## 调用契约证据

固定目标签名收紧、保留可变参数的逐项理由、逐 ID 工厂映射及本轮验证见
[调用契约审计](archive/PATCH_CALL_CONTRACT_AUDIT_2026-10-09.md)。 Rebase 后的新增问题、逐 ID 修复和真实 Bridge 验证见[后续契约审计](archive/PATCH_CALL_CONTRACT_REBASE_AUDIT_2026-10-09.md)。该次审计没有扩大版本门控或设备支持范围。

## 验证记录的适用范围

已有设备验证记录对应 torch / torch_musa 2.7.1、Transformer Engine
2.0.0+651a47b7、Megatron Core 0.16.1、transformers 5.16.1；这是指定栈的记录，
不是对版本门控内所有版本的硬件承诺。不同软件栈及改动后须按相关范围复验。
性能、硬件和训练结果必须附环境、命令及输出记录，不能由“已实现”或测试文件存在推断。

2026-10-14 起 transformers 门控放宽为 `>=5.16.1,<5.20`、torch / torch_musa 放宽为
`>=2.7.1,<2.7.2`（镜像为 5.19.0 / 2.7.1.post1）。该轮完成 5.16.0–5.19.0 五个 tag 的
逐目标源码/调用点核对、契约变化处理与单元 + 真实栈回归，证据、镜像差异和未完成项见
[版本门控扩展记录](archive/TRANSFORMERS_MUSA_VERSION_GATE_EXTENSION_2026-10-14.md)。
历史表格中“HF5.16.1 / torch_musa2.7.1”仍描述当时的设备验证范围，未被本轮升级为
新区间的硬件结论；新区间内只有该记录第 5 节列出的入口在本轮实际执行。

| 范围 | 本仓库验证入口 |
|---|---|
| 设备层与真实导入顺序 | [test_torch_cuda.py](../tests/test_torch_cuda.py) |
| RMSNorm / attention 前后向 | [RMSNorm](../tests/integration/test_rms_norm_musa.py)、[attention](../tests/integration/test_attention_musa.py) |
| GDN / RoPE / TE norm-linear | [SSM](../tests/test_ssm.py)、[RoPE](../tests/test_rope.py)、[TE norm](../tests/test_te_layer_norm.py)，按各用例条件启动硬件 worker |
| 控制通信 | [test_control_collectives.py](../tests/test_control_collectives.py)，包含两 rank 用例 |
| 注册表与逐 ID 覆盖 | [test_ledger.py](../tests/test_ledger.py) |

2026-09-22 静态审查修复及源码依据见 [审查记录](archive/REVIEW_2026-09-22.md)。
该次静态审查未运行测试；下表相关 ID 的待复验注记保留，不能用早期结果证明后续修改。

## 场景验证证据

| 场景 | 结果 |
|---|---|
| Core wheel 端到端（pretrain_gpt.py，2 卡，5 迭代，local impl） | ⚠️ 待重新验收：当前仓库无对应启动器与完整执行记录，不能据局部单元测试声明原始训练入口通过 |
| 无 Megatron 自动激活（transformers-only，Qwen3-VL RMSNorm） | ✅ 通过：bf16 前向/反向有限、数值对照 <2e-2、dtype 提升保留、ENABLED=0 硬退出、DISABLE 生效 |
| attention 硬件矩阵 | ✅ mudnn/te_unfused/GQA 前向+反向、数值 ≤2e-2、mate d=192 前向+反向与参考一致、packed THD 含 padded offsets/空序列零梯度、force 不降级、策略切换改实际路径 |
| fp8 norm-linear（1/2 卡，TP/SP，checkpoint 分片） | ✅ TE_PASS（16 项） |
| Megatron-Core 0.16.1 / 0.19 上游单测全量（8 卡逐文件，d2a471a） | ✅ 0.16.1 对 `main` 0 回归、71 条转通过；0.19 对 megatron-musa-patch 适配 11 条转通过，2 条差异为旧包假通过；见 [0.16.1 / 0.19 验收记录](archive/CORE019_SWEEP_2026-09-25.md) |
| Megatron-Bridge 0.4.2 Qwen3-VL-32B LLaVA-Pretrain（Core 0.19，8 卡 TP1 PP8，bf16，200 步 + 50 步重复） | ✅ 与 megatron-musa-patch 0.19 适配对齐：51–200 步 loss 逐步相对差均值 0.216%（old/new 之间 0.334%），1–50 步本包自身重复 0.146%；步时 22.18 s vs 22.37 s；见 [Bridge 0.4.2 验证记录](archive/BRIDGE_0.4.2_2026-09-25.md) |
| RoPE 融合 | ✅ ROPE_PASS（8 项，真实 apex 核） |
| GDN TileLang | ✅ SSM_PASS：分发位级一致、与 FLA 前向/反向一致、fla-only 降级位级一致、DISABLE 新进程恢复 |
| factory-shim torchscript | ✅ 子进程端到端（ms-swift zigzag_ring_attn 形态）；✅ [09-23 链式 shim 修复](archive/REVIEW_2026-09-23.md)（torchada 0.1.86 在下、TE 在上，`import swift.megatron` 真实链） |

## 2026-10-14 版本门控扩展（transformers 5.19.0 / torch·torch_musa 2.7.1.post1）

镜像把 transformers 升到 5.19.0、torch 与 torch_musa 升到 2.7.1.post1，旧门控
（`transformers ==5.16.1`、`torch ==2.7.1` 等）会拒绝全部补丁。本轮按
[版本门控扩展记录](archive/TRANSFORMERS_MUSA_VERSION_GATE_EXTENSION_2026-10-14.md)
完成逐目标源码核对与契约处理，门控改为 `transformers >=5.16.1,<5.20`、
`torch / torch_musa >=2.7.1,<2.7.2`；上游已修复或契约变化的目标按该记录第 3 节
收窄（`gguf <5.17`、`pp_doclayout_v2 relation-buffer <5.17`、`moshi <5.18`、
`diffusion-gemma fp32-outer-product <5.19`）。

全量回归对照（同一 torchada 0.1.86）：`HEAD` 基线 57 failed / 2711 passed / 27 skipped；
transformers 轮 30 failed / 2843 passed / 27 skipped；全包门控复核轮
**19 failed / 2954 passed / 27 skipped**。累计 38 项基线失败转通过、0 项功能回归；
剩余 19 项均为镜像/厂商缺口：缺 `megatron`（12）、缺 `fla`（1）、缺 `kernels`（1）、
缺 `tilelang`（1，MATE head_dim=256 反向）、MATE 0.2.3 反向 LSE 形状缺陷（1，
禁用本包补丁可复现）、已装 `flash_attn` MUSA 后端不支持 dense 不等 q/k 长度（2）、
既有 offload 预算差异（1）。未据此宣称对应能力通过。

ms-swift 入口补充回归：无 `torchada` 时 `import swift.megatron` 及 Qwen3.5/Qwen3-VL
loader 导入通过；Qwen3.5 dense/MoE、Qwen3-VL dense/MoE 的 tiny Transformers 文本前反向，
以及两种视觉 tower 的 bf16 前反向均通过。完整 `swift sft` 入口已完成 Qwen3.5-2B
权重加载并进入数据阶段，随后因当前工作区磁盘空间不足退出，未将该次运行记为完整训练通过。

全包门控复核同时按发行版清单核对了当前 287 个补丁的 580 条声明门控：deepspeed `==0.19.7`
→ `>=0.19.3,<0.20`（`zero.grad-norm.fp32` 单独收窄为 `>=0.19.6,<0.20`）、mate `==0.2.6`
→ `>=0.2.3,<0.3`、flash-attn-3 `==0.2.6+musa` → `>=0.2.3,<0.3`、huggingface_hub `==1.31.0`
→ `>=1.31,<2.3`，并新增 `deepspeed.fused-adam.musa-builder-apex` 变体（见下方行与
[版本门控扩展记录](archive/TRANSFORMERS_MUSA_VERSION_GATE_EXTENSION_2026-10-14.md) 第 4b 节）。

本轮逐 ID 的处理与证据（ID 已在下方“逐 ID 状态”中登记，不在此重复为表格行）：

- FP8 block 家族（`transformers.fp8.dynamic-block-musa` / `static-block-musa` /
  `tensor-scale-musa`）：按捕获目标是否声明 `output_dtype` 绑定两种包装签名，
  5.16 行保留该实参、5.17+ 行不再转发；✅单元（双签名、第 7 实参拒绝）与
  ✅真实 MUSA smoke（dynamic/static/tensor/UE8M0，`tests/test_fp8_block.py` 23 项通过）。
- `transformers.fp8.experts-block-musa`：仅门控放宽，委派原生 forward 继承 5.18 的
  sentinel 改动；✅真实 MUSA smoke。
- `transformers.moe.grouped-experts.deterministic-counts`：按 `_is_expert_parallel`
  分派掩码与裁剪；✅单元（EP/非 EP、梯度、sentinel 尾）。
- `transformers.flash-attention.loader.failure-atomic`：5.19.0 的第二个 kwargs
  构建器作为可选字段一并回滚；✅单元（7/8 字段命名空间、失败回滚、缺字段报错）。
- `transformers.flash-attention.wide-value-head`：声明并在 5.19 行转发 `cache=`；
  ✅单元（声明/转发/旧行不转发）。
- `transformers.hub-kernels.fla-cpu-fallback`：门控放宽，5.17+ 的二次解析与回退告警
  经捕获装饰器继承；✅单元（含新解析分支的 CPU 分派）。
- `transformers.flash-attn-2.probe.rebind-integration`：门控 `>=5.16,<5.20`；5.18+
  的 MUSA 版本分支仍由能力检查修正；✅单元（门控边界）。
- `transformers.gguf.distribution-version`：收窄 `>=5.16.1,<5.17`；5.17.0 起上游
  直接解析真实发行版，本地 5.19.0 探针返回 `(True, '0.19.0')`；✅单元。
- `transformers.pp_doclayout_v2.relation-buffer.device`：收窄 `>=5.16.1,<5.17`；
  5.17.0 起改为原位 `initialization.copy_`；✅单元。
- `transformers.moshi.eager.missing-causal-mask`：收窄 `>=5.16.1,<5.18`；上游自
  5.18.0 起无条件建掩码，真实 smoke 按上游守卫分支断言；✅单元 + ✅真实 MUSA smoke。
- `transformers.diffusion-gemma.rope.fp32-outer-product`：收窄 `>=5.16.1,<5.19`；
  5.19.0 用逐元素 FP32 乘法取代 K=1 matmul；✅单元（逐 ID 边界）+ ✅真实 smoke 对照。
- `torch.ops.softmax/mean/where.double-cpu` 与 `torch.ops.multinomial.double-selection`：
  目标边界改到 `torch.functional`（ATen 绑定与 `add_docstr` 之后），避免在
  `torch.mean` 等函数被文档化之前安装 callable-object 包装而中断 `import torch`；
  ✅真实栈（自动激活下 `import torch` + `torch.nn.functional` 成功、包装生效，
  `tests/test_torch_double.py` 59 项通过）。
- 其余 100 余个目标未变的 transformers 补丁：仅门控放宽；✅单元，
  真实 smoke 覆盖见[版本门控扩展记录](archive/TRANSFORMERS_MUSA_VERSION_GATE_EXTENSION_2026-10-14.md)第 5 节。

## 逐 ID 状态

### transformers / 设备层

| ID | 目标位置 | 状态 | 验证 |
|---|---|---|---|
| `transformers.qwen3-vl.text-rms-norm.fused-torch` | [patches/transformers/rms_norm.py](../src/training_musa_adaptor/patches/transformers/rms_norm.py) | 已实现（历史硬件验证；当前镜像差异未验收） | fp16/bf16 同 dtype 才融合；镜像原始方法有提前返回，混合 dtype 输出与官方不同。2026-11-16 按用户要求移除失败的前反向/dtype 集成用例，不计为修复或验收通过；见[精度风险与覆盖缺口](archive/QWEN3_VL_RMSNORM_IMAGE_DIFFERENCE_2026-11-16.md) |
| `transformers.qwen3_5.gated-delta-rule.tilelang` | [patches/transformers/qwen35.py](../src/training_musa_adaptor/patches/transformers/qwen35.py) | 已实现（可选 TileLang 快路径） | ✅Qwen3.5 tiny Transformers 文本前反向；torch-musa-op-extension 缺失时保留 Transformers reference fallback |
| `transformers.qwen3_5_moe.gated-delta-rule.tilelang` | [patches/transformers/qwen35.py](../src/training_musa_adaptor/patches/transformers/qwen35.py) | 已实现（可选 TileLang 快路径） | ✅Qwen3.5-MoE tiny Transformers 文本前反向；torch-musa-op-extension 缺失时保留 Transformers reference fallback |
| `transformers.qwen35.gdn-head8.torch-reference` | [patches/transformers/qwen35.py](../src/training_musa_adaptor/patches/transformers/qwen35.py)（Hub GDN 装饰器） | 已实现；仅 Transformers `>=5.16.1,<5.17`、Torch/MUSA `>=2.9.0,<2.9.1`、Triton `3.2.0`、fla-core `0.5.2`、kernels `0.16.2`。对等头数、head dim=8、chunk_size=64 的 dense MUSA BF16 Q/K/V/beta、FP32 decay/state，在执行前选择已有 HF Torch 实现，规避 FLA 编译器 abort；其他调用保留原分派 | ✅2026-10-21 定向验收：Torch/MUSA `2.9.0.post1`、Transformers `5.16.1` 上 tiny 模型前反向及独立数值/输入与状态梯度对照；测试见 [head8 契约与设备入口](../tests/test_qwen35_head8.py)、[独立参考验证](../tests/qwen35_head8_smoke.py)、[ms-swift tiny 模型](../tests/test_ms_swift_qwen.py)。5.17 起参考实现的归一化/递推变化，排除该范围；未验证完整训练、优化器更新或性能；**2026-10-27** `kernels` 改为可选（SOP 不安装）：未安装时包装 HF 的普通函数回退，安装时仍须 0.16.2；有 / 无 kernels 下 head8 设备 smoke 与 ms-swift tiny 训练均通过 |
| `python.typing.override.backport` | `patches/python_compat.py`（已删除）（触发 `emerging_optimizers`） | **2026-10-27 已删除**（不再支持 Python 3.10；3.12 原生提供 `typing.override` 与 `Concatenate[..., ...]`）；已实现（emerging-optimizers 0.1/0.2 在模块顶层 `from typing import override`；core≥0.17 无保护导入，CPython 3.10 上 `import megatron.core` 失败） | ✅单元；✅硬件 0.16.1/0.19 上游单测全量无回归（[0.16.1 / 0.19 验收记录](archive/CORE019_SWEEP_2026-09-25.md)） |
| `python.typing.override.backport.megatron-training` | 同上（触发 `megatron.training`） | **2026-10-27 已删除**（不再支持 Python 3.10；3.12 原生提供 `typing.override` 与 `Concatenate[..., ...]`）；已实现（core≥0.18 `training/models/hybrid.py`、0.19 `gpt.py` 顶层导入 `override`；与上一项共用安装器，先触发者拥有撤销） | ✅单元；✅硬件 0.19 上游单测全量无回归（[0.16.1 / 0.19 验收记录](archive/CORE019_SWEEP_2026-09-25.md)）；⚠️ 专项硬件用例待验收 |
| `python.typing.concatenate.ellipsis` | 同上（触发 `emerging_optimizers`） | **2026-10-27 已删除**（不再支持 Python 3.10；3.12 原生提供 `typing.override` 与 `Concatenate[..., ...]`）；已实现（emerging-optimizers 0.2.0 `registry.py:88` 的 `Concatenate[ParamsT, ...]` 在 3.10 求值报错） | ✅单元；✅硬件 0.16.1/0.19 上游单测全量无回归（[0.16.1 / 0.19 验收记录](archive/CORE019_SWEEP_2026-09-25.md)） |
| `torch.cuda.compat-layer` | [patches/platform.py](../src/training_musa_adaptor/patches/platform.py) + [backends/torch_cuda.py](../src/training_musa_adaptor/backends/torch_cuda.py) | 已实现（已验证；新增 `torch._C._cuda_attach_out_of_memory_observer` → torch_musa 别名与 fp32 matmul TF32 对齐 CUDA 契约，由 Megatron-Bridge 单测暴露，见 [Bridge 0.4.2 验证记录](archive/BRIDGE_0.4.2_2026-09-25.md)） | ✅ 边界测试（torch-first/megatron-first 两种顺序）；2026-10-20 RC5 变更见[本轮记录](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。；2026-11-02：激活时导入 torchada 0.1.103 不再连带导入 sglang——torchada 的 `_patch_flash_attn` 会导入真实 `sgl_kernel`，MUSA 版 `sgl_kernel` 又导入 sglang，其 import 时的 `apply_all()` 全局改写 transformers（`from_dict`、rope 校验、`NemotronHConfig._pattern_to_list` 等），使 Megatron-Bridge 0.6.2 NemotronH recipe 单测 54 例只在启用本包时失败。导入 torchada 期间把 `sgl_kernel` 报告为缺失（torchada 走自身 stub 分支），随后移除 stub 父包、保留 `sgl_kernel.flash_attn`；sglang/sgl_kernel 已加载时不拦截，之后显式 `import sgl_kernel` 仍得到真实包 |
| `torch.cuda.compat-layer.megatron-late-boundary` | 同上（parallel_state 边界） | 已实现（边界修正） | ✅ megatron-first 顺序接管 |
| `torch.cuda.compat-layer.transformers` | 同上（transformers 根边界） | 已实现（多框架） | ✅ transformers-only 独立激活 |
| `torch.cuda.compat-layer.transformers-late-boundary` | 同上（modeling_utils 边界） | 已实现（边界修正） | ✅ modeling-first 顺序由 configuration_utils 边界接管，本 Hook 拒绝重复安装；⚠️ RMSNorm AttrPatch 仍错过边界 |
| `torch.sort.bool-keys` | [patches/torch/sort.py](../src/training_musa_adaptor/patches/torch/sort.py)（触发 `megatron.core`） | 已实现（torch_musa 2.7.1 与 2.9.0 MUDNN 排序缺 `torch.bool` kernel，2026-10-20 在 RC5 复测 dtype 矩阵一致；门控扩至 `torch-musa >=2.7,<2.10`，依据 release/2.7.1、2.9.0、2.9.1 的 `Sort.cpp` 均原样把 bool 交给 muDNN；RC5 上游 Core 重跑（8 卡，core 0.19.1）：`moe_layer`、`a2a_token_dispatcher`、`moe_layer_discrepancy`、`latent_moe_layer`、`token_dispatcher`、`shared_experts`、`upcycling`、`pipeline_layout` 全部通过，不再出现 `SortCall`；core≥0.17 MoE `permute` 对布尔 routing map 做 argsort；以 uint8 视图排序，置换与稳定性不变） | ✅单元；✅硬件 0.19 上游单测全量无回归（[0.16.1 / 0.19 验收记录](archive/CORE019_SWEEP_2026-09-25.md)）；⚠️ 本栈（2.7.1.post1）dtype 矩阵待复测；2.7.1 / 2.9.0.post1 调用方审计见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md) |
| `torch.sort.bool-keys.megatron-late-boundary` | 同上（触发 `megatron.core.parallel_state`） | 已实现（megatron-first 导入顺序的同一安装器，先触发者拥有撤销） | ✅单元  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.flash-attn-2.probe.native-musa` | [flash_attention_probes.py](../src/training_musa_adaptor/patches/transformers/flash_attention_probes.py)（`import_utils` 探针及 `utils` 按值别名） | 已实现；`transformers >=5.16,<5.18`，回移上游 5.18 的 MUSA 分支；仍要求 FA2 发行包及版本 ≥2.3.3，保留原 Hub fallback 和 CUDA/MLU 行为 | [源码边界、启用顺序及验证](#fa2-native-musa-探针)；这是包可用性检测，不代表所有 FA2 算子已经硬件验收 |
| `transformers.flash-attn-2.probe.native-musa-public` | 同上（`transformers.utils` 公开按值导出） | 同一版本门控与检测逻辑；独立绑定以覆盖先导入 utils、后显式安装的顺序；不扫描或修改任意缓存包装器 | 与 native-musa 共用契约测试及三种真实启用顺序测试 |
| `transformers.flash-linear-attn.probe.native-musa` | [flash_linear_attention_probes.py](../src/training_musa_adaptor/patches/transformers/flash_linear_attention_probes.py) | 已实现；`transformers >=5.16`，MUSA 上按 `fla>=0.2.2` 开放 `is_flash_linear_attention_available()`；不导入 fla | ✅单元；[huggingface/transformers#50072](https://github.com/huggingface/transformers/issues/50072)；包可用性 ≠ FLA 算子硬件验收 |
| `transformers.flash-attn-2.probe.rebind-integration` | [patches/transformers/flash_attention_probes.py](../src/training_musa_adaptor/patches/transformers/flash_attention_probes.py)（`transformers.modeling_flash_attention_utils:is_flash_attn_2_available` 按值绑定） | 已实现 | ✅单元（False 透传/缺 API 报 False/bert_padding 缺失报 False/非可调用符号报 False/ABI 与内部缺依赖异常透传/compile-constant 标记/门控边界）；testing-first 测试流中 testing_utils 在 watcher 安装前 exec、装饰器探测无法修正，rebind 使 `_lazy_imports` 中 is_fa2 如实为 False → 走 transformers 自带 hub-kernel fallback（upstream 设计路径）。范围注记：仅 rebind integration 模块按值绑定；import_utils 探针本身与已执行的测试装饰器不受影响（R5）。kernels hub 当前无 MUSA 构建变体，最终失败点为 `Cannot find a build variant`——vendor 缺口见下方缺口节 |
| `torch.cuda.compat-layer.transformers-utils-boundary` | 同上（configuration_utils 边界） | 已实现（边界修正） | ✅ subprocess 边界测试：testing-first（`import transformers.testing_utils`）顺序接管；根/modeling 边界在该顺序均不可达（root 先于 torch、无 modeling 模块）。修复 transformers 测试套件与 trainer 进程的「设备层从未安装」家族（torch.Generator('cuda') → "Cannot get CUDA generator without ATen_cuda library"）。audit hook 实测 5.16.1：root/configuration_utils 之前 chat_template_utils 等已加载、configuration_utils 是首个 torch 后加载的 transformers 模块。同轮新增设备层子项：CUDA 内存统计/流入口族（reset_peak_memory_stats、default_stream、current_stream、set_stream、synchronize 等 13 项）路由 torch.musa（torch._C._cuda* 符号缺失：Trainer 内存统计 AttributeError、offloaded-cache `default_stream` 崩溃）、`torch.backends.musa.matmul.allow_tf32` 别名到 `mudnn.allow_tf32`（training_args musa 分支需要）、补注册 inductor 标准 device-op overrides（torch_musa 先注册 musa 使标准惰性注册被跳过，CPU 图 torch.compile 全量 `InductorError: KeyError: 'cpu'`——transformers test_import_utils 144 例根因）；SDPA/scatter/sampler 计算修复独立登记于 torch_ops，下列设备 Hook 不负责安装它们 |
| `torch.cuda.device-capability.nvidia-scale` | [patches/megatron/device_arch.py](../src/training_musa_adaptor/patches/megatron/device_arch.py) | 已实现 | ✅单元；⚠️ [09-22 修复待复验](archive/REVIEW_2026-09-22.md) |

2026-10-15：`torch.cuda.compat-layer` 的无 torchada 分支补齐 `torch.cuda.random` 的
9 个 RNG 接口，并与根命名空间同步路由到 MUSA（包含此前遗漏的 `seed_all`）。保留子模块
对象身份；撤销时只恢复仍由本库拥有的函数。源码核查与实测为 torch / torch_musa
2.7.1.post1、Megatron-Core 0.16.1、MT-TE 2.0.0+b260a55d；没有调整 version gates。
定向测试 8 项通过：接口绑定与第三方覆盖保护、真实 MUSA RNG 单设备 / 全设备状态恢复、
Megatron tracker 正常及异常退出恢复、bf16 TE `LayerNormLinear` 参数初始化与 RNG 重放
逐参数一致。修复前 `CudaRNGStatesTracker.fork()` 可复现 CUDA 初始化断言；未运行完整
Qwen 八卡训练或 checkpoint 恢复。见[RNG 排障](troubleshooting.md#megatron-rng-调用仍进入-cuda-初始化)。

2026-10-16：上述 `torch.cuda.compat-layer` 系列 Hook 共用的无 torchada 分支，在包装
factory 前填充 PyTorch 2.7.1 的 `_device_constructors()` 缓存，保留原 C factory 的身份。
修复 `with torch.device('meta')` 被包装后落到 CPU、导致 ms-swift Megatron 临时模型实际分配
整份权重的问题；不修改 registry 成员规则，`*_like` 仍继承输入设备。冷缓存的真实子进程
验证覆盖 meta Linear、嵌套 CPU/meta、显式设备优先、set_default_device、MUSA、TE 二次包装
和撤销后 meta 行为；相关 4 项测试通过。训练记录见 [NeXTVideo 示例](../examples/ms_swift/README.md)。

2026-11-18（Torch / Torch-MUSA 2.9.0.post1、ms-swift 4.5.3、PEFT 0.18.0）：
无 torchada 的原生回退保留 `torch.empty` 的 `aten::empty` TorchScript 映射，撤销时清理所拥有的映射。
`megatron.te.attention.capability-dispatch` 在 Core 报告 `HAVE_TE=False` 时跳过占位类。
Swift Megatron 导入、Swift SFT 的 LSE 前向与梯度，以及原生回退映射与撤销均通过定向测试。
移除了依赖镜像外 MUBIN 产物的 `test_real_mate_reduction_gradients` 自动用例，保留
[`mate_reduction_smoke.py`](../tests/mate_reduction_smoke.py) 供匹配产物齐全时手动验证。

### megatron attention / norm / RoPE / SSM

| ID | 目标位置 | 状态 | 验证 |
|---|---|---|---|
| `megatron.te.attention.capability-dispatch` | [patches/megatron/attention.py](../src/training_musa_adaptor/patches/megatron/attention.py) + [ops/attention.py](../src/training_musa_adaptor/ops/attention.py) | 已实现（已验证；需要反向的调用仅在 mate `>=0.2.5,<0.2.8` 时选 mate：0.2.3/0.2.4 的反向对 128/256 以外的 head dim 回落 muDNN，144–192 窗口实测 NOT_SUPPORTED；源码核对 0.2.3–0.2.7） | ✅硬件全矩阵（见上）；框架契约保留；⚠️ [09-22 修复待复验](archive/REVIEW_2026-09-22.md) ；2026-10-19 RC5 Torch 2.9 / TE 2.13：精确识别 FA2/MUSA shim 并补齐 unfused cache 参数，默认 auto 仅处理 dense 等宽 D256，其他形状保留原生；相关 UT 新旧栈各 118 passed，实际模型验证与限制见 [RC5 SOP](archive/MEGATRON_BRIDGE_RC5_QWEN_EXAMPLE_2026-10-19.md)；2026-10-20 RC5 变更见[本轮记录](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)；同日补充：FA2/MUSA shim 执行前拒绝的调用（训练态 dropout≠0、q head dim 不在 [64,192]，源码 `_check_common` / `_check_varlen_tensors`，指纹加 `_MIN_MUSA_DIM = 64`）改走 dispatcher；上游 Core 重跑 `test_attention_packed_seq`、`mimo_1f1b_schedule`、`test_attention_no_rope` 全部通过，`test_attention` 74→48、`test_multi_latent_attention` 8→2 失败，无新增失败；混合 qk/v head dim（MLA 192/128）在可能需要反向时同样交给 dispatcher（muDNN flash 反向报 MuDNNFlashBwd，前向仍走原生）：`a2a_overlap/test_schedule_layer_1f1b` 失败 7→4（剩余 4 例均为 FP8 参数），`test_schedule_chunk_1f1b` 去掉 FP8 参数后 14 例中 12 例按序通过，其余在 TP 1→2→4→8 依次重建并行组后的 teardown barrier 处挂起，单独运行均通过。剩余为 CP 路径（dispatcher 不处理 CP）与 MLA varlen 前向（MuDNNFlashVarlenFwd）。2026-10-21：等宽 D=256 在 mate `>=0.2.4,<0.2.5` 上改选 mate（此前落到 TE unfused）。依据：mate 0.2.4 `FlashAttnVarlenFunc.backward` 对 `headdim in (128, 256)` 已走 TileLang varlen 反向；RC5 实测 GQA 16/4、causal 与非 causal、S 128–4096（含 240/272）前向与 dq/dk/dv 相对 L2 ≤2.6e-3、无 NaN，而 FA2/MUSA shim 的 dense D=256 反向静默算错（dq/dk/dv 相对 L2 1.2–5.3），TE unfused 约 4e-3。0.2.4 需反向时 `_run_mate` 走 dense→varlen。其他 mate 版本的 D=256 未实测，不放开。真机：`tests/mate_d256_smoke.py`（TE DotProductAttention 选中 mate，S 240/1024 误差 ≤2.5e-3）。 2026-10-26 门控与新镜像核查见 [MATE 0.2.8 / FA post2 核查](archive/MATE028_FA_POST2_RECHECK_2026-10-26.md)。 2026-11-02（Megatron-Bridge 0.6.2 新 UT 暴露）：① RC5 缺口判断中的 FP32 不再限于 4 维 dense——TE 的 FlashAttention 对 THD 同样只收 fp16/bf16，Qwen3-VL 的 FP32 视觉塔（`thd_thd_thd`、无 padded offsets、D=72）此前直通原生 FA 后断言失败，现进入 packed 分发；bf16 THD 仍走原生。（MiMo-V2-Flash 的滑窗层用 learnable softmax（attention sink），分发器不支持，属模型级能力缺口，未改。） |
| `transformer_engine.dot-product-attention.capability-dispatch` | [patches/megatron/attention.py](../src/training_musa_adaptor/patches/megatron/attention.py) | 已实现（原地替换 TE `DotProductAttention.forward`；稠密 sbhd/bshd 调用复用 Megatron 包装的资格判断与 ops 选择，Megatron 子类实例直接透传） | ✅单元；✅硬件 0.16.1 `test_mfsdp_fully_shard` 35 条转通过，0.19 `mfsdp_v1` 与旧包一致（[0.16.1 / 0.19 验收记录](archive/CORE019_SWEEP_2026-09-25.md)） |
| `transformer_engine.dot-product-attention.capability-dispatch.te213` | 同上（[patches/megatron/attention.py](../src/training_musa_adaptor/patches/megatron/attention.py)，目标为 2.13 定义模块 `dot_product_attention.dot_product_attention`） | TE 2.13 变体：厂商 TE 2.13（213a232e、develop-v2.13 773c4c1a、develop-v2.13-musa520 0dc5c761，`forward` 签名一致）在 selector 后硬写 `use_flash_attention = True`，FP32、训练 dropout、head dim 不在 [64,192] 被送进 FA2/MUSA shim。auto 下只把这些已测缺口与 D=192/256 交给 dispatcher，其余调用与 Megatron 子类原样走 TE；2.13 新增四个参数非默认时原样走 TE。门控 `transformer_engine >=2.13,<2.14`，并要求硬写行与 FA2 shim 指纹同时存在；TE 2.13 MHA 显式传入与 mask 一致的 `bottom_right_diagonal`，视为已处理。验证（RC5）：FP32 `te.DotProductAttention` 前向与 Q/K/V 梯度对 CPU FP64 误差 ≤1.3e-6；上游 `mfsdp_v1/test_mfsdp_fully_shard` 同一进度（273/329）失败 67→23，该文件随后停在 FP8 `te_quantized` 用例（RC5 FP8 未纳入支持）。未覆盖：原生 DPA 的 packed THD（带 cu_seqlens）FP32 调用，如 `models/test_nemo_transformer_audio` 5 例。 |
| `megatron.te.norm.unfused-musa` | [patches/megatron/layer_norm.py](../src/training_musa_adaptor/patches/megatron/layer_norm.py) | 已实现（门控收窄为 core <0.17.0rc0，见[core 0.17–0.19 契约核查](archive/CORE019_PORT_2026-09-23.md)） | ✅单元 + fp8 集成 |
| `megatron.te.norm.unfused-musa.core17` | 同上 | 已实现（core≥0.17 变体：`TENorm.__new__` 新增 `has_residual`；`fused_residual_rmsnorm` 与 `has_residual` 同时开启时保持上游 `TEFusedResidualRMSNorm`，不仿真） | ✅单元；✅硬件 0.19 上游单测全量无回归（[0.16.1 / 0.19 验收记录](archive/CORE019_SWEEP_2026-09-25.md)）；⚠️ 专项硬件用例待验收 |
| `megatron.te.layer-norm-linear.unfused` | 同上 | 已实现 | ✅单元 + fp8 集成 |
| `transformer_engine.layer-norm-linear.native-unfused` | 同上 | 已实现 | ✅单元 |
| `transformer_engine.layer-norm-mlp.native-unfused` | 同上 | 已实现 | ✅单元 |
| `megatron.te.fused-mlp.unfused` | 同上 | 已实现 | ✅单元 |
| `megatron.fusions.fused-layer-norm.pure-torch` | 同上 | 已实现 | ✅单元 |
| `megatron.fusions.fused-layer-norm.have-apex-flag` | 同上 | 已实现 | ✅单元 |
| `megatron.fusions.persist-layer-norm.disable` | 同上 | 已实现 | ✅单元 |
| `megatron.transformer-block.layer-norm.impl-local` | 同上 | 已实现 | ✅单元 |
| `megatron.embeddings.fused-rope.aten` | [patches/megatron/rope.py](../src/training_musa_adaptor/patches/megatron/rope.py) | 已实现（torch 融合算子优先，apex 回退） | ✅单元 + ✅MUSA 数值（fp32/bf16 × interleaved 双模式、直通拆分、梯度，子进程对照 unfused 参考）+ ✅性能实测（bf16 3.4-4.9x vs apex、7.8-11.1x vs unfused，MTT S5000）；⚠️ thd 未接入（算子无 cu_seqlens 形态）；⚠️ [09-22 修复待复验](archive/REVIEW_2026-09-22.md) |
| `megatron.embeddings.fused-rope.apex` | [patches/megatron/rope.py](../src/training_musa_adaptor/patches/megatron/rope.py) | 已实现（已验证） | ✅硬件 smoke；⚠️ [09-22 修复待复验](archive/REVIEW_2026-09-22.md) |
| `megatron.embeddings.fused-rope-thd.apex` | 同上 | 已实现（已验证） | ✅硬件 smoke；⚠️ [09-22 修复待复验](archive/REVIEW_2026-09-22.md) |
| `megatron.embeddings.rope-fusion.unfused-fallback` | 同上 | 已实现（已验证；门控收窄为 core <0.19，见[core 0.17–0.19 契约核查](archive/CORE019_PORT_2026-09-23.md)） | ✅硬件 smoke |
| `megatron.embeddings.rope-fusion.unfused-fallback.core19` | 同上 | 已实现（core≥0.19 变体：dispatcher 新增 `mla_rotary_interleaved`，MLA/DSA/absorbed-MLA/dynamic inference 调用方按关键字传入；降级逻辑与 <0.19 共用） | ✅单元；✅硬件 0.19 上游单测全量无回归（[0.16.1 / 0.19 验收记录](archive/CORE019_SWEEP_2026-09-25.md)）；⚠️ 专项硬件用例待验收 |
| `megatron.embeddings.fused-rope-thd.apex.core17` | 同上 | 已实现（core≥0.17 变体：thd 调用点新增 interleaved=） | ✅单元（torch-free 桩）；⚠️ [09-22 修复待复验](archive/REVIEW_2026-09-22.md) |
| `megatron.moe.ep-host-ready` | [patches/megatron/moe_host_ready.py](../src/training_musa_adaptor/patches/megatron/moe_host_ready.py) | 已实现；仅 Megatron-Core 0.19.2 / torch_musa 2.9.0.post1，eager、expert TP=1、EP>1、非容量填充 alltoall dispatcher；native preprocess 前增加 EP 子组 Gloo rendezvous | ✅单元；✅8 rank / 两个 EP=4 子组 / 210 秒偏斜下真实 dispatcher counts/splits 对 CPU 参考；原版裸计数通信同条件触发 MCCL AllGather ContextSwitchTimeout。✅122B PP=2/EP=4、GDN 启用，空缓存与预热各 1 步退出 0、loss 12.9044857、grad_norm≈19.67、checkpoint-1 保存；未验长跑/恢复，见 [记录](archive/GDN_122B_AUTOTUNE_DEADLOCK_2026-10-29.md) |
| `triton.musa.autotune-current-stream` | [patches/torch/triton_bench.py](../src/training_musa_adaptor/patches/torch/triton_bench.py) | 已实现；仅厂商 Triton 3.2.0 实际签名 + torch_musa 2.9.0.post1；benchmark 改为当前 stream 同步，保留调优与计时 | ✅单元及两 rank pending-MCCL 对照；单独启用可通过预热 122B，但冷缓存仍因 EP 长等待挂起，需要独立 EP 修复；详见 [诊断及源码门控核查](archive/GDN_122B_AUTOTUNE_DEADLOCK_2026-10-29.md) |
| `megatron.ssm.gated-delta-rule.tilelang` | [patches/megatron/ssm.py](../src/training_musa_adaptor/patches/megatron/ssm.py) + [ops/gated_delta_rule.py](../src/training_musa_adaptor/ops/gated_delta_rule.py) | 已实现（已验证范围见右栏） | ✅硬件 smoke 全链路；⚠️ [09-22 修复待复验](archive/REVIEW_2026-09-22.md)；2026-10-29 122B 挂起定位到首次 JIT 的 rank 偏斜触发 EP MCCL AllGather 超时，另修复 autotune 全设备同步风险；GDN kernel 保持原实现，新增控制补丁后冷/热缓存 1 步均退出 0，见 [记录](archive/GDN_122B_AUTOTUNE_DEADLOCK_2026-10-29.md) |
| `mcore_bridge.ssm.gated-delta-rule.tilelang` | [patches/mcore_bridge/ssm.py](../src/training_musa_adaptor/patches/mcore_bridge/ssm.py) | 已实现 | ✅单元；⚠️ mcore-bridge 未安装时真实桥接路径未跑（单元桩验证）；⚠️ [09-22 修复待复验](archive/REVIEW_2026-09-22.md) |

2026-10-15 GDN 可选依赖核查：`megatron.ssm.gated-delta-rule.tilelang`、
`mcore_bridge.ssm.gated-delta-rule.tilelang`、`transformers.qwen3_5.gated-delta-rule.tilelang`
和 `transformers.qwen3_5_moe.gated-delta-rule.tilelang` 共用的工厂现于绑定前检查 TileLang。
torch-musa-op-extension 的 backend 注册不代表可选编译器已安装；仅 `tilelang` 本身缺失时保留原函数，
已安装编译器的内部依赖错误照常抛出，不在 kernel 执行失败后重试。相关
`tests/test_ssm.py` / `tests/test_review_regressions.py`：54 passed、1 个未启用的硬件用例 skipped；
本轮 full-SFT 实测状态见 [NeXTVideo 示例](../examples/ms_swift/README.md)。

### megatron MoE / GEMM / softmax

| ID | 目标位置 | 状态 | 验证 |
|---|---|---|---|
| `megatron.moe.router-gating.fp64-host` | [patches/megatron/moe.py](../src/training_musa_adaptor/patches/megatron/moe.py) | 已实现 | ✅单元 |
| `megatron.moe.topk.fp64-reference` | 同上 | 已实现，限 MUSA 2.7.1；2.9 独立变体见本页 10-20 记录 | 已移除导入期设备探测；无设备执行/RNG 保持和门控检查通过，见 [10-20 记录](archive/SWIFT_NEXTVIDEO_FIX_2026-10-20.md) |
| `megatron.moe.permutation.unfused-musa` | 同上 | 已实现 | ✅单元 |
| `megatron.moe.unpermutation.unfused-musa` | 同上 | 已实现 | ✅单元 |
| `megatron.moe.permutation.unfused-musa.core17` | 同上 | 已实现（core≥0.17 变体：permute 新增 tokens_per_expert/align_size） | ✅ 单元：参数透传、fused 选择与前置契约（[本轮检查](archive/RELEASE_REVIEW_2026-10-11.md)）；完整 Core 0.17 设备训练未据此验收 |
| `megatron.moe.unpermutation.unfused-musa.core17` | 同上 | 已实现（core≥0.17 变体：unpermute 新增 pad_offsets） | ✅ 单元：参数透传、fused 选择与前置契约（[本轮检查](archive/RELEASE_REVIEW_2026-10-11.md)）；完整 Core 0.17 设备训练未据此验收 |
| `megatron.moe.fused-router.topk-with-score-function` | 同上 | 已实现 | ✅单元（含[可选 router 组件缺失和内部错误边界](../tests/test_moe_router_optional.py)） |
| `megatron.moe.fused-router.moe-aux-loss` | 同上 | 已实现 | ✅单元 |
| `megatron.moe.fused-router.score-for-aux-loss` | 同上 | 已实现 | ✅单元 |
| `megatron.moe.grouped-gemm.torch-ops` | [patches/megatron/grouped_gemm.py](../src/training_musa_adaptor/patches/megatron/grouped_gemm.py) | 已实现 | ✅单元 |
| `megatron.moe.grouped-gemm.available-flag` | 同上 | 已实现 | ✅单元 |
| `megatron.moe.grouped-gemm.assert-noop` | 同上 | 已实现 | ✅单元 |
| `transformer_engine.grouped-gemm.wgrad-reference` | 同上 | 已实现 | ✅单元 |
| `megatron.softmax.kernel-availability.musa` | [patches/megatron/softmax.py](../src/training_musa_adaptor/patches/megatron/softmax.py) | 已实现 | ✅单元：工厂仅探测一次；另有 pretrain smoke 间接覆盖 |

### megatron TE 适配

| ID | 目标位置 | 状态 | 验证 |
|---|---|---|---|
| `megatron.te.quantized-model-init.delayed-compat` | [patches/transformer_engine.py](../src/training_musa_adaptor/patches/transformer_engine.py) | 已实现 | ✅单元 |
| `megatron.te.cpu-offload-context.signature-dispatch` | 同上 | 已实现（新增门控 core <0.17.0rc0，见[core 0.17–0.19 契约核查](archive/CORE019_PORT_2026-09-23.md)） | ✅单元 |
| `megatron.te.cpu-offload-context.signature-dispatch.core17` | 同上 | 已实现（core≥0.17 变体：公开包装新增 `retain_pinned_cpu_buffers`，TransformerBlock 按 7 个位置参数调用） | ✅单元；✅硬件 0.19 上游单测全量无回归（[0.16.1 / 0.19 验收记录](archive/CORE019_SWEEP_2026-09-25.md)）；⚠️ 专项硬件用例待验收 |
| `megatron.te.grouped-linear.mem-monitor-compat` | 同上 | 已实现 | ✅单元 |
| `megatron.te.factory-shim.torchscript-compat` | 同上 | 已实现（已验证） | ✅子进程端到端；✅单元（[09-23 链式 shim 修复](archive/REVIEW_2026-09-23.md)：torchada 层在 TE 之下时别名走查到真实 ATen 函数，真实 `import swift.megatron` 链验证）  2026-10-19 补充覆盖 TE2.13 根模块 factory 布局；真实 Trainer SFT 导入及 `get_half_lse` MUSA 数值/梯度通过，见下方补充记录。；远端 RC5 记录见[接口核查](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。  2026-11-11：installed vendor TE 2.13.0+2f2df9fb 复核——`patch_after_import_torch` 经模块级 getter helper 仅重绑 `torch.cuda.is_available` 与 `torch._utils._get_available_device_type`，不再含 factory wrappers；shim 的活探针在该栈 decline，shim 不激活；TE 单测 33 passed/2 skipped（vendor_hook 模式按双函数 AST 抽取复现 getter）。 |
| `megatron.te.utils-module.safe-seed` | 同上 | 已实现 | ✅单元；✅2026-10-15 PEFT-first / torch-first 真实子进程导入（PEFT 0.20.0、Transformers 5.19.0、MT-TE 2.0.0+b260a55d、torch/torch_musa 2.7.1.post1，无 torchada）；仅禁用此 ID 可复现字典迭代异常。另验证 `import swift.megatron`（ms-swift 4.5.3）通过，未运行完整训练；见[启动排障](troubleshooting.md#peft-导入-te-时出现-dictionary-changed-size-during-iteration) |
| `transformer_engine.rmsnorm.zero-centered-gamma` | 同上（触发 `transformer_engine.pytorch.module`，门控 `transformer_engine >=2.13,<2.14`） | 已实现（厂商 TE 2.13.0+213a232e 的 `tex.rmsnorm_fwd/_bwd` 走 muDNN FusedRMSNorm，静默丢弃 `zero_centered_gamma`：gamma=0 时输出恰为 0，gamma=0.5 时按 0.5 而非 1.5 缩放；`layernorm_fwd/_bwd` 正常。Qwen3.5/3.8 随机初始化首步 loss 恰为 ln(vocab)，加载 HF 权重的 SFT 也按错误尺度计算。替换所有持有这三个入口的 TE 模块（含 LayerNormLinear/LayerNormMLP 反向直接使用的 `transformer_engine_torch`）；无 quantizer 的 [tokens, hidden] 调用以 fp32 计算 `gamma+1`，保留 kernel 的输出 dtype、显式输出与 fp32 rsigma，`rmsnorm_bwd_add` 加上残差梯度；量化或其他布局仍走融合 kernel，传 gamma dtype 的 `1+gamma` 且 flag=False；仅在逐设备探测确认 kernel 丢弃该 flag 后生效） | ✅单元；✅硬件 RC5：`tests/te_rmsnorm_zero_centered_smoke.py`（te.RMSNorm / LayerNormLinear 前反向对 fp32 参考）；`tests/te_zero_centered_rmsnorm_smoke.py`（fp32/fp16/bf16 × 宽度 128/2048/5120 对 CPU FP64，显式输出 identity，LayerNormLinear dx/dgamma）。2026-10-21 取代 `te_normalization` 的 4 个 `transformer_engine.rmsnorm.zero-centered-{forward,backward}.musa[.standalone]`：后者只替换 `cpp_extensions` 与 `ops.basic.rmsnorm`，而 LayerNormLinear / LayerNormMLP 反向直接调用 `transformer_engine_torch.rmsnorm_bwd`，RC5 实测两者 dx 相对 fp32 参考误差 0.88 / 0.89 |
| `transformer_engine.math-lcm.restore-variadic` | [patches/transformer_engine.py](../src/training_musa_adaptor/patches/transformer_engine.py) | 已实现（厂商 TE 2.13 根 `__init__` 的 `py_patch()` 用 `sys.version_info >= (3.9, 0)` 判断，3 >= 3.9 为假，任何 Python 上都把全局 `math.lcm` 换成两参数版本；Bridge 0.6.2 `training/config.py` 的 `math.lcm(*cp, *sp)` 与 Core 0.19 `optimizer/param_layout.py` 的三参数调用因此 TypeError。在 `transformer_engine.pytorch` 执行前，仅当 `math.lcm` 正是 TE 的嵌套函数时放回内置版本（取自 math 扩展模块的新实例）；未改动或第三方替换不动） | ✅单元（门控边界、恢复/撤销所有权、三种第三方替换）；✅真实 TE 2.13.0+4d33acc2 导入：关闭补丁复现 TypeError，开启后 `math.lcm(4, 6, 10) == 60`；Bridge 0.6.2 上游单测见本轮记录 |
| `megatron.te.make-weak-ref.graph-compat` | [patches/megatron/cuda_graphs.py](../src/training_musa_adaptor/patches/megatron/cuda_graphs.py) | 已实现 | ✅单元；⚠️ cuda graph 需 torch_musa>2.9，本栈 2.7.1 硬件验证延期 |
| `megatron.te.telinear.delayed-init` | [patches/megatron/delayed_wgrad.py](../src/training_musa_adaptor/patches/megatron/delayed_wgrad.py) | 已实现 | ✅单元（含 requires 门控） |
| `megatron.te.telinear.delayed-forward` | [patches/megatron/delayed_wgrad.py](../src/training_musa_adaptor/patches/megatron/delayed_wgrad.py) | 已实现 | ✅单元（含 requires 门控） |
| `megatron.te.telinear.delayed-backward` | [patches/megatron/delayed_wgrad.py](../src/training_musa_adaptor/patches/megatron/delayed_wgrad.py) | 已实现 | ✅单元（含 requires 门控） |
| `megatron.te.tegroupedlinear.delayed-init` | [patches/megatron/delayed_wgrad.py](../src/training_musa_adaptor/patches/megatron/delayed_wgrad.py) | 已实现 | ✅单元 |
| `megatron.te.tegroupedlinear.delayed-forward` | [patches/megatron/delayed_wgrad.py](../src/training_musa_adaptor/patches/megatron/delayed_wgrad.py) | 已实现 | ✅单元 |
| `megatron.te.tegroupedlinear.delayed-backward` | [patches/megatron/delayed_wgrad.py](../src/training_musa_adaptor/patches/megatron/delayed_wgrad.py) | 已实现 | ✅单元 |

### megatron 训练系统

| ID | 目标位置 | 状态 | 验证 |
|---|---|---|---|
| `megatron.dist-ckpt.musa-cpu-staging` | [patches/megatron/checkpointing.py](../src/training_musa_adaptor/patches/megatron/checkpointing.py) | 已实现 | ✅单元 |
| `megatron.dist-ckpt.no-fork-writer` | 同上 | 已实现；保持 `megatron-core >=0.13,<0.17` | ✅单元；2026-10-19 修复源码 checkout 缺发行元数据时的版本识别，Core 0.19.1 正确跳过；真实 `pretrain_gpt` 导入通过，未据此宣称 checkpoint/训练验收通过。见下方源码核查说明。 |
| `megatron.serialization.signal-member-globals` | [patches/megatron/control_collectives.py](../src/training_musa_adaptor/patches/megatron/control_collectives.py) | 已实现 | ✅单元 |
| `megatron.training.checkpoint.host-barrier-context` | 同上 | 已实现 | ✅单元 |
| `megatron.training.checkpoint.host-barrier-proxy` | 同上 | 已实现 | ✅单元 |
| `megatron.training.get-device-arch-version.nvidia-scale` | [patches/megatron/device_arch.py](../src/training_musa_adaptor/patches/megatron/device_arch.py) | 已实现 | ✅单元；⚠️ [09-22 修复待复验](archive/REVIEW_2026-09-22.md) |
| `megatron.training.initialize.set-jit-fusion-options.noop` | [patches/megatron/training.py](../src/training_musa_adaptor/patches/megatron/training.py) | 已实现（门控收窄为 core <0.19，见[core 0.17–0.19 契约核查](archive/CORE019_PORT_2026-09-23.md)） | ✅单元 |
| `megatron.training.set-jit-fusion-options.noop` | 同上 | 已实现（门控收窄为 core <0.19） | ✅单元 |
| `megatron.training.initialize.set-jit-fusion-options.noop.core19` | 同上 | 已实现（core≥0.19 变体：`set_jit_fusion_options(tp_size=None)`） | ✅单元；✅硬件 0.19 上游单测全量无回归（[0.16.1 / 0.19 验收记录](archive/CORE019_SWEEP_2026-09-25.md)）；⚠️ 专项硬件用例待验收 |
| `megatron.training.set-jit-fusion-options.noop.core19` | 同上 | 已实现（core≥0.19 变体：training.py 以 `tp_size=` 调用） | ✅单元；✅硬件 0.19 上游单测全量无回归（[0.16.1 / 0.19 验收记录](archive/CORE019_SWEEP_2026-09-25.md)）；⚠️ 专项硬件用例待验收 |
| `megatron.training.overlap-flags.noop` | 同上 | 已实现 | ✅单元 |
| `megatron.training.start-time.integer-microseconds` | [patches/megatron/control_collectives.py](../src/training_musa_adaptor/patches/megatron/control_collectives.py) | 已实现 | ✅单元 |
| `megatron.training.profile.pytorch` | [patches/megatron/training.py](../src/training_musa_adaptor/patches/megatron/training.py) | 已实现 | ✅单元 |
| `megatron.legacy.fused-kernels.load.noop` | 同上 | 已实现 | ✅单元 |
| `megatron.fsdp.premul-sum.device-prescale` | [patches/megatron/distributed.py](../src/training_musa_adaptor/patches/megatron/distributed.py) | 已实现 | ✅单元；⚠️ [09-22 修复待复验](archive/REVIEW_2026-09-22.md) |
| `megatron.bridge-communicator.subgroups-backend` | 同上 | 已实现 | ✅单元 |
| `megatron.hyper-comm-grid.subgroups-backend` | 同上 | 已实现 | ✅单元 |
| `megatron.mimo-colocated-communicator.subgroups-backend` | 同上 | 已实现（core≥0.18：`models/mimo/comm/colocated_communicator.py` 第三个 `new_subgroups_by_enumeration(backend='nccl')` 调用方，复用同一代理） | ✅单元；✅硬件 0.19 `test_mimo_colocated_correctness` 8 条转通过（[0.16.1 / 0.19 验收记录](archive/CORE019_SWEEP_2026-09-25.md)） |
| `torch.distributed.clean-teardown` | 同上 | 已实现 | ✅单元 |
| `megatron.offloading.resident-parameters` | [patches/megatron/offloading.py](../src/training_musa_adaptor/patches/megatron/offloading.py) | 已实现 | ✅单元 |
| `transformer_engine.saved-tensors.offload-markers` | 同上 | 已实现 | ✅单元 |

### Megatron-Bridge（`megatron.bridge.*`，0.4.2 / 0.6.2）

Megatron-Bridge 与 mcore-bridge 是不同项目。支持的发行版为 0.4.2（配 Core 0.19）与 0.6.2（子模块即 Core
`core_v0.19.0` 加 5 个只改 CI 的提交）；两者之间的发行版不核查。目标在两版源码相同或调用契约兼容的补丁用
`megatron-bridge >=0.4.2,<0.6.3`，只适用一版的用 `>=0.4.2,<0.4.3` 或 `>=0.6.2,<0.6.3`。Bridge 以源码树放在
`PYTHONPATH` 上时没有发行元数据，门控不作判定；携带上游函数重写体的补丁另以对应版本源码 sha256 守卫，
不一致即拒绝。验证记录见 [Bridge 0.4.2 验证记录](archive/BRIDGE_0.4.2_2026-09-25.md)；0.6.2 核对结论写在各行。

| ID | 目标位置 | 状态 | 验证 |
|---|---|---|---|
| `megatron.bridge.qwen3-vl.vision-recompute.bounded-chunks` | [patches/megatron_bridge/qwen3_vl_model.py](../src/training_musa_adaptor/patches/megatron_bridge/qwen3_vl_model.py) | 已移植（uniform 重算的 chunk 末端按层数截断（27 层 + recompute_num_layers=2/4 越界）；sha256 守卫；0.6.2 上游已按层数截断 chunk 末端，本补丁只适用 0.4.2） | ✅单元（真实 Bridge 0.4.2 集成）；✅硬件 Bridge 0.4.2 上游单测（B1）；✅硬件 Qwen3-VL-32B bf16 训练对齐 |
| `megatron.bridge.qwen3-vl.deepstack.index-add` | [patches/megatron_bridge/qwen3_vl_model.py](../src/training_musa_adaptor/patches/megatron_bridge/qwen3_vl_model.py) | 已移植（deepstack 用预计算的平坦索引做一次 index_add，bool mask 走上游；0.6.2 方法体相同，门控扩到 0.6.2；包装函数带标记，0.6.2 forward 变体只在它生效时才交出整数下标） | ✅单元（真实 Bridge 0.4.2 集成）；✅硬件 Bridge 0.4.2 上游单测（B1）；✅硬件 Qwen3-VL-32B bf16 训练对齐 |
| `megatron.bridge.qwen3-vl.attention.padding-mask` | [patches/megatron_bridge/qwen3_vl_model.py](../src/training_musa_adaptor/patches/megatron_bridge/qwen3_vl_model.py) | 已移植（带 mask 的 BSHD 因果调用改用 padding_causal（左 padding 不再参与注意力）；0.6.2 签名相同、问题仍在（只新增本地 spec 的 causal 回退），门控扩到 0.6.2） | ✅单元（真实 Bridge 0.4.2 集成）；✅硬件 Bridge 0.4.2 上游单测（B1）；✅硬件 Qwen3-VL-32B bf16 训练对齐 |
| `megatron.bridge.qwen3-vl.model.forward.index-injection` | [patches/megatron_bridge/qwen3_vl_model.py](../src/training_musa_adaptor/patches/megatron_bridge/qwen3_vl_model.py) | 已移植（视觉嵌入按索引注入、保留数据集 3D MRoPE、CP 预切分 THD；sha256 守卫；只适用 0.4.2，0.6.2 见 `.bridge062` 变体） | ✅单元（真实 Bridge 0.4.2 集成）；✅硬件 Bridge 0.4.2 上游单测（B1）；✅硬件 Qwen3-VL-32B bf16 训练对齐 |
| `megatron.bridge.qwen3-vl.model.forward.index-injection.bridge062` | [patches/megatron_bridge/qwen3_vl_model.py](../src/training_musa_adaptor/patches/megatron_bridge/qwen3_vl_model.py) | 已实现（0.6.2 变体：以上游 0.6.2 方法体为底（已原生保留 3D MRoPE、识别 CP 预切分 THD），只做 0.4.2 移植中的去同步改动：视觉行一次 out-of-place index_copy、packed BSHD 的 deepstack 行按下标搬运、deepstack 用扁平下标；deepstack 包装未生效时保持上游 bool mask；0.6.2 新增路径（dist-train 视觉、packed CP 分区下标、预切分 THD）其余照上游；以 0.6.2 源码 sha256 守卫） | 见本轮 0.6.2 记录 |
| `megatron.bridge.qwen3-vl.vision.fast-pos-embed-interpolate.shape-cache` | [patches/megatron_bridge/qwen3_vl_vision.py](../src/training_musa_adaptor/patches/megatron_bridge/qwen3_vl_vision.py) | 已移植（按 (t,h,w) 缓存插值索引/权重；sha256 守卫；0.6.2 方法体 sha256 与 0.4.2 相同，门控扩到 0.6.2） | ✅单元（真实 Bridge 0.4.2 集成）；✅硬件 Bridge 0.4.2 上游单测（B1）；✅硬件 Qwen3-VL-32B bf16 训练对齐 |
| `megatron.bridge.qwen3-vl.vision.rot-pos-emb.shape-cache` | [patches/megatron_bridge/qwen3_vl_vision.py](../src/training_musa_adaptor/patches/megatron_bridge/qwen3_vl_vision.py) | 已移植（按形状缓存旋转频率表与位置 id；sha256 守卫；0.6.2 方法体 sha256 与 0.4.2 相同，门控扩到 0.6.2） | ✅单元（真实 Bridge 0.4.2 集成）；✅硬件 Bridge 0.4.2 上游单测（B1）；✅硬件 Qwen3-VL-32B bf16 训练对齐 |
| `megatron.bridge.qwen3-vl.vision.build-packed-seq-params.shape-cache` | [patches/megatron_bridge/qwen3_vl_vision.py](../src/training_musa_adaptor/patches/megatron_bridge/qwen3_vl_vision.py) | 已移植（按形状缓存 cu_seqlens，max_seqlen 为 host int；sha256 守卫；0.6.2 方法体 sha256 与 0.4.2 相同，门控扩到 0.6.2） | ✅单元（真实 Bridge 0.4.2 集成）；✅硬件 Bridge 0.4.2 上游单测（B1）；✅硬件 Qwen3-VL-32B bf16 训练对齐 |
| `megatron.bridge.qwen3-vl.vision.forward.shape-cache` | [patches/megatron_bridge/qwen3_vl_vision.py](../src/training_musa_adaptor/patches/megatron_bridge/qwen3_vl_vision.py) | 已移植（grid_thw 只拷回 host 一次并传给三个 helper（requires 三者）；sha256 守卫；只适用 0.4.2，0.6.2 见 `.bridge062` 变体） | ✅单元（真实 Bridge 0.4.2 集成）；✅硬件 Bridge 0.4.2 上游单测（B1）；✅硬件 Qwen3-VL-32B bf16 训练对齐 |
| `megatron.bridge.qwen3-vl.vision.forward.shape-cache.bridge062` | [patches/megatron_bridge/qwen3_vl_vision.py](../src/training_musa_adaptor/patches/megatron_bridge/qwen3_vl_vision.py) | 已实现（0.6.2 变体：0.6.2 `forward` 只多了视觉 CUDA graph padding 分支；训练中启用 TE CUDA graph 时整段走上游，否则沿用 0.4.2 补丁的单次 host 读取（requires 三个 helper）；以 0.6.2 源码 sha256 守卫） | 见本轮 0.6.2 记录 |
| `megatron.bridge.qwen3-vl.step.get-batch.first-stage-pixels` | [patches/megatron_bridge/qwen3_vl_step.py](../src/training_musa_adaptor/patches/megatron_bridge/qwen3_vl_step.py) | 已移植（非首 PP stage 只搬 *_grid_thw；sha256 守卫；只适用 0.4.2，0.6.2 见 `.bridge062` 变体） | ✅单元（真实 Bridge 0.4.2 集成）；✅硬件 Bridge 0.4.2 上游单测（B1）；✅硬件 Qwen3-VL-32B bf16 训练对齐 |
| `megatron.bridge.qwen3-vl.step.get-batch.first-stage-pixels.bridge062` | [patches/megatron_bridge/qwen3_vl_step.py](../src/training_musa_adaptor/patches/megatron_bridge/qwen3_vl_step.py) | 已实现（0.6.2 变体：非首 PP stage 只搬 *_grid_thw；保留上游对 collate 打包的拒绝；sha256 守卫） | ✅单元；见本轮 0.6.2 记录 |
| `megatron.bridge.qwen3-vl.step.pack-or-pad.no-host-sync` | [patches/megatron_bridge/qwen3_vl_step.py](../src/training_musa_adaptor/patches/megatron_bridge/qwen3_vl_step.py) | 已移植（不打包时不建 packed 参数、max_seqlen 取 host 值；sha256 守卫；0.6.2 已删除该函数（改名 `_pad_and_pack_qwen3_vl_step`），见 `step.pad-and-pack.no-host-sync.bridge062`） | ✅单元（真实 Bridge 0.4.2 集成）；✅硬件 Bridge 0.4.2 上游单测（B1）；✅硬件 Qwen3-VL-32B bf16 训练对齐 |
| `megatron.bridge.qwen3-vl.step.pad-and-pack.no-host-sync.bridge062` | [patches/megatron_bridge/qwen3_vl_step.py](../src/training_musa_adaptor/patches/megatron_bridge/qwen3_vl_step.py) | 已实现（0.6.2 `_pad_and_pack_qwen3_vl_step`：max_seqlen 取 host 上的 target_len、padded cu_seqlens 复用；参数仍每步构建，因为 forward_step 把 cu_seqlens 交给 FLOPs 统计；sha256 守卫） | ✅单元（四种对齐边界与上游数值一致）；见本轮 0.6.2 记录 |
| `megatron.bridge.qwen3-vl.step.forward-step.batch-positions` | [patches/megatron_bridge/qwen3_vl_step.py](../src/training_musa_adaptor/patches/megatron_bridge/qwen3_vl_step.py) | 已移植（去掉整批 clone、传递数据集 MRoPE id（requires pack-or-pad）；sha256 守卫；只适用 0.4.2，0.6.2 见 `.bridge062` 变体） | ✅单元（真实 Bridge 0.4.2 集成）；✅硬件 Bridge 0.4.2 上游单测（B1）；✅硬件 Qwen3-VL-32B bf16 训练对齐 |
| `megatron.bridge.qwen3-vl.step.forward-step.batch-positions.bridge062` | [patches/megatron_bridge/qwen3_vl_step.py](../src/training_musa_adaptor/patches/megatron_bridge/qwen3_vl_step.py) | 已实现（0.6.2 变体：去掉 token clone、把未切分的 position_ids 交给模型（模型只保留 3D）、模型带标记时传 vision_token_positions；sha256 守卫） | 见本轮 0.6.2 记录 |
| `megatron.bridge.padding.position-ids.mrope-3d` | [patches/megatron_bridge/qwen3_vl_data.py](../src/training_musa_adaptor/patches/megatron_bridge/qwen3_vl_data.py) | 已移植（3D [3,B,S] MRoPE id 的 padding/截断；rebind `megatron.bridge`（qwen3_vl_step、vlm_step 按名导入）；0.6.2 函数相同，门控扩到 0.6.2） | ✅单元（真实 Bridge 0.4.2 集成）；✅硬件 Bridge 0.4.2 上游单测（B1）；✅硬件 Qwen3-VL-32B bf16 训练对齐 |
| `megatron.bridge.qwen3-vl.task-encoder.mrope-batch` | [patches/megatron_bridge/qwen3_vl_data.py](../src/training_musa_adaptor/patches/megatron_bridge/qwen3_vl_data.py) | 已移植（loader 中用 NumPy 版 get_rope_index 生成 3D MRoPE id；0.6.2 中 `QwenVLTaskEncoder` 迁到 `models/qwen_vl/data/energon.py`，见 `.bridge062` 变体） | ✅单元（真实 Bridge 0.4.2 集成）；✅硬件 Bridge 0.4.2 上游单测（B1）；⚠️ 不在已验收训练路径上 |
| `megatron.bridge.qwen3-vl.task-encoder.mrope-batch.bridge062` | [patches/megatron_bridge/qwen3_vl_data.py](../src/training_musa_adaptor/patches/megatron_bridge/qwen3_vl_data.py) | 已实现（0.6.2 `models/qwen_vl/data/energon.py:QwenVLTaskEncoder.batch`：grids 取自 collate 出的 visual_inputs；collate 打包或 port 拒绝的 batch 保留上游 ids） | ✅单元；get_rope_index 对拍见本轮记录 |
| `megatron.bridge.qwen3-vl.task-encoder.visual-inputs` | [patches/megatron_bridge/qwen3_vl_data.py](../src/training_musa_adaptor/patches/megatron_bridge/qwen3_vl_data.py) | 已移植（energon batch 携带视频张量与视觉 token 坐标；0.6.2 中 `GenericVisualInputs` 已原生携带视频字段，只剩坐标，见 `.bridge062` 变体） | ✅单元（真实 Bridge 0.4.2 集成）；✅硬件 Bridge 0.4.2 上游单测（B1）；⚠️ 不在已验收训练路径上 |
| `megatron.bridge.qwen3-vl.task-encoder.visual-inputs.bridge062` | [patches/megatron_bridge/qwen3_vl_data.py](../src/training_musa_adaptor/patches/megatron_bridge/qwen3_vl_data.py) | 已实现（0.6.2 `encode_batch`：GenericVisualInputs 子类只加 vision_token_positions（按 input_ids 中的占位 token 求坐标）；可跨 worker pickle） | ✅单元；✅真实 Bridge 0.6.2 编码与 pickle 往返 |
| `megatron.bridge.qwen3-vl.data.null-media-fields.bridge062` | [patches/megatron_bridge/qwen3_vl_data.py](../src/training_musa_adaptor/patches/megatron_bridge/qwen3_vl_data.py) | 已实现（0.6.2 DirectHFSFT JSON 经 HuggingFace loader 后会把 `image=None` 等 schema 空字段补到 text content；qwen_vl_utils 只要看到 image 键就会调用 `fetch_image(None)`。collate 前复制 conversation 并移除所有 None 字段，保留真实媒体路径；只适用 0.6.2） | ✅单元；✅Qwen3.5-4B 20 步 Bridge 0.6.2 运行验证 |
| `megatron.bridge.qwen3-vl.rope.musa-fused` | [patches/megatron_bridge/qwen3_vl_rope.py](../src/training_musa_adaptor/patches/megatron_bridge/qwen3_vl_rope.py) | 已移植（绝对 RoPE 在 MUSA 上走 torch.rope 融合核（性能）；0.6.2 只改了 assert 文案，门控扩到 0.6.2） | ✅单元（真实 Bridge 0.4.2 集成）；✅硬件 Bridge 0.4.2 上游单测（B1）；✅硬件 Qwen3-VL-32B bf16 训练对齐 |
| `mcore_bridge.qwen35.mrope-rope-fusion` | [patches/megatron_bridge/qwen3_vl_rope.py](../src/training_musa_adaptor/patches/megatron_bridge/qwen3_vl_rope.py) | 已实现，默认应用；当训练参数请求 `apply_rope_fusion=true` 且 mRoPE、非 packing/padding-free、CP=1、attention_scaling=1 时恢复该配置；显式 false 保留。通过 `TRAINING_MUSA_ADAPTOR_DISABLE=mcore_bridge.qwen35.mrope-rope-fusion` 禁用（2026-11-11：3607f82 重写台账时误删本行，补丁仍注册且有单测，按源码与既有证据恢复） | ✅单元；✅35B HF-GDN 1-step 与 30-step 无重计算训练；完整结果见 [S5000 记录](archive/QWEN35_S5000_ADAPTOR_2026-11-02.md) |
| `megatron.bridge.qwen3-vl.vision.patch-embed.linear` | [patches/megatron_bridge/qwen3_vl_patch_embed.py](../src/training_musa_adaptor/patches/megatron_bridge/qwen3_vl_patch_embed.py) | 已移植（Conv3d(kernel==stride) 改为等价 GEMM（性能，参数/钩子/state dict 不变）；0.6.2 整个 `Qwen3VLVisionPatchEmbed` 类与 0.4.2 相同，门控扩到 0.6.2） | ✅单元（真实 Bridge 0.4.2 集成）；✅硬件 Bridge 0.4.2 上游单测（B1）；✅硬件 Qwen3-VL-32B bf16 训练对齐 |
| `megatron.bridge.energon.provider.optional-test-loader` | [patches/megatron_bridge/energon.py](../src/training_musa_adaptor/patches/megatron_bridge/energon.py) | 已移植（EnergonProvider 增加 do_test；rebind `megatron.bridge`（3 处按名导入）；sha256 守卫；0.6.2 已删除 `EnergonProvider`（改为 `data/builders/energon.py`），只适用 0.4.2） | ✅单元（真实 Bridge 0.4.2 集成）；✅硬件 Bridge 0.4.2 上游单测（B1）；⚠️ 不在已验收训练路径上 |
| `megatron.bridge.energon.chatml.path-payloads` | [patches/megatron_bridge/energon.py](../src/training_musa_adaptor/patches/megatron_bridge/energon.py) | 已移植（ChatML 分片允许存图片路径，按 vision_root / 邻近 zip 解码；0.6.2 `videohandler` 相同，门控扩到 0.6.2） | ✅单元（真实 Bridge 0.4.2 集成）；✅硬件 Bridge 0.4.2 上游单测（B1）；⚠️ 不在已验收训练路径上 |
| `megatron.bridge.energon.chatml.vision-root` | [patches/megatron_bridge/energon.py](../src/training_musa_adaptor/patches/megatron_bridge/energon.py) | 已移植（ChatMLWebdataset 接收 vision_root（requires path-payloads）；0.6.2 改了 `__init__` 方法体（energon decoder 参数），签名与 `_decoder.handlers` 不变，门控扩到 0.6.2） | ✅单元（真实 Bridge 0.4.2 集成）；✅硬件 Bridge 0.4.2 上游单测（B1）；⚠️ 不在已验收训练路径上 |
| `megatron.bridge.run-plugins.profiler.collect-shapes` | [patches/megatron_bridge/training.py](../src/training_musa_adaptor/patches/megatron_bridge/training.py) | 已移植（profiler 插件的 record_shapes 映射到 pytorch_profiler_collect_shapes；0.6.2 转换器相同、torch profiler 仍只读 `pytorch_profiler_collect_shapes`，门控扩到 0.6.2） | ✅单元（真实 Bridge 0.4.2 集成）；✅硬件 Bridge 0.4.2 上游单测（B1）；⚠️ 不在已验收训练路径上 |
| `megatron.bridge.modelopt-optional.models.conversion.auto_bridge` | [patches/megatron_bridge/modelopt_optional.py](../src/training_musa_adaptor/patches/megatron_bridge/modelopt_optional.py) | 已实现（2026-11-11 修订：原记录 ID `megatron.bridge.modelopt-optional.lazy-import` 在源码任何提交中均不存在，按 modelopt_optional.py `_TARGETS` 实际注册的 7 个逐模块 ID 逐行更正。Bridge 0.4.2/0.6.2：普通训练路径不强制导入 `nvidia-modelopt`；`scripts/optionalize_bridge_modelopt.py` 可把 0.4.2/0.6.2 source checkout 的 base pin 移到 `modelopt` extra；量化、蒸馏或包含 ModelOpt 状态的 checkpoint 在真正使用时明确报 optional dependency 缺失；不伪造全局 `modelopt` 包） | ✅单元；✅缺包真实导入冒烟（0.4.2/0.6.2）；✅已安装 modelopt 的 0.6.2 导入 |
| `megatron.bridge.modelopt-optional.models.distillation_provider` | [patches/megatron_bridge/modelopt_optional.py](../src/training_musa_adaptor/patches/megatron_bridge/modelopt_optional.py) | 已实现（Bridge 0.4.2/0.6.2：普通训练路径不强制导入 `nvidia-modelopt`；`scripts/optionalize_bridge_modelopt.py` 可把 0.4.2/0.6.2 source checkout 的 base pin 移到 `modelopt` extra；量化、蒸馏或包含 ModelOpt 状态的 checkpoint 在真正使用时明确报 optional dependency 缺失；不伪造全局 `modelopt` 包） | ✅单元；✅缺包真实导入冒烟（0.4.2/0.6.2）；✅已安装 modelopt 的 0.6.2 导入 |
| `megatron.bridge.modelopt-optional.training.checkpointing` | [patches/megatron_bridge/modelopt_optional.py](../src/training_musa_adaptor/patches/megatron_bridge/modelopt_optional.py) | 已实现（Bridge 0.4.2/0.6.2：普通训练路径不强制导入 `nvidia-modelopt`；`scripts/optionalize_bridge_modelopt.py` 可把 0.4.2/0.6.2 source checkout 的 base pin 移到 `modelopt` extra；量化、蒸馏或包含 ModelOpt 状态的 checkpoint 在真正使用时明确报 optional dependency 缺失；不伪造全局 `modelopt` 包） | ✅单元；✅缺包真实导入冒烟（0.4.2/0.6.2）；✅已安装 modelopt 的 0.6.2 导入 |
| `megatron.bridge.modelopt-optional.training.eval` | [patches/megatron_bridge/modelopt_optional.py](../src/training_musa_adaptor/patches/megatron_bridge/modelopt_optional.py) | 已实现（Bridge 0.4.2/0.6.2：普通训练路径不强制导入 `nvidia-modelopt`；`scripts/optionalize_bridge_modelopt.py` 可把 0.4.2/0.6.2 source checkout 的 base pin 移到 `modelopt` extra；量化、蒸馏或包含 ModelOpt 状态的 checkpoint 在真正使用时明确报 optional dependency 缺失；不伪造全局 `modelopt` 包） | ✅单元；✅缺包真实导入冒烟（0.4.2/0.6.2）；✅已安装 modelopt 的 0.6.2 导入 |
| `megatron.bridge.modelopt-optional.training.gpt_step` | [patches/megatron_bridge/modelopt_optional.py](../src/training_musa_adaptor/patches/megatron_bridge/modelopt_optional.py) | 已实现（Bridge 0.4.2/0.6.2：普通训练路径不强制导入 `nvidia-modelopt`；`scripts/optionalize_bridge_modelopt.py` 可把 0.4.2/0.6.2 source checkout 的 base pin 移到 `modelopt` extra；量化、蒸馏或包含 ModelOpt 状态的 checkpoint 在真正使用时明确报 optional dependency 缺失；不伪造全局 `modelopt` 包） | ✅单元；✅缺包真实导入冒烟（0.4.2/0.6.2）；✅已安装 modelopt 的 0.6.2 导入 |
| `megatron.bridge.modelopt-optional.training.train` | [patches/megatron_bridge/modelopt_optional.py](../src/training_musa_adaptor/patches/megatron_bridge/modelopt_optional.py) | 已实现（Bridge 0.4.2/0.6.2：普通训练路径不强制导入 `nvidia-modelopt`；`scripts/optionalize_bridge_modelopt.py` 可把 0.4.2/0.6.2 source checkout 的 base pin 移到 `modelopt` extra；量化、蒸馏或包含 ModelOpt 状态的 checkpoint 在真正使用时明确报 optional dependency 缺失；不伪造全局 `modelopt` 包） | ✅单元；✅缺包真实导入冒烟（0.4.2/0.6.2）；✅已安装 modelopt 的 0.6.2 导入 |
| `megatron.bridge.modelopt-optional.training.post_training.checkpointing` | [patches/megatron_bridge/modelopt_optional.py](../src/training_musa_adaptor/patches/megatron_bridge/modelopt_optional.py) | 已实现（Bridge 0.4.2/0.6.2：普通训练路径不强制导入 `nvidia-modelopt`；`scripts/optionalize_bridge_modelopt.py` 可把 0.4.2/0.6.2 source checkout 的 base pin 移到 `modelopt` extra；量化、蒸馏或包含 ModelOpt 状态的 checkpoint 在真正使用时明确报 optional dependency 缺失；不伪造全局 `modelopt` 包） | ✅单元；✅缺包真实导入冒烟（0.4.2/0.6.2）；✅已安装 modelopt 的 0.6.2 导入 |
| `megatron.bridge.pretrain.nvrx-callwrapper-placeholder` | [patches/megatron_bridge/training.py](../src/training_musa_adaptor/patches/megatron_bridge/training.py) | 已实现（未安装 nvidia-resiliency-ext 时，在 `training/pretrain.py` 执行前注册仅含 `CallWrapper` 占位类的 `nvidia_resiliency_ext.inprocess`；父包保持缺失，其余 nvrx 导入仍报 `ModuleNotFoundError`。gate `megatron-bridge >=0.2.0,<0.7`：v0.2.0–v0.6.2 各 tag 源码核对为顶层导入且仅作注解、`inprocess_restart` 懒加载；v0.7.0 在 teardown 新增无保护的 nvrx 导入，占位不足，排除。取代示例入口里的 `_stub_nvrx_inprocess`） | ✅单元（门控边界、导入语义、真实安装/第三方条目不动、撤销所有权）；真实 Bridge 0.6.2 导入见本轮记录 |
| `megatron.dsa.hadamard-rotation` | [patches/megatron/dsa.py](../src/training_musa_adaptor/patches/megatron/dsa.py) | 已实现（MP31 BF16 归一化 Walsh-Hadamard 变换，替代缺失的 fast_hadamard_transform） | ✅S5000 单元与 8 卡端到端验证 |
| `megatron.dsa.mudnn-cudnn-deps` | [patches/megatron/dsa.py](../src/training_musa_adaptor/patches/megatron/dsa.py) | 已实现（MP31 上安装 mudnn.DSA 时满足 dsa_kernel_backend=cudnn 依赖校验） | ✅S5000 单元与 8 卡端到端验证 |
| `megatron.dsa.mudnn-cudnn-namespace` | [patches/megatron/dsa.py](../src/training_musa_adaptor/patches/megatron/dsa.py) | 已实现（将 Megatron dsa_cudnn_kernels._cudnn_dsa 绑定到 mudnn.DSA MP31 适配器） | ✅S5000 单元与 8 卡端到端验证 |
| `megatron.dsa.mudnn-cudnn-version` | [patches/megatron/dsa.py](../src/training_musa_adaptor/patches/megatron/dsa.py) | 已实现（为 mudnn.DSA 报告兼容的 (1, 33) 版本以启用 q_causal_offsets） | ✅S5000 单元与 8 卡端到端验证 |
| `megatron.dsa.mudnn-device-sm` | [patches/megatron/dsa.py](../src/training_musa_adaptor/patches/megatron/dsa.py) | 已实现（MP31 上安装 mudnn.DSA 时启用 SM90 DSA 分支） | ✅S5000 单元与 8 卡端到端验证 |
| `megatron.dsa.mudnn-cli-support` | [patches/megatron/dsa.py](../src/training_musa_adaptor/patches/megatron/dsa.py) | 已实现（通过 mudnn.DSA.sparse_attention_backward_wrapper 签名探测启用 PR #9414 CLI 融合目标输出） | ✅S5000 单元与 8 卡端到端验证 |
| `megatron.dsa.mudnn-flash-mla` | [patches/megatron/dsa.py](../src/training_musa_adaptor/patches/megatron/dsa.py) | 已实现（将 flash_mla_sparse_fwd 路由至 mudnn.DSA.sparse_attention_forward_wrapper） | ✅S5000 单元与 8 卡端到端验证 |
| `megatron.dsa.mudnn-native-heads` | [patches/megatron/dsa.py](../src/training_musa_adaptor/patches/megatron/dsa.py) | 已实现（MP31 原生 H=32/64 稀疏前向免 64-head padding） | ✅S5000 单元与 8 卡端到端验证 |
| `megatron.dsa.mudnn-native-target-heads` | [patches/megatron/dsa.py](../src/training_musa_adaptor/patches/megatron/dsa.py) | 已实现（MP31 原生 H=32/64 owner target 重算免 padding） | ✅S5000 单元与 8 卡端到端验证 |
| `megatron.dsa.mudnn-native-indexer-heads` | [patches/megatron/dsa.py](../src/training_musa_adaptor/patches/megatron/dsa.py) | 已实现（MP31 SQMMA indexer 反向原生 8 倍数头数免 padding） | ✅S5000 单元与 8 卡端到端验证 |
| `megatron.dsa.mudnn-warmup-dense-kl` | [patches/megatron/dsa.py](../src/training_musa_adaptor/patches/megatron/dsa.py) | 已实现（将 021 Warmup Dense KL 路由至 mudnn.DSA.dense_indexer_kl_loss_wrapper） | ✅S5000 单元与 8 卡端到端验证 |
| `te.cp.mla-allgather-forward` | [patches/transformer_engine.py](../src/training_musa_adaptor/patches/transformer_engine.py) | 已实现（TE 2.13 异维 MLA `qk=192/v=128` 下 `AttnFuncWithCPAndKVAllGather.forward` 输出张量按 `v.shape[-1]` 分配；AST 定点改写 + `>=2.13,<2.14` 门控） | ✅单元；✅S5000 4 卡 `CP=4` 与 8 卡 128K 实测 |
| `te.cp.mla-allgather-backward` | [patches/transformer_engine.py](../src/training_musa_adaptor/patches/transformer_engine.py) | 已实现（TE 2.13 异维 MLA 下 `AttnFuncWithCPAndKVAllGather.backward` 的 `dout` view 与 `dv` 分配改按 `v.shape`；AST 定点改写 + `>=2.13,<2.14` 门控） | ✅单元；✅S5000 4 卡 `CP=4` 与 8 卡 128K 实测 |
| `te.cp.mla-allgather-allow` | [patches/transformer_engine.py](../src/training_musa_adaptor/patches/transformer_engine.py) | 已实现（TE 2.13 `attn_forward_func_with_cp` 放行 `enable_mla + cp_comm_type=all_gather` 并重绑 `backends.py` 导入；AST 定点改写 + `>=2.13,<2.14` 门控） | ✅单元；✅S5000 4 卡 `CP=4` 与 8 卡 128K 实测 |

### peft

| ID | 目标位置 | 状态 | 验证 |
|---|---|---|---|
| `peft.lora.torchao-probe.version-compat` | [patches/peft.py](../src/training_musa_adaptor/patches/peft.py)（`peft.import_utils:is_torchao_available`） | 已实现 | ✅单元（含门控边界与异常透传）；✅LoRA SFT 训练入口（Qwen2.5-0.5B，1×MUSA，torchao 0.9.0 + peft 0.19.1 真实冲突链） |

门控证据（peft sdists 0.14.0/0.15.2/0.16.0/0.17.1/0.18.0/0.19.0/0.20.0/0.21.0，
证据副本在任务目录 `upstream-src/peft-*/`）：`is_torchao_available` 自 0.14.0 引入即对
低于最低版本的 torchao 抛 ImportError，但 0.14.0-0.18.x 的最低版本是 0.4.0；0.19.0 起
最低版本跳到 0.16.0，0.19.0-0.21.0 的消息与签名一致。本环境 torchao 0.9.0（社区构建）
能通过 0.14-0.18 的门、被 0.19+ 的门拒绝，而 `peft/tuners/lora/torchao.py:dispatch_torchao`
对每个 LoRA 目标先调用该探针再检查 weight 类型，因此 `get_peft_model` 全量崩溃。
补丁范围 `>=0.19,<0.22`：0.22 尚未发布，上界是保守核查边界，不是已证实的不兼容点。

### deepspeed

| ID | 目标位置 | 状态 | 验证 |
|---|---|---|---|
| `deepspeed.fused-adam.musa-builder-apex` | [patches/deepspeed.py](../src/training_musa_adaptor/patches/deepspeed.py)（`deepspeed.ops.op_builder.musa.fused_adam:FusedAdamBuilder.load`） | 已实现（2026-10-14 新增变体） | ✅单元（按捕获的 `load(self, verbose=True)` 声明绑定、门控边界）；✅真实栈：`tests/test_deepspeed.py` 49 项通过，含新进程 checkpoint 恢复；MUSA fork 经 `get_accelerator().create_op_builder` 选择该子类，其原生 `torch.ops.torch_musa.fused_adam` 在本镜像不可用，改由本变体提供 Apex 实现  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `deepspeed.zero.grad-norm.fp32` | [patches/deepspeed.py](../src/training_musa_adaptor/patches/deepspeed.py)（`deepspeed.runtime.zero.utils:get_norm_dtype`） | 已实现 | ✅单元（CUDA 保持/MUSA 降级/门控边界）；✅ZeRO-3 LoRA SFT 训练入口（Qwen2.5-0.5B，2×MUSA，社区 deepspeed 0.19.7） ；RC5 的 DS 0.19.3 不含该 API，本轮收紧下界到 0.19.6，按版本拒绝且不访问缺失符号；[本轮核查](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md) |

门控证据（本轮校验 PyPI sdists 0.19.0/0.19.3/0.19.4/0.19.5/0.19.6/0.19.7，
源码摘要见[RC5 UT 核查](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)）：
`get_norm_dtype` 在 0.19.6 首次出现；0.19.0/0.19.3/0.19.4/0.19.5 均无此函数，
0.19.7 的 CUDA accelerator `is_fp64_supported()` 恒 True 而 torch_musa 无 fp64 norm
kernel，ZeRO-3 首个 optimizer step 在 `get_grad_norm_direct` 崩溃；MPS accelerator
`is_fp64_supported() -> False` 是上游对「无可用 fp64 设备」的既有先例。
补丁范围 `>=0.19.6,<0.20`：0.20 是保守核查上界，不宣称后续版本不兼容。
历史训练采用社区 0.19.7；RC5 当前厂商构建为 0.19.3+d9080f7f，不能把历史包版本当作现场版本。

### sampler 适配背景

MT-TE 的 musa 模块改写 `torch.get_default_device`，使 accelerate 1.12.0
构造的 sampler generator 可能落到 MUSA；当前两个补丁分别处理缺失 generator 的
Accelerate 边界和已有 MUSA generator 的 Torch RandomSampler 边界。
`accelerate.seedable-random-sampler.cpu-generator-musa` 已注册于 `accelerate` suite；
旧 `accelerate.seedable-random-sampler.cpu-generator` 是未发布方案，已由新 ID 替代。
TE 对 `torch.is_autocast_enabled` 的改写仍是独立缺口，sampler 修复不代表该问题已解决。

### torch 算子层（torch_ops）

| ID | 目标位置 | 状态 | 验证 |
|---|---|---|---|
| `torch.ops.sdpa.fp32-bool-mask` | [patches/torch/ops.py](../src/training_musa_adaptor/patches/torch/ops.py)（`torch.nn.functional:scaled_dot_product_attention`） | 已实现 | ✅单元（CPU 位置/关键字契约透传、bf16/float mask 不改写）；✅硬件（部分遮蔽行与 native float-mask 一致、混合/全遮蔽前向和 Q/K/V 梯度对照 CPU、全遮蔽输出与梯度精确零、左 padding + 位置参数形态）。根因：musa fp32 SDPA 对 bool mask 的 -inf 填充返回 NaN（bf16/fp16/float mask 正常）。语义：部分遮蔽用 finfo.min，全遮蔽行进入 kernel 前使用零 bias、输出再置零；仅验证所测有限输入，不将有限 mask 推导为任意 Q/K/V 均数值安全 |
| `torch.ops.scatter.int32-index` | 同上（`torch._tensor:Tensor.scatter`） | 已实现 | ✅单元（musa int32→int64 提升、值一致、CPU/int64 透传）；✅硬件（out-of-place 与 int64 参考逐位一致、src 梯度有限）。根因：torch_musa scatter 拒绝 int32 index（CUDA 接受） |
| `torch.ops.scatter.int32-index-inplace` | 同上（`torch._tensor:Tensor.scatter_`） | 已实现 | ✅单元 + ✅硬件（与 out-of-place 结果一致） |
| `torch.random-sampler.musa-cpu-generator` | 同上（`torch.utils.data.sampler:RandomSampler.__iter__`） | 已实现 | ✅单元/设备（真实 accelerate SeedableRandomSampler 序列、replacement/num_samples/epoch、CPU generator/None 透传、真实 MUSA factory 保留、vendor getter exact-op probe）；根因是 generator 与 RandomSampler 实际 index factory 可能不匹配。 |

设备层同轮新增：`torch.backends.cuda.is_built` 恢复真实构建旗标（`torch._C._has_cuda`）。torchada 将其伪装 True，而本构建无 CUDA C++ 符号，
`torch._inductor.cudagraph_trees.py:100` 的 `if torch.backends.cuda.is_built(): from torch._C import _cuda_CUDAAllocator_AllocatorState...`
在 inductor import 时即 ImportError——torch.compile 全量失败与大量模型文件 `AllocatorState` 异常的根因。MUSA 可用性由
`torch.cuda.is_available` 独立表达，不受此修正影响。inductor CPU/MPS override 注册为持久副作用（无安全 undo，不进入 `_OVERRIDES`），
CPU 注册及内部依赖/ABI 错误原样抛出；仅 MPS 目标模块确实缺失可忽略。


本轮复审（2026-09-28）验证和限制见 [复审记录](archive/REVIEW_TRANSFORMERS_2026-09-28.md)。
采样器仅以 initial_seed 建立新的 CPU RNG 流，不迁移已推进的 MUSA RNG 状态，
不更新外部持有的 generator 引用（如 Accelerate 的 synchronized_generator）。
SeedableRandomSampler 的逐 epoch 重播种已测；非 seedable 多 rank 同步/恢复未完成。
新门控仍为 `torch_musa >=2.7,<2.8` 和 `transformers >=5.16,<5.17`；本轮不改范围。
实际源码/硬件核对仅覆盖 2.7.1 和 5.16.1，发布线内其他版本的 tag/SHA 证据尚缺，
不能将当前边界比较测试写成整个发布线已验证。

### 2026-09-28 Transformers 增量适配

本轮源码、硬件和剩余失败见 [开发记录](archive/TRANSFORMERS_ADAPTATION_ROUND_2026-09-28.md)，门控证据见 [源码审计](archive/TRANSFORMERS_SOURCE_AUDIT_2026-09-28.json)。下列均为本轮新增独立 ID；设备验证限该记录中的 torch_musa 2.7.1 栈，不代表整个框架全量通过。

| ID | 目标 | 状态 / 验证边界 |
|---|---|---|
| `torch.cuda.compat-layer.deepspeed` | `deepspeed` | 已实现；单元与本轮定点硬件验证，剩余覆盖见开发记录  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `torch.cuda.compat-layer.deepspeed-late-boundary` | `deepspeed.accelerator.real_accelerator` | 已实现；单元与本轮定点硬件验证，剩余覆盖见开发记录  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `torch.ops.sdpa.half-bool-mask` | `torch.nn.functional:scaled_dot_product_attention` | 已实现；单元与本轮定点硬件验证，剩余覆盖见开发记录 |
| `torch.ops.sdpa.short-value-pad` | `torch.nn.functional:scaled_dot_product_attention` | 已实现；单元与本轮定点硬件验证，剩余覆盖见开发记录  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `torch.ops.pad.long-right-replicate` | `torch.nn.functional:pad` | 已实现；单元与本轮定点硬件验证，剩余覆盖见开发记录  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `torch.ops.sdpa.flash-small-head-pad` | `torch.nn.functional:scaled_dot_product_attention` | 已实现；显式 Flash 小 head 的独立前后向参考，受限输入窗口 |
| `torch.distributed.init_process_group.musa-backend` | `torch.distributed.distributed_c10d:init_process_group` | 已实现；单元与本轮定点硬件验证，剩余覆盖见开发记录  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `torch.distributed.new_group.musa-backend` | `torch.distributed.distributed_c10d:new_group` | 已实现；单元与本轮定点硬件验证，剩余覆盖见开发记录  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `torch.distributed.device-mesh.cpu-gloo` | `torch.distributed.device_mesh:DeviceMesh._init_process_groups` | 已实现；单元与本轮定点硬件验证，剩余覆盖见开发记录 |
| `transformers.flash-attention.loader.failure-atomic` | `transformers.modeling_flash_attention_utils:lazy_import_flash_attention` | 已实现；契约/真实入口已验，FA2 仍因无 MUSA build 失败  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.hub-kernels.causal-conv1d-mapping` | `transformers.integrations.hub_kernels:_HUB_KERNEL_MAPPING` | MUSA 2.7.1 / Transformers 5.16.1 / kernels 0.16.2 下补齐 causal-conv1d Hub mapping；保留原 loader、版本校验和缺少变体时的错误  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.hub-kernels.empty-user-agent` | `kernels.utils:_get_hf_api` | 已实现；契约/真实入口已验，FA2 仍因无 MUSA build 失败  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.inkling.scale-plan.cpu-context` | `transformers.models.inkling.modeling_inkling:plan_out_scales` | 已实现；单元与本轮定点硬件验证，剩余覆盖见开发记录  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.granite_speech.projector.window-batch` | `transformers.models.granite_speech.modeling_granite_speech:GraniteSpeechEncoderProjector.forward` | 已实现；单元与本轮定点硬件验证，剩余覆盖见开发记录  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.granite_speech_plus.projector.window-batch` | `transformers.models.granite_speech_plus.modeling_granite_speech_plus:GraniteSpeechPlusEncoderProjector.forward` | 已实现；单元与本轮定点硬件验证，剩余覆盖见开发记录  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.deimv2.position-embedding.cpu-fp64` | `transformers.models.deimv2.modeling_deimv2:build_2d_sinusoidal_position_embedding` | 已实现；单元与本轮定点硬件验证，剩余覆盖见开发记录；远端 RC5 记录见[接口核查](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。 |
| `transformers.d_fine.position-embedding.cpu-fp64` | `transformers.models.d_fine.modeling_d_fine:build_2d_sinusoidal_position_embedding` | 已实现；单元与本轮定点硬件验证，剩余覆盖见开发记录；远端 RC5 记录见[接口核查](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。 |
| `transformers.pp_doclayout_v2.position-embedding.cpu-fp64` | `transformers.models.pp_doclayout_v2.modeling_pp_doclayout_v2:build_2d_sinusoidal_position_embedding` | 已实现；单元与本轮定点硬件验证，剩余覆盖见开发记录；远端 RC5 记录见[接口核查](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。 |
| `transformers.pp_doclayout_v3.position-embedding.cpu-fp64` | `transformers.models.pp_doclayout_v3.modeling_pp_doclayout_v3:build_2d_sinusoidal_position_embedding` | 已实现；单元与本轮定点硬件验证，剩余覆盖见开发记录；远端 RC5 记录见[接口核查](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。 |
| `transformers.rt_detr.position-embedding.cpu-fp64` | `transformers.models.rt_detr.modeling_rt_detr:build_2d_sinusoidal_position_embedding` | 已实现；单元与本轮定点硬件验证，剩余覆盖见开发记录；远端 RC5 记录见[接口核查](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。 |
| `transformers.rt_detr_v2.position-embedding.cpu-fp64` | `transformers.models.rt_detr_v2.modeling_rt_detr_v2:build_2d_sinusoidal_position_embedding` | 已实现；单元与本轮定点硬件验证，剩余覆盖见开发记录；远端 RC5 记录见[接口核查](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。 |
| `transformers.vit_mae.position-embedding.cpu-fp64` | `transformers.models.vit_mae.modeling_vit_mae:build_2d_sinusoidal_position_embedding` | 已实现；单元与本轮定点硬件验证，剩余覆盖见开发记录；远端 RC5 记录见[接口核查](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。 |
| `transformers.pp_doclayout_v2.relation-buffer.device` | `transformers.models.pp_doclayout_v2.modeling_pp_doclayout_v2:PPDocLayoutV2PreTrainedModel._init_weights` | 已实现；单元与本轮定点硬件验证，剩余覆盖见开发记录  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。；远端 RC5 记录见[接口核查](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。 |
| `transformers.dtensor.shard-size-offset` | `transformers.distributed.sharding_utils` | 已实现；单元与本轮定点硬件验证，剩余覆盖见开发记录 |
| `transformers.dtensor.strided-shard.classification` | `transformers.distributed.sharding_utils:DtensorShardOperation.shard_tensor` | 已实现；单元与本轮定点硬件验证，剩余覆盖见开发记录  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.zero3.initialize.gather-parameters` | `transformers.modeling_utils:PreTrainedModel._initialize_weights` | 已实现；单元与本轮定点硬件验证，剩余覆盖见开发记录  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.zero3.initialize.partitioner-boundary` | `deepspeed.runtime.zero.partition_parameters` | 已实现；单元与本轮定点硬件验证，剩余覆盖见开发记录  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |

## 已知缺口（如实记录）

1. `transformer_engine.dot-product-attention.capability-dispatch`（TE 原生 DPA
   包装，megatron-FSDP 直连 te.TransformerLayer 场景）已有 0.16.1/0.19 上游单测全量记录
   （[0.16.1 / 0.19 验收记录](archive/CORE019_SWEEP_2026-09-25.md)）；两个 Core 版本上 megatron-FSDP 仍各有与旧包相同的剩余失败，不声明该 suite 完整支持。
2. ms-swift / mcore-bridge 尚无完整原始训练入口的验收记录：其中 transformers RMSNorm、平台设备层和 Core GDN 有独立验证；
   mcore-bridge 的实际桥接路径仍只有桩测试，
   完整上层入口验证列为下一步。
3. 两 rank 控制通信测试已通过：实际启动归约片段、checkpoint host-barrier
   控制流与 SIGTERM 序列化。subgroups-backend、完整 checkpoint 恢复及
   故障退出仍需独立的跨 rank 验收，不能据此声明通信域全部验证。
4. `megatron.softmax.kernel-availability.musa` 已补工厂探测次数回归；
   数值路径仍主要通过 pretrain smoke 间接覆盖。
5. modeling-first 极端导入顺序下 transformers 建模模块自身的 AttrPatch 错过
   边界（设备层仍经 modeling_utils 就位）——记录为兼容缺口，见
   [patches/platform.py](../src/training_musa_adaptor/patches/platform.py) 头注。

## 2026-09-28 本地 FA2 kernel 续轮

| 补丁 ID | 状态与范围 | 验证及边界 |
| --- | --- | --- |
| `transformers.mamba2.musa-kernel-method-fallback` | `transformers.models.mamba2.modeling_mamba2:Mamba2Mixer.__init__` | MUSA 2.7.1 无 hub kernel 方法时，为原生 `forward` 暴露 parity fallback；不替换已注册 provider、不宣称融合 kernel；真实 slow/fast 与 grouped 节点回归中  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.flash-attention.fa2-local-mate` | 已实现；本轮加入12/48维，42项算子前后向通过；8/12/48维三步Adam/checkpoint通过；本轮模型2通过/2失败 | Transformers 5.16.1 / torch_musa 2.7.1 / MATE 0.2.6；拒绝非零 dropout 和 sink；自定义 Hub/FA3 保留原路径。[评估与边界](archive/TRANSFORMERS_LOCAL_KERNEL_ASSESSMENT_2026-09-28.md)；历史全组156/177通过、11失败、10上游skip未全量重跑。[本轮证据与剩余问题](archive/TRANSFORMERS_MUSA_FA2_WIDTHS_2026-10-08.md)。  续轮reduction梯度布局修复：4组设备+42组原数值回归及checkpoint通过，强制GQA/SDPA四节点仍失败。[证据](archive/TRANSFORMERS_MUSA_MATE_REDUCTION_2026-10-09.md)。  续轮标准paged read/write-index接入：原始CB2节点、12组graph重放、实际prefix-sharing对照通过；无融合KV更新。[边界及compile分类](archive/TRANSFORMERS_MUSA_PAGED_FA2_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。；远端 RC5 记录见[接口核查](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。；**2026-10-27** MATE 门控扩展为 `>=0.2.4,<0.2.9,!=0.2.7`（10-26 核查漏改，0.2.8 上桥接被跳过，paged FA2 两个设备用例失败）；0.2.8 显式 mutlass / tilelang 后端；post2 仍带 RC5 shim 指纹，paged 继续走 MATE；`test_transformers_local_flash_attention.py` 40 项通过（含 paged 回放与生成） |
| `transformers.deepseek-v3.router.valid-topk-indices` | 已实现；18组独立路由权重/梯度及84项相关测试通过；两模型30个历史eager失败回归29通过/1失败，FA2续写3种子复验通过 | Transformers 5.16.1 / torch_musa 2.7.1；局部FP32 router最终topk，专家数≤256，设备sort避免-inf返回255索引。[根因、边界与成本](archive/TRANSFORMERS_MUSA_ROUTER_TOPK_2026-10-08.md)。 |
| `transformers.kimi-k25.position.weighted-bags` | 已实现；FP16/BF16独立bag与真实位置模块前后向通过；Kimi static-cache原失败及3个训练/checkpoint节点通过 | Transformers 5.16.1 / torch_musa 2.7.1；仅4/16邻点加权sum，FP32累加并还原dtype；最终专属测试9通过。[数值、边界与显存成本](archive/TRANSFORMERS_MUSA_KIMI_POSITION_2026-10-08.md)。 |
| `transformers.eomt.sdpa.fp32-additive-mask` | 已实现；16个原始SDPA失败全部通过；6组独立输出/梯度与9项专属测试通过 | Transformers 5.16.1 / torch_musa 2.7.1；保留FP32有限mask，Math允许时临时提升Q/K/V，输出还原；Flash-only透传。[契约纠正与验收](archive/TRANSFORMERS_MUSA_EOMT_MASK_2026-10-08.md)。 |
| `torch.ops.sdpa.materialize-broadcast-mask` | 已实现；50个相关原始失败47通过/3缓存一致性失败；独立Q/K/V/mask梯度及最终专属10项通过 | torch / torch_musa 2.7.1；规范广播与singleton stride，允许Math时半精度中间计算/归约用FP32；保留Flash-only。[证据与边界](archive/TRANSFORMERS_MUSA_SDPA_BROADCAST_2026-10-08.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `torch.ops.sdpa.empty-additive-rows` | 已实现；Parakeet/Nemotron ASR 36 原始节点、181 相关回归通过；性能验收待完成 | torch / torch_musa 2.7.1；只修复有限且保守无溢出的全 -inf 行，保留 RNG、后端及异常值。[边界、成本与剩余清单](archive/TRANSFORMERS_MUSA_EMPTY_MASK_ROWS_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `torch.export.dynamic-dim-hint` | `torch.export.dynamic_shapes:Dim.DYNAMIC` | torch 2.7.1 public API compatibility: bounded `Dim.DYNAMIC(max=...)` factory delegates to native `Dim`; internal sentinel and other devices/versions unchanged; DynamicCache export 3 个节点通过；hybrid export 因 Dynamo/UE8M0 tracing 边界仍开放 |
| `torch.ops.softmax.double-cpu` | 已实现；严格FP64数值/梯度、102项相关回归及SynthID三个原始统计节点通过 | torch / torch_musa 2.7.1；函数API，CPU double计算并返回MUSA，保留广播/参数/梯度；eager限定。[边界与成本](archive/TRANSFORMERS_MUSA_DOUBLE_OPS_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。；远端 RC5 记录见[接口核查](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。 |
| `torch.ops.softmax.double-tensor-cpu` | 已实现；严格FP64数值/梯度、102项相关回归及SynthID三个原始统计节点通过 | torch / torch_musa 2.7.1；Tensor API，CPU double计算并返回MUSA，保留广播/参数/梯度；eager限定。[边界与成本](archive/TRANSFORMERS_MUSA_DOUBLE_OPS_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。；远端 RC5 记录见[接口核查](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。 |
| `torch.ops.mean.double-cpu` | 已实现；严格FP64数值/梯度、102项相关回归及SynthID三个原始统计节点通过 | torch / torch_musa 2.7.1；函数API，CPU double计算并返回MUSA，保留广播/参数/梯度；eager限定。[边界与成本](archive/TRANSFORMERS_MUSA_DOUBLE_OPS_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。；远端 RC5 记录见[接口核查](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。 |
| `torch.ops.mean.double-tensor-cpu` | 已实现；严格FP64数值/梯度、102项相关回归及SynthID三个原始统计节点通过 | torch / torch_musa 2.7.1；Tensor API，CPU double计算并返回MUSA，保留广播/参数/梯度；eager限定。[边界与成本](archive/TRANSFORMERS_MUSA_DOUBLE_OPS_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。；远端 RC5 记录见[接口核查](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。 |
| `torch.ops.where.double-cpu` | 已实现；严格FP64数值/梯度、102项相关回归及SynthID三个原始统计节点通过 | torch / torch_musa 2.7.1；函数API，CPU double计算并返回MUSA，保留广播/参数/梯度；eager限定。[边界与成本](archive/TRANSFORMERS_MUSA_DOUBLE_OPS_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。；远端 RC5 记录见[接口核查](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。 |
| `torch.ops.where.double-tensor-cpu` | 已实现；严格FP64数值/梯度、102项相关回归及SynthID三个原始统计节点通过 | torch / torch_musa 2.7.1；Tensor API，CPU double计算并返回MUSA，保留广播/参数/梯度；eager限定。[边界与成本](archive/TRANSFORMERS_MUSA_DOUBLE_OPS_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。；远端 RC5 记录见[接口核查](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。 |
| `torch.ops.sdpa.odd-half-head-math` | 已实现；SAM/SAM-HQ、SeamlessM4T、PP-FormulaNet及pipeline相关节点通过 | torch / torch_musa 2.7.1；奇数半精度head且Math允许、dropout=0时FP32运算；保留强制Flash和原scale。[数值、门控与成本](archive/TRANSFORMERS_MUSA_SDPA_LAYOUT_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `torchada.multinomial.preserve-native-rng` | 已实现；三个cache生成失败关闭；最终关联50节点全部通过；加载前后48项样本/RNG矩阵通过 | torch / torch_musa 2.7.1、torchada 0.1.86；仅首次C++加载时禁用时钟采样覆盖，显式配置保留，已加载则拒绝。[证据与生命周期](archive/TRANSFORMERS_MUSA_SAMPLING_RNG_2026-10-08.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。；远端 RC5 记录见[接口核查](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。；**2026-10-27** 门控放宽为 `torchada >=0.1.86,<0.1.104`：PyPI 0.1.97–0.1.103 的 `load_cpp_ops`、导入时加载、`ops.h` 覆盖开关（仅 VERSION 不同）与 multinomial kernel 一致，torch_musa 2.9 仍注册时钟采样覆盖；0.1.103 + torch_musa 2.9.0.post1 设备 smoke 通过；**2026-11-12** 门控扩至 `torchada >=0.1.86,<0.1.106,!=0.1.104.*`：安装版 0.1.105 活体审计——`_cpp_ops_module` 模块全局、导入时 `load_cpp_ops()` 调用、仅 `>=2.11.0.post2` 才自禁（torch_musa 2.9.0.post1 不自禁）、`ops.h` per-op flag 与 multinomial kernel/impl 均与已审计 0.1.97–0.1.103 契约一致，kernel 仍 `seed_base ^ counter ^ clock64()`；0.1.104 源码未获取（本轮网络不可达），`!=0.1.104.*` 通配排除整条未核实 0.1.104 线（rc/dev/post 后缀一并排除——packaging `<` 仅在同样 base 上界才拒预发布，放宽为 `<0.1.106` 后 `!=0.1.104` 等值比较挡不住 `0.1.104rc1`）、不记已核实；`<0.1.106` 为保守核查边界。0.1.105 + torch_musa 2.9.0.post1 设备 smoke 通过（48 项），见 [门控扩展](archive/TORCHADA_MULTINOMIAL_GATE_EXTENSION_2026-11-12.md)。；**2026-11-12**（同日二次放宽，维护决策）上界 `<0.1.106` → `<0.2.0`：torchada 由另一团队高频刷新，按维护者指示放宽上界以免 adaptor 频繁追改 gate；0.1.106–0.1.x 源码未核对（两轮网络不可达、多数未发行），不记已核实，放宽窗口为声明边界、非已证实不兼容点；`!=0.1.104.*` 保留（该线源码仍未获取）；探针矩阵确认 `<0.2.0` 同 base 上界自动拒绝 0.2.0rc/dev 整条预发布线（无需额外排除项），窗口内 0.1.x 预发布（如 0.1.106rc1）放行属维护决策的既定语义；设备验收范围不变（仍仅 0.1.105 + torch_musa 2.9.0.post1） |
| `torch.ops.multinomial.double-selection` | 已实现；FP64指数竞赛/CDF独立参考与新进程状态恢复通过 | torch / torch_musa 2.7.1；MUSA随机源、CPU double选择、MUSA int64结果，保持out身份；eager限定。[精度与成本](archive/TRANSFORMERS_MUSA_SAMPLING_RNG_2026-10-08.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。；远端 RC5 记录见[接口核查](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。 |
| `torch.ops.multinomial.double-tensor-selection` | 已实现；Tensor API及generator状态通过 | 与functional共享数学实现，保留方法无out的契约。[验证](archive/TRANSFORMERS_MUSA_SAMPLING_RNG_2026-10-08.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。；远端 RC5 记录见[接口核查](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。 |
| `transformers.vit-mae.masking.fp64-noise-sort` | 已实现；原始25节点全部通过，三种dtype的精确排序/梯度/RNG通过 | 保留 double 精度、原始 RNG 与 feature gather 梯度；仅移动排序输入，捕获时拒绝。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `torch.checkpoint.musa-live-initialization` | 已实现；两种checkpoint的参数/loss/CPU与MUSA RNG对照通过；原SwitchTransformers3节点通过 | 不修改全局状态，不主动初始化；修复 dropout 重算漏存 RNG。torch / torch_musa 均限定 2.7.1。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `triton.sglang.next-power-of-two.constexpr` | 已实现；host边界与独立eager JIT通过；与GLM5索引补丁合用70个原节点通过 | 只解包 `tl.constexpr`，保留 Python int 语义；以身份修复 `triton` 的既有别名。6个KDA训练/梯度节点仍未关闭，原生反向编译有600s超时证据。；远端 RC5 记录见[接口核查](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。 |
| `transformers.glm5-next.topk-mask.int64-indices` | 已实现；六项精确mask检查通过；与constexpr补丁合用70个原节点通过 | 保留原始 sentinel 过滤、重复计数与 mask 生成；不包装全局 scatter_add_。 |

## 2026-09-28 模型初始化与 ZeRO 续轮

实现、源码核查与硬件证据见 [模型/ZeRO 开发记录](archive/TRANSFORMERS_MODEL_ZERO_ROUND_2026-09-28.md)。版本门控命中不代表完整框架支持。

| 补丁 ID | 实现与验收 | 边界 |
| --- | --- | --- |
| `transformers.zero3.from-config.reuse-outer-init` | 复用真正处于 active 状态的外层 MUSA zero.Init；原始节点和两 rank 初始化/训练/恢复通过 | 不补batch，不更改配置；保留量化状态、CPU和无外层Init路径；非法训练配置仍拒绝  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.zero3.from-config.partitioner-boundary` | framework-first 的独立类方法补绑定；所有权/重复安装/异常恢复已测 | 只查看完成加载的HF模块；第三方后写descriptor保留  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.funnel.zero3.initialize-child-parameters` | 只gather父初始化器读取的embedding；原始节点、两rank padding row/广播/异常重新分片通过 | 不递归gather整模型，不按本地空分片决定collective  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.t5gemma.zero3.initialize-child-parameters` | 只gather父head的out_proj weight/bias；原始节点与两rank LM/分类head初始化通过 | 保留原始缩放公式、bias及tie分支  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.bamba.initialize.log-arange-promotion` | 初始化器内精确整数range生成后提升到默认浮点dtype；原始节点与RNG检查通过 | 仅plain MUSA、起点1、未指定dtype的arange；不包装全局log  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.falcon_h1.initialize.log-arange-promotion` | 同一局部提升契约；原始初始化/加载节点通过 | CPU/meta/显式dtype保留原路径  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.jamba.initialize.log-arange-promotion` | 局部初始化提升；原始加载节点通过 | 保留expand/contiguous、Parameter与原初始化逻辑  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.nemotron_h.initialize.log-arange-promotion` | 局部提升；checkpoint已加载参数guard和随机dt分支保留 | 原随机操作完整委托，不改整个构造设备  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.zamba2.initialize.log-arange-promotion` | 局部提升；原始构造/加载节点通过 | 保留dt采样的设备、顺序和RNG  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.jamba.construct.log-arange-promotion` | 处理早于_init_weights的A_log构造；全局MUSA device原节点通过 | 不复制构造器，不将Parameter置于CPU  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.glpn.silog.integer-target` | 整数depth target按默认dtype提升；原节点和三种默认dtype的loss/预测梯度通过 | 保留有效深度mask，浮点/CPU/子类输入委托  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.moe.grouped-experts.deterministic-counts` | sorted IDs以searchsorted计数；独立值/梯度、原实现零容差与确定性重复检查通过 | 仅同设备plain MUSA且deterministic开启；num_experts>=2；原grouped-linear/gating/bias保留，非多rank EP验收  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.moe.grouped-experts.registry-binding` | 修复原注册表按值持有的函数；MoE原节点76通过/1上游skip | 显式requires前一ID；不改字典；保留自定义/local/mock注册  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.zero3.resize.tied-bias-shape` | 新增：MUSA/ZeRO resize 的 tied bias shape 校验与显式 expand/shrink copy 契约；r18 的 Longformer/Albert/Data2Vec/Cohere2Vision 代表节点通过 | 不使用无条件 min 截断；新行保留 HF 初始化；空/不一致 shape 抛错；DiffusionGemma/CohereASR 仍分别受 shape/config 前置约束。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.zero3.resize.partitioner-boundary` | 新增：framework-first 的 resize 方法 late binding | 仅已完成 modeling_utils，第三方后写绑定保留。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.siglip.zero3.initialize-child-parameters` | 新增：Cohere2Vision/Siglip 嵌套 Linear 初始化 gather；原始 Cohere2Vision 两节点通过 | 仅 Siglip attention/MLP/pooling 子参数，保留外层 gather ownership。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.sew.zero3.initialize-nested-gather` | 新增：SEW Conv1d/PositionalConvEmbedding 初始化的嵌套 gather 局部过滤；r22 节点通过 | 仅 SEWPreTrainedModel._init_weights；参数化 Conv1d/容器递归 gather，局部过滤当前外层已 gather 参数并恢复原 DS 绑定。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.sew_d.zero3.initialize-nested-gather` | 新增：SEW-D Conv1d/PositionalConvEmbedding 初始化的嵌套 gather 局部过滤；r22 节点通过 | 仅 SEWDPreTrainedModel._init_weights；参数化 Conv1d/容器递归 gather，局部过滤当前外层已 gather 参数并恢复原 DS 绑定。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.hubert.zero3.initialize-nested-gather` | 新增：HuBERT Conv1d 初始化的嵌套 gather 局部过滤；r21 两个节点通过 | 仅 HubertPreTrainedModel._init_weights；参数化 Conv1d 递归 gather，局部过滤当前外层已 gather 参数并恢复原 DS 绑定。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.patchtst.zero3.initialize-nested-gather` | 新增：PatchTST positional encoding 嵌套 gather 局部过滤；r21 定点节点通过 | 仅 PatchTSTPreTrainedModel._init_weights；局部过滤当前外层已 gather 参数并恢复原 DS 绑定。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.ibert.quant.fixed-point-double-round` | 2026-10-08 修正：局部 CPU float64 Round 后复制回原 MUSA 设备；舍入边界零容差、STE 对照及 18 个原始节点通过 | 取消 float32 降精度；仅 plain MUSA double Round，保留 descriptor/CPU/out；同步开销和 capture 拒绝见[精度验收](archive/TRANSFORMERS_MUSA_PRECISION_FIXES_2026-10-08.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.ibert.quant.residual-gradient-slot` | 2026-10-08 新增：MUSA residual STE 梯度从错误的 scale 槽位移回 identity；实际 apply、广播、累积、SGD 和 18 个原始节点通过 | 保留原 backward 算法和非 MUSA 行为；两个梯度修复独立，见[训练契约验收](archive/TRANSFORMERS_MUSA_TRAINING_FIXES_2026-10-08.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.zaya.qk-norm.contiguous-operand` | 2026-10-08 新增：只连续化非连续 4D MUSA Q/K 的 norm 输入；fp32/fp16/bf16 输出、梯度对照及 6 个原始节点通过 | 保留原 norm/epsilon/clamp、温度参数及 Q/K 布局；每次增加 Q/K 大小的设备副本，实际开销见本轮记录。 |
| `transformers.oneformer.loss.double-exp` | 2026-10-08 修正：标量 Exp/Clamp 在 CPU float64 执行，可微拷贝保持原 Parameter；阈值附近值与梯度零容差通过 | 仅 scalar double MUSA、标量 clamp 边界；与下面 CE 补丁组合后完整 loss/梯度及 4 个原始节点通过，拒绝 capture。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.oneformer.loss.contiguous-cross-entropy` | 新增：OneFormer 内非连续 2D float32 logits 在设备上连续化，修复 fused CE 转置输入反向错误；loss、双侧特征与 scale 梯度对照通过 | 仅 loss_contrastive 调用域；保留 CE 所有参数和输入存储；额外分配 batch² 个 float32 元素，不包装全局 CE。 |
| `deepspeed.accelerator.musa-fp16-capability` | 收窄：仅当前 accelerator 解析为 MUSA 时修正 fp16 探测，保留其他设备和非法参数原行为 | DS==0.19.7/musa==2.7.1；与 fused Adam 桥接组合的最新原节点 33 passed/3 上游 skip，首次梯度累积 NaN 仍保留为待查。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `deepspeed.fused-adam.local-musa-apex` | 新增：复用已安装 Apex MUSA multi_tensor_adam，保留原 DeepSpeed optimizer/state；三种 dtype 的多步独立参考及新进程恢复通过 | 原生 ABI/版本与 provider 源码探针门控；低精度 moment 经临时 fp32 更新后写回。性能、一次性 NaN 和未验收项见[本轮记录](archive/DEEPSPEED_MUSA_FUSED_ADAM_2026-10-08.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。；远端 RC5 记录见[接口核查](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。 |
| `deepspeed.lr-scheduler.zero-warmup-initial-lr` | 2026-10-08 新增：zero-warmup 在 step -1 返回 max_lrs；保留正数 warmup 及原衰减公式 | 构造补丁的显式前置；门控 DS==0.19.7/musa==2.7.1，见[验收与退出限制](archive/DEEPSPEED_ZERO_WARMUP_FIX_2026-10-08.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。；远端 RC5 记录见[接口核查](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。 |
| `deepspeed.lr-scheduler.zero-warmup` | 修正：保留初始 -1/显式恢复计数及恢复 optimizer LR；31 项局部测试含新进程参数/momentum/LR 一致性通过 | 五个原始节点断言通过；默认退出 MCCL abort 仍开放，显式单 rank group 清理后退出码 0。不扩大为多 rank/ZeRO 新进程恢复支持。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。；远端 RC5 记录见[接口核查](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。 |

2026-10-08：撤回未验收的 SynthID `torch.ops.softmax.double-musa` 实验注册（未发布）；float32 softmax/where 不能保持 float64 契约，原始 SynthID 工作项仍开放。ONLY/DISABLE 中若手工加入过该实验 ID，应删除该条目；它现在按未知 ID 报错。参见[本轮记录](archive/TRANSFORMERS_MUSA_PRECISION_FIXES_2026-10-08.md)。


## 2026-10-08 最新基线与 CPU GDN 路由续轮

[验收与后续清单](archive/TRANSFORMERS_MUSA_CPU_ROUTING_2026-10-08.md)：已从 09-29 run 重建 1,519 个失败/收集错误节点；旧 adaptation-plan 来源为 09-28，保留但不作为新失败基线。范围内历史节点数不是当前剩余数。

| 补丁 ID | 验收 | 边界 |
| --- | --- | --- |
| `transformers.hub-kernels.fla-cpu-fallback` | 新增：捕获的 Torch GDN/KDA 函数服务受限 plain CPU query；GDN 历史八节点通过，KDA 本轮六组数值/梯度与 CPU 模型续算通过 | 保留 Hub wrapper 身份和显式 kernel 替换；MUSA/CUDA、子类及非默认 packed/scale 布局委托原路径；不重试失败 kernel。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。；远端 RC5 记录见[接口核查](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。 |
| `transformers.qwen4-exp.qsa.cpu-scatter-indices` | 新增：Qwen4 indexer 内 CPU int32 scatter index 局部转 int64；四个 CPU 节点及完整组中对应节点通过 | 普通 CPU scatter 行为保留；MUSA 调用不进入模式。Qwen4 全组 155 passed/11 failed，剩余数值/offload 项仍开放。 |


| `transformers.qwen4-exp.eager.masked-rows` | 新增：对 QSA additive mask 全 `-inf` 行输出零 attention 权重；7 个左 padding NaN 原始节点、50 个 eager/SDPA regression 和 93 项局部回归通过 | 仅 Qwen4 eager MUSA fp32/fp16/bf16；finite mask 行、CPU、subclass、无 mask委托；cached/full 的 FLA chunk 精度差异仍开放。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |


## 2026-10-08 单设备映射元数据续轮

| 补丁 ID | 已实现与验收边界 | 仍未关闭 |
| --- | --- | --- |
| `transformers.loading.single-device-map-metadata` | 成功 finalize 后发布实际 single non-disk map 副本；CPU/MUSA/整数/auto 加载、保存重载与真实混合 hooks 验收通过 | 不改变预算/放置。Qwen4 原 CPU offload 仍要求混合 map，不能由 metadata 修复算作通过。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。；远端 RC5 记录见[接口核查](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。 |
| `transformers.gemma3n.initialize.half-constant-buffers` | 已实现；1个原始dtype加载节点通过；常量/guard/梯度与门控验收通过 | Transformers5.16.1 / torch_musa2.7.1；仅指定非持久Half标量的局部FP32→Half初始化。[语义与证据](archive/TRANSFORMERS_MUSA_HALF_CONSTANT_BUFFERS_2026-10-09.md)。 |
| `transformers.reformer.initialize.half-constant-buffers` | 已实现；2个原始dtype加载节点通过；常量/guard/梯度与门控验收通过 | Transformers5.16.1 / torch_musa2.7.1；仅指定非持久Half标量的局部FP32→Half初始化。[语义与证据](archive/TRANSFORMERS_MUSA_HALF_CONSTANT_BUFFERS_2026-10-09.md)。 |
| `transformers.diffusion-gemma.rope.linear-constants` | 已实现；原始缩放节点及27项相关回归通过 | HF5.16.1 / torch_musa2.7.1；linear频率CPU常量重算并原位复制；其他RoPE类型、buffer和配置不变。[精度和设备参考核查](archive/TRANSFORMERS_MUSA_DIFFUSION_ROPE_2026-10-09.md)。；远端 RC5 记录见[接口核查](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。 |
| `transformers.diffusion-gemma.rope.fp32-outer-product` | 已实现；原始缩放节点及27项相关回归通过 | HF5.16.1 / torch_musa2.7.1；K=1频率外积使用FP32广播乘法；保留全局TF32设置。[精度和设备参考核查](archive/TRANSFORMERS_MUSA_DIFFUSION_ROPE_2026-10-09.md)。；远端 RC5 记录见[接口核查](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。 |
| `transformers.gemma4.ple.scalar-opmath` | 已实现；原始packed节点、冻结反例及128项相关回归通过；PLE梯度/AMP/graph检查通过 | HF5.16.1 / torch_musa2.7.1；仅两个BF16 PLE系数乘法使用FP32中间计算并恢复dtype。[反例、CPU归因更正与证据](archive/TRANSFORMERS_MUSA_GEMMA4_REPRO_2026-10-09.md)。；远端 RC5 记录见[接口核查](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。 |
| `transformers.moshi.eager.missing-causal-mask` | 已实现；原始BF16 packed节点、140项相关回归通过；完整CPU double输出/梯度和cache对照通过 | HF5.16.1 / torch_musa2.7.1；仅Moshi eager缺mask时使用原builder，保留packed识别和单次embedding。[证据及Gemma4待办](archive/TRANSFORMERS_MUSA_MOSHI_MASK_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。；远端 RC5 记录见[接口核查](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。 |
| `transformers.bark.flash.cache-head-layout` | 已实现；Semantic/Coarse两个原始FA2续写节点、125项相关回归通过 | HF5.16.1 / torch_musa2.7.1；仅Bark Flash的BSHD与标准BHSD cache边界转置，外部cache和kernel不变。[源码与梯度证据](archive/TRANSFORMERS_MUSA_BARK_CACHE_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.timm-wrapper.offload-execution-device` | 已实现；PE AudioVideo三个原始offload节点、75项相关测试通过 | HF5.16.1 / Accelerate1.12 / torch_musa2.7.1；仅meta参数且真实AlignDevicesHook指定MUSA执行的Timm wrapper。保留权重存储、预算及未分派meta行为。[源码和生命周期验收](archive/TRANSFORMERS_MUSA_TIMM_OFFLOAD_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。；远端 RC5 记录见[接口核查](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。  2026-11-11：accelerate 门控由 ==1.12.0 放宽为 >=1.12,<1.16，见[accelerate 门控扩展核查](archive/ACCELERATE_GATE_EXTENSION_2026-11-11.md)。 |
| `transformers.loading.tied-disk-index` | 已实现；GLM4V-MoE原始bin offload节点、78项相关回归通过 | HF5.16.1 / Accelerate1.12 / torch_musa2.7.1；仅真实共享Parameter且均在disk的缺失safe-file别名，保留原index/预算。[源码与单文件读取证据](archive/TRANSFORMERS_MUSA_TIED_DISK_INDEX_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。；远端 RC5 记录见[接口核查](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。  2026-11-11：accelerate 门控由 ==1.12.0 放宽为 >=1.12,<1.16，见[accelerate 门控扩展核查](archive/ACCELERATE_GATE_EXTENSION_2026-11-11.md)。 |
| `transformers.loading.empty-no-split-balance` | 已实现；12 原始 offload 节点、57 相关测试及真实预算参考通过 | Transformers 5.16.1 / torch_musa 2.7.1；仅规范当前实例中全部缺席的 no-split 声明，保留原预算与实际块约束。[版本核查与证据](archive/TRANSFORMERS_MUSA_EMPTY_NO_SPLIT_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。；远端 RC5 记录见[接口核查](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。 |
| `transformers.loading.offload-bfs-fallback` | 已实现；Qwen4三个原始CPU/disk offload节点通过，37项规划/加载约束测试通过 | Transformers5.16.1 / Accelerate1.12.0 / torch_musa2.7.1；仅全CPU/disk的auto/balanced计划，原预算、大小与ties一致才启用BFS；显式sequential不变。[证据与边界](archive/TRANSFORMERS_MUSA_OFFLOAD_FALLBACK_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。；远端 RC5 记录见[接口核查](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。  2026-11-11：accelerate 门控由 ==1.12.0 放宽为 >=1.12,<1.16，见[accelerate 门控扩展核查](archive/ACCELERATE_GATE_EXTENSION_2026-11-11.md)。 |
| `transformers.oneformer.zero3.initialize-child-parameters` | 已实现；原始ZeRO节点、358项相关回归、普通四节点及两rank值/RNG/克隆独立性检查通过 | HF5.16.1 / DS0.19.7 / torch_musa2.7.1；局部初始化与完整层克隆后同partitioner分片分别处理。[证据与内存边界](archive/TRANSFORMERS_MUSA_ZERO_ONEFORMER_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.oneformer.zero3.clone-query-parameters` | 已实现；原始ZeRO节点、358项相关回归、普通四节点及两rank值/RNG/克隆独立性检查通过 | HF5.16.1 / DS0.19.7 / torch_musa2.7.1；局部初始化与完整层克隆后同partitioner分片分别处理。[证据与内存边界](archive/TRANSFORMERS_MUSA_ZERO_ONEFORMER_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.mask2former.zero3.initialize-child-parameters` | 已实现；原始节点、340项相关回归、普通四节点及两rank参数/RNG验收通过 | HF5.16.1 / DS0.19.7 / torch_musa2.7.1；限定网格/投影及逻辑rank矩阵集合，保留Sequential排除。[证据与边界](archive/TRANSFORMERS_MUSA_ZERO_MASK2FORMER_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.lw-detr.zero3.initialize-child-parameters` | 已实现；原始节点、331项相关回归、普通两节点与两rank参数/RNG验收通过 | HF5.16.1 / DS0.19.7 / torch_musa2.7.1；只处理原attention与可选head属性分支，保留ViT初始化器。[证据与边界](archive/TRANSFORMERS_MUSA_ZERO_LWDETR_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.rt-detr-v2.zero3.frozen-batch-norm` | 已实现；原始ZeRO节点、321项相关回归和五模型两rank初始化验收通过 | HF5.16.1 / DS0.19.7 / torch_musa2.7.1；保留V2 n_points_scale buffer、有限子参数与外层所有权。[证据与限制](archive/TRANSFORMERS_MUSA_ZERO_RTDETRV2_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.rt-detr-v2.zero3.initialize-detector-children` | 已实现；原始ZeRO节点、321项相关回归和五模型两rank初始化验收通过 | HF5.16.1 / DS0.19.7 / torch_musa2.7.1；保留V2 n_points_scale buffer、有限子参数与外层所有权。[证据与限制](archive/TRANSFORMERS_MUSA_ZERO_RTDETRV2_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.table-transformer.zero3.frozen-batch-norm` | 已实现；原始ZeRO节点、303项相关回归、普通两节点及两rank值/RNG验收通过 | HF5.16.1 / DS0.19.7 / torch_musa2.7.1；限定BN只读转换和位置子embedding初始化，保留外层所有权。[证据与边界](archive/TRANSFORMERS_MUSA_ZERO_TABLE_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.table-transformer.zero3.initialize-position-children` | 已实现；原始ZeRO节点、303项相关回归、普通两节点及两rank值/RNG验收通过 | HF5.16.1 / DS0.19.7 / torch_musa2.7.1；限定BN只读转换和位置子embedding初始化，保留外层所有权。[证据与边界](archive/TRANSFORMERS_MUSA_ZERO_TABLE_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.falcon-mamba.zero3.initialize-state-parameters` | 已实现；两个原始节点、449项相关回归及两rank参数/RNG/norm-buffer验收通过；正确自动开关下普通三节点通过 | HF5.16.1 / DS0.19.7 / torch_musa2.7.1；保留Falcon原状态方法和显式依赖，裸mixer默认构造问题另记。[证据与边界](archive/TRANSFORMERS_MUSA_ZERO_FALCON_MAMBA_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.falcon-mamba.zero3.initialize-parent-projections` | 已实现；两个原始节点、449项相关回归及两rank参数/RNG/norm-buffer验收通过；正确自动开关下普通三节点通过 | HF5.16.1 / DS0.19.7 / torch_musa2.7.1；保留Falcon原状态方法和显式依赖，裸mixer默认构造问题另记。[证据与边界](archive/TRANSFORMERS_MUSA_ZERO_FALCON_MAMBA_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.unispeech.zero3.initialize-audio-children` | 已实现；对应原始ZeRO节点通过，439项相关回归与五模型两rank值/梯度/RNG验收通过 | HF5.16.1 / DS0.19.7 / torch_musa2.7.1；限定原参数化/子投影分支，保留原构造器gather和外层所有权。[证据与边界](archive/TRANSFORMERS_MUSA_ZERO_UNISPEECH_WAVLM_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.wavlm.zero3.initialize-audio-children` | 已实现；对应原始ZeRO节点通过，439项相关回归与五模型两rank值/梯度/RNG验收通过 | HF5.16.1 / DS0.19.7 / torch_musa2.7.1；限定原参数化/子投影分支，保留原构造器gather和外层所有权。[证据与边界](archive/TRANSFORMERS_MUSA_ZERO_UNISPEECH_WAVLM_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.chinese-clip.zero3.initialize-child-parameters` | 已实现；两个原始ZeRO节点、421项相关回归及两rank参数/buffer/RNG验收通过 | HF5.16.1 / DS0.19.7 / torch_musa2.7.1；只收集原类型分支访问的权重，保留padding、buffers及外层所有权。[证据与边界](archive/TRANSFORMERS_MUSA_ZERO_CHINESE_CLIP_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.detr.zero3.frozen-batch-norm` | 已实现；对应原始节点、411项相关回归、普通前向及两rank值/RNG验收通过 | HF5.16.1 / DS0.19.7 / torch_musa2.7.1；限定BN与原特殊叶参数，保留DAB差异及外层所有权。[297节点复测与验收](archive/TRANSFORMERS_MUSA_ZERO_LAUNCHER_DETR_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.detr.zero3.initialize-child-parameters` | 已实现；对应原始节点、411项相关回归、普通前向及两rank值/RNG验收通过 | HF5.16.1 / DS0.19.7 / torch_musa2.7.1；限定BN与原特殊叶参数，保留DAB差异及外层所有权。[297节点复测与验收](archive/TRANSFORMERS_MUSA_ZERO_LAUNCHER_DETR_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.conditional-detr.zero3.frozen-batch-norm` | 已实现；对应原始节点、411项相关回归、普通前向及两rank值/RNG验收通过 | HF5.16.1 / DS0.19.7 / torch_musa2.7.1；限定BN与原特殊叶参数，保留DAB差异及外层所有权。[297节点复测与验收](archive/TRANSFORMERS_MUSA_ZERO_LAUNCHER_DETR_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.conditional-detr.zero3.initialize-child-parameters` | 已实现；对应原始节点、411项相关回归、普通前向及两rank值/RNG验收通过 | HF5.16.1 / DS0.19.7 / torch_musa2.7.1；限定BN与原特殊叶参数，保留DAB差异及外层所有权。[297节点复测与验收](archive/TRANSFORMERS_MUSA_ZERO_LAUNCHER_DETR_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.dab-detr.zero3.frozen-batch-norm` | 已实现；对应原始节点、411项相关回归、普通前向及两rank值/RNG验收通过 | HF5.16.1 / DS0.19.7 / torch_musa2.7.1；限定BN与原特殊叶参数，保留DAB差异及外层所有权。[297节点复测与验收](archive/TRANSFORMERS_MUSA_ZERO_LAUNCHER_DETR_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.dab-detr.zero3.initialize-child-parameters` | 已实现；对应原始节点、411项相关回归、普通前向及两rank值/RNG验收通过 | HF5.16.1 / DS0.19.7 / torch_musa2.7.1；限定BN与原特殊叶参数，保留DAB差异及外层所有权。[297节点复测与验收](archive/TRANSFORMERS_MUSA_ZERO_LAUNCHER_DETR_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.diffusion-gemma.zero3.resize-tied-embeddings` | 已实现；原始ZeRO resize节点、14项局部回归、普通三节点及两rank扩缩容/绑定/冻结/RNG/state_dict验证通过 | HF5.16.1 / DS0.19.7 / torch_musa2.7.1；只修复既有canonical decoder别名，保留LM原流程及模块类型。[根因与验收边界](archive/TRANSFORMERS_MUSA_DIFFUSION_RESIZE_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.maskformer.zero3.initialize-detr-children` | 已实现；原始ZeRO节点、357项相关回归与两rank参数/buffer/RNG验收通过 | HF5.16.1 / DS0.19.7 / torch_musa2.7.1；两个父入口独立选择原分支叶参数，保留空projection与BN/loss逻辑。[证据与边界](archive/TRANSFORMERS_MUSA_ZERO_MASKFORMER_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.maskformer.zero3.initialize-main-children` | 已实现；原始ZeRO节点、357项相关回归与两rank参数/buffer/RNG验收通过 | HF5.16.1 / DS0.19.7 / torch_musa2.7.1；两个父入口独立选择原分支叶参数，保留空projection与BN/loss逻辑。[证据与边界](archive/TRANSFORMERS_MUSA_ZERO_MASKFORMER_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.grounding-dino.zero3.initialize-child-parameters` | 已实现；对应原始ZeRO节点通过，335项相关回归及两rank参数/RNG验收通过 | HF5.16.1 / DS0.19.7 / torch_musa2.7.1；仅原分支的有限子参数，保留two-stage及MM专有偏置差异。[证据与边界](archive/TRANSFORMERS_MUSA_ZERO_GROUNDING_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.mm-grounding-dino.zero3.initialize-child-parameters` | 已实现；对应原始ZeRO节点通过，335项相关回归及两rank参数/RNG验收通过 | HF5.16.1 / DS0.19.7 / torch_musa2.7.1；仅原分支的有限子参数，保留two-stage及MM专有偏置差异。[证据与边界](archive/TRANSFORMERS_MUSA_ZERO_GROUNDING_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.omdet-turbo.zero3.initialize-child-parameters` | 已实现；原始ZeRO节点、315项相关回归与两rank参数/RNG验收通过 | HF5.16.1 / DS0.19.7 / torch_musa2.7.1；仅原encoder/decoder初始化分支的有限子参数，保留随机顺序与外层所有权。[证据与后续入口](archive/TRANSFORMERS_MUSA_ZERO_OMDET_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.mamba.zero3.initialize-state-parameters` | 已实现；两个原始ZeRO节点、305项相关检查与两rank参数/RNG/flags验收通过 | HF5.16.1 / DS0.19.7 / torch_musa2.7.1；状态与父投影分开gather，父ID显式依赖状态ID。[证据与边界](archive/TRANSFORMERS_MUSA_ZERO_MAMBA_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.mamba.zero3.initialize-parent-projections` | 已实现；两个原始ZeRO节点、305项相关检查与两rank参数/RNG/flags验收通过 | HF5.16.1 / DS0.19.7 / torch_musa2.7.1；状态与父投影分开gather，父ID显式依赖状态ID。[证据与边界](archive/TRANSFORMERS_MUSA_ZERO_MAMBA_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.unispeech-sat.zero3.initialize-audio-children` | 已实现；对应原始ZeRO节点通过，277项相关回归和两rank值/梯度/RNG验收通过 | HF5.16.1 / DS0.19.7 / torch_musa2.7.1；先gather参数化原参数，再执行原父初始化，保留外层所有权。[证据与限制](archive/TRANSFORMERS_MUSA_ZERO_AUDIO_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.wav2vec2.zero3.initialize-audio-children` | 已实现；对应原始ZeRO节点通过，277项相关回归和两rank值/梯度/RNG验收通过 | HF5.16.1 / DS0.19.7 / torch_musa2.7.1；先gather参数化原参数，再执行原父初始化，保留外层所有权。[证据与限制](archive/TRANSFORMERS_MUSA_ZERO_AUDIO_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.wav2vec2-conformer.zero3.initialize-audio-children` | 已实现；对应原始ZeRO节点通过，277项相关回归和两rank值/梯度/RNG验收通过 | HF5.16.1 / DS0.19.7 / torch_musa2.7.1；先gather参数化原参数，再执行原父初始化，保留外层所有权。[证据与限制](archive/TRANSFORMERS_MUSA_ZERO_AUDIO_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.t5gemma2.zero3.initialize-shape-children` | 已实现；对应原始ZeRO节点通过，249项相关回归及两rank参数/RNG验收通过 | HF5.16.1 / DS0.19.7 / torch_musa2.7.1；有限子参数gather，保留原公式和外层所有权。[证据与边界](archive/TRANSFORMERS_MUSA_ZERO_SHAPE_CHILDREN_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.whisper.zero3.initialize-shape-children` | 已实现；对应原始ZeRO节点通过，249项相关回归及两rank参数/RNG验收通过 | HF5.16.1 / DS0.19.7 / torch_musa2.7.1；有限子参数gather，保留原公式和外层所有权。[证据与边界](archive/TRANSFORMERS_MUSA_ZERO_SHAPE_CHILDREN_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.siglip2.zero3.initialize-shape-children` | 已实现；对应原始ZeRO节点通过，249项相关回归及两rank参数/RNG验收通过 | HF5.16.1 / DS0.19.7 / torch_musa2.7.1；有限子参数gather，保留原公式和外层所有权。[证据与边界](archive/TRANSFORMERS_MUSA_ZERO_SHAPE_CHILDREN_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.blt.zero3.initialize-child-projections` | 已实现；两个原始ZeRO resize节点、当前221项相关回归和两rank参数/RNG验收通过 | HF5.16.1 / DS0.19.7 / torch_musa2.7.1；只gather原初始化分支的子投影，保留外层所有权及原公式。[验收与剩余17项](archive/TRANSFORMERS_MUSA_ZERO_BLT_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.d-fine.zero3.frozen-batch-norm` | 已实现；原始ZeRO resize节点通过，210项相关检查及真实两rank初始化验收通过 | HF5.16.1 / DS0.19.7 / torch_musa2.7.1；只读gather直接BN affine参数，保留buffer复制和外层所有权。[边界与证据](archive/TRANSFORMERS_MUSA_ZERO_DETECTORS_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.d-fine.zero3.initialize-detector-children` | 已实现；原始ZeRO resize节点通过，210项相关检查及真实两rank初始化验收通过 | HF5.16.1 / DS0.19.7 / torch_musa2.7.1；仅gather原特殊初始化分支使用的叶节点参数，并广播rank0修改。[边界与证据](archive/TRANSFORMERS_MUSA_ZERO_DETECTORS_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.deformable-detr.zero3.frozen-batch-norm` | 已实现；原始ZeRO resize节点通过，210项相关检查及真实两rank初始化验收通过 | HF5.16.1 / DS0.19.7 / torch_musa2.7.1；只读gather直接BN affine参数，保留buffer复制和外层所有权。[边界与证据](archive/TRANSFORMERS_MUSA_ZERO_DETECTORS_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.deformable-detr.zero3.initialize-detector-children` | 已实现；原始ZeRO resize节点通过，210项相关检查及真实两rank初始化验收通过 | HF5.16.1 / DS0.19.7 / torch_musa2.7.1；仅gather原特殊初始化分支使用的叶节点参数，并广播rank0修改。[边界与证据](archive/TRANSFORMERS_MUSA_ZERO_DETECTORS_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.pp-doclayout-v3.zero3.frozen-batch-norm` | 已实现；原始ZeRO resize节点通过，210项相关检查及真实两rank初始化验收通过 | HF5.16.1 / DS0.19.7 / torch_musa2.7.1；只读gather直接BN affine参数，保留buffer复制和外层所有权。[边界与证据](archive/TRANSFORMERS_MUSA_ZERO_DETECTORS_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.pp-doclayout-v3.zero3.initialize-detector-children` | 已实现；原始ZeRO resize节点通过，210项相关检查及真实两rank初始化验收通过 | HF5.16.1 / DS0.19.7 / torch_musa2.7.1；仅gather原特殊初始化分支使用的叶节点参数，并广播rank0修改。[边界与证据](archive/TRANSFORMERS_MUSA_ZERO_DETECTORS_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.rt-detr.zero3.frozen-batch-norm` | 已实现；原始ZeRO resize节点通过，210项相关检查及真实两rank初始化验收通过 | HF5.16.1 / DS0.19.7 / torch_musa2.7.1；只读gather直接BN affine参数，保留buffer复制和外层所有权。[边界与证据](archive/TRANSFORMERS_MUSA_ZERO_DETECTORS_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.rt-detr.zero3.initialize-detector-children` | 已实现；原始ZeRO resize节点通过，210项相关检查及真实两rank初始化验收通过 | HF5.16.1 / DS0.19.7 / torch_musa2.7.1；仅gather原特殊初始化分支使用的叶节点参数，并广播rank0修改。[边界与证据](archive/TRANSFORMERS_MUSA_ZERO_DETECTORS_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.deepgemm.fp8-padding-bytes` | 已实现；原始FP8 dispatch节点通过，10项专用检查含全256位模式与六组设备布局通过 | HF5.16.1 / torch2.7.1 / torch_musa2.7.1；仅非grad FP8 padding的uint8视图搬运，不提供DeepGEMM CUDA kernel或e8m0支持。[证据及全量复核](archive/TRANSFORMERS_MUSA_FP8_PADDING_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.lightglue.matching.max-layout` | 已实现；原始批量等价节点通过，20项专用检查含36组设备值/索引/梯度对照通过 | HF5.16.1 / torch2.7.1 / torch_musa2.7.1；只在模型匹配范围连续化singleton-batch分数切片，保留native max。[根因、边界与证据](archive/TRANSFORMERS_MUSA_KEYPOINT_MAX_2026-10-09.md)。 |
| `transformers.superglue.matching.max-layout` | 已实现；原始批量等价节点通过，20项专用检查含36组设备值/索引/梯度对照通过 | HF5.16.1 / torch2.7.1 / torch_musa2.7.1；只在模型匹配范围连续化singleton-batch分数切片，保留native max。[根因、边界与证据](archive/TRANSFORMERS_MUSA_KEYPOINT_MAX_2026-10-09.md)。 |
| `torch.fx.device-literal-binding` | 已实现；两个原始缓存导出节点通过；CPU/MUSA图执行、梯度、pickle及门控验证通过 | torch/torch_musa2.7.1；只修复代理与原生device builtin之间的绑定失配；第三个节点的有界动态提示API仍开放。[源码、验收和后续边界](archive/TRANSFORMERS_MUSA_FX_DEVICE_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `torch.ops.double.torchscript-builtins` | 已实现；DeBERTa真实导入、原生aten图、Tensor方法/模块算子属性及pickle通过 | torch/torch_musa2.7.1；只识别当前自有FP64函数算子对象，保留既有JIT映射；不是编译态FP64桥接。[回归原因与验证](archive/TRANSFORMERS_MUSA_OFFLOAD_FALLBACK_2026-10-09.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。；远端 RC5 记录见[接口核查](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。 |
| `transformers.loading.single-device-map-qwen4-boundary` | 经 Qwen4 真实 PreTrainedModel alias 补齐 framework-first 绑定；descriptor 幂等/撤销与原节点 applied 已验证 | 只验证该 late boundary，不宣称所有模型的导入顺序均覆盖。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。；远端 RC5 记录见[接口核查](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。 |

2026-10-09 续查：[全 disk 预算约束分析](archive/TRANSFORMERS_MUSA_ALL_DISK_ANALYSIS_2026-10-09.md)。6 个 safetensors 节点仍失败；新增真实 planner 的不可拆分块/bool-buffer 越预算拒绝回归，不改变预算或消账。

完整证据、预算值及 GDN IEEE 实验更正见[本轮记录](archive/TRANSFORMERS_MUSA_OFFLOAD_ANALYSIS_2026-10-08.md)。原始 offload 三项仍失败，没有伪造混合设备映射。


## 2026-10-08 FLA fp32 chunk 精度续轮

| 补丁 ID | 实现/证据 | 范围 |
| --- | --- | --- |
| `triton.fla.fp32-chunk-ieee` | 显式十四个 FLA kernel 的 BT=64/fp32/MUSA launch 在 mudnn TF32 关闭时使用 IEEE-only 编译选项；原 cached 节点、8 项 Qwen 回归、27 项局部测试含短/跨 chunk 六类梯度和缓存切换通过；完整 Qwen4 166 项为 163 passed/3 offload failed | Triton3.2.0/fla-core0.5.2/musa2.7.1，保留显式 Triton 精度策略与半精度原路径。小输入前向约 0.88ms→2.89ms；完整节点进度和限制见[记录](archive/TRANSFORMERS_MUSA_GDN_PRECISION_2026-10-08.md)。；远端 RC5 记录见[接口核查](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。 |
| `triton.fla.fp32-chunk-ieee.torch29` | 独立Torch/MUSA2.9变体，仅8个GDN/common FP32、BT64 kernel在mudnn TF32关闭时使用IEEE launch选项；旧2.7及KDA专用范围不扩展 | 原路径32种子10失败，正式变体32通过；短/跨chunk输出、状态、六类梯度与缓存切换通过；Qwen3-Next整文件151 passed/141 skipped，148项契约通过。源码/边界/冷编译成本见[持续记录](archive/HF29_PATCH_IMPLEMENTATION_2026-10-19.md) |


| `transformers.patchtst.batchnorm.contiguous-input` | 新增：PatchTST 非连续 BatchNorm 输入局部连续化；2 个原始反向节点、fp32 输出/梯度/statistics smoke 和 75 项回归通过 | 生产范围仅 MUSA fp32；fp16/bf16 vendor dtype/statistics 仍开放。证据见[PatchTST BN 记录](archive/TRANSFORMERS_MUSA_PATCHTST_BN_2026-10-08.md)。 |


## 2026-10-09 并发开发项的调用契约登记

| 补丁 ID | 实现/证据 | 范围 |
| --- | --- | --- |

## 2026-10-10 CPUAdam 原生构建

| 补丁 ID | 实现 | 范围 | 验证 |
| --- | --- | --- | --- |
| `deepspeed.cpu-adam.musa-cpu-jit` | [patches/deepspeed.py](../src/training_musa_adaptor/patches/deepspeed.py)（CPUAdamBuilder.jit_load） | 已实现；仅 DS 0.19.7 / torch_musa 2.7.1 | ✅ 原始 ZeRO-2/3 CPU offload 四配置；✅ Adam/AdamW 参数、动量和新进程恢复；详见 [2026-10-10 记录](archive/TRANSFORMERS_MUSA_CPU_ADAM_2026-10-10.md)；✅ 双卡三种 offload 配置；不扩大到所有 CPU 低精度状态  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |

## 2026-10-10 单 query FP32 SDPA

| 补丁 ID | 实现 | 范围与证据 |
| --- | --- | --- |
| `torch.ops.sdpa.fp32-single-query-math` | [patches/torch/ops.py](../src/training_musa_adaptor/patches/torch/ops.py) | torch/torch_musa 2.7.1；FP32 单 query、4D additive mask、零 dropout、Math 允许、非 autocast；Pix2Struct 原始生成节点通过，18 组 CPU double 前反向/RNG、6 组拒绝透传、70 项回归通过；保留 TF32/显式后端策略。见 [验收记录](archive/TRANSFORMERS_MUSA_SDPA_DECODE_2026-10-10.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |

## 2026-10-10 Wav2Vec2 perplexity

| 补丁 ID | 实现 | 范围与证据 |
| --- | --- | --- |
| `transformers.wav2vec2.perplexity-contiguous-reduction` | [patches/transformers/audio_quantization.py](../src/training_musa_adaptor/patches/transformers/audio_quantization.py) | HF 5.16.1、torch/torch_musa 2.7.1；FP32 非空三维 MUSA 概率按连续样本轴 sum/mean，保留 mask 分母及熵公式；原始预训练节点、五组 CPU double 前向/梯度、两步完整模型训练和 11 项局部回归通过。见[记录](archive/TRANSFORMERS_MUSA_WAV2VEC2_PERPLEXITY_2026-10-10.md)。 |

## 2026-10-10 MATE sink 梯度

| 补丁 ID | 实现 | 范围与证据 |
| --- | --- | --- |
| `mate.attention.learnable-sink-gradient` | [patches/mate.py](../src/training_musa_adaptor/patches/mate.py)（独立 mate 套件） | MATE 0.2.6、torch/torch_musa 2.7.1；BF16 dense/packed、可训练逐 head sink、单 rank、tensor-only 输出，保留原生 Q/K/V backward 并补齐 sink 梯度；五组 CPU double 参考及 sink-only、11 项局部回归通过。限制与证据见[记录](archive/MATE_SINK_GRADIENT_2026-10-10.md)，不宣称 HF 指定 FA3/FA4 仓库已支持。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 2026-10-26：门控收窄为 `mate <0.2.8`，0.2.8 由 `mate.attention.learnable-sink-gradient.mate028` 变体承担，见 [MATE 0.2.8 / FA post2 核查](archive/MATE028_FA_POST2_RECHECK_2026-10-26.md)。 |
| `mate.attention.learnable-sink-gradient.mate028` | [patches/mate.py](../src/training_musa_adaptor/patches/mate.py)（独立 mate 套件，2026-10-26 新增） | MATE 0.2.8、torch/torch_musa 2.9.0.post1；与上一行相同的修复，签名增加 0.2.8 的 `return_max_logits` / `bwd_backend`，请求 max logits 或 MUBIN backward 时原样委派。关闭补丁时 sink 梯度为 None；packed BF16 GQA 8/2 D128 值与 Q/K/V/sink 梯度对 CPU FP64 通过，`mate_sink_smoke.py` 5 组通过，见 [MATE 0.2.8 / FA post2 核查](archive/MATE028_FA_POST2_RECHECK_2026-10-26.md)。 |

## 2026-10-20 MUSA graph capture 新显存分配

| 补丁 ID | 实现 | 范围与证据 |
| --- | --- | --- |
| `torch.musa-graph.relaxed-capture-allocation` | [patches/torch/graph_capture.py](../src/training_musa_adaptor/patches/torch/graph_capture.py)（torch_ops 套件） | torch_musa `>=2.7.1,<2.9.1`（源码核查 release/2.7.1 `b7862e1c`、2.9.0 `08d66e77`；2.9.1 `01a53e62` 在 MUSA≥5.1 构建时已原生启用 guard，排除），并要求 `capture_begin` 签名源码指纹；global/thread_local capture 以 relaxed 开始，pool、relaxed 与未知模式原样透传。RC5 上 gemma4 PLE、SiLU×2、paged FA2 graph replay、FA2 生成对照、flash256 与 4 模式×3 分配的设备 smoke 通过；旧栈 2.7.1 上 graph 用例通过。根因、原生复现矩阵与限制见[记录](archive/MUSA_GRAPH_CAPTURE_2026-10-20.md)。 |

## 2026-10-10 本地 FA3 模型策略

| 补丁 ID | 范围与证据 |
| --- | --- |
| `transformers.granite-swa.local-fa3-compatibility` | 精确 MUSA/本地 FA3 栈，保留显式 Hub/FA4；原始续写与普通窗口 BF16 训练通过。GPT-OSS 短窗口原严格梯度界限失败及补充精度预算验证均保留，见[验收记录](archive/TRANSFORMERS_MUSA_LOCAL_FA3_MODELS_2026-10-10.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.granitemoe-swa.local-fa3-compatibility` | 精确 MUSA/本地 FA3 栈，保留显式 Hub/FA4；原始续写与普通窗口 BF16 训练通过。GPT-OSS 短窗口原严格梯度界限失败及补充精度预算验证均保留，见[验收记录](archive/TRANSFORMERS_MUSA_LOCAL_FA3_MODELS_2026-10-10.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.gpt-oss.local-fa3-compatibility` | 精确 MUSA/本地 FA3 栈，保留显式 Hub/FA4；原始续写与普通窗口 BF16 训练通过。GPT-OSS 短窗口原严格梯度界限失败及补充精度预算验证均保留，见[验收记录](archive/TRANSFORMERS_MUSA_LOCAL_FA3_MODELS_2026-10-10.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |

## 2026-10-10 MiMo 与宽 V FlashAttention

| 补丁 ID | 实现 | 范围与证据 |
| --- | --- | --- |
| `transformers.flash-attention.wide-value-head` | [patches/transformers/mimo_flash_attention.py](../src/training_musa_adaptor/patches/transformers/mimo_flash_attention.py) | HF 5.16.1 / torch、torch_musa 2.7.1；MUSA 宽 V 时等价补齐 Q/K 并保留原 scale；独立 Q/K/V/sink 梯度、三组模型训练及原始续写通过，见[记录](archive/TRANSFORMERS_MUSA_MIMO_FA3_2026-10-10.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.mimo-v2-flash.local-fa3-compatibility` | 同上，独立策略工厂 | 另限定 MATE 0.2.6 / FA3 0.2.6+musa；保留显式 FA4，原始续写 1 passed；BF16 小型模型 QK8/V16、QK192/V128 训练通过，不扩大到完整预训练权重或全部 FA4 功能。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |

2026-10-10：`transformers.hub-kernels.fla-cpu-fallback` 扩展受限 KDA CPU 回退；`transformers.glm5-next.topk-mask.int64-indices` 扩展模型 CPU 索引提升。该 CPU 修复轮次未关闭 MUSA 数值失败，后续 IEEE 修复见下方记录；历史证据详见 [KDA 验证记录](archive/TRANSFORMERS_MUSA_KDA_CPU_2026-10-10.md)。

2026-10-10：`triton.fla.fp32-chunk-ieee` 补齐六个 KDA/GLA 计算核，并修复 q=None 时遗漏 k 精度检查的问题；原 GLM5 Next MUSA 续算节点通过，三组固定模型输入与短/跨 chunk 梯度对照通过。版本门控与显式精度优先级不变，详见 [KDA 精度修复](archive/TRANSFORMERS_MUSA_KDA_PRECISION_2026-10-10.md)。

2026-10-10 测试启动配置补充：FSDP1/2 原始环境一致性节点各自双 rank 通过；采用上游外部设备规范读取真实 MUSA 能力，不新增生产 patch ID。见 [设备规范验收](archive/TRANSFORMERS_MUSA_FSDP_DEVICE_SPEC_2026-10-10.md)；不代表训练/恢复验收。

| ID | 实现与验收 | 边界 |
|---|---|---|
| `transformers.audio.video-pyav-auto` | TorchCodec 缺失时为有视频格式提示的 auto 音频输入使用 PyAV 最佳音频流与 mono float32 重采样；两个原始 Omni 节点通过 | HF5.16.1 / av17.1.0 / torch_musa2.7.1；显式后端与已安装 TorchCodec 委托原路径，异常不重试。验收记录见 [视频音频修复](archive/TRANSFORMERS_MUSA_PYAV_AUDIO_2026-10-10.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |


| ID | 实现与验收 | 边界 |
|---|---|---|
| `torch.ops.ue8m0.to-cpu-conversion` | CPU 精确编码后按 uint8 传回 MUSA，恢复真实 UE8M0 dtype | 同步 dtype-only、plain dense、无梯度；详见 [UE8M0 记录](archive/TRANSFORMERS_MUSA_UE8M0_2026-10-10.md)  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `torch.ops.ue8m0.float-cpu-conversion` | UE8M0 字节在 CPU 解码后返回 MUSA FP32 | 保留 memory_format；不提供量化计算核  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `torch.ops.ue8m0.copy-fp32-conversion` | UE8M0 到 FP32 原地复制，通过捕获的 copy_ 保留目标语义 | 不同存储、同步、无梯度；不按字节直接写入 FP32  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.gguf.distribution-version` | GGUF 导入路径与发行记录匹配时恢复真实版本，修复 N/A 比较错误 | HF5.16.1 / gguf0.19.0 / torch_musa2.7.1；不改变其它包和无法确认来源的情况。见 [GGUF 元数据验收](archive/TRANSFORMERS_MUSA_GGUF_METADATA_2026-10-10.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |


| ID | 实现与验收 | 边界 |
|---|---|---|
| `transformers.fp8.dynamic-block-musa` | 动态 E4M3 配合 FP32/UE8M0 block scales 的 MUSA 组合计算，保留激活量化和 bias 顺序 | 核心反向拒绝、bias-only 梯度；静态/MX/grouped 等仍委托。见 [FP8 block 修复](archive/TRANSFORMERS_MUSA_FP8_BLOCK_2026-10-10.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |


| ID | 实现与验收 | 边界 |
|---|---|---|
| `transformers.fp8.static-block-musa` | 静态激活尺度的 E4M3 block 组合实现，保留饱和与最后乘回尺度的顺序 | 独立于动态 ID；核心反向拒绝、bias-only 梯度；[静态验收](archive/TRANSFORMERS_MUSA_FP8_STATIC_2026-10-10.md)  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |


| ID | 实现与验收 | 边界 |
|---|---|---|
| `transformers.fp8.tensor-scale-musa` | 单权重尺度与逐 token 整行激活量化的 MUSA 组合 | 显式 activation_scale、其它格式与 provider 委托；[验收](archive/TRANSFORMERS_MUSA_FP8_TENSOR_2026-10-10.md)  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |

| `transformers.fp8.expert-forward-musa` | 候选补丁已撤回，未注册；原专家入口保持上游行为 | provider ImportError 被吞并、CPU 透传失效及梯度边界缺口；不计为适配通过。见 [复审](archive/TRANSFORMERS_MUSA_FP8_EXPERT_2026-10-10.md)。 |
| `transformers.fp8.expert-grouped-musa` | 候选补丁已撤回，未注册；原专家入口保持上游行为 | provider ImportError 被吞并、CPU 透传失效及梯度边界缺口；不计为适配通过。见 [复审](archive/TRANSFORMERS_MUSA_FP8_EXPERT_2026-10-10.md)。 |

| `torch.ops.silu.bf16-fp32-intermediates` | MUSA BF16 非原地 SiLU 使用原生 FP32 中间量后转回 BF16，保留原生 autograd | 仅 torch/torch_musa 2.7.1；inplace、其它 dtype/device、子类与非 strided 委托；CPU 非逐位一致。见 [SiLU 验收](archive/TORCH_MUSA_SILU_2026-10-11.md)。；本轮范围/边界见[RC5 UT 核查](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。 |

| `transformers.fp8.experts-block-musa` | 原生 FP8 专家注册表的动态 E4M3 block 组合路径；保留 grouped 排序、门控、sentinel 和输出归约 | 精确 HF5.16.1 / torch、torch_musa2.7.1 / kernels0.16.2；仅对齐 block；核心 backward 拒绝，路由权重梯度及其它格式委托；固定形状计算有 E×S 成本。见 [验收](archive/TRANSFORMERS_MUSA_FP8_EXPERT_BLOCK_2026-10-11.md)。  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |

FP8 动态 block、静态 block、tensor-scale 三个既有 ID 与专家 ID 共用原生 loader 来源判定，拒绝安装前已替换的公共 loader；126 项回归含真实 MUSA 输出/参数/梯度所有权验证通过。见 [所有权修复](archive/TRANSFORMERS_MUSA_FP8_LOADER_OWNERSHIP_2026-10-11.md)。

| `torch.ops.silu.fp16-fp32-intermediates` | MUSA FP16 非原地 SiLU 采用原生 FP32 中间计算，独立于 BF16 ID | 有限 FP16、前后向、布局、ONLY 与图回放通过；仍有少量舍入差异和额外开销。见 [FP16 验收](archive/TORCH_MUSA_SILU_FP16_2026-10-11.md)。；本轮范围/边界见[RC5 UT 核查](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。 |

| `transformers.fp8.explicit-musa-environment` | 显式 MUSA device_map 保留 FP8 量化请求，不将架构3.1当作NVIDIA SM门槛 | 保留 accelerate 与混合 offload 检查；原生MUSA自动/索引映射及真实CUDA别名已补齐；真实CUDA、CPU、未知映射及显式dequantize委托；[checkpoint验收](archive/TRANSFORMERS_MUSA_FP8_CHECKPOINT_2026-10-11.md)  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `transformers.fp8.parallel-plan-defaults` | 缺失expert override按恒等处理；Qwen3 MoE保留专家计划；避免重复scale后缀 | 保留已有映射及原字典，计划单测不代表多rank训练验收；[记录](archive/TRANSFORMERS_MUSA_FP8_CHECKPOINT_2026-10-11.md)  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |

`transformers.fp8.parallel-plan-defaults` 后续补齐已注册普通字典override的重复scale后缀保护；真实量化器两次更新结果一致，覆盖空override与样式映射，仍不代表DeepGEMM或多rank计算验收。见 [checkpoint记录](archive/TRANSFORMERS_MUSA_FP8_CHECKPOINT_2026-10-11.md)。

FP8加载与专家路径后续补齐小模型预量化checkpoint的CPU/disk offload验收：两个专家实现的卸载权重字节、logits和生成token一致，执行后各17个meta参数；未新增运行时ID。格式和存储边界见[checkpoint记录](archive/TRANSFORMERS_MUSA_FP8_CHECKPOINT_2026-10-11.md)。

| `transformers.fp8.offload-read-bytes` | Accelerate .dat FP8元数据按uint8读取后恢复真实dtype，保留全部payload位 | 五种当前FP8 dtype；标量/非连续来源、原错误与晚导入别名验证；[记录](archive/TRANSFORMERS_MUSA_FP8_DAT_2026-10-11.md)  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 2026-11-11：accelerate 门控由 ==1.12.0 放宽为 >=1.12,<1.15——1.15.0 上游原生恢复 FP8，属有据排除而非保守边界（1.12.0–1.14.0 offload.py 字节级一致；见[accelerate 门控扩展核查](archive/ACCELERATE_GATE_EXTENSION_2026-11-11.md)）。 |
| `transformers.fp8.offload-write-bytes` | 非空dense无梯度FP8按字节交给原生writer，成功后发布真实dtype索引 | 显式依赖同模块reader；不提供文件级事务，未改变其它dtype；[记录](archive/TRANSFORMERS_MUSA_FP8_DAT_2026-10-11.md)  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 2026-11-11：accelerate 门控由 ==1.12.0 放宽为 >=1.12,<1.15（随 reader；1.15.0 有据排除），见[accelerate 门控扩展核查](archive/ACCELERATE_GATE_EXTENSION_2026-11-11.md)。 |

| `torch.ops.ue8m0.to-fp32-conversion` | 同步dtype-only Tensor.to(FP32)的UE8M0解码；CPU原生解码后返回原MUSA设备 | 独立于编码/float ID；全部256编码、13组布局/重载及HF量化流程通过，捕获/异步/梯度等仍有边界；[记录](archive/TRANSFORMERS_MUSA_UE8M0_TO_FP32_2026-10-11.md)  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |

动态 block 线性层与专家路径已增加设备端 UE8M0 scale 精确解码；限定计算与图重放验证通过，MiniMax UE8M0 checkpoint 保存与新进程恢复已由后续布局补丁验证，见[本轮记录](archive/TRANSFORMERS_MUSA_FP8_UE8M0_COMPUTE_2026-10-12.md)。


| 新增 ID | 功能 | 验证边界 |
|---|---|---|
| `torch.ops.ue8m0.contiguous-bytes` | UE8M0 非连续 tensor 经设备端 uint8 复制恢复布局，无复制时保留原对象 | plain dense、无梯度；不适用格式保留原 MUSA 行为；[验收](archive/TRANSFORMERS_MUSA_UE8M0_LAYOUT_2026-10-12.md)  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `torch.ops.ue8m0.stack-bytes` | 同设备 UE8M0 scale 的原始字节堆叠 | list/tuple、无梯度、out=None；经已完成的 torch 别名边界安装  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |
| `torch.ops.ue8m0.cat-bytes` | 同设备 UE8M0 scale 的原始字节拼接 | 混合 dtype/device、out、子类、命名维度等委托；MiniMax 新进程恢复通过  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。 |


| 新增 ID | 功能 | 验证边界 |
|---|---|---|
| `transformers.asr.preserve-input-dict` | ASR 原生 preprocess 迭代开始时浅复制普通输入 dict，避免 pop 消耗调用方音频字段 | 保留数组/元数据引用、生成器协议和原生异常；dict 子类/自定义实现委托或不包装；[验收](archive/TRANSFORMERS_MUSA_ASR_INPUT_2026-10-12.md)  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。；远端 RC5 记录见[接口核查](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。 |

| 新增 ID | 功能 | 验证边界 |
|---|---|---|
| `torch.ops.sdpa.flash-head256-local-fa3` | 显式 Flash-only 的 MUSA head256 SDPA 调用本地 FA3，保留 GQA、scale 和 AMP | 无 mask/dropout，非 causal 或方阵 causal，正 scale；其它后端和确定性模式委托；[验收](archive/TRANSFORMERS_MUSA_SDPA_FUSED_ASSESSMENT_2026-10-12.md)  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。；远端 RC5 记录见[接口核查](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。 2026-10-26 门控与新镜像核查见 [MATE 0.2.8 / FA post2 核查](archive/MATE028_FA_POST2_RECHECK_2026-10-26.md)。 |
| 新增 ID | 功能 | 验证边界 |
|---|---|---|
| `transformers.loading.single-device-map-layers-boundary` | 在 modeling_layers 完成导入时通过真实 PreTrainedModel 别名应用原单设备 metadata finalizer | 补齐 framework-first 遗漏，不改变预算、no-split、实际放置；[验收](archive/TRANSFORMERS_MUSA_LOADING_BOUNDARY_2026-10-12.md)  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。；远端 RC5 记录见[接口核查](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。 |

| 新增 ID | 功能 | 验证边界 |
|---|---|---|
| `transformers.images.integer-normalization-values` | 原生 ImagesKwargs 的整数 mean/std 无损转 float，兼容普通归一化参数 | 仅普通整数及数值 list/tuple，范围±2^53；bool、非法值、自定义 schema 和其它字段保留原验证；[验收](archive/TRANSFORMERS_MUSA_IMAGE_NUMERIC_2026-10-12.md)  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。；远端 RC5 记录见[接口核查](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。 |

| 新增 ID | 功能 | 验证边界 |
|---|---|---|
| `transformers.loading.nested-buffer-work-queue` | HF 原生规划初始化队列保留嵌套直接 buffer，拒绝任何执行设备都放不下的非持久 buffer | 不改模型/预算/no-split；量化、共享、自定义遍历及既有dispatch等委托；[验收](archive/TRANSFORMERS_MUSA_BUFFER_PLANNING_2026-10-12.md)  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。；远端 RC5 记录见[接口核查](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。 2026-11-11：accelerate 门控由 ==1.12.0 放宽为 >=1.12,<1.16，见[accelerate 门控扩展核查](archive/ACCELERATE_GATE_EXTENSION_2026-11-11.md)。 |
| `transformers.loading.accelerate-buffer-work-queue` | Accelerate 自身初始化队列采用相同 buffer 补齐 | 保留原 dtype/special_dtypes 与 ties、BFS策略，不调用另一补丁私有状态  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。；远端 RC5 记录见[接口核查](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。 2026-11-11：accelerate 门控由 ==1.12.0 放宽为 >=1.12,<1.16，见[accelerate 门控扩展核查](archive/ACCELERATE_GATE_EXTENSION_2026-11-11.md)。 |
| `transformers.loading.accelerate-bool-storage-size` | torch.bool 按实际1字节而非1/8字节计数 | 其它dtype和packed INT2/INT4委托；公共utils别名/卸载/第三方后写验证  本轮门控及验证见[2.9 镜像核查](archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)。；远端 RC5 记录见[接口核查](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。 2026-11-11：accelerate 门控由 ==1.12.0 放宽为 >=1.12,<1.16，见[accelerate 门控扩展核查](archive/ACCELERATE_GATE_EXTENSION_2026-11-11.md)。 |

## 2026-10-19 Core 源码 checkout 的版本识别修复

`megatron.dist-ckpt.no-fork-writer` 的范围没有放宽。对照
`megatron/core/dist_checkpointing/strategies/filesystem_async.py` 的目标与调度调用方：

| 版本 / commit | 目标及调用关系 | 决策 |
|---|---|---|
| core_v0.16.1 / `55ac7082517c3878ae653c07c09c534b8aed49f6` | 调度 `write_preloaded_data_multiproc`；内部创建 `mp.get_context("fork")` | 仍适用旧补丁 |
| core_v0.17.0 / `9539a12e1b04a68423f57b3eb41d6125161dca24` | 改为 `write_preloaded_data_multithread`，旧方法移除 | 保持 `<0.17` 排除边界，包括 0.17.0rc0 |
| core_v0.19.0 / 当前源码 0.19.1 / `5be9626709af2722333bf54797c954c09edeada3` | 仍使用多线程方法 | 不能应用旧多进程写入补丁 |

当前 Python 3.10.12 / torch·torch_musa 2.9.0.post1 环境通过源码目录导入 Core，
没有 `megatron-core` 发行元数据；原门控将未知版本放行，导致旧补丁解析已移除目标。
版本门控现在仅在发行元数据缺失时读取已加载的 `megatron.core.__version__`
（实际为 `0.19.1+5be962670`），在解析目标之前给出带来源的 `skipped` 原因。
该规则复用既有发行名到模块名映射；未改 registry/import watcher、未导入框架探测版本，
也未修改 Megatron 源码或伪造发行元数据。详见[运行时版本来源](versioning.md#运行时版本来源)。

验证：`tests/test_version_gates.py` 覆盖旧范围成功、新范围拒绝且不解析缺失目标、
真实缺失目标仍报错、发行元数据优先、无惰性导入、无版本缓存及 Hook 拒绝；
同时运行 engine、lifecycle、activation、Python 兼容与镜像门控回归，共 **154 passed**，无失败/跳过。
使用 `TRAINING_MUSA_ADAPTOR_AUTOLOAD=1`，不设置 ONLY/DISABLE，真实
`import torch; import pretrain_gpt` 已通过，该 ID 正确 `skipped`。
这是导入与门控验证，未运行训练或 checkpoint 保存/恢复。

## 2026-10-19 TE2.13 factory 布局与 Trainer TorchScript 修复

`run_qwen3_5_9b_full_sft.sh` 的 Trainer 入口导入 `swift.pipelines` 时，会经
PEFT/TE 与 `swift.sequence_parallel.zigzag_ring_attn` 编译 `get_half_lse`。
TE2.13 的 `torch.empty` 是含 `*args, **kwargs` 的 Python 包装；补丁原先依赖
`transformer_engine/musa/` 目录且只接受该模块名，在新布局上错误跳过。

源码比较：

| 来源 | 位置与结果 |
|---|---|
| MUSA TE2.0 `651a47b75ebaf095c1552be402351d7757146178` | `transformer_engine/musa/__init__.py::patch_after_import_torch` |
| MUSA TE2.13 `213a232e768165fc65923f888f36ba53681361b4` | 包装迁入 `transformer_engine/__init__.py`；七个 `patched_tensor/zeros/ones/empty/rand/arange/empty_like` 函数与旧版 AST 一致，仍捕获 `original_<name>` |
| PyTorch v2.7.1 与安装的 2.9.0.post1 | `torch/jit/_builtins.py::_get_builtin_table` / `_find_builtin` 签名和函数 AST 一致 |

修复保留原 ID 和 TE 根包导入边界，独立检查两种已核对的源码布局；不再用旧
mem-monitor 目录是否存在决定 TorchScript 修复。仅在源码探针明确为 True 时安装，
编译时仍核对确切模块名、闭包和最终 ATen factory 身份，再临时注册编译器 builtin。
未知源码、无对应包装、非 ATen 闭包继续拒绝；现有第三方 builtin 映射不覆盖，编译异常
清理与 script 撤销仍按身份判断。eager 工厂始终保留，不关闭 JIT，不改写 ms-swift 或 TE。
其他 TE2.0 补丁的门控与旧 utils/mem-monitor 探针未放宽。

验证环境：Python 3.10.12、torch/torch_musa 2.9.0.post1、torchada 0.1.97、
TransformerEngine 2.13.0+213a232e、Transformers 5.16.1、ms-swift 4.5.3、MTT S5000。
修复前真实 `import train_sft` 复现 `patched_empty` 的 NotSupportedError，新增根布局
回归失败而旧布局通过；修复后真实 SFT 导入成功，`get_half_lse` 仍为 ScriptFunction，
图含 `aten::empty`，前/后半段的 MUSA 切片数值及梯度均与独立索引参考完全相等。
同时确认 eager `torch.empty(device="cuda")` 仍分配 MUSA tensor。

测试入口：[TE 工厂与生命周期测试](../tests/test_transformer_engine.py)、
[真实 ms-swift SFT 导入测试](../tests/test_ms_swift_qwen.py)；使用小张量验证，不加载 9B
模型、不下载数据、不执行完整 SFT。目标回归 **146 passed / 2 deselected**；独立真实 SFT 导入与 helper 设备回归 **1 passed**，
当时独立入口 `train_sft.py --help` 退出 0。9B 脚本现已使用官方 Trainer CLI，
正常退出清理由[入口清理补丁](archive/SWIFT_CLI_CLEANUP_2026-10-21.md)处理。
相关记录在 `/tmp/tma-te213-*.log`。
旧 utils 的合成单元测试显式模拟旧源码探针，避免依赖当前 2.13 wheel 已移除的目录。

## 2026-10-20 RC5 UT 接口核查

[版本范围、源码对照、依赖导入修复及未通过项](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。
本轮只调整记录中列出的非 FP8 gate；历史逐项验收仍保留其原版本和日期。
`>=2.7.1,<2.10` 是选定 Python/API 契约的核查范围，不代表全部补丁、全部负载或 2.8 设备验收。

| ID | 本轮变化及边界 |
|---|---|
| `deepspeed.fused-adam.local-musa-apex.vendor-builder` | 补齐厂商 `deepspeed.ops.op_builder.musa.fused_adam:FusedAdamBuilder.load` 实际覆盖入口；复用原 Apex 绑定，保持 optimizer/state 与错误传播；DS >=0.19.3,<0.20 / Torch、MUSA >=2.7.1,<2.9.1,!=2.8.* / Apex0.1；与 `deepspeed.fused-adam.musa-builder-apex` 保留为同目标兼容 ID，共用已审计 gate 和 factory；原新进程 checkpoint 回归证据见记录。本轮范围/边界见[RC5 UT 核查](archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。 |


### FA2 native MUSA 探针

`transformers.flash-attn-2.probe.native-musa` 仅补齐设备类型判断；不导入 FA2 kernel，
不改写 CUDA 可用性，也不绕过 integration 层现有的 API 完整性检查。
源码核查使用相邻 Transformers checkout 的以下发行提交，核对
`utils/import_utils.py:is_flash_attn_2_available` 和 `utils/__init__.py` 的按值导出：

| 版本 | commit | 判断及范围理由 |
|---|---|---|
| 5.15.1 | `550d7b3834670483a4df436541272c055dc364bf` | 同样缺 MUSA；本补丁保守从项目已审计的 5.16 基线开始 |
| 5.16.0 | `93d1bcfbd2af5798e2f66bf7955e31a537902b64` | 仅 CUDA/MLU；纳入 |
| 5.16.1 | `93c8b7b485963a10800c91f55304db6be211c2bd` | 同上；当前设备验证版本 |
| 5.17.0 | `856157a2f3e9594954310df18fdccc31ffddebe9` | 仍缺 MUSA；Hub fallback 的版本选择有变化，保留调用原函数处理 |
| 5.18.0 | `a906d3c4b65095f2308b6a6a193e934d03b8eb5d` | 上游加入 MUSA；补丁退出 |
| 5.19.0 | `c4c4605f961877852b89b97478536bb3a26b6fd1` | 保留上游修复；不应用 |

自动加载默认关闭，且首次调用探针才可能导入 Torch。必须在取得探针引用前启用 adaptor：

```bash
python3 -c "import training_musa_adaptor as tma; tma.install(); from transformers.utils import is_flash_attn_2_available; print(is_flash_attn_2_available())"
# 或使用已开启的 Torch 自动加载入口，先导入 Torch：
TRAINING_MUSA_ADAPTOR_AUTOLOAD=1 python3 -c "import torch; from transformers.utils import is_flash_attn_2_available; print(is_flash_attn_2_available())"
```

仅设置自动加载变量、不提前导入 Torch，不能保证调用方已取得的原函数引用得到替换。
当前验证栈为 Transformers 5.16.1、Torch/MUSA 2.9.0.post1、flash-attn 2.8.3.post1；
对应测试见 [test_flash_attention_probes.py](../tests/test_flash_attention_probes.py)，覆盖包缺失、
FA4 同名空间、旧/非法版本、非 MUSA 透传、fallback、缓存与三种启用顺序。
本条不新增 FlashAttention 数值或性能验收声明。
