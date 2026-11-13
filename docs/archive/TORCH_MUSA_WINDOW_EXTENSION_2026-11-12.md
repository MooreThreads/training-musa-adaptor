# torch_musa 版本窗口放宽与 TE hash 解耦（2026-11-12）

## 0. 环境与任务来源

| 项 | 值 |
|---|---|
| 设备 | 8× MUSA（MTT S5000 80GiB）；本轮 CI 侧 CPU 排除 `0,1,32,33,64,65,96,97` |
| 软件 | Linux 5.15；Python 3.12.13；pytest 7.2.2 |
| 栈 | torch 2.9.0.post1（build 树 `/home/pytorch`）；torch_musa 2.9.0.post1（build 树 `/home/torch_musa`）；torchvision 0.22.1+6b25dcc（CUDA 构建，无 MUSA 后端）；torchada 0.1.105；transformer-engine 2.13.0+2f2df9fb；transformers 5.16.1；accelerate 1.15.0；megatron-core 0.19.2；deepspeed 0.19.7 |

任务（用户指示，2026-11-12）：torch_musa 与 transformer_engine 由同事维护、频繁更新
（TE 经常改包但不更新版本号）。torch_musa 的 version-gate 直接放宽到
`">=2.7.1,<2.10.0"`；TE 的 version-gate 不与 git-hash 绑定。这两个包的 gate 规则按
例外处理，不按外部开源包的流程逐发行 tag 严格校准。

据此声明：`<2.10.0` 与 TE `<2.14` 是**有说明的保守核查边界**——未获取源码的后续版本
记为未核实，**不是已证实的兼容承诺，也不是已证实的不兼容点**（AGENTS §6.3）。
本机已核实的版本仍只有 torch_musa 2.7.1 / 2.9.0.post1 与 TE 2.13.0 系列各 build
（651a47b7 / 213a232e / 4d33acc2 / 2f2df9fb）。

## 1. 变更范围（census）

diff 触及 **142 处** `torch_musa` gate 字符串，**下界逐一保留**
（`>=2.7.1`×102、`>=2.9.0`×38、`>=2.7.0`×1、`>=2.7`×1），仅上界统一到 `<2.10.0` 族。
放宽后 src 全量存量（`grep -o 'torch_musa ?[<>=][^",]*'`，含无空格拼写）：

| gate 字符串 | 数量 | 说明 |
|---|---|---|
| `torch_musa >=2.7.1,<2.10.0` | 101 | 主形态 |
| `torch_musa >=2.9.0,<2.10.0` | 38 | 主形态（原下界 2.9.0） |
| `torch_musa>=2.9.0,<2.10.0` | 14 | 无空格拼写（语义同上） |
| `torch_musa >=2.7.1,<2.10` | 6 | 无 `.0` 拼写（PEP 440 零填充等价，position_embeddings/model_shapes/torch-silu） |
| `torch_musa >=2.7.0,<2.10.0` | 1 | megatron_bridge/qwen3_vl_rope.py |
| `torch_musa >=2.7,<2.10.0` | 1 | megatron/frozen_linear.py |
| `torch_musa >=2.9,<2.10` | 1 | megatron/frozen_linear.py（无 `.0` 拼写） |
| 小计放宽 | **162** | |

保留窄组 **18 处**（未放宽，理由是上界编码**补丁适用性/精确审计**，不是未核查维护边界；
按 AGENTS §6.3“按契约破坏/目标移除/补丁不再适用确定排除边界”，不属本轮决策可放宽对象）：

| gate 字符串 | 数量 | 位置与理由 |
|---|---|---|
| `torch_musa >=2.7.1,<2.7.2` | 13 | 2.7.1 行缺陷修复的适用性边界：upstream 记录目标为 2.7.1 特有（如 `torch.ops.sdpa.half-bool-mask` upstream="torch_musa 2.7.1 SDPA"）。其中与外部包窄 gate 并列的（export.py、distributed.py、audio_quantization.py、dtensor_compat.py、model_shapes.py:1016 均带 `torch >=2.7.1,<2.7.2`/`>=2.7,<2.8`，torch gate 本轮不动）单独放宽 torch_musa 无行为意义且会错误表述审计窗口；单列的（triton.py:46/:214、model_initialization.py:303/:439、model_shapes.py:85、megatron/moe.py:340、ops.py:456/:490）其目标本身即 2.7.1 行特有 |
| `torch_musa ==2.9.0.post1` | 4 | 单精确 build 审计：tls.py（与 `torch ==2.9.0.post1` 并列）、triton_bench.py:98（与 `triton ==3.2.0` 并列）、triton.py:61、megatron/moe_host_ready.py:75（与 `megatron-core ==0.19.2` 并列） |
| `torch_musa >=2.7,<2.8` | 1 | ops.py:32 SDPA（`_TORCH_MUSA_GATE`），2.7 行 SDPA 缺陷组；窄/宽分组由 test_torch_ops.py `admits_2_8` 参数化显式断言 |

原 `!=2.8.*` 排除（ops.py 等）随放宽取消：torch_musa 无 2.8 发行线（ops.py 头注）；
未来若出现 2.8.x，按上述声明维护边界放行。拼写变体（无空格/无 `.0`）语义等价
（PEP 440 零填充），本轮不做统一改写（避免无关 churn，§5.1）。

## 2. TE hash 解耦与变体退役

src/training_musa_adaptor/patches/transformer_engine.py 本轮 diff（3 处）：

1. 基础 `te.musa.runtime-state-probes` gate：
   `transformer-engine==2.13.0+213a232e` → `>=2.13,<2.14`；
   `torch_musa>=2.9.0,<2.9.1` → `>=2.9.0,<2.10.0`（companion `torch>=2.9.0,<2.9.1`
   不变）。upstream 字段改记：厂商 TE 在 2.13.0 下同号重建、不更新版本号，gate 跟踪
   已审计的 2.13 发行线而非 build hash（与 autocast 同策略）；已审计 build
   651a47b7（musa/__init__.py）+ 213a232e/4d33acc2（root `__init__.py`，自 1fa7f46e
   未变，均先 import pytorch 再调 `patch_after_import_torch`）含相同三个查询 clobber；
   已装机 2.13.0+2f2df9fb 移除了 root clobber，工厂在该 build 上经活源码/身份探针
   **主动拒绝**（decline），原生查询自答真值——工厂活探针即逐 build 适用性证明；
   `<2.14` 为保守核查边界（2.14 源码未获取），非已证实不兼容。
2. 删除整个 `te.musa.runtime-state-probes.te2134d33` 变体注册块（含
   `from dataclasses import replace` import）。**配置影响**：`TRAINING_MUSA_ADAPTOR_ONLY` /
   `TRAINING_MUSA_ADAPTOR_DISABLE` 列表中仍写旧变体 ID 的部署将按未知 ID 报错，需改用
   基础 ID `te.musa.runtime-state-probes`。
3. `te.musa.autocast-dtype.te2134d33`：torch_musa gate `>=2.9.0,<2.9.1` →
   `>=2.9.0,<2.10.0`（TE gate `>=2.13,<2.14` 为前一轮
   [TE 门控扩展核查](TE_AUTOCAST_GATE_EXTENSION_2026-11-12.md)所设，本轮不动）。

## 3. 门控探针矩阵

脚本 runs/torch_musa_window_extension_20261112/probe_gates.py，输出 probe_gates.log，
88 格全绿（末行 `all asserted probe cells match the widened window`）。关键格：

- torch_musa 窗口内部（2.7.1、2.9.0.post1 及同基后缀）放行；低于下界拒绝；
  上界线整条拒绝：2.10.0rc1 / 2.10.0.dev1 / 2.10.0.post1 均 decline
  （packaging 预发布规则：上界同基时整条预发布线被拒）。
- TE `>=2.13,<2.14`（两种发行名拼写各探一组）：2.12.0 / 2.12.9+vendor 拒；
  2.13.0、2.13.0+2f2df9fb、2.13.0+deadbeef、2.13.5+abc123、2.13.9 放行
  ——**hash 解耦证明**：任意 `+hash` 后缀不再影响裁决；2.14.0rc1 / 2.14.0 / 2.15.0 拒；
  2.13.0rc1 / 2.13.0.dev1 拒（下界预发布规则）。
- 合并后 companion `torch>=2.9.0,<2.9.1`：2.8.0 拒、2.9.0.post1 放行、2.9.1 拒
  （未随本轮放宽——torch 为外部开源包规则）。

## 4. 测试同步（58 文件）与 broadcast_mask 修复

58 个被编辑测试文件 = gate 同步 parametrize 行更新（torch-musa 2.9.1 拒→放等）。
两处结构性修改：

- tests/test_torch_ops.py 门控组参数化增加 `admits_2_8` 维度：SDPA/scatter 三条保持
  `("torch_musa >=2.7,<2.8",), False`（审计窄界），sampler 改
  `("torch_musa >=2.7,<2.10.0",), True`；统一断言
  `spec.contains("2.8.0") is admits_2_8` 且 `not spec.contains("2.10.0")`。
- tests/test_torch_ops.py:610 broadcast_mask 组：`("2.7.1","2.9.1",False)` → `True`
  （musa 子句放宽后 2.9.1 放行；同表 `("2.9.1","2.7.1",False)` 保持拒绝——那是
  torch 子句上界所致，注释已写明分工）。修复后单文件复跑
  `35 passed in 1.58s`（broadcast_mask_rerun.log，exit 0）。

58 文件首跑（targeted_regression.log）19 failed = 12 条 broadcast_mask 组
（parametrize 期望未同步，本轮回归，上述修复）+ 7 条 test_torch_cuda.py 污染失败
（既有问题，见 §5）。

### 4.1 第二波：全量 sweep 暴露的 5 条失败（4+1）与修复

首轮全量 sweep（unit_full_after_fix.log，1933.73s）在 58 文件复跑与 lint 全绿之后
暴露 5 条失败（4713 passed / 75 skipped / 5 failed；上午基线 4704 / 75 / 0——
collected 较基线 +14，为 58 文件同步引入的参数化行变化）：

1. **4 条 `[torch-musa-2.8.0]` 拒绝用例**：test_fp8_experts.py::test_gate_rejection、
   test_fp8_loading.py::test_version_gate_rejection×2（index 0/1）、
   test_gguf_metadata.py::test_outside_stack_declines_before_factory，均为
   `assert 'applied' == 'skipped'`。定性：**本轮放宽引出的期望未同步**（与
   broadcast_mask 同类，按 §5.3 第 2 条当自己回归修复根因并重跑）——三个补丁文件的
   torch_musa gate 现为 `>=2.7.1,<2.10.0`（fp8_block.py:331/350/373/630、
   fp8_loading.py:139/152、gguf_metadata.py:58），旧窗口靠 `!=2.8.*` 排除的 2.8.0
   在新窗口内放行，而这三处拒绝矩阵仍以 2.8.0 作窗口外样本。这 3 个测试文件不在
   58 文件同步集内：同步扫描按 gate 字符串与 2.9.1 期望行定位文件，未覆盖以
   “2.8.0 排除样本”编码的矩阵行。修复：torch-musa 拒绝样本
   `("torch-musa","2.8.0")` → `("torch-musa","2.10.0")`（镜像 test_sdpa_flash256.py
   已通过的 `[torch-musa-2.10.0]` 行）。不动项：各文件 `("torch","2.8.0")` 行保留
   ——torch gate 未放宽，2.8.0 对 torch 仍真实拒绝；test_image_codecs.py:257 的
   `("torch-musa","2.8.0",False)` 亦保留——该补丁 torch_musa 下界为 2.9.0，
   2.8.0 真实拒绝（sweep 中该文件本就全绿）。契约不变：仍断言窗口外版本
   skipped/declined、工厂未执行、目标未被改写。
2. **1 条 test_ledger.py::test_documented_patch_ids_cover_the_registry**：
   `duplicate patch IDs in the ledger`（首列 ID 行 425 vs 唯一 424）。根因是本轮
   台账新节（“2026-11-12 torch_musa 版本窗口放宽与 TE hash 解耦”）的 autocast 行以
   `te.musa.autocast-dtype.te2134d33` 裸 ID 作首列，与逐 ID 表同 ID 行重复命中
   `^\| \`ID\` \|` 解析。修复：该行首列改为注记形式
   `te.musa.autocast-dtype.te2134d33`（torch_musa 子句放宽）——同节
   runtime-state-probes 合并行与 2026-10-30 节退役行的既有注记惯例；逐 ID 表仍为
   该 ID 的唯一规范行，台账语义不变。

本轮测试编辑面合计 61 个文件（58 + 本节 3）。修复后验证：5 文件定向复跑（3 个修复
文件 + 台账 + test_image_codecs.py 兼作 black/isort 重排后验证）
**773 passed / 9 skipped（FP8 硬件既有 skip）/ 0 failed，8.27s**
（targeted_second_wave_fix.log）；lint 复跑 exit 0（lint_second_wave_fix.log）；
test_image_codecs.py 单文件复跑 87 passed 6.98s（image_codecs_solo_after_reformat.log）。
第二次全量 sweep 见 §6。

## 5. 连带失败调查：torchvision/torch_musa 导入顺序污染（既有问题）

### 5.1 现象与第一阶段（contam_probe.py）

7 条失败全在 tests/test_torch_cuda.py：
test_native_fallback_real_cuda_spellings(:435)、test_tensor_type_reports_cuda_names(:1608)、
test_fp32_matmul_follows_the_standard_tf32_switch(:1641)、
test_real_subclass_transfer_preserves_memory_format(:1688)、
test_torchada_device_string_rewriting(:1710)、test_torchada_tensor_transfer_helpers(:1722)、
test_tensor_musa_same_device_transfer_is_no_copy(:1844)。单文件运行 96 passed
（torch_cuda_solo.log）——毒物来自更早的其他文件。

contam_probe.py 在首条失败处打点：torchada / megatron / transformer_engine 均不在
sys.modules（排除三方嫌疑）；失败位于 `torch.zeros(2, device="musa")` 之下——张量
物化到 **CUDA dispatch key**，`aten::zero_` 抛 NotImplementedError；kernel 表显示
PrivateUse1 的 zero_ kernel **已注册**
（`/home/torch_musa/build/torch_musa_codegen/ATen/RegisterMUSA.cpp:28512`）。

### 5.2 第二阶段：逐测试 canary（canary_probe.py）

每个测试边界（logstart）执行 `torch.zeros(2, device="musa")` canary，首次破裂即退出
会话。插件只在 torch+torch_musa 已驻留时激活，绝不自行 import。prefix-40 运行
（canary_prefix.log）：127 passed/3 skipped 后，canary 在
tests/test_deepspeed.py::test_zero_warmup_preserves_counter_groups_and_decay[-1-True]
首测边界即 BROKEN（45.00s，pytest.exit）——毒化早于该测试。

### 5.3 第三阶段：锚点全跑二分（canary_follow.py）

CLI 首位放置锚点模块（收集期导入真实 torch+torch_musa，使 canary 从第一个测试边界
即激活）：7 文件前缀（te_runtime_smoke + accelerate_ddp … deepspeed）全跑绿
（bisect2：177 passed/2 skipped 174.37s）；较早的半区全跑亦绿
（bisect1：130 passed/2 skipped 47.97s）。结论：**测试执行期无毒**；毒化发生在
**收集期模块级导入**。

### 5.4 第四阶段：collect-only 探针（canary_collect.py）与二分收敛

`--collect-only` 下 sessionfinish 自行 import torch_musa + zeros canary（无测试运行，
安全）。prefix-40 收集即 BROKEN（1144 collected 6.51s，canary_collect40.log）。
二分链（前台 collect 探针）：A(#1-24) 破 → B1(#1-16) 绿 → B2(#1-7+17-24) 破 →
C1(#1-7+17-20) 绿 → C2(#1-7+21-24) 破 → D1(#1-7+21-22) 破 → D2(#1-7+23-24) 绿 →
**E1(#1-7+test_image_codecs.py) 破** → E2(#1-7+test_image_version_gates.py) 绿。
元凶：tests/test_image_codecs.py 的**模块级 torchvision 导入**（tests/ 中唯一）。

### 5.5 纯库级最小复现（四个变体）

| 变体 | 顺序 | 结果 |
|---|---|---|
| A | `import torchvision.io.image` → `import torch_musa` | BROKEN |
| B | `import torch_musa` → `import torchvision` | OK（canary device=musa:0） |
| C | 裸 `import torchvision` → `import torch_musa` | BROKEN |
| D | 仅 `import PIL` → `import torch_musa` | OK |

结论：torchvision（本机为 CUDA 构建 0.22.1+6b25dcc）先于 torch_musa 导入即破坏
torch_musa 随后的 PrivateUse1 设备注册（'musa' 张量落 CUDA dispatch key）；PIL 无辜；
与 adaptor 补丁无关（复现脚本不导入本包）。

### 5.6 上午全量绿与子集破的差异解释

上午全量 `pytest tests`（4704 passed/75 skipped/0 failed，1940.15s）绿：pytest 按文件
名字母序收集，tests/test_cuda_graphs.py:19-20 模块级
`pytest.importorskip("torch")` / `("torch_musa")` 在收集期执行（'c' < 'i'），
torch_musa 先于 test_image_codecs.py 的 torchvision 驻留 → 顺序 B → 绿。
本轮只跑 58 个编辑文件的 CLI 列表不含 test_cuda_graphs.py / test_frozen_linear.py
（后者 torch_musa import 在 DEVICE_SCRIPT 子进程字符串内，非收集期）→ 顺序 A → 毒化。
smoke 文件默认不被收集（无 python_files 覆盖，上午日志无 smoke test ID）。

### 5.7 §5.3 定性与处置

定性：**既有问题（厂商栈 import-order 危害），非本轮回归**——本轮 test_image_codecs.py
diff 仅 1 行 parametrize（torch-musa 2.9.1 False→True），模块级 import 未改；由
“只跑编辑过的 58 文件”这一选择暴露。对生产的同样警示：用户代码若在 torch_musa 之前
import torchvision（CUDA 构建），将同样破坏 MUSA 设备注册。不修改厂商栈；修复限于本
仓库测试收集路径。

### 5.8 修复与验证

tests/test_image_codecs.py 模块级在 torchvision 之前 try-import torch_musa
（ImportError 时 `torch_musa = None`——无 MUSA 栈环境仅失去顺序保护，本文件测试均为
CPU 契约；后续 import 加 `# noqa: E402`）。安全性依据：tests/ 中零条 in-process
`torch_musa not in sys.modules` 断言（grep 空）；全量收集时 test_cuda_graphs.py 已更早
导入 torch_musa，全量行为不变；修复目标只是“任意只含本文件的子集也保持顺序 B”。

修复后 collect-only 探针双绿：
collect_probe_single_after_fix.log（87 collected 6.19s，canary OK）、
collect_probe_pfx40_after_fix.log（1144 collected 8.11s，canary OK device=musa:0）。

次要未决（良性，不阻塞）：绿 run 中 torch_musa 于 reg-test → deepspeed warmup 窗口
进入 sys.modules 的确切导入者（test_deepspeed.py 自身无直接 import，系测试体传递性
导入）；无 laziness 断言受影响。

## 6. 验收复跑

| 验证 | 命令（节选） | 结果 |
|---|---|---|
| 门控探针矩阵 | `python3 runs/torch_musa_window_extension_20261112/probe_gates.py` | 88 格全绿，exit 0 |
| 点名硬件用例 | TMA_RUN_INTEGRATION=1 下点名 2 条 | 2 passed 88.50s（hardware_named_pair.log） |
| broadcast_mask 单文件 | `pytest -q tests/test_torch_ops.py`（filter） | 35 passed 1.58s，exit 0 |
| 修复后 collect 探针 | `-p canary_collect --collect-only`（单文件 / prefix-40） | 87 / 1144 collected，canary 均 OK |
| 58 文件复跑 | 线程约束 env + `pytest -q $(cat /tmp/edited_tests.txt)` | **2333 passed / 16 skipped / 0 failed**，917.86s（rerun58_after_fix.log，exit 0） |
| 全量 sweep（首轮） | `bash scripts/ci/unit-tests.sh`（不加 TMA_UT_THREADS） | **5 failed / 4713 passed / 75 skipped / 28 warnings，1933.73s**（unit_full_after_fix.log；上午基线 4704/75/0，1940.15s）。5 条失败为 §4.1 第二波同步项，修复后定向复跑绿 |
| 全量 sweep（第二轮） | 同上 | **4718 passed / 75 skipped / 28 warnings / 0 failed，1941.95s**（unit_full_after_fix2.log，exit 0；首轮 4713+5 全数转绿，skip 持平；较上午基线 +14 为 58 文件同步的参数化行变化） |
| lint | `bash scripts/ci/lint.sh` | ruff + black + isort + mypy（130 files）+ check_docs（172 files / 17 examples）全部通过，exit 0（lint_after_fix.log） |

lint 过程记录：首轮 lint.sh 在 ruff "All checks passed!" 后**静默退出 1**——`black
--check --quiet` 失败不打印（--quiet 抑制非错误输出），元凶是
test_image_codecs.py 新加的 `# noqa: E402` 使 patch import 行超 88 列。black 要把
noqa 放多行 import 尾行、isort 要放首行，按 isort 首行形式解决（对多行语句的 E402
抑制首行即规范位置；首行 <88 列后 black 不再改写），black/isort/ruff 三方复验通过。
该重排仅改 import 折行，模块导入顺序与语义不变；重排后单文件复跑见下表。

| 复验 | 结果 |
|---|---|
| test_image_codecs.py 单文件（black/isort 重排后） | **87 passed，6.98s**，exit 0（image_codecs_solo_after_reformat.log） |
| 第二波 5 文件定向复跑（3 个拒绝样本修复 + 台账 + 上行单文件） | **773 passed / 9 skipped（FP8 硬件既有）/ 0 failed**，8.27s（targeted_second_wave_fix.log） |
| lint 第二轮（第二波修复后） | exit 0：ruff + black + isort + mypy（130 files）+ check_docs（172 files / 17 examples）（lint_second_wave_fix.log） |

## 7. 未完成验收与限制

- `<2.10.0` / TE `<2.14` 为维护决策下的保守核查边界：窗口内未获取源码的版本
  （含假想的 torch_musa 2.8.x、TE 2.13.x 任意 hash build）**未逐版本源码审计**，
  仅有门控行为（packaging 规则）与工厂活探针（TE）保障；不写成整个区间的兼容承诺。
- 上界调整仅及 torch_musa / TE；companion torch gate（如 `torch >=2.9.0,<2.9.1`）
  与其他外部开源包 gate 未动。
- import-order 污染为厂商栈既有问题：本仓库修复只保证测试收集路径；生产用户代码的
  torchvision→torch_musa 顺序风险未（也无法在本仓库内）修复。
- 次要未决见 §5.8 末。
