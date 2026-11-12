# ms-swift 版本门控扩展 v4.0.0–v4.6.0 与 torch/torch_musa 门控移除（2026-11-11）

对应台账条目：[补丁台账 2026-11-11 节](../PATCH_LEDGER.md)。本记录是
AGENTS §6"version_gates 必做核查"要求的源码对照存档，覆盖 5 个 ms-swift 补丁
ID：`ms-swift.safe-ddp.host-barrier-proxy`、`ms-swift.safe-ddp.host-barrier-context`、
`ms-swift.{sft,pt,rlhf}.cli-mccl-cleanup`。

## 0. 结论

- 5 个 ID 的 version_gates 由 `("ms-swift >=4.5.0,<4.5.4", "torch >=2.9.0,<2.9.1",
  "torch_musa >=2.9.0,<2.9.1")` 改为 `("ms-swift >=4.0.0,<4.6.1",)`。
- 下界 `>=4.0.0`：契约首次成立（`swift.pipelines.train` 入口 + CLI 模块体调用路由 +
  torch_utils 契约 + safe_ddp_context 调用方全部落在 rebind 前缀内）。
- 上界 `<4.6.1`：v4.6.0 已逐函数审计并纳入；其后 4.6.x 未获取源码，采用有说明的
  **保守核查边界，不是已证实的不兼容点**。
- v3.x 排除依据是**调用方拓扑**（swift.llm.\*/swift.megatron.\* 在 rebind 前缀外，
  stale from-import 保住未包装上下文）与 `swift.pipelines` 不存在；v3.9.3–v3.12.6
  的目标函数 AST 与 v4 相同，**不是**函数契约差异。v3.0.0 另缺契约本身。
- torch/torch_musa 门控移除：补丁行为由运行时探针（初始化状态、MCCL 后端、
  torch.musa 可用性、两种 ProcessGroup timeout API 形态）决定，不依赖发行版版本；
  cli_cleanup 保留 ms-swift/torch/torch-musa 发行版存在性检查。**源码审计范围 ≠
  硬件验证范围**：硬件验收仍绑定 torch/torch_musa 2.9.0.post1 栈。

## 1. 核查对象与方法

- **核查对象**：外部官方开源仓库 `modelscope/ms-swift`（adaptor 的适配目标），
  不是任何 vendor fork。
- **获取方式**：GitHub codeload 固定 tag tarball
  （`https://codeload.github.com/modelscope/ms-swift/tar.gz/refs/tags/<tag>`），
  提取树放任务临时目录 `/tmp/msw-audit/src/<tag>/`（--strip-components 后 tag
  目录即仓库根）；tag→SHA 映射取自官方 GitHub API `/repos/modelscope/ms-swift/tags`
  响应（存档 tags1/tags2.json，共 140 个 tag，与本轮 29 个 tag 全部吻合）。
- **不可信数据处理**：下载与提取树按不受信数据对待；读取它们的 Python 一律
  `python3 -I`（隔离 sys.path/环境），AST 比对脚本独立放在审计目录外，只
  `ast.parse`/`ast.dump`，不执行树内任何代码。
- **留存溯源**：12 个 tarball 的 sha256 见 §1.1；更早一批（17 个 tag）的 tarball
  提取后已清理，审计产物为提取树与本记录；SHA 锚定到官方 commit，可按固定 URL
  重新下载复核。
- **AST 比对**：`md5(ast.dump(node))[:8]`（Python 3.12，同解释器内可比）。
  本文函数级哈希全部于 2026-11-11 会话对全部 29 棵提取树统一重推导，非抽样。
- **本机安装交叉验证**：已安装 ms-swift 的 `swift/utils/torch_utils.py`
  md5 = `1f5621836ef0feb01b894f98d80e58bc`，对应 §2 的 v4.4.3–v4.5.3 整文件组
  → 本机安装为 4.4.3–4.5.3 行（发行元数据报告 4.5.3，一致）。

### 1.1 留存 tarball sha256

```
892b3b42f5b882fcfa310037330b3b2dc7ce7d69e1118e760b4a681b268e1df7  ms-swift-v3.10.0.tar.gz
8b31cad643926ff36565d106c07dda84850f6b7c7fab94c321795a219c987073  ms-swift-v3.12.6.tar.gz
6504f5a0f47d077b30861e0a779e0183ecf6e1de4e5a8c9eb034066ce25fef0d  ms-swift-v4.3.2.tar.gz
a04b1122bdff5f4816bb42c12ac37ec649786bada2dda7e589ee0f4cda42d58d  ms-swift-v4.4.0.tar.gz
e3e287d93175880c6e601b5ae5982ce4f6d59e6754478f9fe131e691bd409aca  ms-swift-v4.4.1.tar.gz
8dcbd0394fbfe07b60911971f3e539a572fa042e73f0495571efadf612892b28  ms-swift-v4.4.2.tar.gz
89b6b4715cbd5c79e97c020087755ab45c2c4725eebf799244a434d202c0722c  ms-swift-v4.4.3.tar.gz
d5af40e7c4b2067a24735607de101c0491c2b29f4c03e30ee882f82b1b4b45c9  ms-swift-v4.5.0.tar.gz
1aa20bfbb8e808cef067f6b9a7ed0343cf4555daabff54d03efe356788aa5a12  ms-swift-v4.5.1.tar.gz
bd5bc2cfa7db8c59b73b85545033b49236f273e0227a333951269789dc8f2084  ms-swift-v4.5.2.tar.gz
0f54520a57f5e8a5bd699552a807889773083d63500affbc3aa2aa08975ece03  ms-swift-v4.5.3.tar.gz
18f545f127b7d9b47a9b8b96a85ef56a11e5ad8e5cb4a6881c949ae2d8197acf  ms-swift-v4.6.0.tar.gz
```

## 2. tag/SHA 对照表

哈希缩写：**S** = `safe_ddp_context` AST（v3.9.3–v4.6.0 均为 `e2ea7c0b`）；
**I** = `init_process_group` AST（`f594d807`，v4.6.0 为 `e7f77668`）；
**D** = `disable_safe_ddp_context_use_barrier` AST（`19f796b5`）；
**Flag** = `_DISABLE_USE_BARRIER=False` 模块赋值；
**tu** = `swift/utils/torch_utils.py` 整文件 md5 前 8 位（组内一致）；
**cli** = `swift/cli/{sft,pt,rlhf}.py` 整文件 md5 前 8 位；
**caller** = 精确 `safe_ddp_context`（词边界，不含 disable 变体）使用方文件分布；
**pipes** = `swift/pipelines/train/{sft,pretrain,rlhf}.py` 存在性。

| 版本/tag/SHA | 目标与调用方源码 | 契约变化 | 纳入/排除理由 | 实际测试 |
|---|---|---|---|---|
| v4.0.0 `5e853413bce67a41f329e7bf4c5b3fd443e4af20` | tu=8e8be416；cli=42b790b0/f0b77e14/4baedb75；pipes=有；caller=swift/{utils,dataset,model} 内 8 文件 | S/I/D/Flag 全部成立（基线） | **纳入（下界）**：契约首次成立 | AST 逐 tag 比对；门控单元放行 |
| v4.0.1 `15b24428f54631cca22cbe1e42994ac98601c7c9` | tu=8e8be416；cli 同上；pipes=有；caller 同上 | 无 | 纳入：契约延续 | AST 比对；门控单元（区间内） |
| v4.0.2 `da96d9b485df3729fbe179220e91def36996ed43` | tu=34bb96d6；cli 同上；pipes=有；caller 同上 | 无（整文件组变化仅模块组成） | 纳入：契约延续 | AST 比对；门控单元 |
| v4.0.3 `45a14812acce7f2f9a03711831063b7f5dffc05f` | tu=34bb96d6；cli 同上；pipes=有；caller 同上 | 无 | 纳入 | AST 比对；门控单元 |
| v4.0.4 `ba4631cd60e744e0c1a709068758480abfc429a5` | tu=34bb96d6；cli 同上；pipes=有；caller 同上 | 无 | 纳入 | AST 比对；门控单元 |
| v4.1.0 `5b40cf2b43051f42b396510590a5ed834b83e8e0` | tu=34bb96d6；cli 同上；pipes=有；caller 同上 | 无 | 纳入 | AST 比对；门控单元 |
| v4.1.1 `1e4388426accf22cab61cebdd3b247a2288737b6` | tu=34bb96d6；cli 同上；pipes=有；caller 同上 | 无 | 纳入 | AST 比对；门控单元 |
| v4.1.2 `3d9907dbc11cee41058b5122e429100d1f5446a9` | tu=34bb96d6；cli 同上；pipes=有；caller 同上 | 无 | 纳入 | AST 比对；门控单元 |
| v4.1.3 `c6875ef6a962e83f01138bb239b5fb4e5e55b37f` | tu=34bb96d6；cli 同上；pipes=有；caller 同上 | 无 | 纳入 | AST 比对；门控单元 |
| v4.2.0 `73b97df14ec4f6d3415461d75487cc2a88ab6d09` | tu=34bb96d6；cli 同上；pipes=有；caller 同上 | 无 | 纳入 | AST 比对；门控单元 |
| v4.2.1 `37917fb39d784e5e704ca0a29f471361278257e` | tu=34bb96d6；cli 同上；pipes=有；caller 同上 | 无 | 纳入 | AST 比对；门控单元 |
| v4.2.2 `f2797138dba0e224cfff735cd89a528a08d8732a` | tu=34bb96d6；cli 同上；pipes=有；caller 同上 | 无 | 纳入 | AST 比对；门控单元 |
| v4.2.3 `a884c6f22339d041623e205032cb3dbd854eb085` | tu=34bb96d6；cli 同上；pipes=有；caller 同上 | 无 | 纳入 | AST 比对；门控单元 |
| v4.3.0 `2d3694fb1862b83a9633a95c5a51607b07198034` | tu=c7691592；cli=ebb9d988/f0b77e14/4baedb75；pipes=有；caller 同上 | 无（cli/sft.py 仅 try_init_ray import：swift.ray→swift.ray_utils） | 纳入 | AST 比对；门控单元 |
| v4.3.1 `332bb8fb1071ee692235a502f4ad8b0473b4a432` | tu=e0273779；cli 同上；pipes=有；caller 同上 | 无 | 纳入 | AST 比对；门控单元 |
| v4.3.2 `d639d2f8dcc5ab48dfa9e330cc6264dfbed39f60` | tu=5620a083；cli 同上；pipes=有；caller 同上 | 无 | 纳入 | AST 比对；门控单元 |
| v4.4.0 `0bf4560c321fea823c147461085d8a20a9cd762b` | tu=2801b861；cli 同上；pipes=有；caller 同上 | 无 | 纳入 | AST 比对；门控单元 |
| v4.4.1 `98a09c18cdf95ff07051324b9b8cc90f5184b24b` | tu=2801b861；cli 同上；pipes=有；caller 同上 | 无 | 纳入 | AST 比对；门控单元 |
| v4.4.2 `f48847d23dbcd72ceb15fdbc5a1482cc7eb0359d` | tu=2801b861；cli 同上；pipes=有；caller 同上 | 无 | 纳入 | AST 比对；门控单元 |
| v4.4.3 `e1287928be4451b9ed5e2fb00a24ad3c8f61287b` | tu=1f562183（=本机安装组）；cli 同上；pipes=有；caller 同上 | 无 | 纳入 | AST 比对；门控单元 |
| v4.5.0 `074cacc1b8a0a5f5816913bc2e42ab295754cf83` | tu=1f562183；cli 同上；pipes=有；caller 同上 | 无 | 纳入 | AST 比对；门控单元 |
| v4.5.1 `7aebb021eac6659d9ae5a8b216e204afde18342c` | tu=1f562183；cli 同上；pipes=有；caller 同上 | 无 | 纳入 | AST 比对；门控单元 |
| v4.5.2 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` | tu=1f562183；cli 同上；pipes=有；caller 同上 | 无 | 纳入 | AST 比对；门控单元 |
| v4.5.3 `faed594ce0edabdd82a50a3d4111b0f0ffd9487a` | tu=1f562183（=本机安装）；cli 同上；pipes=有；caller 同上 | 无 | 纳入：本机硬件验证栈所在行 | AST 比对；✅门控单元 + ✅双卡 CLI lifecycle 子进程（真实栈） |
| v4.6.0 `ad818a2cdfafaf4305ac40c4acd892a211978bc2` | tu=b19e196d；cli=ebb9d988/f0b77e14/4baedb75；pipes=有；caller 同上 | S/D/Flag 不变；I 增 `is_torch_musa_available` mccl 默认后端分支——经代理 dist 透传，两个包装目标不涉该分支 | **纳入（上界内最新）** | AST 比对；门控单元放行 |
| v3.12.6 `8773ecd08ef075a3c9b889ca967cd94e9c308fbd`（v3 尾） | tu=15044ee6；cli=5d515d6a/e2a888e6/1051c794；pipes=**无**；caller=swift/llm/dataset/\*、swift/llm/model/\*、swift/megatron/init.py（前缀外），swift/utils 仅定义+re-export | S/I/D/Flag 与 v4 相同——排除**不是**函数契约差异 | **排除**：调用方拓扑在前缀外（stale from-import 保住未包装上下文）；pipelines/CLI 路由不存在 | AST 比对；门控单元拒绝（3.12.6） |
| v3.10.0 `35c05425bc2e2cb9fcbe5b055c977b61740df79d` | tu=430ca929；cli 同 v3.12.6；pipes=无；caller 同上 | S/I/D/Flag 成立 | 排除：同 v3.12.6 | AST 比对（门控单元以 3.12.6 代表 v3 尾） |
| v3.9.3 `aa368293005c49eac8df21e31c82b9dc501f19ba` | tu=ff5fcb38；pipes=无；caller 同上 | S/I/D/Flag 成立（本行起） | 排除：同 v3.12.6 | AST 比对 |
| v3.0.0 `6a34e96723a96648cdf77e42e9e89626060b8ea0` | tu=0b376c63；pipes=无 | S=8fe3ff4b（**不同**）；I/D/Flag 缺失；无 `.env is_dist` 导入 | **排除**：契约本身缺失 | AST 比对 |

## 3. safe-ddp 契约核查（control_collectives 两个 ID）

补丁契约：`swift.utils.torch_utils` 模块级 `dist`（被代理对象）与
`safe_ddp_context`（`@contextmanager` 且内层 `__wrapped__` 为生成器函数）、
`_DISABLE_USE_BARRIER=False` 模块赋值、相对导入 `from .env import ... is_dist ...`
（v4.5.3:19、v4.6.0:20 直接核实）、无参 `dist.barrier()` 调用形态。

逐函数 AST 重推导（§2 表）显示：

- `safe_ddp_context`（S=e2ea7c0b）自 v3.9.3 起至 v4.6.0 逐 tag 一致；
- `init_process_group`（I）v3.9.3–v4.5.3 一致（f594d807），v4.6.0 变为
  e7f77668，唯一变化是 `is_torch_musa_available` 时增加 mccl 默认后端分支。
  该函数不是包装目标；代理 `dist` 对 `init_process_group` 内的调用按
  `__getattr__` 原样转发，不拦截该分支；
- `disable_safe_ddp_context_use_barrier`（D=19f796b5）与 `_DISABLE_USE_BARRIER=False`
  赋值全区间不变（megatron 侧只依赖 disable context，与补丁目标正交）；
- `torch_utils.py` **整文件** md5 在 v4 区间分 8 个组（8e8be416/34bb96d6/c7691592/
  e0273779/5620a083/2801b861/1f562183/b19e196d）——模块组成在演进（导入、辅助函数），
  但补丁命名的函数契约逐 tag 不变；所以门控依据是函数级 AST 而非整文件一致。
- caller 分布：v4.0.0–v4.6.0 精确 `safe_ddp_context` 使用方固定 8 文件
  （swift/dataset/{dataset_meta,loader,media,preprocessor/core}.py、
  swift/model/patcher.py、swift/utils/{__init__ re-export,hub_utils,torch_utils 定义}），
  全部位于 `rebind_prefixes=("swift.utils","swift.dataset","swift.model")` 内；
  swift/megatron/\* 文件命中的是 `disable_safe_ddp_context_use_barrier` 子串，
  非 `safe_ddp_context` 调用方（词边界 grep 复核）。

## 4. CLI 契约核查（cli_cleanup 三个 ID）

补丁契约：`swift.pipelines.train.{sft,pretrain,rlhf}` 的 `*_main` 函数为被替换
目标；调用方是 `swift/cli/{sft,pt,rlhf}.py` 模块体的直接调用，且进程 `__main__`
模块的 `__file__` 必须指向该 cli 文件（`replace_cli_main` 运行时校验）。

- `cli/pt.py`（f0b77e14）与 `cli/rlhf.py`（4baedb75）在 v4 全线 25 个 tag
  字节一致；`cli/sft.py` v4.0.0–v4.2.3 为 42b790b0，v4.3.0 起 ebb9d988，唯一
  差异是 `try_init_ray` 的导入来源（swift.ray → swift.ray_utils），不触及
  `*_main` 调用路由；
- `swift/pipelines/train/{sft,pretrain,rlhf}.py` 在全部 25 个 v4 tag 存在；
- Megatron 路径上游已有自己的清理，且不经过这三个 CLI 入口，不在目标内。

## 5. v3.x 排除

- v3.9.3（aa368293）起 S/I/D/Flag 已与 v4 相同——**v3 的排除不是函数契约差异**；
- v3 全线（含 v3 尾 v3.12.6）`swift/pipelines` 不存在（文件系统核实），
  `swift/cli/{sft,pt,rlhf}.py` 改为调用 `swift.llm` 入口——cli_cleanup 契约不成立；
- v3 的 `safe_ddp_context` 调用方在 `swift.llm.dataset.*`、`swift.llm.model.*`、
  `swift.megatron.init`——均在 control_collectives 的 rebind 前缀
  （swift.utils/swift.dataset/swift.model）之外，stale from-import 会保住未包装
  上下文，包装只对定义模块内的调用可见，无法覆盖调用方；swift/utils 下只有
  定义与 re-export，无调用点；
- v3.0.0（6a34e967）另缺契约本身：`safe_ddp_context` AST 不同（8fe3ff4b），
  无 `init_process_group`/disable context/`_DISABLE_USE_BARRIER`/`.env is_dist`。

## 6. torch/torch_musa 门控移除

- control_collectives：包装内部先探 `dist.is_initialized()` 与 MCCL 后端，非
  MCCL/未初始化一律走原上下文；host group 的 timeout 读取兼容两种
  ProcessGroup API 形态（`world.options._timeout` 与
  `world._get_backend(torch.device("musa")).options._timeout`）。行为由运行时
  探针决定，与 torch 发行版版本号无契约耦合。
- cli_cleanup：world 归属（进入时未初始化、退出时已初始化）、MCCL 后端、
  `torch.musa.is_available()` 三个运行时条件决定是否清理；工厂保留
  ms-swift/torch/torch-musa 发行版存在性检查（任一为 None 即拒绝安装）。
- 移除门控的理由：torch/torch_musa 版本号不构成这两个补丁的目标/调用方契约
  边界；旧门控会无证据地拒绝本可正确运行（或正确不动作）的栈。
- 边界重申：**源码审计范围 ≠ 硬件验证范围**。本轮只对 torch/torch_musa
  2.9.0.post1 + ms-swift 4.5.3 做了双卡 lifecycle 硬件验证；其他 torch 栈的
  行为由单元级契约测试覆盖，未做逐栈硬件验收。

## 7. 门控边界测试

两个测试文件的 `test_registration_gate_and_reversible_bindings` /
`test_gates_and_undo` 以显式独立预期覆盖 11 组参数（合成 `distribution_version`，
经真实引擎 register/install/report/uninstall）：

| 参数 | 预期 | 覆盖点 |
|---|---|---|
| ms-swift 3.12.6 | 拒绝（"does not match"） | v3 尾排除 |
| ms-swift 4.0.0 | 放行 | 下界含 |
| ms-swift 4.5.3 | 放行 | 本机栈 |
| ms-swift 4.6.0 | 放行 | 上界内最新 |
| ms-swift 4.6.1 | 拒绝 | 上界不含 |
| ms-swift 4.0.0rc0 | 拒绝 | 预发布低于下界 |
| ms-swift 4.6.0rc1 | 放行（prereleases=True 语义） | 上界内预发布 |
| ms-swift 4.5.3+musa | 放行 | 厂商 local 后缀 |
| torch 2.8.0 / 3.1.0 | 放行 | torch 门控移除生效 |
| torch-musa 2.7.1 | 放行 | torch_musa 门控移除生效 |

拒绝分支额外断言目标未被替换、detail 含原因；放行分支额外断言 uninstall 后
绑定恢复原对象。

## 8. 验证记录

环境：本仓库工作区（editable 安装），Python 3.12，torch/torch_musa
2.9.0.post1，ms-swift 4.5.3，2×MUSA GPU。

| 命令 | 结果 |
|---|---|
| `python3 -m pytest tests/test_ms_swift_cli_cleanup.py tests/test_ms_swift_control_collectives.py -q` | **59 passed，exit 0**（141s，含 4 个 `musa` 标记的双卡 CLI lifecycle 子进程用例） |
| `python3 -m training_musa_adaptor list` | 5 个 ms-swift ID 注册正常，目标/门控与本文一致 |

**环境陷阱记录（AGENTS §2.4）**：本轮首次运行出现 12 failed / 47 passed。
排查确认 pytest 从 site-packages 的**旧拷贝**导入被测补丁模块（非 editable
安装残留，门控仍为 `>=4.5.0,<4.5.4` + torch 门控、无 `_GATES` 属性），而测试
文件读自工作区——12 个失败全部与旧门控语义一一吻合（含 `4.5.3+musa` 因
PEP 440 local version 匹配 `>=4.5.0,<4.5.4` 而通过的细节）。按 §5.2 重装
`python3 -m pip install --no-deps -e .` 并确认
`training_musa_adaptor.__file__` 解析到 `src/` 后重跑，59 项全部通过。
教训：混用 wheel/editable 时先确认被测副本，失败模式与"刚改的门控没生效"
吻合时应先核对 import 路径。

## 9. 尚未完成的验收

- v4.0.0–v4.6.0 区间为**源码审计 + 单元边界**通过；除 v4.5.3（本机栈，双卡
  lifecycle）外未做逐版本硬件验证，不据此宣称整个区间"硬件已支持"。
- `<4.6.1` 是保守核查边界：v4.6.0 已审计纳入，4.6.1 及之后未获取源码，
  **不是已证实的不兼容点**；出现 4.6.x 需按 §1 方法重新核对。
- 完整 `swift sft` 训练验收沿用既有台账范围（9B 级完整训练未在本轮重跑）。
