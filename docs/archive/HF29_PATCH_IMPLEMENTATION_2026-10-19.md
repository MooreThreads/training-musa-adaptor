# Transformers / MUSA 2.9 补丁实施记录

本记录承接相邻工作区 `transformers-musa-report/PATCH_IMPLEMENTATION_PLAN_2026-10-19.md`。
目标保持 P01–P24 的完整范围；待实施/待验收不代表支持。未改动上游测试或已安装依赖。

## 基线与证据

- 开始基线：adaptor HEAD `255f324`，保留已有暂存/未暂存修改。
- 现场快照与测试日志：`/tmp/tma-hf29-implementation/`；`baseline.diff`、
  `baseline.status` 记录本轮修改之前的状态。该目录为临时证据，不随包发行。
- Torch 2.9.0.post1，真实设备验证选择 MUSA 可见卡 6；自动加载通过新进程隔离。
- 不重新运行全量 Transformers；先复现各根因，再运行必要契约、设备与原失败节点。

## 逐项进度

| 计划 | 状态 | 本轮证据 / 下一步 |
|---|---|---|
| P01 cat/stack 别名 | 已实现，目标验收通过 | 新回归修改前 2 failed；修改后 UE8M0/签名测试 171 passed，含设备字节/图重放；报告中 54 条 axis 失败全部 passed |
| P02 double 编译 | 已实现，原 33 个相关模型节点通过 | 既有 59 项 + 新 fullgraph 单元通过；原始 wrapper 编译失败，修复后真实 Inductor 前后向及第二次调用通过 |
| P03 UE8M0 to 编译 | 已实现，原 16 节点分两轮通过 | 修改前最小 fullgraph 1 failed，准确复现 set/dict_keys；修改后 61 passed，真实 Inductor 前后向通过 |
| P04 SDP 状态编译 | 已实现，原 68 节点分两轮通过 | 4 项 layout 检查含设备梯度；4 种 SDP probe 开关切换均受 guard 保护 |
| P05 TLS | 已实现；87完整文件回归结束，无signal退出 | 首轮14040 passed/11890 skipped/3 failed；VaultGemma与Qwen3-Next后续整文件已通过，仅保留GPT-OSS上游kernels API失败；各轮快照不同，不宣称最新代码一轮87文件全绿 |
| P06 FA2 特性分派 | 两变体已实现，新97节点回归与独立复验审计完成 | 95节点首轮通过、2次输入复制停滞中止；独立复验1通过/1位置契约失败，最终96 passed/1 failed，保留中止attempt；三个softcap模型、50组内核、窗口/模式/契约验证通过 |
| P07 fused AdamW | 已实现选择、CPU计数器分配/校验与旧格式恢复；核心验收通过 | 原72节点、AMP跳步和恢复已过；新增checkpoint元数据保护后，202项契约与双rank ZeRO-2/3×FP16/BF16恢复矩阵再验通过；跨实现迁移与capturable不作支持承诺 |
| P08 pooling query | 已实现；P16 后 6 条失败已定位为测试预算/规划假设 | 首轮 119 节点为 89 passed/30 failed；P16 后只复跑剩余 30，24 passed/6 failed；两个 Linear 路线各 48 组数值/梯度通过 |
| P09 compiled BMM | 已实现；首轮 43 passed，剩余 Qwen4Exp 后续通过 | 17 个原始布局组均修复；21 组梯度/out/graph 验收通过；Qwen4Exp cache identity 经独立 static-input patch 后通过，非同轮重跑 44 条 |
| P10 空 broadcast | 根因修正并实现，原 20 节点与两 rank 通过 | 逻辑非空参数被内层重分片；补外层所有权标记，未添加假完成 handle |
| P11 router topk | 已实现，原 46 节点首轮 40 passed/6 failed | 两模型 determinism/cache/save-load 和 Kimi reentrant 梯度通过；后续四个 fullgraph/static-cache 节点已通过；最后两条 FA2 unequal q/k 在 P06 的 97 节点轮次通过；未将不同轮次证据合称一次 46 条通过 |
| P12 EOMT mask | 已实现，原 16 节点及完整 Attention 编译验收通过 | finite mask、独立数值/梯度、Dynamo 身份修复、半精度 addmm 舍入保护；默认 Inductor FP16/BF16 整层前反向、持久缓存命中和新长度冷编译均通过 |
| P13 Zaya norm | 已实现独立 2.9 变体，原六个训练节点通过 | 137 项契约、三阶导数/JVP/vmap、边界及算子级 compile/capture 通过；整模型编译仍按上游限制跳过，debug backend CPU 回退与单次诊断等待记录保留 |
| P14 PatchTST BN | 已实现，原节点和两种导入顺序均通过 | 独立 2.9 变体；CPU 数值/梯度/statistics 与原两节点通过；framework-first pending 经通用完成边界修复，核心回归 265 passed |
| P15 matching max | 两个 2.9 变体已实现；两个 pipeline 原失败保留为 CPU 基线排序差异 | 两模型 batching 均通过；48 组 primitive 检查通过；预期坐标在 CPU/MUSA 都排第二，禁用 adaptor 的 CPU 复现 |
| P16 timm meta | 已实现，原 12 节点全部通过 | 标量规划与 rotary 非持久 buffer 初始化两 ID；契约 131 项、CPU/MUSA buffer 重建通过；缺失权重 2 passed、1 上游 skip |
| P17 query offload | 已实现，原 6 节点与重复/多帧验收通过 | 143 项契约检查；三 dtype 的 query 小模型 CPU/disk offload、正常梯度；真实 VideoMT 三帧重复推理通过 |
| P18 TE 状态查询 | 已实现，状态/训练/pipeline 验收通过 | 三导入顺序、CPU/MUSA/meta、autocast、真实 graph 捕获/重放、Trainer fp16/bf16 均通过；独立修复 Torch reset None context |
| P19 device_map | 已复核，无需额外生产 patch | P18 后原 7 条 pipeline 全通过；显式/auto map、CPU/disk offload 与禁止移动行为通过 |
| P20 FP8 告警 | 契约复核完成，不新增生产告警补丁 | 禁用 adaptor 的 CPU 原两节点同样 failed；25 项契约和三条本地 MUSA 路线通过；保留过时警告断言失败 |
| P21 codec | 已实现，原 129 节点全部通过 | HF 图片及五个 annotation 读取别名；199 项 codec/门控/契约检查通过；保留公开 torchvision API 与预处理逻辑 |
| P22 video layout | 修正归因，不实施生产回退 | 上游 f690a2a1e0 有意改为 TCHW 且支持 URL；旧测试/文档未同步，不能为断言回退合法行为 |
| P23 FlexAttention tile | 已实现，原四节点通过；低精度精度限制保留 | 逻辑 18 / tile 32 reshape 修复；八组 FP32 值/梯度/复用通过；FP16/BF16 与原生幂次路径逐位一致，但严格 FP64 参考仍失败 |
| P24 TE / Tensor.type | 既有 TE 修复保留；新增 type 缓存识别和 mode 分派，定点验证通过 | 两个原 fullgraph 节点通过；三导入顺序 CPU/MUSA 转换/梯度/查询/mode 通过；176 项契约通过；扩大检查的两项独立失败保留 |

## P01：调用契约

修改现有 `torch.ops.ue8m0.cat-bytes` / `stack-bytes`，不更改版本范围。
原生 Torch 2.9 CPU 接受 `axis`，旧包装拒绝；新包装只解析 byte-join 候选，
其他输入和非法重复参数完整委派，保持原生错误、out 身份和 subclass 路径。
签名审计新增有明确理由的 C++ overload 白名单；没有扩大普通 Python API 的参数范围。

源码核查：PyTorch v2.7.1 `e2d141dbde55c2a4370fac5165b0561b6af4798b` 与当前
2.9.0.post1 `0fabc3ba44823f257e70ce397d989c8de5e362c1` 的
`torch/csrc/utils/python_arg_parser.cpp` 均保留 `dim` 的 `axis` 别名。
两条已支持发布线的 parser 契约一致；未开放 2.8 或未知后续版本。

验证日志：`p01-before.xml`、`p01-after.xml`、`p01-hf.xml`、`p01-hf.log`。
171 项包括已有 UE8M0 编解码/contiguous/join 真实设备子进程与签名检查；
先复跑 Bros/Funnel 的 `test_all_tensors_are_parameter_or_buffer`，随后按原始
failures.jsonl 选择全部 54 条 axis 失败，得到 **54 passed / 0 skipped**，
日志 `p01-hf54.xml` / `p01-hf54.log`，精确命令 `p01-hf54-command.json`。
不是两个模型全量测试，也未顺带执行原来的 compile/ZeRO 失败。

## P02–P04：编译包装

P02/P03 保留原来的 gate、FP64/UE8M0 eager fallback 和非法调用语义，只在
普通 dtype 不可能需要 fallback 时先委派。CPU tracing 单元不是完整设备验收；
另执行 MUSA 原生 Inductor forward/backward、两次不同输入调用的 CPU 独立参考。
基线 `double-before.py` 从任务开始已有的 index 提取，编译失败位置与原报告一致。
原有 double 的 59 项包含真实 FP64 前后向/out/capture 和 TorchScript 子进程。

P04 对普通 layout 移除无关 probe，再以两个 AttrPatch 为原生
`math/flash/mem_efficient/cudnn_sdp_enabled` 登记 guarded constant folding。
`constant-fold` requires `guards`；关闭前置时不得单独常量化。
原表 copy-on-write，已有条目保留，不修改当前开关值。

源码比较：v2.7.1、本轮浏览的官方 v2.8.0/v2.9.0
`torch/_dynamo/variables/torch.py` 与当前 vendor 源码均使用
`CallFunctionNoArgsSource` + `EQUALS_MATCH` 守护此类查询。
新 gate 仅限 Torch/MUSA `>=2.9.0,<2.9.1`：旧 2.7 的 compile 不在任务支持范围，
2.8 未验收，2.9.1 是尚未审查的上界，不是已证实不兼容。
参考[官方 v2.9.0 源码](https://github.com/pytorch/pytorch/blob/v2.9.0/torch/_dynamo/variables/torch.py)。

日志前缀：`p02-*`、`p03-*`、`p04-*`。计划中的完整 HF fullgraph/cache 仍需在
后续基础运行时修复后验收，不能由 tiny compiled graph 推导全部模型通过。

注册组合测试最初失败：Dynamo 按公开 `torch.softmax` 构建 map 时看到了 wrapper，
导致 wrapper 捕获的原生 C builtin 不再受识别。新增
`torch.dynamo.native-reduction-bindings`，只补 mean/softmax/where 的原生身份，
不跳过 wrapper 的 dtype 检查；复制原 map，保留已存在的规则，reset 同时清理两层缓存。
`p02-p04-registered-r2.xml` **22 passed**，包含注册后真实 MUSA Inductor 前后向、
第二次调用和 SDP 开关切换。此项与直接调用工厂的成功证据分开记录。

执行期间观察到外部操作更新了 git index，部分本轮较早的 P01 修改已被暂存；
本任务没有执行 git add/commit/reset，后续继续以实际内容和开始快照区分改动。

## P05 最小反例与本批检查

独立进程关闭 adaptor/backend autoload，仅导入 Torch 后测量
`torch._C._stash_obj_in_tls`：对象初始引用计数 3，stash 后仍是 3
（owning holder 应为 4），覆盖同 key 后变成 2（应恢复为 3）。
`p05-tls-refcount.log` 记录完整数值。诊断子进程用 `_exit` 避免在已证明引用
不平衡的对象上继续运行析构；这不是生产 workaround，也不是修复验收。

整合契约检查 `p01-p04-contracts.xml`：192 passed、1 failed、1 deselected。
唯一失败是既有 `test_image_version_gates.py::test_sglang_variants_are_disjoint`
仍期待当前源码已没有的 `vendor-20261017` ID；开始快照已存在源码/测试不一致，
本批不覆盖这份并行维护的 SGLang 改动。不能据此宣称全套检查通过。
文档检查通过（135 文件、16 个示例），改动 Python 文件 Ruff 检查通过。
该早期轮次环境没有 mypy（`No module named mypy`），当时未执行类型检查；当前核心文件的定点检查见后续记录。

## P13/P14 的 2.9 独立复验

P14 新增 `transformers.patchtst.batchnorm.contiguous-input.torch29`，gate 为
HF `>=5.16.1,<5.20`、torch_musa `>=2.9.0,<2.9.1`。旧 ID 的 2.7.1 gate
保持不变，两个变体不重叠，也没有顺带开放共享 `_GATES` 的其他模型。
目标 PatchTSTBatchNorm 在 v5.15.1–v5.19.0 AST 一致；调用方 EncoderLayer 在
v5.16.0–v5.19.0 一致，5.15→5.16 的变化仅为 attention 返回项拆包，BN 调用不变。
逐版本 hash 保存于 `p13-p14-source-audit.txt`。

`p14-native.log` 原生反向报 NativeBatchNormBwd；`p14-fixed.log` 在 CPU 独立参考下
通过 FP32、momentum=0.1/None、连续两次 train + eval、input/affine 梯度及
running_mean/var/num_batches_tracked。`p14-unit.xml` 7 passed；
`p14-hf.xml` retain-grad 1 passed，`p14-hf-training.xml` training 1 passed。
二者覆盖原报告的两个 BN 失败，不包括该文件的 ZeRO 空 broadcast。
额外的 framework-first 新进程绑定检查发现：直接从 Transformers 导入
PatchTSTBatchNorm 时，旧 ID 和新变体都仍为 pending，而非已应用。
因此不能由 pytest（torch-first）的通过推广为所有入口通过；此导入时序缺口
并入后续 P24/激活边界审查。当时保持未完成；现由下文“P14 后续”补齐并重新验证。

P13 原 `test_training` 再现 FillOp RunMask；临时 pytest 诊断仅替换 QK norm 后通过。
捕获输入为 BLHD=(13,7,2,16)、stride=(224,1,112,7)、FP32，区别于普通的
feature-stride=1 transpose。初始独立探针在 FP16 forward 出现原生和旧修复相同的
1 ULP 级 CPU 差异。真实 stride 的 `p13-native-r2.log` 准确复现 FillOp；
`p13-fixed-r2.log` 不再报运行时错误，但小范数 FP32 梯度在 2912 个元素中有
1 个不满足默认参考容差。进一步用保留原 dtype epsilon 的独立 FP64 公式做
参考（`p13-fixed-r3.log`）仍有 1 个元素超阈值，最大相对差约 2.48e-6，
高于 1.3e-6。未放宽容差、未扩大 gate；`tests/zaya_qk_norm_smoke.py` 是仍失败的
独立诊断脚本，尚未登记为通过的 pytest 验收。

## P22 方案纠正：生产 TCHW 并非意外

原报告节点复跑仍失败（`p22-before.xml`），但源码历史表明
`f690a2a1e09e8a8c7b04cc050ef24838c609060b` 明确把 torchvision reader 的
`output_format` 从 THWC 改为 TCHW、移除 numpy 转换，同时取消 torchvision 的 URL
拒绝。旧测试仍期待 THWC 并要求 URL 抛错；后一个预期同样与当前调用约定不符，
不能只凭修复 shape 就宣称整条测试得到正确修复。
v5.16.0–v5.19.0 reader AST 一致，registry 和 load_video 保持该路径。
因此不新增将生产返回布局改回 THWC 的 patch，不通过重新禁止 URL 迎合旧测试。
此项归为上游测试及 docstring 不同步，原始失败保留，不计 adaptor 已修复用例。

## P05 原生实现与模型复验

新增 `patches/torch/tls.py` 两个 graph 导入前 Hook，及 `_native/tls_owned.cpp`。
原生 helper 直接调用当前 Torch 的 ThreadLocalPythonObjects/SafePyObject ABI，
先以 RAII 获取强引用，成功创建 owning holder 后转移引用，再写入 TLS。
不调用有缺陷的原 stash、不用 ctypes、不修改 Torch 安装目录。
同一安装器同时包装 stash/get/contains，仅在实际 MUSA graph 模块调用两条已审
键时加命名空间；普通调用与 CUDA graph 键不变。

门控为 Torch/torch_musa `==2.9.0.post1`，另核对 Torch git build
`0fabc3ba44823f257e70ce397d989c8de5e362c1` 和原生 builtin 身份。
未知构建拒绝；graph 状态已建立时明确拒绝迟到安装，不能修补已经悬空的对象。
两个 Hook 中先执行者拥有三个 API 的撤销；后执行者报告 skipped（已被前者覆盖）。
撤销保留第三方后写对象，编译/加载的本地主机库缓存不可撤销。

这是本项目新增的少量原生 glue，需现成的 C++ 编译器及 Ninja，首次相关导入
通过 Torch cpp_extension 编译、按源文件 hash 缓存。仅包含一个小型主机 translation
unit，`with_cuda=False`，不新增 GPU kernel 或设备同步。包中只发行 `.cpp`，
不发行构建机器的 `.so`。安装本包不会自动安装或升级编译工具/厂商栈。

本轮证据位于 `/tmp/tma-hf29-implementation/`：

| 证据 | 结果与覆盖 |
|---|---|
| `p05-native-extension-probe.log` | 原生 helper 强引用增减、获取对象、覆盖与 GC 通过 |
| `p05-contracts.xml` | 116 passed：初始 TLS 边界/所有权检查与既有签名测试 |
| `p05-tls-final.xml` | 6 passed，含真实图模块、不同于主线程的 MUSA autograd worker、三个 reset |
| `p05-binary-gates.xml` | 5 passed；Torch 与 MUSA 的 exact post1 门控独立拒绝相邻版本 |
| `p05-musa-first.xml` | 1 passed；先导入 MUSA graph 模块的真实 worker/键隔离/reset 验证，补齐另一导入顺序 |
| `p05-wheel-build.log` / `p05-wheel-runtime.log` | 干净临时源码副本构建，wheel 包含原生源文件且无 `.so/.o/.pyc`；隔离安装位置导入、原生编译/引用/GC 通过 |
| `p05-bart-compile.xml` | 原 `BartStandaloneDecoderModelTest::test_generate_compilation_all_outputs` 1 passed，进程退出 0 |
| `p05-afmoe-static.xml` | 原节点退出 1，无原 weakref/锁对象错误或 signal11；失败推进为第二次生成的 cache identity guard 重编译 |

Afmoe 的后续失败定位于新建 StaticCache 后 `layers[0].keys` 对象身份改变。
当前 HF `_prepare_static_cache` 每次分配新 cache，而 lazy_initialization 默认
`mark_static_address(..., guard=True)`；日志记录准确的 `___check_obj_id` guard。
后续必须保留缓存所有权/旧输出和真实 graph 重放语义，不能通过关闭 graph 或
忽略重编译断言关闭此项。P05 的原生基础修复不等于全部 compile 用例已经通过。

## 2026-10-20 P07：Trainer MUSA FusedAdamW

新增 `transformers.trainer.fused-adamw.musa`，目标为 Trainer 的 static method
`get_optimizer_cls_and_kwargs(args, model=None)`。先运行原选择器，仅对真实 MUSA
目标、原生 Torch AdamW、`adamw_torch_fused` 且 `fused=True` 的结果选择
`torch_musa.optim.FusedAdamW`。复制 kwargs，仅移除 vendor 构造器不接受的 `fused`。
显式 CPU/offload、自定义 provider、未知选项、capturable/differentiable 请求保留原路径。
不替换全局 Torch optimizer，不修改 TrainingArguments 或调用方 kwargs。

接口核查：当前 vendor 构造器没有 `foreach`/`fused` 参数，step counter 位于 CPU，
支持 AMP scaling 接口；本项不把名为 capturable 的参数当作 graph optimizer
已验收的证明。未知 kwargs 不丢弃。CPU offload 配置的 None 表示无 offload，
cpu/nvme 则不路由到 MUSA provider。跨其他 optimizer 实现的旧 checkpoint 尚未验收。

HF v5.15.1、v5.16.0、v5.16.1、v5.17.0、v5.18.0、v5.19.0 的选择器 AST 相同；
dispatch handler 明确返回 Torch AdamW 与 fused=True。新 gate 纳入当前项目 HF
支持基线 `>=5.16.1,<5.20`，Torch/MUSA 仅 `>=2.9.0,<2.9.1`；旧 vendor 优化器
未纳入，未来版本为未审边界。真实设备验收组合为 HF5.16.1/Torch-MUSA2.9.0.post1。
vendor v2.7.1 (`5ee0a647`)、v2.9.0 (`0680da10`) 与当前 `08d66e7` 的
FusedAdamW 构造器/step/load_state_dict AST 一致，记录于 `p07-vendor-source-audit.txt`；
本次不因此宣称旧栈已通过设备验收。

| 证据（临时证据根目录下） | 结果与边界 |
|---|---|
| `p07-provider-probe.log` | 原生 Torch fused step 报不支持；Trainer 选择 MUSA provider 后发生真实权重更新 |
| `p07-selection-final.xml` | 21 个选择/descriptor/透传/错误/版本门控单元通过 |
| `p07-contracts.xml` | 123 项选择与签名检查通过（新增 gate 单元前的组合） |
| `p07-save.log` | FP32 CPU AdamW 独立参考；两个参数组、weight decay、AMSGrad、maximize、EMA/step、真实 GradScaler 溢出跳步通过 |
| `p07-resume.log` | 新进程加载 checkpoint 后继续更新，权重、scheduler LR 与无中断运行一致，step 保持 CPU |
| `p07-integrated-resume.xml` | 自动化 save/resume 子进程验收 1 passed；同时覆盖上面的参数组/CPU reference/AMP 检查 |
| `p07-tensor-lr.log` | CPU/MUSA 两种 Tensor LR × FP32/FP16/BF16 六组真实更新与 CPU reference 通过；已纳入 smoke 脚本 |
| `p07-trainer.xml` | mixed bf16、mixed fp16、Trainer resume 三个原节点通过 |
| `p07-originals/*.xml` | 62 个普通 Trainer 原 fused 失败节点全部通过，按六个文件分新进程 |
| `p07-ds-resume.xml` | 单 rank ZeRO-2/3 × fp16/bf16，HF optimizer + DS scheduler 恢复四项全部通过 |
| `p07-ds-other.xml` | 另外五个 DS 原 fused 失败节点全部通过 |
| `p07-auto-ds.xml` | 自动 batch-size 的 DS 原失败节点通过；使用完整 rank 环境和租用端口 |
| `p07-exact-coverage.json` | 逐 nodeid 与原 failures.jsonl 对照，72/72 passed，0 failed、0 skipped；不重复计入上面单独抽查的三项 |

上述 DeepSpeed 原测试使用 world_size=1，不宣称多 rank 已通过。

## 2026-10-20 P10：嵌套 gather 所有权，非合法空广播

原计划的 completed-handle 方案未采用。`p10-colpali-before.log` 显示外层
GatheredParameters.__exit__ 收到 `ds_numel=32`、`ds_shape=(1,1,32)`、
当前 `shape=(0)` / NOT_AVAILABLE 的参数。这不是逻辑空参数，而是内层
initializer 在外层仍使用参数时提前 repartition；返回一个 Noop 会掩盖问题。

已有 HF initializer wrappers 通过 `_ds_z3_gathered_param_context_depth`
过滤外层已拥有的参数，但当前 DS 没有设置该标记。核对 vendor
`3791c4da8804bb236476bbe8631da6c33d46854d` 和 `d9080f7f`，
GatheredParameters 构造、enter、exit 的 AST 都一致，均不提供该标记。
因此不是推定“新版删除标记”，而是现有消费方所需协议未接上。

新增 `deepspeed.zero3.gather-ownership-depth`：继承原生类和构造器，成功 enter
之后标记 plain MUSA 参数；原生 exit 完成或抛错后恢复本层拥有的标记。
保留第三方修改、CPU/子类输入和原始异常。不改 gather、broadcast、partition
算法或通信顺序；与已有 HF non-overlap 过滤器配合，不能用于宣称任意原生
嵌套 GatheredParameters 都安全。source probe 检测到 vendor 已实现标记或
源码未知时拒绝，防止重复管理。仅纳入 `deepspeed ==0.19.3+d9080f7f` 和
MUSA `>=2.9.0,<2.9.1`，未扩大旧或未知 DS 版本。

| 证据 | 结果 |
|---|---|
| `p10-colpali-before.xml` / `p10-colpali-after.xml` | 原节点先失败，新增所有权桥后通过 |
| `p10-depth-unit.xml` | 初始所有权/签名检查 115 passed |
| `p10-depth-regression.xml` | 所有权、异常恢复、vendor probe 与已有 child-gather 回归 282 passed |
| `p10-originals/*.xml` / `p10-exact-coverage.json` | 对照原 failures.jsonl 的 20 个 None.wait nodeid，全部 passed，0 skipped |
| `p10-two-rank.log` | GPU 0/1，两个 rank 的 world group 与独立 subgroup 均通过；外层参数保持完整，rank0 修改正确广播，退出后恢复 CPU shard，body 抛错也恢复标记 |

两 rank 入口为 `torchrun --standalone --nproc_per_node=2 tests/zero_gather_depth_smoke.py`；
独立于 P07 的 optimizer 多 rank 验收，不用本项结果替代它。


## P08：pooling query 的零 batch stride

新增 `patches/transformers/pooling_query.py`，分别注册
`transformers.videoprism.pool-query.contiguous` 和
`timm.attention-pool.query.contiguous`。只在原 forward 的作用域中识别精确 query
对象的 `Tensor.expand`，对 MUSA FP32/FP16/BF16、batch>1、latent_len=1、
batch stride=0 的结果调用 contiguous。保持原投影 module、hooks、attention 参数、
mask/dropout、权重与 autograd；不全局包装 Linear，不改 Parameter。

最小原生实验 `p08_probe.py` / `p08-probe.log` 在 Torch/MUSA 2.9.0.post1、S5000 卡 6
复现 singleton expand 的 MmCall，物化后同组前反向可运行。batch=1 和 latent_len=3
为对照；不能把“可运行”代替数值验收。

源码范围：VideoPrism pooling class 在 v5.15.1/v5.16.1/v5.19.0 的 AST 相同
（SHA256 `d81fe58f070a120a16bdf258ffb90517c67fcb17a2ce836da447339a53ddf620`）。
门控 HF >=5.16.1,<5.20，实际设备为 5.16.1。timm v1.0.15 forward 没有 attn_mask；
v1.0.16/v1.0.17 forward 相同（AST SHA256
`c208a29eeff9a7bed66034abf18f085abcc0dee4f9b3307edd338fb884afd83c`），
本轮仍锁定已安装 1.0.16，MUSA >=2.9.0,<2.9.1。原始 tag 文件保存在
`/tmp/tma-hf29-implementation/p08-timm-v*.py`。

契约/门控/签名检查 `p08-contracts.xml`：127 passed。模型初筛
`p08-models-fixed.xml`：4 passed、1 skipped（PE video attention 输出测试本身不支持
设置 timm output_attentions，不计通过）。完整原失败回归只选报告中的 35+41+43 条
MmCall 节点，命令与 JUnit 保存在 `p08-originals/`，不重新跑全量测试。

数值脚本 `tests/pooling_query_smoke.py` 保留 CPU 独立参考和原生 MUSA control，
前向/梯度不放宽默认阈值。参考输入必须保持未适配路径的原始布局：latent_len=3
不发生物化；强制把这组 control 改为 contiguous 会切换半精度 Linear 的运算路径，
产生不同舍入。早期 FP64 单次舍入参考也不能代替 half 梯度中间舍入。
最终验收以本节后续记录和原始日志为准，不将早期失败日志改写为通过。


P08 原节点最终 JUnit 汇总（2026-10-20）：

| 文件 | 原节点数 | passed | failed | skipped |
|---|---:|---:|---:|---:|
| pe_audio_video | 35 | 16 | 19 | 0 |
| pe_video | 41 | 30 | 11 | 0 |
| videoprism | 43 | 43 | 0 | 0 |
| 合计 | 119 | 89 | 30 | 0 |

`p08-exact-coverage.json` 对照原 failures.jsonl 验证节点集合完全相等；30 个剩余
失败 traceback 均无 MmCall，分别为 21 个 eager/SDPA 数值差异（含 NaN）和
9 个 CPU/disk offload 数值差异。后续需定位初始化、attention、offload 链路，
不能仅据本次错误变化归因到其他 patch，也不能宣称这 30 个节点已经修复。

`p08-numeric-strided.log`：48 组前反向通过，CPU 同 dtype 独立参考保留默认
assert_close 阈值；原生 MUSA control 输出和 query/weight/bias 梯度完全相等。
覆盖三种 dtype、batch=1/4、latent_len=1/3、bias 有无、最后一维 stride=2 的
query 参数、两个包装入口和 Linear pre-hook。日志生成命令为：

```bash
TRAINING_MUSA_ADAPTOR_AUTOLOAD=0 TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
MUSA_VISIBLE_DEVICES=6 OMP_NUM_THREADS=2 PYTHONPATH=src \
python tests/pooling_query_smoke.py
```

其后单独使用 `--zero-linear` 验证 DeepSpeed 的 `zero3_linear_wrap` 调用/反向契约；
此模式不等于完整 ZeRO 多 rank 模型训练。新补丁未测性能，不作吞吐改善承诺。

DeepSpeed linear 补充验收完成：`p08-numeric-zero-linear-final.log` 退出 0，
48 组通过。独立 CPU oracle 使用该入口对 rank-three 输入规定的 matmul 后加 bias
运算顺序，自动求导核对 DS 自定义 backward；设备 control 使用未包装的
`zero3_linear_wrap`。普通 Linear 与 DS Linear 各 48 组，均未放宽误差阈值。
早期直接将 DS 输出与 fused Linear 严格逐位比较的诊断失败保留为日志，
不将不同算法的舍入差异解释为 patch 缺陷。完整 ZeRO 多 rank 仍需模型层单独验收。

本批最终检查：Black、Ruff、`git diff --check` 和
`python scripts/ci/check_docs.py` 通过。没有重跑全量测试、修改上游断言或提交代码。


## P16：EVA meta 标量规划及 rotary 非持久缓冲区

新增 `patches/transformers/timm_meta.py`，包含两个独立补丁：

- `timm.eva.drop-path.cpu-plan`：保持 timm 1.0.16 的完整 constructor 签名，
  用 scoped TorchFunctionMode 识别原 constructor code 直接调用的 linspace。
  沿实际 factory 的 `__wrapped__` 链记录 Python 包装 code，兼容 torchada；
  不接受自定义层的调用帧。先执行原 factory，仅当结果为 meta 时重新生成
  同参数的 CPU 标量列表来源。其他参数/缓冲区分配及非 meta 结果不改动。
- `transformers.timm.rotary-cat.nonpersistent-init`：原生 HF `_init_weights` 完成后，
  为精确的旧 `RotaryEmbeddingCat`、固定 grid、非 pixel 模式重建 `pos_embed`。
  调用原生 `build_rotary_pos_embed`，FP32 生成后转回原 buffer dtype，并 copy_ 到
  原 buffer，保留身份、device 与 nonpersistent 标记。保持 1.0.16 构造器未传递
  temperature 的实际行为；不自行改变频率公式。不处理 subclass、动态 bands、
  pixel 模式或已经提供原生 buffer 初始化接口的类。

第二项来自修复标量规划后的真实失败：原 12 节点首先达到 7 passed / 5 failed，
5 个失败都为 `test_init_weights_can_init_buffers` 的 `RotaryEmbeddingCat.pos_embed`
不一致。`to_empty` 不保留数据，而 HF 的已有重建分支只识别较新 timm 的接口；
当前 1.0.16 没有这些接口。不能通过把整个构造器搬到 CPU 或跳过 buffer 比较解决。

门控及源码：两个 ID 均限定 timm==1.0.16、torch_musa>=2.9.0,<2.9.1；HF buffer
补丁额外限定 Transformers>=5.16.1,<5.20。EVA constructor 在 timm 1.0.15、1.0.16、
1.0.17 的签名不同（1.0.16 新增 attn_type/pooling/norm 参数，1.0.17 新增 mixed
rope 等参数），故不扩展 timm 范围。三版 constructor 均只有一个直接 linspace 调用。
HF `_init_weights` 在 v5.15.1/v5.16.1/v5.19.0 AST 相同，SHA256
`378c7e429bf99d5180220a73b14d259196e711893fd264bf8f9be09af5a85219`。
timm 1.0.16 constructor AST SHA256
`16d8088f31a38bf6e564ed87ef4efdb30bad0acd22d6c924799ccdb11cd08983`，
RotaryEmbeddingCat class AST SHA256
`9fa3be277020bfc5ddb56870b87824125f6f47fbb03a5b26f69c0e0f73cc6cf7`。
下载的三版原始文件保存在 `p16-v*.py`、`p16-pos-v*.py`，均位于本轮临时证据目录。

定点验证：

- `p16-before.log`：未修复的真实 EVA meta 构造在 linspace/item 失败。
- `p16-meta.log`：depth=0/1/5、rate=0/0.3 与 CPU schedule 一致；所有模型
  parameters/buffers 仍为 meta；真实 constructor signature 一致；自定义层内的
  linspace 仍在 meta；负 depth 保留原异常，退出后 context 正常。
- `p16-trace.log`：首次框架回归定位 torchada factory 的绑定/调用帧差异。
  对应回归覆盖原生/透明包装两种 factory，不将第一次 12 failed 隐藏为通过。
- `p16-contracts-complete.xml`：契约、gate 边界和签名共 131 passed。
- `p16-rotary.log`：CPU/MUSA × fp32/fp16/bf16 六组与正常构造逐位一致，包含
  不同 ref grid、offset、重复初始化、buffer 身份和持久性；unsupported 路径不改动。

设备命令（在 adaptor 根目录，实际使用 S5000 卡 6）：

```bash
TRAINING_MUSA_ADAPTOR_AUTOLOAD=0 TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
MUSA_VISIBLE_DEVICES=6 OMP_NUM_THREADS=2 PYTHONPATH=src \
python tests/timm_meta_smoke.py

TRAINING_MUSA_ADAPTOR_AUTOLOAD=0 TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
MUSA_VISIBLE_DEVICES=6 OMP_NUM_THREADS=2 PYTHONPATH=src \
python tests/timm_rotary_init_smoke.py
```

原 12 节点最终回归使用 `p16-complete/` 的命令和 JUnit；缺失权重初始化使用
`p16-missing-final.xml`，不将测试本身的 skip 计为通过。新增 buffer 修复涉及此前
P08 遗留数值问题，因此另选那 30 个失败节点复跑，结果保存在 `p08-after-p16/`。


P16 最终原节点结果：Gemma3n 3、PE Audio/Video 2、PE Video 5、PerceptionLM 2，
合计 **12 passed / 0 failed / 0 skipped**。`p16-complete-coverage.json` 对照原报告
确认节点集合精确相等。`p16-missing-final.xml` 中 Gemma3n 与 PerceptionLM 的
`test_can_init_all_missing_weights` 均通过，PE Video composite 该测试由上游跳过，
不能将其计为已验证。

P08 后续 30 节点（`p08-after-p16-coverage.json`，精确集合匹配）：

- PE Audio/Video：19 passed。
- PE Video：5 passed、6 failed。
- 全部 21 条 eager/SDPA 数值比较及 3 条 PE Audio/Video offload 数值比较通过。
- 剩余 6 条为 PE Video encoder/composite 各 3 条：CPU offload 断言期望 device_map
  含设备 0，实际不含；bin/safetensors disk offload 被判断为整模型放到 disk。
  原数值不一致已消失，但设备放置失败尚待定位，不能宣称已修复。

此次只复跑这 30 条后续失败，没有把首轮 89 passed 伪装为本轮重新验证的结果。
P16 补齐了原生初始化缺口；其他 P01–P24 未完成项仍保持原状态。
Black、Ruff、`git diff --check`、文档链接检查通过；未修改上游测试、未提交代码。


## P18 / P19：恢复真实运行状态及设备放置复核

新增 `te.musa.runtime-state-probes`（`patches/transformer_engine.py`）。实际 TE 导入
顺序为：root 定义 `patch_after_import_torch` → 导入 `.pytorch` → 调用 patcher。
Hook 在 `.pytorch` exec 前包装父模块 patcher，调用时捕获真实 default-device/autocast
函数；vendor 执行后仅在新函数的 nested code object 和 globals 都属于该 patcher
时恢复它们，capture 查询绑定真实 MUSA API。其他 CUDA/MUSA shims 不移除。
vendor 失败保留原异常；finally 仍恢复已经被覆盖的目标。后写第三方函数不覆盖；
undo 只恢复仍持有的身份，重复调用的记录最多三个条目。

Hook 同时在 TE 包装 factory 前调用原生 `_device_constructors()`，让标准缓存保留
真正执行的 factory identities。否则 TE-first 的首次 device context 会缓存包装器，
而后续内建 factory 不能被 DeviceContext 识别，meta 分配会错误留在 CPU。
这是原生缓存的预热；undo 不清空已被其他消费者使用的标准缓存。

门控精确限定 TE `2.13.0+213a232e`、Torch/MUSA >=2.9.0,<2.9.1，并要求三个已审
source marker。TE `651a47b7` 的 `musa/__init__.py` 与 `213a232e` 的 root 文件含
相同三个假查询，但旧布局的触发边界不同，未开放旧 TE gate。未知 source 和已执行
vendor patcher 的晚安装都拒绝；不把现存假函数当作可恢复的原始句柄。

补充 `torch.default-device.none-context`（`patches/torch/device.py`）：真实运行暴露
Torch 2.9 在 `set_default_device(None)` 后将 context 设为 None，却仍解引用
`.device`。仅当显式 reset 且没有局部 DeviceContext 时返回 CPU，其余状态委派原生。
拒绝非原生/第三方 query，保留参数错误；没有重新实现正常设备查询。
目标使用 `torch._torch_docs:torch.get_default_device` 的已完成模块边界，因为
Torch backend autoload 时 root 尚在初始化，而 `_torch_docs` 已执行完毕；单纯 target
`torch:get_default_device` 在本环境会保持 pending。Torch 2.7.1 也有 None 解引用，
但没有 2.9 的局部 mode-stack 分支，本实现只开放已验证的 2.9 范围并检查 source。

验证证据（均位于 `/tmp/tma-hf29-implementation/`）：

| 证据 | 结果/覆盖 |
|---|---|
| `p18-before.log` | TE 导入后默认设备从 CPU 变成 MUSA；meta 查询仍报 MUSA；MUSA autocast 内假查询为 False，而捕获的真实查询为 True |
| `p18-after-context.log` | 恢复真实查询及 factory cache 后，CPU/meta/autocast 状态一致 |
| `p18-order-final-{torch,transformers,te}.log` | 三种新进程导入顺序全通过：CPU/MUSA/meta 局部/全局 context、None reset、FP16/BF16 autocast 嵌套和实际输出 dtype、真实 MUSAGraph 捕获前/中/后状态及 replay |
| `p18-trainer.xml` | TrainerMixedPrecisionTest fp16/bf16 两项 passed，包含真实训练与梯度缩放检查 |
| `p18-pipeline-coverage.json` | 原报告 7 条 pipeline device 冲突精确集合匹配，7 passed、0 skipped |
| `p19-device-map.xml` | 既有真实 device-map 两种激活入口均通过：显式 CPU/MUSA/整数 map、auto、保存恢复、CPU/MUSA 混合 dispatch |
| `p19-pipeline-contract.log` | 普通 CPU load 无伪 hf_device_map，可创建 MUSA pipeline；显式 map 仍拒绝冲突 device；CPU/disk 分片保持禁止 `.to()`，pipeline 连续两次输出正确，用后参数重新 offload 为 meta |

P19 原有 finalizer 保留，不新增删除 metadata 或绕过 Pipeline 校验的 patch。
本轮没有修改 `model_loading.py` 的生产实现。之前 P08 的 6 条 PE Video 设备放置/
offload 失败另行复跑仍失败（`p08-after-p18/`）；不能因普通 pipeline 已通过而把
这 6 条独立模型放置失败计为修复。


P18/P19 最终契约检查：`p18-contracts-complete.xml` 为 **177 passed、2 deselected**；
两个设备验证随后单独执行，`p19-device-map.xml` 为 **2 passed**，并非将 deselected
视作通过。加入“仅原生 query 可包装”的保护后，TE-first 的完整状态/autocast/graph
smoke 再次通过（`p18-te-final-guard.log`）。Black、Ruff、`git diff --check` 与
文档检查通过。未运行全量测试，未提交代码；其余未完成计划继续保持待实施/待验收。


## P11：DeepSeek/Kimi router masked top-k

新增 `transformers.deepseek-v3.router.valid-topk-indices.torch29`，复用既有局部
`replace_deepseek_router_topk`，不扩大旧 ID 或其他 `_GATES`。门控
Transformers>=5.16.1,<5.20、torch_musa>=2.9.0,<2.9.1。

Torch/MUSA 2.9.0.post1 原生实验 `p11-native.log` 仍复现 8/64 专家行在选择部分/
全部 -inf 时返回重复 255；本轮 256/257 专家的原生样本正常，不能将 255 故障推广成
所有长度都失败。保留旧方案 bounded <=256 作用域及 sorted=False 允许的排序契约；
不改变 logits、group 选择、mask、归一化、routing scale，不在 gather clamp 索引。

源码对照 HF v5.15.1/v5.16.1/v5.19.0，忽略参数类型标注后 router AST 相同，SHA256
`be2a6166c21ec01fb8ee2ee93eaa1572ecfbef3a63785f981d66bb6a183c6aba`；
MoE caller AST 同为
`7338f1b0c37857d78723d923d949375132098b42614c217d6741de815067ffc0`。
实际设备验收为 5.16.1，不将源码一致表述为其他组合已通过训练。

- `p11-router.log`：复用 `tests/deepseek_router_smoke.py`，8/64/256 专家 × 三种
  dtype × 全选/半选 18 组独立 CPU 权重/梯度通过；部分/全 -inf、ties、NaN/Inf、
  values 对应索引、选择梯度、返回结构及全局 topk 所有权检查通过。
- `p11-boundaries.log`：额外 1/2/8/64/255/256/257 专家 × finite/ties/partial/all
  28 组合法唯一索引、values/gather 对应及梯度通过；257 专家保留原生调用结果。
- `p11-gates-final.xml`：18 项门控/拒绝/CPU 透传检查通过，143 个无关测试 deselected。
- `p11-originals/`：两个 modeling 文件各 23 条原失败（含编译、FA2、DeepSpeed），
  使用完整单 rank 环境及独立端口复跑；不筛掉后续不同根因失败。

无当前 2.9 性能基准，不引用旧 2.7 的耗时作为本轮性能结论。完整排序与 Python mode
仍有额外开销；目标是保留正确专家索引和梯度，不宣称吞吐提升。


P11 原失败集合复跑完成：DeepSeekV3 20 passed/3 failed，Kimi_K25 20 passed/3 failed，
总计 40 passed/6 failed/0 skipped。`p11-exact-coverage.json` 对照两个 modeling 文件
各 23 条原记录，确认集合精确相等。Kimi 的 reentrant checkpoint 参数梯度已通过，
因此没有扩大 `transformers.kimi-k25.position.weighted-bags` 的旧 gate。

回归进一步要求修复 2.9 编译路径，不能将它按旧 2.7 策略延期：

1. router 包装原来在 forward 内定义 `RouterTopk` 类，fullgraph 报 LOAD_BUILD_CLASS。
   将类定义移到 patch factory，forward 只创建带 top_k/num_experts 的局部 mode。
   每次调用仍独立，无共享 tensor/可变模型状态；原生计算和 gate 不变。
   `p11-router-hoisted.log` 的 18 组设备参考及选择契约再次通过。
2. P18 恢复真实 autocast 查询后，Torch/MUSA Python wrapper 捕获的 C builtin 不在
   Dynamo fold table 中，fullgraph 无法接收 bool 结果。新增
   `torch.dynamo.autocast.native-probe`，只向复制的 constant_fold_functions 表添加
   原生 `torch._C.is_autocast_enabled` 身份。Torch 原有 GlobalStateGuard.AutocastState
   跟踪所有支持设备（含 PrivateUse1）的 enabled/dtype/cache 状态，不额外固定结果。
3. 状态测试发现 Dynamo 已从 BF16 切换 FP16 时重新调用 backend，但 AOT 仍命中旧
   BF16 artifact，输出 dtype 错误（`p11-autocast-compile-debug.log`）。新增
   `torch.aot-autograd.musa-autocast-cache-key`，在原生 AOTAutogradCacheDetails 完成后
   增加 `(musa_enabled, dtype_if_enabled, cache_enabled)` 字段参与序列化/缓存键。
   保留原字段、异常和缓存设施，不清 cache、不关闭 cache、不改用户 autocast 设置。

两个 compiler ID 仅启用 Torch/MUSA >=2.9.0,<2.9.1。Torch v2.7.1 与 vendor
0fabc3ba 的 guard 结构和 AOT constructor 调用契约均已核对，2.7 也包含 PrivateUse1
状态，但本轮没有扩大 2.7 compile 的运行支持范围。

验证：

- `p11-compiler-contracts.xml`：146 passed、1 个独立设备测试 deselected。
- `p11-autocast-cache-fixed.log`：真实 Inductor fullgraph 前后向通过。
- `p11-autocast-cache-reuse.log`：新进程使用持久缓存，3 次 AOT cache hit；
  disabled → BF16 → disabled → FP16 的 Dynamo backend 调用计数为 `[1,2,2,3]`，
  输出 dtype、输出数值和梯度均正确，第三次复用先前 disabled graph。
- `p11-fullgraph-hoisted.xml`：两模型均能追踪/执行 fullgraph，继续失败在
  `___check_obj_id(kwargs['past_key_values'].layers[0].keys, ...)`，即此前已识别的
  静态 cache 生命周期/地址 guard 问题。测试整体仍是 2 failed，不能计作 fullgraph
  验收通过。原 FA2 两条仍为 dense unequal q/k 限制，另外两条 static-cache
  no-recompile 也保持失败。

cache 状态验证命令（adaptor 根目录）：

```bash
TRAINING_MUSA_ADAPTOR_AUTOLOAD=1 TORCH_DEVICE_BACKEND_AUTOLOAD=1 \
MUSA_VISIBLE_DEVICES=6 OMP_NUM_THREADS=2 PYTHONPATH=src \
python tests/autocast_compile_smoke.py

# 第二个新进程须命中已有 AOT cache 并保持正确状态/dtype
TRAINING_MUSA_ADAPTOR_AUTOLOAD=1 TORCH_DEVICE_BACKEND_AUTOLOAD=1 \
MUSA_VISIBLE_DEVICES=6 OMP_NUM_THREADS=2 PYTHONPATH=src \
python tests/autocast_compile_smoke.py --expect-cache-hit
```

在 class hoist 和 compiler 变更后，另对先前 40 条 passed 节点执行定点回归，
证据位于 `p11-final-regression/`；不将之前的通过状态直接充当修改后的证据。


P11 最终回归：`p11-final-regression-coverage.json` 确认先前 40 条 passed 的精确集合
在最终 class hoist/compiler 实现下仍为 **40 passed / 0 skipped**，两个进程均退出 0。
其中包括 determinism、cache continuation、save/load、DeepSpeed resize，以及 Kimi
reentrant checkpoint 的真实参数梯度。六条剩余测试仍未通过，不计作本项修复成果。

退出阶段观察：上述 DeepSeek 进程在 JUnit 完成、20 passed 之后，由于测试没有显式
销毁 process group，日志出现 destroy_process_group 警告及 MCCL async system error；
退出码仍为 0。另以临时 pytest sessionfinish 插件同步 MUSA 并 destroy_process_group，
重跑相同 DeepSeek 20 条（`p11-clean-teardown/`）仍为 20 passed/退出 0，且不再出现
该 MCCL 日志。插件仅在临时验证目录，未加入生产补丁或修改上游测试；这项诊断不等于
完成多 rank 通信/退出生命周期验收。原始错误日志保留。

本批 Black、Ruff、`git diff --check` 与文档检查通过；未提交代码。


## P12：EOMT FP32 additive mask 与半精度 attention

新增 `transformers.eomt.sdpa.fp32-additive-mask.torch29`，只对
Transformers>=5.16.1,<5.20、torch_musa>=2.9.0,<2.9.1 启用。保留旧 2.7 ID 的 gate。
已有局部修复增加显式 `torch.autocast("musa", enabled=False)`，保证 Q/K/V 的 FP32
提升不被外层 autocast 撤销；保持 mask 的 FP32 dtype、对象、1/-1e9 数值、scale 和
输出 dtype，不转换为 bool 或 -inf。Math 必须允许，Flash-only/dropout/causal/GQA 等
不匹配请求保持原路径。

原生证据 `p12-native.log`：Math 后端在 FP16/BF16 Q/K/V + FP32 mask 时报告
`Unsupported binary mode: ADD ... HALF/BFLOAT16 ... FLOAT`。开启 autocast 后可执行
不等于保留有限 mask 的语义，因此不采用简单依赖 autocast 的绕过。
上游测试在所有 16 个节点均设 `enable_math=True`；`sdpa_kernels` 后缀只是额外启用
Flash/efficient，并非要求 Flash-only。本轮未修改后端全局开关来通过原节点。

源码审计 HF v5.15.1/v5.16.1/v5.19.0：EomtAttention.forward AST SHA256 相同，
`5c903f4f2a03949b9550643754166e4360894b9178afc64f924349703623a553`；
包含 mask 产生逻辑的 EomtForUniversalSegmentation.forward AST 相同，
`978caf143e694ae76269a58d90dce223ccee55a264edd5b8dec967a8f19f28c4`。
真实设备为当前 5.16.1 / Torch-MUSA 2.9.0.post1 / S5000 卡 6。

编译路径另新增两个独立 ID（均限定 Torch/MUSA 2.9.0 线）：

- `torch.dynamo.native-contiguous-binding`：将被 UE8M0 wrapper 遮住的原生
  `torch._C.TensorBase.contiguous` 加入 Dynamo cached method set，保持其他成员、
  原始缓存及 cache_clear 传播。没有扩大到任意 Tensor method 或全局 allow_in_graph。
- `torch.dynamo.sdpa.native-override`：将原生 SDPA builtin 加入 Dynamo cached
  overridable-function set。源码已核对 v2.7.1 与 2.9 vendor：该集合来自公共属性扫描，
  `torch_function_override_enabled` 先检查成员身份，遗漏 native 句柄时会静默绕过
  active TorchFunctionMode。修复前 EOMT FX 图没有 FP32 cast/autocast-disable；修复后
  图中恢复这两个操作。只复制集合并保留/清理两个缓存，不改 SDPA 实现。

验证结果：

| 证据 | 结果 |
|---|---|
| `p12-exact-coverage.json` / `p12-originals/test_modeling_eomt.xml` | 原报告 16 个节点精确集合相等，16 passed / 0 skipped |
| `p12-mask-numeric.log` / `p12-device.xml` | 16 组独立参考值与 Q/K/V 梯度通过；含 fp16/bf16、width 4/32、length 7/425、scale、autocast 内外、完全遮蔽的有限 mask 行；设备测试入口 1 passed |
| `p12-gates-final.xml` | 22 passed（含邻接 router/HF gate 复用），148 无关测试 deselected |
| `p12-dynamo-final.xml` | 158 passed，1 个旧独立设备测试 deselected，不计作通过 |
| `p12-fx-mode-fixed.log` | 真实 EomtAttention 的 Dynamo fullgraph + FX eager backend 前向/参数与输入梯度、重复调用，fp16/bf16 均通过；这不是 Inductor 验收 |
| `p12-sdpa-compile-final.log` | 默认 Inductor 的 EOMT SDPA 核心 fullgraph 前反向/重复调用，两种 dtype 均通过，包含 finite fully-masked row；mask 内容不变 |

普通数值参考沿用独立 CPU FP64；对 -1e9 全遮蔽行，单独用显式 CPU FP32
matmul/add/softmax/matmul 公式保留原有限 bias 的 FP32 舍入语义。没有放宽误差阈值。

**首次额外诊断（已在下节解决）**：`tests/eomt_compile_smoke.py` 保留默认 Inductor 下完整
EomtAttention 的严格 eager 对照，当时 FP16 前向失败（48/224 元素，最大绝对差
约 0.0002746582）。不能将 SDPA 核心通过替代完整层数值通过。证据
`p12-compile-mode-fixed.log`。单独 q projection 的 eager/compiled 结果一致；
TF32 两侧都关闭；临时 `emulate_precision_casts=True` 诊断仍失败，均未写入生产策略。
因此当时不能直接归因于 TF32 或简单的精度转换融合。后续中间结果和生成代码定位见下节。

命令（adaptor 根目录）：

```bash
TRAINING_MUSA_ADAPTOR_AUTOLOAD=0 TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
MUSA_VISIBLE_DEVICES=6 OMP_NUM_THREADS=2 PYTHONPATH=src \
python tests/eomt_mask_smoke.py

TRAINING_MUSA_ADAPTOR_AUTOLOAD=1 TORCH_DEVICE_BACKEND_AUTOLOAD=1 \
MUSA_VISIBLE_DEVICES=6 OMP_NUM_THREADS=2 PYTHONPATH=src \
python tests/eomt_sdpa_compile_smoke.py
```

完整层的失败诊断没有改成 skip/xfail；原 16 个失败修复与额外编译数值缺口分别记录。
P17 的 query offload 三个原失败尚未由本项处理。未提交代码。


## P12 后续：完整 attention 的 addmm 舍入边界（已解决）

新增 `torch.inductor.addmm-preserve-half-upcast`，实现位于
`patches/torch/inductor.py`，不更改模型配置、全局 precision 设置或测试容差。

根因证据：

- `p12-stages.log`：显式返回 q/k/v、attention、flat 和 final output 时，每一阶段
  compiled/eager 最大差均为 0，表明差异与中间结果是否物化有关。
- `p12-inductor-ir.log`：AOT 图保留半精度 addmm；post-grad 后的生成代码将其拆为
  `extern_kernels.mm(..., out=FP16)`，后续 Triton kernel 用 FP32 做 bias 加法并直接
  写入 FP32 Q/K/V，没有保留 addmm 输出应有的半精度舍入。
- `should_prefer_unfused_addmm` 只检查后续是否为 pointwise 使用，因而选择了这个
  unfuse。单独 q projection 没有后续 FP32 转换时不会触发相同优化，这解释了它单测通过。
  `emulate_precision_casts=True` 的早期诊断未改变该 pattern 选择，不作为修复策略。

修复在 `torch._inductor.fx_passes.post_grad` exec 前安装 Hook，包装
GraphPatternEntry 的构造器；仅在注册原生 `unfuse_bias_add_to_pointwise` 且 extra_check
仍为同模块原生 `should_prefer_unfused_addmm` 时包装该 predicate。它首先执行原检查，
再对 MUSA FP16/BF16 addmm 输出沿已列明的 view/reshape/permute 等路径查找 FP32 cast；
存在该转换时保留原生 addmm。CPU、FP32、其他 dtype 转换、其他 pattern/handler 和
不匹配的第三方入口保持原有决策。没有全局关闭 pattern matcher、autotune、fusion 或编译。

注册时的函数指针已经被 pattern entry 捕获，因此只改公开 predicate 模块属性不会生效。
Hook 记录受影响 entry 的弱引用，并在 undo 时仅恢复仍持有的 constructor/predicate
身份，保留第三方后写对象；第二个 constructor 安装失败时回滚第一项修改。

编译缓存同步：Hook 还向原生 FxGraphHashDetails（包含 AOT 子类）的新实例添加
`_tma_addmm_rounding_policy="half-upcast-v1"`，使修复后的缓存键与旧策略隔离。
保留原字段及用户 cache_key_tag；不删除缓存，不关闭缓存。该 MUSA 栈使用新策略后
会首次重新编译；后续稳定键正常命中，CPU 图的 rewrite 决策不变。

门控为 Torch/MUSA >=2.9.0,<2.9.1，另要求精确 source markers。Torch v2.7.1 与
vendor 0fabc3ba 的 predicate/handler AST 相同：

- should_prefer_unfused_addmm：`efdfd82c6384dd677b1db5f8357e1a89c8f5d5c1f975c50f6cf86c1b35956b46`
- unfuse_bias_add_to_pointwise：`8e85a893bda2c610be390747abeb1cafce7e6ea671a0481ca7d9e6bc9acf1629`

GraphPatternEntry 的 dataclass 构造签名、FxGraphHashDetails 构造签名和 compile_fx 的
codecache → post_grad 导入顺序均已核对。本轮不扩大 2.7 compile 支持。

验证：

| 证据 | 结果 |
|---|---|
| `p12-rounded.log` | 隔离缓存中的默认 Inductor，完整 EomtAttention FP16/BF16 前向、输入/参数梯度和重复调用通过 |
| `p12-rounded-default-cache.log` | 包含旧失败产物的默认缓存目录，新增策略键后通过 |
| `p12-rounded-cache-reuse.log` | 新进程 2 次 AOT cache hit，FP16/BF16 全部数值/梯度检查仍通过 |
| `p12-rounded-new-shape.log` | 序列长度 9 的新 shape，AOT cache hits=0；两种 dtype 的冷编译前后向通过，并断言原生 pattern entry 确实持有修复 predicate |
| `p12-addmm-contracts-final.xml` | 132 passed；含 bounded predicate、两个 cast 入口、view 路径、非 MUSA/未知 source 拒绝、门控、原异常、undo、第三方所有权及部分安装失败回滚 |

此前失败诊断已成为正常回归脚本 `tests/eomt_compile_smoke.py`。默认长度 7；
`--new-shape` 验证长度 9；`--expect-cache-hit` 验证独立新进程的持久缓存复用。
所有比较继续采用原默认 assert_close 阈值，没有放宽数值标准。
未测吞吐/峰值显存，也未宣称 max-autotune 等其他编译配置已验证。

```bash
TRAINING_MUSA_ADAPTOR_AUTOLOAD=1 TORCH_DEVICE_BACKEND_AUTOLOAD=1 \
MUSA_VISIBLE_DEVICES=6 OMP_NUM_THREADS=2 PYTHONPATH=src \
python tests/eomt_compile_smoke.py

TRAINING_MUSA_ADAPTOR_AUTOLOAD=1 TORCH_DEVICE_BACKEND_AUTOLOAD=1 \
MUSA_VISIBLE_DEVICES=6 OMP_NUM_THREADS=2 PYTHONPATH=src \
python tests/eomt_compile_smoke.py --expect-cache-hit
```

P12 原 16 节点通过记录保持有效；本轮关闭其额外整层编译数值缺口。P17 offload 等
其余未完成计划继续保持原状态。未提交代码。


## P17：EOMT / VideoMT query offload 访问

新增 `patches/transformers/query_offload.py`：
`transformers.eomt.query.offload-access`、`transformers.videomt.query.offload-access`。
只在 MUSA 输入的原 forward 作用域中，拦截该 query 的精确
`weight[None, :, :]`。query 必须为原生 nn.Embedding，具有现存 `_hf_hook`、meta
权重，权重 shape 与 num_embeddings/embedding_dim 一致，且 padding_idx/max_norm
为 None、sparse/scale_grad_by_freq 未启用。CPU 输入、真实非 meta 权重、Tensor/
Embedding subclass、其他索引和不匹配配置保留原路径。

命中后用完整有序 CPU int64 query IDs 调用同一个 Embedding 子模块。Accelerate
原 pre_forward 负责移动 IDs/加载权重，post_forward 负责重新 offload；补丁不直接
调用或改写 hook，不缓存权重，不把整个模型搬上卡，不改预算，不使用 to_empty。
保留原 expand、最终 device 转换、VideoMT propagated query/update 及全部模型逻辑。
VideoMT 每帧重新读取当前 query.weight，兼容 post_forward 更换 meta Parameter 身份。
代价为一次 query 大小的 embedding 输出及 IDs；未测吞吐，不作性能改善承诺。

门控：Transformers>=5.16.1,<5.20、Accelerate==1.12.0、torch_musa>=2.9.0,<2.9.1。
两模型 forward 在 HF v5.15.1/v5.16.1/v5.19.0 AST 一致：

- EOMT：`978caf143e694ae76269a58d90dce223ccee55a264edd5b8dec967a8f19f28c4`
- VideoMT：`7873ddf26bd195495bdef46e9ee870df72b3939f05d0e507d410b1f190732ab1`

Accelerate v1.11.0/v1.12.0 的 add_hook_to_module、AlignDevicesHook.pre_forward、
post_forward AST 相同，分别为：
`911f7516fe49c84d2c7ec4b9061442b1e3eb7ad47a6698fe9dcd856737ec65ef`、
`45f15f6de06196bf07844bf269a82045df7851d7af115782b68036b756d782aa`、
`2098f6091db1158bcf65b5c3ef4e5e84f4822fbba8a3bef2dac3cb5f43c8198d`。
本轮仅开放已安装且完成运行验证的 1.12.0；下载源码保存为 `p17-hooks-v*.py`。

验证（当前 HF 5.16.1、Torch/MUSA 2.9.0.post1、S5000 卡 6）：

| 证据 | 结果 |
|---|---|
| `p17-final-originals/` / `p17-exact-coverage.json` | 两模型各 CPU、disk bin、disk safetensors 三个原失败，精确集合匹配：6 passed / 0 skipped |
| `p17-contracts-final.xml` | 143 passed：参数转发、错误和 mode 清理、精确索引、缺失 hook、非默认选项、CPU/子类/形状拒绝及门控 |
| `p17-query-dtypes.log` | FP32/FP16/BF16 × none/CPU/disk 九组；每组连续 3 forward，两次 query 读取；加载后输出正确、query 重新 meta、每个 offload 组确有 6 次子模块调用；无 offload 的 input/query 参数梯度与 CPU 参考一致 |
| `p17-query-smoke.log` / `p17-query-dtypes.log` | 同一个无补丁直接 weight 访问独立复现 cannot copy out of meta，证明不是移除了测试前提 |
| `p17-videomt-frames.log` / `p17-videomt-final.log` | 真实 VideoMT，batch=2、frames=3，CPU/disk 两种 offload 连续 2 forward；mask/class logits 和 last_hidden_state 与非 offload 模型一致，每组 6 次 query hook，调用后权重回到 meta |

原 VideoMT tester 默认只有 1 帧，因此多帧验收单独执行，覆盖首帧和 propagated-query
两个源码访问点。真实多帧模型验收使用 FP32；三 dtype 矩阵为 query 小模型，不扩大
为整模型半精度 offload 训练支持声明。Accelerate offload 验收为推理；未声称支持
通过 offloaded 参数反向训练。

```bash
TRAINING_MUSA_ADAPTOR_AUTOLOAD=0 TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
MUSA_VISIBLE_DEVICES=6 OMP_NUM_THREADS=2 PYTHONPATH=src \
python tests/query_offload_smoke.py

TRAINING_MUSA_ADAPTOR_AUTOLOAD=1 TORCH_DEVICE_BACKEND_AUTOLOAD=1 \
MUSA_VISIBLE_DEVICES=6 OMP_NUM_THREADS=2 PYTHONPATH=src \
python tests/videomt_query_offload_smoke.py
```

Black、Ruff、diff 检查通过，未修改上游断言或修改原测试输入，未提交代码。
其他未完成计划继续保持原范围。


## P15：LightGlue / SuperGlue matching max 布局

新增两个独立 2.9 变体：
`transformers.lightglue.matching.max-layout.torch29`、
`transformers.superglue.matching.max-layout.torch29`。
复用原局部 `replace_keypoint_matching_max_layout`，保持旧 2.7 gate；只物化原 matching
函数内的 MUSA fp32/fp16/bf16、rank=3、batch=1、末维 stride=1、行间有孔的 max
reduction 输入。返回 values/indices、first-index tie 规则和梯度保持原生，不改变阈值、
匹配排序、坐标或置信度。

门控为 Transformers>=5.16.1,<5.20、Torch/MUSA>=2.9.0,<2.9.1。
HF v5.15.1/v5.16.1/v5.19.0 中两个目标 AST 均一致：

- LightGlue get_matches_from_scores：`2bed59b28c972df8896116fb62b0e42b5cc08f91719f62ae18fff18d8922e1b3`
- SuperGlue _match_image_pair：`ca1bc01798c8ff0d2ab12e039d1be6cc7a0a456a4b4fdfe0c889402baf3ae915`

当前 Torch/MUSA 2.9.0.post1、S5000 卡 6 的证据：

| 证据 | 结果 |
|---|---|
| `p15-native.log` | 原生带孔 score view 的 max values 与 CPU 不同（首个 23 元素输出全部不一致） |
| `p15-fixed.log` | 初始 36 组 dtype/layout/dim/keepdim、ties/NaN/gradient 检查通过 |
| `p15-device.xml` | 扩展全 tie 行后的 48 组 values/indices/gradient 检查与错误清理、global ownership 通过；pytest 设备入口 1 passed |
| `p15-contracts.xml` | 155 passed，1 个设备测试先 deselected、随后单独执行如上；包含两变体独立 gate 及 CPU/subclass/out/错误契约 |
| `p15-originals/` / `p15-exact-coverage.json` | 原 4 节点精确集合：LightGlue/SuperGlue batching 各 1 passed；pipeline 2 failed，0 skipped |

**pipeline 归因修正**：原 `592 != 698` 比较的是首匹配点 x 坐标，不是匹配数量。
相邻实施方案中这一描述已纠正。当前默认 pipeline 实际设备为 MUSA，与旧 2.7 历史
记录中默认 CPU 的环境不同，不能直接沿用旧设备结论。

固定本轮 model commit `f4041f88aa6789c46558efaafc98316c6b58a382`（
`magic-leap-community/superglue_outdoor`）、dataset fingerprint `baf8493dce90120c`，
image processor 为 SuperGlueImageProcessor；同一图像对的结果为：

| 执行 | 第一匹配点 image0 → image1 | 第一分数 | 测试预期点的当前 rank / score |
|---|---|---:|---|
| CPU（adaptor 激活但 CPU 路径透传） | (592,387) → (357,366) | 0.9905543923 | 第二 / 0.9905459285 |
| MUSA（2.9 max-layout 变体） | (592,387) → (357,366) | 0.9905539155 | 第二 / 0.9905459285 |
| CPU（adaptor autoload 关闭，相关 patch 未应用） | (592,387) → (357,366) | 0.9905543923 | 第二 / 0.9905459285 |

三种执行均得到 272 个匹配；测试预期的 (698,469) → (434,440) 实际存在，只是排名第二。
CPU 前两名分数相差约 8.46e-6。证据 `p15-pipeline-probe.log`、
`p15-pipeline-rank.json`、`p15-cpu-unadapted.log`、`p15-cpu-unadapted.json`。
这是当前 CPU 也可复现的首点排序基线差异，不证明 checkpoint 已变化，也不应通过
降低精度、重排结果或修改原断言强制得到指定首点。两个原 pipeline outcome 保留 failed。

本项设备 max 缺陷和两个模型 batching 已修复；不宣称两个 pipeline 测试已经通过。
未运行上述模型标记为 slow 的 compile/training 测试，也不扩大为这些路径已验收。
Black、Ruff、diff 检查通过，未提交代码。


## P20：FP8 output_dtype 弃用策略复核（不新增生产告警）

`p20-cpu-originals.xml` 在 `TRAINING_MUSA_ADAPTOR_AUTOLOAD=0`、
`TORCH_DEVICE_BACKEND_AUTOLOAD=0`、`TRANSFORMERS_TEST_DEVICE=cpu` 下执行原两节点，
均仍为 **FutureWarning not triggered**。只使用原测试已有的 kernel/arch stub；
没有改原断言。runner 的 te_jit_compat 只补 TorchScript factory alias，不修改 FP8
函数或 warning 策略。两项失败保留为原生测试期望与当前弃用策略不一致，不计作修复收益。

当前 5.16.1 的两个原目标均使用
`@deprecate_kwarg("output_dtype", version="v5.16")`。
原生装饰器默认 `warn_if_greater_or_equal_version=False`，到期后将 NOTIFY 改为 NONE。
故 5.16.1 不应凭空新增这条警告。DeepGEMM 的这个 linear 函数不是 adaptor 的替换目标。

本地 tags 实际声明核查：

| HF tag | finegrained_fp8_linear | deepgemm_fp8_fp4_linear |
|---|---|---|
| v5.16.1 | 声明 output_dtype，装饰器默认到期不警告，数值忽略该值 | 同样声明/忽略，默认到期不警告 |
| v5.17.0 | 参数与装饰器删除，额外关键字/位置参数须拒绝 | 仍保留参数与同一装饰器 |
| v5.19.0 | 与 5.17 的删除契约相同 | 仍保留参数与同一装饰器 |

不能将“5.17 删除参数”推广到 DeepGEMM。现有 FP8 wrappers 继续按捕获函数签名
选择 legacy/modern 变体，不改已有 version gate。

已修正文档性误导：`fp8_block.py` 的旧注释声称位置转发会保留原装饰器的 warning 行为，
这对仍有警告的旧版本并不成立。现在明确：受支持的 5.16.1 已关闭该通知，当前位置
转发保持该版本的契约；不声称保留 5.15 等未启用版本的关键字来源。生产转发代码、
本地算法和 provider 选择均未改动。

验证：

- `p20-contracts.xml`：25 passed、5 个旧设备测试 deselected；使用真实 upstream
  decorator 和显式版本 stub 验证 5.15.1 告警、5.16.0/5.16.1/5.17.0 过期不告警；
  三种 wrapper 验证未传、显式 None、keyword/positional、重复/非法 kwargs、
  bias/activation_scale 转发及 modern 声明拒绝旧参数。
- `p20-local-provider.log`：真实 5.16.1 finegrained 原函数与三个 adaptor wrapper
  在 CPU provider override 下保持 dtype、bias 数值和 activation_scale 身份；
  MUSA dynamic-block/static-block/tensor-scale 三条本地路线各四种调用形式，
  输出 dtype 跟随 BF16 输入，结果逐位一致，均不发 output_dtype FutureWarning。
  本地路线确认 `_FINEGRAINED_FP8` 始终为 None，没有被 Hub provider 接管。
- 原两条测试的 failed 状态与上面契约测试的 passed 分开记录，没有把它们改为 skip/xfail。

建议上游按实际版本策略调整测试：5.16.1 检查参数被忽略且无过期通知，5.17+ 的
finegrained 接口检查拒绝已删除参数，DeepGEMM 按其实际装饰器独立检查。
本任务未修改相邻 Transformers 测试，也未向外部提交消息或 PR。

```bash
TRAINING_MUSA_ADAPTOR_AUTOLOAD=0 TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
MUSA_VISIBLE_DEVICES=6 OMP_NUM_THREADS=2 PYTHONPATH=src \
python tests/fp8_deprecation_smoke.py
```

该验证聚焦调用/弃用契约，不替代完整 FP8 训练或梯度验收。未提交代码。


## P21：codec-less torchvision 的 HF CPU 图片读取兼容

新增 `patches/transformers/image_codecs.py`：

- `transformers.images.cpu-codec-fallback`，只替换 `transformers.image_utils:decode_image`。
- `transformers.{detr,conditional_detr,deformable_detr,grounding_dino,yolos}.annotations.cpu-codec-fallback`，
  分别替换这五个 image_processing 模块的 `read_image` 别名。原报告的 annotation
  失败分布为 2/2/2/1/2，共 9 条，不仅是最初列出的三个 DETR 模块。

未替换 torchvision 公共函数、已安装 wheel、HTTP/base64 loader、resize、normalization
或 downstream device placement。HF RGB/UNCHANGED 的 PNG/JPEG 在已确认缺少对应
native codec 时由 CPU decoder 处理；其他格式/模式、非法或非 CPU/非 strided encoded
Tensor、TorchScript/tracing、Pillow 宽松截断策略继续原入口。解码错误不捕获重试。
Python 层第三方 decoder 不替换；原 read_file 仍负责文件读取与错误。

能力 gate 同时包含：HF>=5.16.1,<5.20、torchvision==0.22.1+6b25dcc、Torch/MUSA
>=2.9.0,<2.9.1，以及 image.so 的编译缺失字符串、原生 `_jpeg_version()==-1` 和
Pillow JPEG/zlib feature。正常 codec build 或不可确认的构建不启用该兼容。能力检查
在 factory 执行，不逐图片试错，不吞掉网络/损坏数据错误。

当前实测依赖：Pillow 11.3.0（JPEG/zlib 可用）、NumPy 1.26.1、OpenCV 4.10.0。
普通 PNG/JPEG 使用 Pillow；16-bit 彩色/灰度-alpha PNG 因 Pillow 会丢弃低位，按需
导入已有 OpenCV 保持 uint16。未安装 OpenCV 时该分支明确暴露依赖错误，不返回损失
精度的图像。没有自动安装/升级依赖。README 中英文与 NOTICE 已同步该可选依赖边界。

像素契约：

- PNG 的 RGB、灰度、RGBA/LA 输入；UNCHANGED palette 保留 ID，RGB palette 按色表解码。
- 8-bit 返回 uint8；16-bit 灰度/RGB/gray-alpha/RGBA 返回 uint16。RGB 转换保留位深、
  去除 alpha 而不混合背景。原方案中“始终 uint8”的描述已按 torchvision 0.22.1 修正。
- 默认不应用 encoded-image EXIF；显式 True 应用方向 1..8。HF PIL 分支仍由原代码
  exif_transpose，与路径/base64/URL 分支的既有差异保留。
- JPEG UNCHANGED 的 CMYK 使用 libjpeg 相对 Pillow 的反相约定；RGB/灰度 JPEG 的
  解码精度采用与 torchvision 原测试一致的独立 libjpeg 路线比较（abs mean diff < 2）。
- PNG 校验 chunk checksum 后解码，损坏字节明确失败；GIF 等未覆盖格式仍调用原函数。

源码审计：torchvision v0.21.0/v0.22.1 的 decode_image/read_image AST 一致，分别为
`5138bbaea1b91603e10c275363004507a60820bf624b39558a82194c51e754fb`、
`bf1c2e5e408036eae5258f10da405d624ad36cca1f07f9793f40c5ad753008e1`。
本地 vendor checkout 为 `6b25dccdafb94e90f24c4e80070d9d7db747fdb6`；其 C++
PNG/JPEG 模式、uint16 与 CMYK 约定也已对照。五个 HF annotation 模块在 v5.15.1/
v5.19.0 都从 torchvision.io 导入 read_image，并以 `read_image(annotation_path)`
调用。部署仍锁定本轮实际 vendor build，不扩大成通用 torchvision 替换。

验证结果：

| 证据 | 结果 |
|---|---|
| `p21-contracts-final.xml` | 199 passed；包括独立 PNG 像素/色表/alpha/16-bit goldens、JPEG 跨 decoder 对照、CMYK、EXIF、URL timeout/base64/path/PIL 策略、错误/委派、CPU placement、能力探针及六个 ID 的 gate |
| `p21-originals/` | 41 个文件中原 129 个 codec 失败定点回归，129 passed / 0 skipped；含 120 个 image-loader 路径和 9 个 annotation 路径 |
| `p21-exact-coverage.json` | 与原 failures.jsonl 的 PNG/JPEG codec 失败节点集合精确相等，无缺失或额外节点 |

16-bit PNG goldens 由已知 uint16 像素、标准 PNG chunk/CRC 和 zlib 编码构造，覆盖
0/1/255/256/32768/65535，避免用被测 decoder 自己生成期望值。JPEG 使用当前 OpenCV
的独立 libjpeg decoder 作数值对照；采用上游既有容差，未调整 Transformers 原断言。
本次回归每文件新进程，最多两进程并行，使用独立端口；没有重新跑全量测试。

Black、Ruff、diff 与文档检查通过。该项是可选构建兼容，不是 MUSA kernel 修复。
未提交代码；其他未完成计划继续保持原状态。


## P09：MUSA Inductor BMM 的 singleton zero-stride

新增 `torch.inductor.bmm.musa-singleton-strides`，实现于 `patches/torch/bmm.py`。
门控 Torch/MUSA >=2.9.0,<2.9.1，另核对 kernel/bmm.py 中 native extern 注册源码。

原生证据：`p09-native.log` 显示 FP32/FP16/BF16 的 `(8,1,16)/(16,0,1)` 左输入均因
`invalid parameter lda 0` 失败；`.contiguous()` 保持原 stride，因此仍失败。仅改变
singleton 的 view stride 或真实 clone 都可执行。不能把合法 Tensor stride 等同于
muDNN descriptor 已支持。

实现边界：

- 在 `torch._inductor.kernel.bmm` exec 前包装 ExternKernelChoice 构造器，只识别
  native bmm/bmm_dtype 的已审注册。generated Python code 从 extern_kernels 获取
  修复 callable；普通 `torch.bmm` 和其他 extern 没有替换。
- 只规范化 plain MUSA fp32/fp16/bf16、合法非空 rank-three BMM 的 size=1/stride=0。
  不改变多元素维的 stride，不改 dtype、数据或 storage offset。
- 当 input 内部不重叠可确认时使用 view；可能重叠或非 dense 时真实 clone。
  这是因为对 overlapping leaf 增加 as_strided 可能重新分配梯度，不能仅据前向相等
  就认定正确。广播数据须真实物化，不能伪造 stride。
- 合法 singleton-strided out 使用共享存储 view 调用原 kernel，返回原 out 对象，
  保持 out stride/offset/data_ptr；多元素 zero-stride out、子类、非 strided/nested、
  非 MUSA/非支持 dtype、empty、非法调用交还原入口。不捕获执行错误重试。
- 保留原 C overload 与 torchada out_dtype 参数转发；未扩大 out_dtype 算法支持。
  原生 C++ wrapper codegen 仍保留其原 cpp kernel，不属于本 Python-extern 变体验收。
- 在调用边界激活前启动新进程；undo 仅恢复仍持有的 constructor/namespace entry，
  保留第三方后写对象。缓存 Python 代码读取同一 extern namespace，不修改生成产物。

源码审计覆盖 Torch v2.7.1 与 vendor 0fabc3ba 的 ExternKernelChoice.__init__/
to_callable/call_name 契约，以及当前 kernel/bmm.py 注册和 MUSA Matmul.cpp BmmCall
的 leading stride 处理。2.7 compile 支持范围没有扩大。

完整布局记录：`p09-layout-detail.json` 从原 44 个 JUnit traceback 定位各生成文件，
全部仍存在且行内容与 traceback 一致；只读这些文件，未修改任何产物。
`p09-layout-groups.json` 按两输入 shape/stride/offset 与 out 分配信息分为 17 组，
实际 out 均为 FP32。除 attention `(B,1,K)` 行 stride=0 外，还包括 RoPE 的
`(6,4,1)/(0,1,0)` 与 `(6,1,1)/(1,0,0)` 等广播/多 singleton 组合。

| 证据 | 结果 |
|---|---|
| `p09-exact-layouts.log` | 17 组原始布局的 native 调用全部失败；相同输入/out 经 registered extern 后全部与 CPU 参考一致 |
| `p09-device-final.log` | 三 dtype × row/column/batch/both/broadcast-left/broadcast-right/offset 共 21 组，值和梯度通过；out 身份/stride/offset/pointer 不变；empty 和真实 MUSAGraph replay 通过 |
| `p09-contracts-final.xml` | 131 passed，含 stride 边界、调用错误、CPU 透传、注册/撤销、第三方所有权、源码拒绝和版本 gate |
| `p09-originals/` / `p09-exact-coverage.json` | 原 44 个 BmmCall 节点精确集合相等：43 passed / 1 failed / 0 skipped；所有 compilation-all-outputs 节点通过 |

唯一剩余节点是 Qwen4Exp 的 `test_static_cache_no_recompile_with_smaller_length`。
已越过 BMM；现有失败为 `layers[1].indexer_keys` 及 `layers[1].keys` 的
`___check_obj_id` guard，属于之前已识别的 cache 生命周期/重编译问题，仍保留 failed。
不把 43 个通过外推为其他 static-cache no-recompile 节点已修复。

```bash
TRAINING_MUSA_ADAPTOR_AUTOLOAD=1 TORCH_DEVICE_BACKEND_AUTOLOAD=1 \
MUSA_VISIBLE_DEVICES=6 OMP_NUM_THREADS=2 PYTHONPATH=src \
python tests/bmm_singleton_smoke.py
```

未测 Python metadata 开销/clone 的吞吐与峰值显存，也未宣称 C++ codegen 或其他编译
配置已验证。本项没有关闭 compilation/graph/cache 功能，未提交代码。

## Static cache：新缓存身份导致的重复编译（2026-10-20）

新增三个独立 AttrPatch，位于 `patches/transformers/static_cache.py`：

- `transformers.cache.kv.musa-static-input`
- `transformers.cache.indexer.musa-static-input`
- `transformers.cache.linear.musa-static-input`

这是 P05/P09/P11 原节点越过早期故障后的共同后续问题。HF `_prepare_static_cache`
每次 generate 新建缓存，仅保持最大长度；原初始化用 `mark_static_address(..., guard=True)`。
当前 Torch builder 将这类 tensor 安装为带 ID_MATCH 的图常量，因此第二次生成仍编译。
修复在原生初始化之后，仅把已标记的 plain MUSA tensor 改为 `guard=False`，保留 static
输入语义，让 graph trees 对指针变化做原生校验和重录。不复用用户已返回的 cache，
不替换 tensor/storage，不删除标记，不改变全局 mark_static_address 或编译配置。
CPU、tensor subclass、编译中的初始化、未标记的 record_past conv state 保持原行为。
若 inline modules 与 graph input mutation 两项均关闭，保留 guarded 标记。

源码对照：HF v5.15.1/v5.16.0/v5.16.1/v5.17.0/v5.18.0/v5.19.0 的 StaticLayer
初始化 AST 相同；v5.18 indexer 从已有计数 tensor `.to(device)` 改为本地创建 long
标量，但目标属性及标记契约不变。LinearAttentionLayer 的参数、state_idx 和两类
标记入口相同。当前 gate 为 HF >=5.16.1,<5.20、Torch/MUSA >=2.9.0,<2.9.1；
只在原生模块/类方法身份及 mark_static_address 源码名字相符时包装。
Torch 0fabc3ba builder guarded 分支及 MUSA 08d66e7 graph static pointer invariants
均经源码核对；本轮设备结论仅覆盖当前 5.16.1 / 2.9 vendor build。

本轮证据在 `/tmp/tma-hf29-implementation/`：

| 证据 | 结果与范围 |
|---|---|
| `cache-contracts.xml` | 147 passed，含本项 CPU/错误/未知来源拒绝/三 ID 门控及既有签名审计；首轮测试误用 report.reason，已改为真实 detail 字段重跑通过 |
| `cache-static-final.log` | 原生 KV/indexer/linear、CPU/record_past/配置边界及交错缓存值、graph 重录重放全部通过；退出码 0 |
| `cache-originals.xml` | 正式注册入口，无诊断 monkeypatch：Afmoe 与 Qwen4Exp 原 `test_static_cache_no_recompile_with_smaller_length` 共 2 passed / 0 skipped |
| `cache-model-probe-kv-only.xml` | 隔离诊断：仅 KV/indexer 后 Afmoe 通过，Qwen4Exp 仍因 conv_states identity 失败；这是增加 linear 变体的直接证据 |
| `cache-model-probe-linear.xml` | 临时完整候选对 Qwen4Exp 1 passed；正式结果以上一行 originals 为准 |
| `cache-static-long-probe.log` | 保留 132 份不同地址缓存：独立 CPU 数值对照通过、Dynamo 仅编译一次，但累计 132 个 graph；不能宣称新地址零重录或 graph 数有界 |
| `cache-release-probe.log` | 每轮释放缓存、140 轮各执行三次：所有旧 tensor 弱引用失效，地址复用、graph 数始终 1、Dynamo 编译一次；这不是内存碎片负载或任意 allocator 行为的证明 |

运行时重录策略保持原生：`inline_inbuilt_nn_modules=True` 时不执行意外重录上限；
否则当前默认 128 的上限可能导致原生退出 graph 路径。补丁不扩大上限或删除检查。
长时间保留不同缓存会增加 graph 数，尚未评估真实模型的显存/延迟代价。

独立设备入口 `tests/static_cache_graph_smoke.py` 检查三个缓存交错更新、CPU 参考、
graph 重录及再次复用；还检查原生 KV/indexer/linear 初始化、CPU、record_past 和
禁用指针重录能力时的标记边界。正式模型节点仅证明重编译断言通过；DeepSeek/Kimi、
encoder-decoder/offload、完整生成输出及缓存返回后的继续使用仍需后续定点验收。
本项保持“已实现、部分硬件验收”，不把整体计划或 P05/P11 标记完成。

## Static cache 后续：完整生成输出的 graph 生命周期（2026-10-20）

`cache-deepseek-kimi.xml` 已将 P11 的四个编译失败节点复跑为 **4 passed / 0 skipped**：
两个模型各自的 fullgraph（含动态 cache 参考值对比）及 static-cache 缩短长度测试。
这不是重新执行原 46 条集合；原 40 条的历史证据保留，两条 FA2 unequal q/k 仍未修复。

进一步的完整数值检查暴露了此前 shape-only 检查遗漏的问题：HF `_sample` 已复制
logits，却把 compiled forward 的 attention/hidden tensor 直接存入最终返回值。
同次生成中的下一次 graph replay 会使早先的 attention 输出不可读取，报
`accessing tensor output of CUDAGraphs that has been overwritten by a subsequent run`。
`cache-generation-llama.log` 记录本轮复现；禁用三个 static-input ID 后的
`cache-output-native-identity.log` 仍在首次生成复现相同错误，证明它不是这些 ID 引入的。

新增 `transformers.generation.musa-graph-output-lifetime`，实现于
`patches/transformers/generation_outputs.py`。在 `PreTrainedModel.get_compiled_call`
返回的真实 `_compiled_call` 外建立调用包装，执行图之后、后续 replay 之前，复制
no-grad `ModelOutput` 的 plain MUSA attentions/hidden_states、decoder 对应字段及
cross_attentions。保持嵌套 tuple 和重复 tensor 的别名一致；返回原 ModelOutput
对象，更新字段同时遵守其字典同步契约。logits、past_key_values 不复制/替换；
CPU、Tensor subclass、grad-enabled、非 ModelOutput 和原生 eager 例外路径保留。
不改变生成的 token、精度、graph/compile 开关，也不捕获 kernel 错误后换实现。

源码对照：HF v5.15.1、v5.16.0、v5.16.1、v5.17.0、v5.18.0、v5.19.0 的
get_compiled_call AST 相同。gate 为 HF >=5.16.1,<5.20，Torch/MUSA >=2.9.0,<2.9.1；
factory 检查原方法模块、qualname、`_compiled_call` 入口。返回 callable 的 variadic
签名用于保留不同模型的原 Module.__call__ 参数，已纳入专门签名审计说明。

新增 `tests/static_cache_generation_smoke.py`，以微型 Llama/Bart 检查三次不同输入、
生成长度 4/2/3 的全部公开返回值（cache 除外逐字段比较，atol/rtol=1e-5），并保留
旧返回对象验证后续生成不改写其值；KV/cross cache 对先前快照零容差比较，Llama
还用第一份保留 cache 继续一步，与其提前复制的独立 cache 计算结果比较。
reference 使用原 eager 路径，受测路径保持 fullgraph；只对 reference 使用 force_eager。

当前额外限制：Llama/Bart 的 `--offload` 均在 Dynamo 追踪
`torch.cuda.default_stream(...).wait_stream(self.prefetch_stream)` 时报非 Tensor Stream
返回错误（`cache-generation-{llama,bart}-offload.log`），尚未进入完整数值验收。
源码指向 Torch `variables/builder.py` 的 StreamVariable 判定只列出设备接口的
current_stream；MUSA trace_rules 却将 default_stream 注册为普通 in-graph 函数。
后续须独立修复 default-stream 追踪及流同步契约；不能用 current_stream 替换
默认流、忽略 wait_stream 或关闭 fullgraph。此失败不标 skip，也不宣称 offload 支持完成。

`cache-output-contracts.xml`：**162 passed**，覆盖可选字段/重复别名、cache/logits
身份、CPU/子类/grad/non-ModelOutput/eager 例外、原生异常、版本门控及签名审计。
保留可选输出需要独立存储；本轮没有吞吐/峰值显存基准，不宣称无额外开销。

本批最终结果：

- `cache-generation-llama-final.log`、`cache-generation-bart-final.log`：均退出 0；
  每模型三次生成的所有公开数值字段、旧返回输出与 cache 不变性通过；Llama 旧 cache
  续用检查当时报告通过，但其容量前提不足，该部分证据已撤回并由下节 capacity 检查替代。中间测试脚本的 snapshot 同名局部变量错误已修正，失败日志另存
  `cache-generation-*-harness-name-error.log`，未改生产行为或容差。
- `cache-output-originals.xml`：新增输出包装后再跑 DeepSeek/Kimi 的四个编译节点，
  加 Bart/Llama 的 compilation-all-outputs，共 **6 passed / 0 skipped**。
- Black、Ruff、文档链接/示例检查及 diff 检查通过。没有提交、修改安装源或重跑全量套件。

Offload 后续诊断（非生产修复）：`cache_default_stream_probe.py` 在独立进程中仅将
确切 native default_stream 的 traced output 包装为 StreamVariable，保留原调用与
wait_stream。`cache-default-stream-probe.log` 表明它越过第一处错误，继续失败在
`Cache.prefetch` 的 `with self.prefetch_stream`（Unsupported context manager）。
因此只补 default_stream 返回类型不足以完成 offload；还须核对直接 Stream 上下文的
进入/退出和流恢复，再验证多层异步预取/回传。没有把该诊断 monkeypatch 注册到生产。

## Offload：默认流追踪、预取上下文与 Bart cross-cache 复用（2026-10-20）

新增三个独立 ID：

| ID | 实现与边界 |
|---|---|
| `torch.dynamo.musa-default-stream` | `patches/torch/streams.py`，仅将确切 native MUSA default_stream 的 FX 返回值标为 StreamVariable；保留函数、device 参数、wait 调用及其他所有 traced output。来源不匹配或已显式包含 default_stream 处理时拒绝。 |
| `transformers.cache.musa-prefetch-stream-context` | `cache_offload.py`，只在编译中的选中 MUSA 层使用 `torch.musa.stream(prefetch_stream)`。保留原线性/滑窗排除、查找/回绕、无合法层时 ValueError；eager/非 MUSA 委派原方法。没有直接扩展所有 Stream 上下文的编译支持。 |
| `transformers.bart.cross-cache.offload-reuse` | `cache_offload.py`，仅在 no-grad、plain MUSA 输入、已更新的非滑窗 cross layer 且 offloading 时，补该层预取、真实 default-stream wait、原 attention、finally 回传。原 K/V 投影不重算，cache 对象不替换；初次填充、self-attention、CPU/子类/grad/常驻路径保留。 |

第一个缺口来自 vendor trace_rules 把 default_stream 登记为 in-graph 函数，但
Torch builder 仅把设备接口 current_stream 归类为 StreamVariable。第二个缺口来自
HF 在 >=2.7 时使用直接 `with torch.Stream`，当前 Dynamo 仅支持 backend 的显式
stream-context 形式。第三个缺口独立于前两者：Bart `is_updated` 分支直接读取跨注意力
层的 keys/values，绕过 Cache.update 中的预取和 offload 生命周期。补齐前两项后，
Bart 从 Stream 错误推进到 MUSA/CPU matmul FakeTensor device mismatch；三项结合后
真实 offload 生成通过。

版本与源代码证据：`cache-stream-source-audit.json` 保存 HF 六个 tag 的 commit、
签名和函数 AST SHA256。v5.15.1/v5.16.0/v5.16.1/v5.17.0/v5.18.0/v5.19.0 的
Cache.prefetch（23a8bffc69b5…）、BartAttention.forward（03e39cb4e009…）分别一致。
Torch v2.7.1 与本地 vendor 0fabc3ba 的 handle_traced_output 调用契约及 current-stream
判定已审；本地没有 v2.9.0 tag，不把缺失 tag 写成已核对。MUSA 08d66e7 的
StreamContext、默认流入口及 Dynamo 注册也已检查。运行门控仍仅 Torch/MUSA
>=2.9.0,<2.9.1；HF 两项 >=5.16.1,<5.20，未扩大 2.7 compile 支持范围。

### 续用测试的容量更正

此前 `static_cache_generation_smoke.py` 在没有预留额外 cache 容量时做一次手动续用。
HF 默认按 `generation_config.max_length - 1` 规划容量；这不能证明还有空间继续写。
Bart 的新增检查出现旧缓存差异，额外等待 D2H 后差异仍在，最终定位到测试超出静态
容量的非法操作，而不是据此修改生产 cache 或容差。**此前未检查剩余容量的续用
结果撤回，不作为有效验收证据**；此前不涉及该手动续用的上游节点结果仍独立有效。

现测试使用原生 `max_cache_len=12` 预留容量，并在手动续用前断言 seq_length < max_length。
同时检查深拷贝缓存的 tensor data_ptr 与原缓存不同。Stream handle 不可 pickle，
仅在顺序执行的独立参考中共享 handle，所有 cache tensor/counter 均独立复制。
读取非阻塞 D2H 后的 CPU 快照前显式 synchronize 属于测试观察要求，没有在生产补丁
添加全局同步。没有调整数值容差或让 cache 自动越界增长；非法越界不是本批支持范围。

最终有效设备证据（均在 `/tmp/tma-hf29-implementation/`，进程退出 0）：

| 证据 | 结果 |
|---|---|
| `cache-offload-llama-capacity.log` | Llama offloaded_static 三次长度 4/2/3 的完整输出与 eager 对比、旧输出/cache 不变性、合法容量内续用通过 |
| `cache-offload-bart-capacity.log` | Bart 同上；另确认 cross-cache 在每次生成后已回传 CPU；首次保留 cache 的继续解码通过 |
| `cache-static-{llama,bart}-capacity.log` | 两模型普通 static 路线的相同检查通过，纠正容量后的续用证据替代旧记录 |
| `cache-stream-combined.xml` | 195 passed：Stream/prefetch/Bart 边界、此前 static-input/output-lifetime 契约及签名审计；三个新 ID 分别验证 gate |

**图能力边界**：offload 日志仍有原生 `skipping musagraphs ... cpu device`，原因是图输入
含 CPU cache；本批保持原生配置和选择，没有关闭 graph 功能，但只能宣称 offload
fullgraph Inductor 执行/数值通过，不能宣称 offload MUSA graph capture/replay 已支持。
不同 cache 的新 prefetch stream 也没有承诺零重编译。本轮不验证跨设备流上下文恢复、
多 rank、训练态 cache offload、所有 encoder-decoder 模型或性能/峰值显存。

诊断日志保留：`cache-stream-context-bart.log` 是补前两项后的真实 device mismatch；
`cache-bart-cross-probe*.log` 包含临时候选及 runpy 名称绑定错误，均不代替正式注册入口
的 capacity 日志。两个 CPU 单元桩问题（未提供 torch.musa、无 TracingContext）已通过
明确模拟依赖边界修正，不按主机环境 skip。

本批设备模型为本地构造的 FP32 微型 Llama/Bart、batch=2，完整参考是同权重 eager 路径；没有下载模型。Black、Ruff、文档检查和 diff 检查通过，未提交代码。

## P23：FlexDecoding value tile 的 reshape（2026-10-20）

新增 `torch.inductor.flex-attention.musa-value-tail`，位于 `patches/torch/flex_attention.py`。
实际目标为 `torch._inductor.kernel.flex.flex_decoding:flex_decoding_template.template`。
现栈模板已移入 `kernel/flex/templates/flex_decode.py.jinja`，不是旧版单个 flex_decoding.py。

原四条失败的生成文件仍可读。`p23-original-dimensions.json` 记录对应 nodeid/文件及常量：
全部 QK_HEAD_DIM=V_HEAD_DIM=18，两个 ROUNDED 均为 32。acc 按 `[BLOCK_M,32]`
分配，却 reshape 到 `[G,BLOCK_M_PER_HQ,18]`，无法保持元素数。原 store 已有
`idx_d < V_HEAD_DIM` 的逻辑截尾 mask，修复只把 reshape 最后一维改为 ROUNDED。
不改 Q/K/V、scale、score_mod、block mask、模型配置、backward 算法或后端选择。

实现以独立 AttrPatch 替换 Jinja program，保留 TritonTemplate owner、all_templates
注册表、grid 和所有已有引用。工厂核对圆整分配、列索引、逻辑 mask 及唯一旧 reshape，
并比较当前 root code/environment/globals 与原生文件构建的模板；已有修复、第三方模板或启用
代码生成缓存时拒绝。直接使用已有 canonical environment 的 from_string，不调用会重置共享
Jinja filter 的构造 helper，单元验证第三方 filter 不被覆写。工厂不直接修改目标；undo 恢复仍持有的 template 属性，保留第三方
后写对象。不会删除用户编译缓存，也不承诺撤销已经生成的可执行内核。

源码对照：Torch v2.7.1 的内联 flex_decoding 源码也有同一错误，但目录/目标不同；
本变体仅 gate Torch/MUSA >=2.9.0,<2.9.1。当前 vendor 0fabc3ba 的 TritonTemplate
constructor/template render 与 `.template` 接口已核对，默认 codegen caching=False。
本次只修当前 2.9 模板，不扩大 2.7 的 compile 支持范围。

证据均位于 `/tmp/tma-hf29-implementation/`：

| 证据 | 结果与准确范围 |
|---|---|
| `p23-native.log` | 修改前真实 MUSA 16-wide QK / 18-wide V、GQA 复现 accumulator reshape CompilationError |
| `p23-fixed-probe.log` | 临时一行修复越过编译错误，并执行 backward；最终验收以下述注册入口结果为准 |
| `p23-seamless_m4t.xml`、`p23-seamless_m4t_v2.xml`、`p23-exact-coverage.json` | 原四节点精确集合相等，4 passed / 0 skipped；原测试虽叫 with_grads，但源码仅执行 forward |
| `p23-fp32-final.log`、`p23-decode-one.log` | 八组 FP32：QK/V 16、18、32、33，混合宽度、GQA、q_len=1、非整除 M/N、长 query 主 Flex 路线、causal/全屏蔽行、score bias；独立 CPU FP64 前向及 Q/K/V 梯度、同图第二次不同输入调用均通过 |
| `p23-persistent-cache-final.log` | 新进程 q_len=1 GQA 的值/梯度通过，持久图缓存命中 1；另直接检查当前内存模板已是修复版，避免仅凭旧 artifact 命中误判激活 |
| `p23-boundaries.log` | QK 或 V 宽度 3/4/8 的六组请求保留原生 minimum-head=16 拒绝，不以 pad/eager 假装支持 |
| `p23-contracts.xml` | 126 passed：源片段、已修/未知/缓存启用拒绝、文件读取异常、嵌套属性安装/撤销/第三方所有权、版本含 prerelease 边界及既有签名审计 |

直接调用底层 FlexAttention 的设备测试先走 adaptor 的 ensure_cuda_compat，以复现
报告环境中 torchada 的 MUSA device validation 兼容。没有 torchada 时原 FlexAttention
_validate_device 仍可能先拒绝 MUSA；本项不宣称单独补齐该通用设备入口。

### 低精度参考差异，未通过项保留

`tests/flex_value_tail_smoke.py` 对 FP16/BF16 继续保留原严格 FP64 逐元素参考断言。
`p23-device.log` 的 FP16 与 `p23-case7.log` 的 BF16 因数值差异失败；没有放宽容差、
删掉检查、增加 skip 或将其计为通过。默认运行全部 case 会暴露此限制；`--dtype fp32`
是显式的已验证 FP32 子集，`--boundaries` 是独立拒绝边界检查。

独立诊断 `tests/flex_value_tail_precision_smoke.py` / `p23-half-control-final.log` 将
相同 V 零填充至 32，保持原 Q/K、scale、mask、score_mod 和 logical output slice；
这一幂次宽度路径不受本次 reshape 修改影响。FP16/BF16 的 output、dQ、dK、dV 与
该原生路径均逐位相同。因此当前差异是既有低精度路径的精度边界，不是新修复引入的
数值变化；但不能据此宣称低精度已满足严格数学参考。

又按本地上游 `test/inductor/test_flex_attention.py::_check_out_and_grad` 的方法记录
compiled 相对 CPU FP64 golden 的平均误差与 eager 平均误差之比，保持原 1.1 标准。
两 dtype 的 output/dV 满足此项；dQ/dK 比例分别约 FP16 1.160/1.132、BF16 1.176/1.189，
仍超过 1.1。诊断脚本退出 0 仅表示幂次路径逐位一致，JSON 中 false 的精度项不是通过。
未用这套统计替换严格断言。低精度误差仍需另行研究，不把它混入模板形状修复或承诺
通过全部 dtype 精度验收。

P23 本批 Black、Ruff、文档链接/示例与 diff 检查通过。未提交、未修改安装源码或生成文件，
没有全量重跑，也没有关闭 FlexAttention/compile/graph 或改变数学参考容差。

## P24：Tensor.type 的缓存识别和 torch-function 分派（2026-10-20）

本批新增两个 ID，均在 `patches/torch/dynamo.py`，gate Torch/MUSA >=2.9.0,<2.9.1：

| ID | 最终实现 |
|---|---|
| `torch.dynamo.native-type-binding` | 对 get_tensor_method 返回的缓存集合补 native TensorBase.type，保留所有成员，并将 cache_clear 传给整个已有包装链。没有改 Tensor.type 本身。 |
| `torch.dynamo.type-mode-public-binding` | 在原生 dispatch_torch_function 收到已被公开 wrapper 遮蔽的 TensorBase.type 时，提供当前 torch.Tensor.type 的带 guard Source；保留原 dispatcher、mode/subclass 顺序、参数和错误。仅重绑源码确认的 variables.torch 静态 import 别名，不修改共享 all_tensor_attrs。 |

两个问题分别有负例：

1. 当前 MiMo/Nemotron 原节点在新 patch 前也能通过，因为 import 过程已预热包含 native
   descriptor 的方法集合。TE 包装完成后 clear_lru_cache，会由公开 Tensor 属性重建集合，
   native Type 从 True 变成 False，立即复现 TensorBase.type marked-as-skipped。
   `p24-type-rebuilt.log` 是该负例；不能把预热后的模型通过解释成原缺口已经不存在。
2. 导入时保存的 all_tensor_attrs 还能导致 mode 观察到错误函数身份。禁用两个新 ID 且
   方法缓存仍包含 native Type 的 `p24-type-mode-baseline.log`：eager 为全 1，compiled
   却为全 12。此处 mode 仅在收到指定 native descriptor 时 +11，而 eager 实际交给它的
   是当前公开 wrapper。修复在公共 dispatcher 入口完成，既覆盖 TensorVariable 的路径，
   也覆盖 override 集合已有 native Type 时绕过 call_method 的路径。

方案中的 dtype→to 分支未采用：native TensorVariable.method_type 已具备必要 lowering，
补身份可保留更多原生契约；无需猜测 string/class overload、重写未知 kwargs 或插入新的
公开 Tensor wrapper。两个 ID 默认协同工作，分别修复可独立复现的缓存与分派缺口，
没有跨模块 requires、隐式启用、编译关闭或长期 pytest 插件。

源码对照：v2.7.1 与 vendor 0fabc3ba 的 get_tensor_method 均扫描公开 Tensor descriptor，
返回 frozenset。v2.7.1 的 TensorVariable.call_method 动态 inspect.getattr_static；当前
2.9 改为导入时 all_tensor_attrs 快照。公共 dispatch_torch_function 协议及调用者已审，
variables.torch 的静态别名确实存在，其他调用者在调用时导入或直接查本模块名字。
保护范围不包含未知未来版本，也没有扩大 2.7 compile 支持。

验证（证据目录 `/tmp/tma-hf29-implementation/`）：

| 证据 | 结果与边界 |
|---|---|
| `p24-originals-final.xml` | 最终两个 ID 下 MiMoV2Flash/NemotronH 原 fullgraph 节点 2 passed / 0 skipped；不是新增“净修复两条”的统计，因为本轮开始的预热缓存也使它们通过 |
| `p24-type-{torch,transformers,te}-final.log` | 三个全新导入顺序 × CPU/MUSA：缓存重建后 fp16/bf16/fp32 的返回转换值及梯度零容差通过；无参查询、同 dtype identity、异 dtype copy、eager string/class/子类/非法调用通过 |
| 同上 | mode 的公开/native 身份分支、覆盖集合冷/热两条路径、自定义查询字符串、数值/梯度，以及公开 Tensor.type 后续替换触发 guard 后行为均与 eager 相等；每种顺序断言两个新 ID applied |
| `p24-type-contracts.xml` | 176 passed：Dynamo 定点检查、既有 type 契约、签名审计；新增覆盖串联缓存清理、所有权撤销、已绑定别名撤销和第三方后写对象保留 |
| `p24-collection.log` | DeBERTa、PEFT integration、Trainer 三文件无 runner 插件 collection：297 tests collected / 退出 0；仅 collection，不是这些测试全部执行 |

原 `megatron.te.factory-shim.torchscript-compat` 的已有根目录/旧 musa 目录兼容被保留，
未复制新的 hook，也没有把该已有修改算作本批新实现。模型回归与 collection 均显式设置
`PYTEST_PLUGINS=`，PYTHONPATH 不包含 runner 插件目录。

数值测试的必要区分：早期“低精度→FP32→sin”测试要求与 eager 的中间截断一致，但当前
Inductor 默认允许消除中间 downcast/upcast。`p24-roundtrip-native-control.log` 用本栈
原生 `.to()` 复现完全相同的 0.000554203987121582 最大误差，与 type 绑定修复无关；
临时 emulate_precision_casts=True 的 CPU 对照也未通过，不能宣称这个开关能修复。
因此最终 type 契约测试直接观察返回的转换 tensor，要求值和转换梯度均零容差；没有
放宽阈值、改变生产编译配置，原复合算子诊断日志仍保留。

扩大回归的独立失败没有掩盖：`p24-contracts.xml` 当时为 257 passed / 2 failed。
`p24-independent-baselines.xml` 在禁用新 type-binding 后复现相同两项失败：

- `test_platform_hook_metadata` 仍期待 DeepSpeed 的旧 MUSA <2.7.2 gate，当前已审源码
  为 >=2.7.1,<2.9.1,!=2.8.*；本批没有覆盖其他工作的版本门控/旧断言。
- `test_fp32_matmul_follows_the_standard_tf32_switch` 的显式 allow_tf32=True 未使
  muDNN 标志变 True。该 setter 同步问题独立于本批 type 元数据修复，后续需单独定位；
  没有通过强制精度开关使 type 测试或该测试变绿。

本批只把定点契约标为通过，不把扩大回归称为全绿；也不外推未测试的全部 type overload
在 fullgraph 下均受支持。未提交代码，其他 P01–P24 未完成项继续保留。

P24 最终 Black、Ruff、文档链接/示例和 diff 检查通过。三种导入顺序及最终两个原节点的进程均已退出 0。

## P14 后续：framework-first 的属性完成边界（2026-10-20）

本轮关闭此前 PatchTST 的 framework-first pending 缺口，没有再改 BN 算法或版本 gate。
`p14-framework-current.log` 中直接导入 PatchTSTBatchNorm 后两个 ID 都 pending、forward
未包装；原因是模型模块的 loader 已在执行，其内部首次 import torch 才安装 watcher。
单个模型补丁无法补回该 loader 的 after-exec，因此修复放在通用导入完成机制。

新增 `_engine/inflight.py`，由 ImportWatcher/Engine 在安装或显式晚注册时调用：

- 仅查看当前线程的标准 importlib `_load_unlocked` 调用栈，匹配已注册且 pending 的
  AttrPatch 模块。没有框架名称特判、全局模块扫描、额外自动激活入口或主动导入所有目标。
- 标准 ModuleSpec 临时使用一个无新增 slot 的完成子类。只响应所属 importlib frame 对
  `_initializing=False` 的最终赋值，模块体自己的同名赋值不会提前应用。完成时恢复原类，
  在属性提交前保持初始化标志 True，其他导入线程继续等待；from-import 获得已绑定对象。
- 惰性自动安装排除最内层 bootstrap 模块，保持普通 import torch 不提前冻结配置的
  语义。显式 install 和晚注册可观察自己所在的目标模块。
- Hook 仍只允许 before-exec；错过的 Hook 标为 phase_missed，不在完成回调补跑。
  多个引擎共享完成状态并按安装顺序应用。取消和重复清理释放 spec/namespace/引擎引用。
- 导入体错误保留原异常；尚未冻结配置时也记录失败，并允许后续正常 import 重试。
  工厂错误沿用引擎异常链，在 importlib finally 中补做仍拥有的 sys.modules 清理，
  不删除第三方替换。新旧 module 对象替换、自定义 spec、第三方写入均有边界检查。
- 不使用 sys.setprofile/sys.settrace，不改变现有 profiler。非标准 spec 或执行中替换
  spec 类不被强行覆盖；应在导入目标前显式安装。该能力不承诺任意特殊 loader 或并发
  运行时切换均可恢复，具体限制已写入生命周期文档。

证据目录仍为 `/tmp/tma-hf29-implementation/`：

| 证据 | 结果 |
|---|---|
| `p14-framework-fixed.log` | 正式入口的新 2.9 ID applied，detail=trigger=in-flight-import；旧 2.7 ID 按原 gate skipped；spec 已恢复 ModuleSpec |
| `p14-framework-device-final.log`、`p14-torch-device.log` | 两种自动导入顺序实际绑定均通过；调用真实模块而非手工 replacement，CPU 独立参考的 FP32 输出、输入/affine 梯度、两次 train+eval、momentum=0.1/None、running stats 与 child hooks 均通过 |
| `p14-originals-final.xml` | 原 retain-grad 和 training 两节点 2 passed / 0 skipped，未使用 runner 插件 |
| `p14-framework-type-regression.log` | framework-first Trainer 导入后的 P24 CPU/MUSA type/query/梯度、缓存重建和 mode 回归通过 |
| `p14-engine-regression.xml` | 265 passed，覆盖新增导入窗口以及原引擎/lifecycle/activation/config/gate/signature 检查 |
| `p14-core-mypy.log` | 当前环境 mypy 2.4.0 已可用；三个改动核心文件使用 --follow-imports=skip 检查通过，不宣称全仓库类型检查通过 |

新增核心回归还覆盖：lazy bootstrap 不冻结、from-import、错过的 Hook、导入/工厂错误及
清理、失败重试、取消与重复清理、显式 install/晚注册、disabled 选择、多引擎、cProfile
不受影响、非标准/第三方 spec、最终 module 替换和其他线程等待属性提交。

README 中英文入口、生命周期与测试文档已同步。Black、Ruff、isort、文档检查和 diff
检查通过。未提交；这个完成边界的通过不代替其他模型补丁的数值或训练验收。

## P06 续轮：native FA2 不等长 dense 布局（2026-10-20）

新增 `transformers.flash-attention.fa2-dense-unequal.musa`，在 HF `_lazy_imports`
返回的 dense slot 包装已核对的 native provider；varlen、KV-cache、pad/unpad 保留原对象。
本项尚未完成整个 P06：softcap、window 和真实 packed causal 的训练路径仍未补齐。

原方案中的 MATE 路线经设备探针不能直接用于训练：
`p06-mate-unequal.log` 的 unequal causal packed 前向正确，但 dQ 最大误差 2.059，
约 95.8% 元素不匹配；`p06-mate-softcap.log` 的 backward 在 native FFI 的
`softcap == 0.0` 断言失败。等长 noncausal 对照通过不代表这些特性可用。
因此保持既有 MATE bridge 不变，没有把 FA2 请求换成 eager/Math。

当前实现仅选择普通 MUSA FP16/BF16、非空 rank-4、相同 Q/K/V head width、合法 GQA、
width 4/8/12/16/32/48/64/128、全窗口、零 dropout/softcap、无 ALiBi/辅助输出的 unequal dense。
小于 64 的 width 补零到 64，但保留原始 scale，结果裁回原 width；通过原算子 autograd
传递梯度。不支持的特性、tensor subclass、CPU、未知 provider、图捕获均委派原实现，
选择前不 `.item()`，kernel 执行出错后不重试其他实现。

- 非 causal 和单 token causal：真正打包 rank-3，并构造 int32 offsets，调用 native
  noncausal varlen。右下 causal 的单 query 能看到全部 keys；不生成 K 个 dummy queries。
- 其他 causal Q<K：前补零 query 到 K，调用等长 dense causal，丢弃 dummy 输出。
- causal Q>K：跳过必然全遮罩的前 Q-K query，调用等长 dense，恢复这些位置的零输出；
  对应输入梯度为零。多 query Q<K 增加计算，可能达到 K²，不能宣称性能提升。

门控为 HF >=5.16.1,<5.20，Torch/torch_musa >=2.9.0,<2.9.1，flash-attn==2.8.3.post1。
加载前还核对 provider Python 函数身份、共享 backend namespace 与 `musa.py` SHA256
`b7fef21013fddbe503587a877f2affe6d373fbc2b9aaba076eb060fbaa83ba00`。
`p06-source-audit.json` 保存 HF v5.15.1、v5.16.0、v5.16.1、v5.17.0、v5.18.0、v5.19.0
的实际 commit/loader 契约，以及本地/安装 flash provider 源码摘要；较早版本没有因此扩门控。

证据位于 `/tmp/tma-hf29-implementation/`：

| 证据 | 结果与范围 |
|---|---|
| `p06-contracts.xml` | 128 passed，含选择/委派/错误不重试、签名、provider 探针与门控 |
| `p06-fp16-complete.log`、`p06-bf16-complete.log` | 每 dtype 10 组独立 CPU FP64 前向和 Q/K/V 梯度通过；覆盖 Q<K/Q>K、单 query/长 KV、GQA/MHA、显式 scale、width128、偏移/非连续、reentrant checkpoint；重复梯度逐位相同 |
| 同上选择检查 | 真实设备 tensor 加 spy provider 验证不支持选项/capture 委派、Tensor bool 不同步、执行异常不重试 |
| `p06-mypy.log` | 单文件 --follow-imports=skip 类型检查通过 |
| `p06-originals/selection.json` | 从原始 failures.jsonl 精确选出 97 个 unequal dense 节点，86 文件；每文件新进程、两卡并发、独占端口；最终 XML 精确覆盖全部 97 节点：96 passed、1 failed、0 skipped |

已有生产源码在该轮原节点回归期间保持冻结。逐节点命令和退出状态保存于同目录，
不使用进程退出 0 推断节点通过；最终以完整 JUnit testcase 及选择集合核对。

Kosmos2.5 原节点已经越过 unequal kernel 错误，仍在生成结果比较失败。进一步核对：
`modeling_kosmos2_5.py::Kosmos2_5TextForCausalLM.prepare_inputs_for_generation`
明确 `pop("position_ids")`，要求 embedding 以 padding_idx offset 重算；通用测试的手动
forward 却传入从 0 开始的 position IDs。禁用 adaptor/后端自动加载的 CPU eager FP32
小配置对照 `p06_kosmos_cpu.py` / `p06-kosmos-cpu.log` 复现最大差异 0.34481755；
手动续写也使用默认位置规则时，与 generate 最大差异 0.0。该对照不是原 FA2 节点通过，
也不是修改上游测试；保留其 failed 状态，不改变模型位置语义或放宽容差。
初次直接导入原测试类被无 adaptor 的 TE TorchScript 问题阻断；最终对照直接构造与
tester 相同的小配置，随机无 padding 输入，避免导入无关 pipeline，已成功完成。

P07 接口复核补充：vendor custom op 的 beta1/beta2 为 float，不能从官方 Tensor-beta
签名推导兼容。选择器现只转换长度为 2、元素为普通 int/float 的 tuple/list betas；
Tensor beta 或非法结构保留原选择结果，不隐式 scalarize。`p07-beta-selection.xml`
为 23 passed / 1 deselected（明确未重复执行设备恢复测试）；普通标量路径逻辑未变。
此项不补齐 P07 多 rank 验收，也不宣称跨 optimizer checkpoint 可互换。


P06 原节点回归最终完成，`p06-originals/audit-summary.json` 用 testcase 完整名称的
Counter 与原选择集合逐条核对：97/97 精确覆盖、96 passed、1 failed、0 skipped；
86 个文件全部终态（85 个退出 0，Kosmos2.5 文件退出 1）。源码 SHA 与启动前 audit
一致，没有将执行中的旧代码结果归给新实现。Kosmos2.5 的独立失败归因见上文。
最终契约 `p06-contracts-final.xml` 为 128 passed。Black、Ruff、isort、文档链接/示例
与 diff 检查通过；smoke 脚本只调整了 import 排序，生产 FA2 源码保持不变。

## P07 续轮：两 rank Trainer/ZeRO 与新进程恢复（2026-10-20）

新增 `tests/trainer_adamw_distributed_smoke.py`。通过真实 Trainer optimizer 选择器，
确认返回 FusedAdamW，并在训练后再次检查 DS engine 底层 optimizer 实例；未直接调用
replacement 工厂。使用两张 S5000（可见物理卡 6/7）、gradient_accumulation_steps=2、
每 rank microbatch=2，训练 4 个 optimizer steps。数据按 Trainer distributed sampler
分配；保存 checkpoint-2 和 checkpoint-4，继续运行结果逐 rank 保存为独立 CPU 快照。
随后在全新 torchrun 进程从 checkpoint-2 恢复到 step 4，零容差比较完整模型权重、
底层 optimizer state_dict、DS WarmupDecayLR 状态和 engine global_steps。

组合矩阵为 ZeRO-2/3 × BF16/FP16，FP16 使用固定 loss_scale=1。没有 optimizer CPU
或 NVMe offload；没有将此矩阵推广为动态 loss scaling 溢出、多节点或图捕获验收。
原有独立 AMP skip 和 CPU AdamW reference 证据仍单独保留。
运行命令、每 rank PASS、退出状态与快照位于临时证据目录的 `p07-two-rank-*`。
首轮最终 ZeRO-2/3 × BF16/FP16 的 save/resume 全部通过（ZeRO-3 使用下述修正脚本）；
每 rank 权重、AdamW 动量/step 与 scheduler 零容差一致。FP32 主权重补验见下文。
复现入口见 docs/testing.md；本轮未改变 optimizer 更新算法。

ZeRO-3 首轮训练完成且 checkpoint 已保存，但验收脚本直接访问底层 optimizer 的
state_dict 时 KeyError。源码 `stage3.py::_rigid_state_dict` 表明 ZeRO-3 会在 step 之间
清空底层 param_groups，导出时必须先恢复 FP32 partition 映射。脚本改用 ZeRO-3 公共
state_dict 的 OPTIMIZER_STATE_DICT 项，未修改生产 optimizer；stage 2 原分支保持不变。
首轮失败证据保留，修正后的 stage 3 使用带 `-r2` 的独立日志和 checkpoint 目录。

P13 同期新增只读诊断 `p13_cpu_reference_control.py`：把原独立 smoke 的实际路线改为
CPU 原生（保持相同输入种子、FP64 oracle 与容差）。FP32 两种布局均通过；FP16 在
前向已有 5/2912 元素超阈值（最大绝对误差 0.001953125）。这不消除原 MUSA FP32 梯度
差异，但证明 half 的严格 FP64 oracle 失败不能独自归因于 patch。未更改生产代码或
放宽测试容差，P13 保持未完成。


P07 恢复验收补充：低精度模型权重与 AdamW 动量一致仍不单独证明 ZeRO 持有的 FP32
主权重相同。脚本新增 master_weights、loss_scaler 属性快照及每个非空 optimizer state
step==4 断言。最终矩阵使用全新 `p07-two-rank-*-final` 目录，重新覆盖所有四组合的
save/resume，运行中；源码摘要存于 `p07-two-rank-final-source.sha256`。此前通过结果
只代表旧脚本覆盖范围，不冒充新增断言已经通过。此轮仅修改验收脚本，无生产算法改动。


## P07 最终两 rank 恢复矩阵（2026-10-20）

`p07-two-rank-final-driver.log` 的 8 个新 torchrun 进程全部退出 0；ZeRO-2/3 ×
BF16/FP16 四组合均在两个 rank 上通过 save 和 resume，共 16 条 PASS。
`p07-two-rank-final-audit.json` / `.log` 核对 8 个 rank/组合快照、每个 optimizer
state 的 step==4、FP32 主权重 dtype/有限值、两个 rank 的完整模型权重一致，以及
运行源码 SHA 与最终脚本一致。每个 resume 进程已零容差比较对应 rank 的模型权重、
FP32 主权重分片、AdamW state_dict、loss scaler、scheduler 与 engine global_steps。

固定 loss_scale=1、两张 S5000、同 world size 恢复；不推广为动态溢出、多节点、改变
world size、CPU/NVMe optimizer offload、跨 optimizer 迁移或 graph capture。
上述限定范围的多 rank 验收完成。选择器参数组覆盖与默认设备初始化等额外接口边界
仍继续审查，不把这些范围外行为记为通过。本轮无生产 optimizer 算法变更。

## P08 剩余 offload 失败：原生预算规划对照（2026-10-20）

以原测试的 AST 配置在 CPU 直接构造两个模型，禁用 adaptor 和后端自动加载，通过
HF 原生 compute_module_sizes/_get_device_map 规划，无需加载 GPU 模型：

| 模型 | 总字节 | 不可拆分视觉模块 | 70% GPU 预算 | 原生结果 |
|---|---:|---:|---:|---|
| PeVideoEncoder | 849392 | 752944 | 594574 | GPU 70%+CPU 200% 为全 CPU；GPU/CPU 各 70% 为全 disk |
| PeVideoModel | 932664 | 752944 | 652864 | GPU 70%+CPU 200% 为全 CPU；GPU/CPU 各 70% 为全 disk |

证据 `p08-placement-cpu.json`，扩展预算对照 `p08-placement-cpu-expanded.json`。
原生 `_no_split_modules` 包含 TimmWrapperForImageClassification，70% 预算不足以
容纳视觉模块；planner 保留 offload 回载空间。Encoder 在 90% 预算仍全 CPU，composite
90% 才出现 GPU/CPU 混合。原通用 CPU offload 测试在第一个 70% 档便要求包含设备 0；
disk 测试以同一 70% CPU/GPU 档要求可 dispatch 的部分 disk map，均不符合本配置实际
规划结果。没有删除 no-split、修改预算、篡改 map 或改变上游断言来消除这六条失败。

独立诊断使用可行的 95% GPU 预算，CPU 200%（CPU offload）/2%（disk offload），保持
模型配置和正式 patches，分别保存/重新加载 encoder 与 composite 的 safetensors。
`p08-feasible-offload.log` 四组合全部通过；每组真实 map 必须同时包含设备 0 与对应
CPU/disk，两次连续 forward 的所有嵌套输出均与原 MUSA 基线在原测试 1e-5 容差下比较。
这补充实际 offload 运行证据，不把原六个失败节点重记为 passed。随后 `p08-feasible-bin-offload.log` 中两模型的
bin disk 路径也通过相同两次调用/全输出比较；共六个序列化/放置组合通过。


P07 默认设备初始化缺口已由设备元数据探针确认：`p07-default-device-probe.log`
在 CPU 默认上下文中 step=cpu、moment=musa；在 `torch.device("musa")` 上下文中
step=musa、moment=musa。直接调用 vendor `_init_group` 检查，不执行底层 optimizer
step，避免其 host 指针路径读设备内存。需补独立、局部的 CPU step 初始化修复，并
验证普通/显式 MUSA 默认上下文的更新与状态恢复；不全局切换默认设备、不移动动量。
因此 P07 的多 rank 矩阵通过不等于全部接口边界完成。

## P07 默认设备修复：显式 CPU step（2026-10-20）

新增 `torch-musa.optim.fused-adamw.cpu-step`，目标为 vendor
`FusedAdamW._init_group`，独立注册在 torch_ops suite，不依赖 Trainer 选择器私有状态。
精确核对整个方法 AST SHA256
`ee731a9063ece10497ffcb1cf8462b05f45c07ea56df256f7a0080818094e5b8`，并将源代码重新
编译的 bytecode/constants/names/locals 与实际函数核对；闭包、未知源码、源文件缺失、
外部字节码或默认参数改写均拒绝。匹配时只在唯一的 scalar zeros 调用增加 device="cpu"。
返回方法保留实际签名、原 globals、原生校验与异常、lazy initialization、已有状态，
不用每步 TorchFunctionMode，不切全局/局部默认设备，不重写安装源码。

`p07-step-init-source-audit.json` 核对 v2.7.1 (`5ee0a647`)、v2.9.0 (`0680da10`)、
v2.9.1 (`a18d871c`) 与实际 vendor `08d66e7` 的 _init_group 和 step AST 均相同。
门控仅 Torch/torch_musa >=2.9.0,<2.9.1；2.9.1 是保守的未验设备栈边界，不写成已证实
API 不兼容。旧 2.7 支持范围未扩展。源代码不可获得时不强行改写。

| 证据 | 结果 |
|---|---|
| `p07-default-device-fixed.log` | CPU/MUSA 默认上下文均 step=cpu、moments=musa；原缺口准确消失 |
| `p07-step-device-contracts-final.xml` | 128 passed，包含新工厂/拒绝/门控/卸载、实际签名、ambient meta/CPU 对照及全项目签名检查 |
| `p07-default-context-save-r2.log` / `p07-default-context-resume-r2.log` | local MUSA context，4 次真实更新逐步对照独立 CPU AdamW，save 后新进程恢复结果逐位相同；step 保持 CPU，动量保持参数设备 |
| `p07-default-global-save-r2.log` / `p07-default-global-resume-r2.log` | global MUSA default 下同样通过；调用期间默认分配仍 MUSA，退出后恢复原默认设备 |
| `p07-step-device-amp-resume.xml` | 原普通参数组/AMSGrad/maximize、GradScaler 溢出跳步和新进程恢复回归 1 passed（内部两个新进程） |

初轮设备参考脚本误把 CPU reference 放在外层 MUSA default 中，普通 Torch AdamW 的
step 初始化也会受影响，导致 reference 的 CPU step 断言失败。只给独立 CPU oracle
建立 CPU context 后复验，实际 vendor 路线仍在 local/global MUSA context 内；原日志
保留为 `p07-default-context-save.log`，未修改任何数值容差。

注册/独立性首轮 524 passed/1 failed，失败为台账已有 SDPA ID 在历史与当前章节各列
一行。合并到唯一 ID 行，完整保留旧 2.7 验收与链接；没有改测试断言或生产 SDPA 行为。
本变更不迁移 load_state_dict 输入，不修复已在设备上的旧 step，不宣称跨 optimizer
状态互换、动态默认设备下的所有 optimizer 或 graph capture；同 vendor 正常 CPU
step checkpoint 的新进程恢复已验证。先前两 rank 矩阵作为独立历史轮次保留。


默认设备修复最终注册/独立性检查 `p07-step-registration-final.xml` 为 525 passed；
两个依赖的门控分别覆盖下界、相邻旧版本、预发布、本地后缀与排除上界，最终契约
128 passed。Black、Ruff、isort、单文件 mypy、文档及 diff 检查通过。

下一轮 P02–P04 原节点验收已启动：`p02-p04-originals/selection.json` 精确包含
68 条 math_sdp_enabled、25 条 strict=False、8 条 result_type、16 条 set/dict_keys，
共 117 条。最后一类由完整 JUnit 的原始异常确认，而非依赖截断的 failures.jsonl msg。
每节点新进程、GPU 6/7 两卡并发、独占端口，Inductor compile_threads=2；每次启动
保存 adaptor 全部 Python 源码摘要、命令与节点。运行中，不提前统计修复收益。

## P13 精度候选隔离验证（2026-10-20，尚未生产注册）

保持正在运行的 117 节点基线源码不变，本轮只在临时进程中验证候选。
`p13-variants-r2.json` 使用与原 smoke 相同的随机输入/布局，对比 norm operand copy、
完整输入 copy、clamp 后平方和/sqrt、rsqrt、乘除顺序变体。连续与非连续布局的小范数
FP32 dK 都仍有元素不满足原 1.3e-6/1e-5 容差；简单布局/表达式改写不能关闭精度项。
未采用未 clamp 的 square/sqrt：它在零范数的 backward 会生成 NaN。

`p13-fp64-kernel-probe.log` 证明本机 Triton 可以在设备内用 FP64 累加完成 norm、
输入梯度和温度梯度 partials。实验文件 `p13_precise_trial_r2.py` 采用融合归一化
forward/backward 和设备端温度梯度 reduction；无输入/梯度 CPU 搬运，输出与梯度
恢复原 dtype。原 `tests/zaya_qk_norm_smoke.py` 不改容差、也不改 oracle：
`p13-precise-trial-r2.log` 的 FP32/FP16/BF16 × 连续/真实 CCA stride 共六组全部通过，
包含零范数、小范数、Q/K/温度参数梯度。该精度证据目前只覆盖 head_dim=16 的这些输入。

初版 BF16 编译触发 vendor Triton `TruncFOpConversion` 原生断言（FP64 直接转 BF16
不被支持）；日志 `p13-precise-trial.log` 保留。R2 显式先转 FP32 再写目标 dtype，重新
执行全部六组通过；不是捕获 kernel 错误后的运行时回退。

通过临时 pytest 插件替换 ZayaQKNorm.forward，六个原 FillOp 训练/retain-grad/
checkpoint 节点全部通过，见 `p13-precise-trial-originals.xml`。这仍是诊断：不是正式
patch ID 的自动激活验收，生产 gate 未扩大。后续要核对源码/调用契约、混合 dtype、
非 MUSA/subclass 委派、高阶梯度、compile/capture、动态长度和生命周期，再注册独立
2.9 变体。当前实验 custom backward 尚未提供可追踪的高阶梯度，不能直接发布。

`p13-precise-bench.json` 记录独立 GPU 5、FP32/BF16、(13,7,2/2,16) 与
(2,256,8/2,128) 两种 Q/K 尺寸的同步前后向短循环（5 次预热、3 组各 20 次）。
含 Python 调度的每步中位耗时：旧布局 wrapper 约 2.47–2.52 ms，实验实现约
1.18–1.22 ms。其他卡同时在做编译回归，未据此宣称训练吞吐提升；head128 的这一项
是开销检查，不是独立精度参考验收。

## P02–P04 首个后续失败：DiffusionGemma MM 与 step marker

117 节点基线中 DiffusionGemma 的 `test_generate_1_static_cache` 已越过原
set/dict_keys 异常，进入新的 MmCall：生成代码的右操作数 shape=(1,16)、stride=(0,1)。
`mm-singleton-native.log` 独立复现 vendor 明确输出 `invalid parameter ldb 0`；
`mm-singleton-fixed.log` 的 FP32/FP16/BF16 × 三种 singleton MM 布局，共 9 组在仅
规范无效 singleton stride 后通过值、梯度和 out 比较。这不等同于 MM 补丁已经注册。

进一步局部诊断发现：

1. 直接重用旧 RoPE TorchFunctionMode 修复会在 fullgraph 新增 TensorBase.float
   Unsupported（`mm-diffusion-trial.xml`），不能仅扩大旧 gate。
2. 保留 no_grad/dynamic_rope_update，直接将 FP32 K=1 外积写成广播乘法，越过 MmCall，
   但暴露 accepted_token_mask 图输出失效（`mm-diffusion-direct-trial.xml`）。
3. 当前 `torch.compiler.cudagraph_mark_step_begin()` 只修改 CUDA graph tree 的
   MarkStepBox，MUSA 独立计数器不变。对照明确打印 `(0,0) -> (-1,0)`；这不能标记
   DiffusionGemma 同一步中 decoder/accept_canvas/renoise_canvas 的 MUSA 执行边界。
4. 在同一隔离诊断中再映射到原生 MUSA mark_step_begin，原失败节点完整通过：
   `mm-diffusion-marker-trial.xml` 为 1 passed，不增加采样器状态复制，不关闭 compile。

下一批应分别实现可追踪的 DiffusionGemma 2.9 外积变体与原生 MUSA step-marker
映射，并审查各自门控、非 MUSA/第三方绑定、所有权恢复和真实图重放。当前结论来自
临时插件，不能在台账写成生产修复已完成；117 节点基线继续使用未改动的生产代码。


## P02–P04 原节点最终覆盖与后续修复（2026-10-20）

基线 `p02-p04-originals/final-audit.json` 按 testcase 完整名称核对 117/117，
115 passed、2 failed、0 skipped；所有启动命令保存的 adaptor Python 源码摘要完全
一致。分组：strict=False 25/25、result_type 8/8、SDP 状态 67/68、set/dict_keys
15/16。两个失败已是后续问题，分别为 DiffusionGemma MM/marker 与 MiniMax cache
对象身份，不再是原始 wrapper 编译错误。

本轮在基线完整结束后新增三个正式 ID：

- `torch.compiler.musa-step-marker`：只在 MUSA-only 构建选中已审查的原公共函数。
  工厂检查源码与字节码；首次调用才加载并核实 native MUSA marker，缓存 callable，
  不缓存 tensor。零参数签名、native 异常保留；CUDA/HIP、第三方公共函数、未知静态
  source 不应用。MUSA provider 若在加载时不再符合已审契约，明确报错，不悄悄调用
  无效的 CUDA counter。没有 graph reset、强制 eager 或额外输出 clone。
- `transformers.diffusion-gemma.rope.fp32-outer-product.torch29`：完整 AST/字节码核对后
  仅改原 forward 的 K=1 matmul；复制已有 no_grad 和 dynamic-RoPE decorator closure，
  保持原 globals、helper 与 context 对象，不重新执行安装源码。不使用 TorchFunctionMode。
  外层仅选择普通 MUSA 输入；动态 provider 若在更新中产生 subclass，内层仍走原 matmul。
  不改旧 2.7 ID，HF5.19 已改外积实现，因此排除。
- `transformers.cache.minimax-index.musa-static-input`：MiniMax 的自定义 StaticCacheLayer
  不经过通用 StaticIndexedLayer 初始化。其 idx_keys/idx_cumulative_length 在 native
  首次 update 后同样改为 unguarded static input，仅在支持 native pointer rerecording
  时生效。保留原 buffer、返回对象、update/reset/reorder、CPU 与 tracing 边界。

`diffusion-marker-source-audit.json`、`minimax-index-source-audit.json` 记录固定源码。
Torch marker 核对官方 v2.9.0 `0fabc3ba`、v2.9.1 `d38164a5`、本地 0fabc3ba，另对照
v2.7.1；取到的官方源码和 tag commit 保存在 `marker-reference/`。MUSA marker 在
v2.7.1/v2.9.0/v2.9.1/08d66e7 相同。RoPE 在 HF5.15.1–5.17 相同，5.18 仅改变 MPS
设备判定，分别指纹匹配；5.19 改外积，排除。MiniMax cache 的 init/update/reset/reorder
在 HF5.15.1–5.19 完全相同。新 runtime 范围仍限定当前 Torch/MUSA 2.9.0 线；未来
栈边界不写成已证实 API 不兼容，源码兼容也不替代设备验收。

| 证据 | 结果 |
|---|---|
| `compile-followup-contracts-final.xml` | 181 passed，覆盖三项选择/拒绝/门控、原装饰器/global/no_grad 保留、subclass、未知源码/字节码、CPU 透传、native 异常与相关签名 |
| `compile-followup-final-diffusion.xml` | 最终生产入口、无诊断插件，原 DiffusionGemma static-cache 节点 1 passed |
| `compile-followup-minimax.xml` | 正式生产入口、无诊断插件，原 MiniMax fullgraph 节点 1 passed |
| `marker-device.log` | 实际公共入口六次 mark，MUSA counter 减 6、CUDA counter 不变；两个 compiled 函数之间的 sampler mask 保持有效，值零容差正确且真实 graph roots 存在 |
| `diffusion-rope-device-final.log` | default/linear/dynamic × 三 dtype × 三长度 × 两 layer，共 54 组 cos/sin 通过 CPU FP64 oracle；外部 BF16 autocast 下保持目标 dtype/no_grad；动态缓存长度增长与原频率恢复均断言通过 |
| `minimax-cache-device.log` | CPU/MUSA marker 边界、两个索引 cache 独立持有、更新/reset/reorder 与禁用 rerecord 配置保持 guarded 通过；原 KV/indexer/linear 回归及三缓存一 Dynamo 编译/三 MUSA 图复用通过 |

因此上述 117 个原节点均有通过证据，来自两轮：没有把基线 115 条写成新增补丁后
重新执行的 115 条。先前诊断插件结果不计入正式通过数。P05 全部崩溃、P06 剩余特性、
P13 正式实现等仍未关闭，整体目标继续。

后续修复最终质量检查：`compile-followup-registration.xml` 为 532 passed；三个生产
文件的定点 mypy、九个相关源码/测试的 Black/Ruff/isort、文档链接与 diff 检查通过。
最终 __wrapped__ 元数据赋值的类型/风格调整后，RoPE 12 项契约再次通过；没有改变
执行算法。最终生产源码摘要保存于 `compile-followup-final-sources.json`。

P05 原 TLS 节点定向回归现已启动：从完整 JUnit 精确筛选 musagraph_trees.py:352/354
get_container 栈，共 115 个唯一节点、79 文件；不是根据 weakref 字符串的子集推断。
`p05-original-selection.json` 保留原错误，`p05-originals/` 保存逐节点命令、源码摘要、
日志和 JUnit。仍为 GPU 6/7、每节点新进程、两卡并发、独占端口；运行中，尚不计通过。
文件级 87 个 signal11 仍是另一个待核对集合，不与这 115 个用例混计。


## P05 原 TLS 节点最终验收（2026-10-20）

`p05-originals/final-audit.json` 核对 115/115 个唯一 testcase：全部 passed，
0 failed/error/skipped；79 文件中的相关节点分别在新进程执行。所有命令记录中的
生产 Python 源码摘要一致。包括原 weakref 54、__enter__ 35、builtin 14、property 4
以及其他 get_container 异常；没有用退出码代替 JUnit。
该结果不替代 87 个文件级 signal11 的独立复验，也不等于整个对应文件全量通过。

## P13 高阶梯度与真实设备路径核查（2026-10-20，仍未注册）

进一步探针发现 dtype 支持不能仅按 API 返回设备判断：普通 FP64 mul/div 在
`torch_musa/csrc/aten/ops/Binary.cpp::BinarycommonDtype` 明确调用 self.cpu()/other.cpu()。
`p13-native-contract-probe.log` 虽然一至三阶梯度、forward AD 和 vmap 均通过，却被
Profiler 的 CPU 激活复制断言拒绝；未将其当成全设备方案。

`p13-fp64-routes.json` 按单算子记录真实 profiler 路径：普通 mul/div 各有 11 个 CPU
张量事件，foreach_mul/foreach_div、pow、sum、add、比较和 dtype 转换未观察到这些事件。
旧 Tensor.norm 的 FP64 入口不支持，linalg.vector_norm 也不能仅因返回 MUSA 就认定
原生设备执行。FP64 clamp_min/maximum/sqrt/rsqrt/log 存在明确 dtype 拒绝。

临时 `p13_gpu_composite_r2.py` 仅在 norm 内用设备 foreach 乘除、可微的局部规则与
正值平方根处理，保留原生函数变换能力，并规范 singleton stride，避免 foreach
无意进入慢回退。其六组 dtype/layout 精度检查、一至三阶梯度、forward AD、vmap 通过；
`p13-gpu-profile.json` 检查 955 个 Tensor metadata 未发现完整 CPU 激活/梯度运算，
`p13-gpu-singletons.json` 的三组最小尺寸前向/二阶梯度没有 D2H copy。
`p13-modes-probe.log` 另验证 Inductor fullgraph 三 dtype 前后向，以及普通模式原生
MUSA graph 捕获/改变输入后的两次重放。其他 compiler backend 的实际执行路径尚未验收。

但这份全组合候选微基准约 11.3–11.7 ms/前后向，旧布局版本约 2.1–2.7 ms。
因此继续评估融合的一阶路径与设备组合高阶路径，未把明显成本转嫁给普通训练。
最新 `p13_hybrid_trial.py` 已在较小尺寸通过一至三阶梯度、forward AD、vmap 与
44 个 Tensor profiler metadata 检查；原尺寸有一次设备复制等待长期无进展。
已保留 Python/native live stacks，确认卡在 muMemcpyDtoHAsync，终止该诊断进程；
独立前向、含零/小范数的同步与复制对照均通过，精确原输入的限时复验继续进行。
该稳定性缺口未关闭，不宣布生产实现完成；先前 R2 融合候选的数值证据仍独立保留。

P13 后续设备路径与稳定性：GPU 4/5 的精确原输入新进程复验均通过六组；各自使用全新
TRITON_CACHE_DIR 的两份冷缓存复验也均通过。未据此宣称早先单次设备等待的根因已修复。
融合候选的三阶梯度、forward AD、vmap 和无 CPU 激活运算探针通过；普通一阶路径与
高阶路径分开，避免把全组合约 11 ms 成本加到通常训练。候选仍未生产注册，后续还要
核对正式选择边界、完整模型入口和编译 backend 的实际执行路径。

87 个文件级崩溃的最后节点已另开定向复验：`p05-crash-original-selection.json` 为
87 个唯一节点（86 个模型文件、1 个 utils 文件）。这只能验证记录的最后节点，不能
证明整个文件的原执行顺序不再导致内存破坏；结果不会重记为 87 个完整文件通过。
为允许后续开发继续，运行使用 `p05-crash-snapshot/src` 的冻结源码副本；复制时排除
pycache，保留原生扩展源文件与资源，`manifest.json` 记录所有文件摘要。工作区原文件
未重置/覆盖。`p05-crash-nodes/` 保存逐节点命令、日志、JUnit 和退出状态，GPU 6/7
两卡并发、独立进程与端口。当前运行中。

## P13 正式实现与入口验收（2026-10-20）

新增 `transformers.zaya.qk-norm.precise-musa.torch29`，旧 2.7 `contiguous-operand`
变体不扩 gate。框架边界位于 patches/transformers/zaya_norm.py；运行时计算在工厂
通过检查后才加载 backends/zaya_norm.py，共用于 query、带温度的 key 及其导数规则。

实现保留原 dtype epsilon、head_dim_scale、温度参数、输出 dtype/布局；内部采用 FP64
累加。普通前后向融合在 MTGPU Triton kernel，长度/stride 为运行参数，不按持续变化的
长度建立自定义缓存；head width 与 dtype/scale 是编译元数据。Q 与 K 分别建立梯度边，
冻结 query 不会因 key/temperature 可训练而意外变成 requires_grad，未使用的独立输入
仍保留 None 梯度语义。高阶梯度、forward AD、vmap 采用局部可微 foreach 乘除与正值
平方根规则，避免 vendor Tensor FP64 mul/div 的 CPU 复制；singleton stride 显式规范，
防止 foreach 慢回退。没有全局改写 FP64 算子或修改安装包。

工厂核对原 forward AST/bytecode、原生 foreach 入口和 MTGPU provider；未知源码或
provider、CPU/CUDA/HIP、subclass、空输入、非目标 dtype/布局、head width>256、行数
超 int32 grid 范围保留 original，执行异常不重试。当前 gate 为 HF>=5.16.1,<5.20、
Torch/MUSA>=2.9.0,<2.9.1、Triton==3.2.0，实际设备为 S5000。HF5.15.1–5.19 的
ZayaQKNorm/attention caller 审计见 p13-p14-source-audit.txt，不因此扩展旧设备栈。

首次正式入口被工厂拒绝：不导入的 find_spec 探针无法发现尚未加载的 triton.backends
子包。修正为先检查顶层 triton 存在，再在 post-gate 工厂边界读取后端注册表；包内部
导入/ABI 错误仍传播。原失败记录 p13-production-originals.xml 保留；不将这一轮归因于
内核，也不把手工插件通过替代真实自动激活。

| 证据（/tmp/tma-hf29-implementation） | 结果 |
|---|---|
| p13-production-contracts-final.xml | 137 passed；版本/源码/provider 拒绝、CPU/subclass/shape 委派、调用契约、选中错误不重试、卸载与签名 |
| p13-production-r2-originals.xml | 六个原 FillOp 训练、retain-grad、checkpoint 节点全部 passed，无诊断插件 |
| p13-production-device-r2.log | 正式 ID applied；原 FP32/FP16/BF16 × 两布局六组，零/小范数及 Q/K/温度梯度通过 |
| p13-production-boundaries.log | 10 组额外值/梯度：width1/3/17/128/256、GQA、混合 FP32 temperature、offset+stride2、expanded 输入、strided temperature |
| p13-production-advanced-final.log | 三阶导数、forward AD、vmap、布局、独立梯度边通过；一/二阶组合路径 profiler 2109 个 Tensor metadata，没有完整 CPU 激活运算或 D2H copy |
| p13-production-modes.log | 正式 QKNorm 模块三 dtype fullgraph 前后向通过且记录真实 Dynamo graph；原生 MUSA graph 捕获和两次改变方向的输入重放值/梯度通过 |
| p13-production-compiled-profile.log | 已预热 Inductor 路径 D2H=0，无新增编译；debug backend=eager 有 62 次 D2H，明确不算全设备执行 |
| p13-production-bench.json | 两尺寸 × FP32/BF16 同步短循环，普通一阶实现约1.60–1.91 ms；旧布局对照约2.50–2.93 ms。不是完整模型吞吐比较 |

编译时提供普通 ATen 表达式，以保留 Dynamo/Inductor 可追踪性；本机 Dynamo 明确不支持
带自定义 jvp 的 autograd.Function 直接进入训练图。Inductor 的实际设备路径已核对，
其他 debug/第三方 backend 保留各自 ATen 执行策略，不能宣称全部 backend 都无 CPU 回退。
源输入/输出 dtype 不变；高阶规则额外 FP64 临时量与 foreach 物化存在显存/延迟成本。
早先单次 muMemcpyDtoHAsync 等待在多卡精确输入、独立冷缓存复验中未复现，仍保留异常
现场和这一限制，不写成已定位修复。正式模型生成/缓存编译回归另在执行中。

## 87 个崩溃末节点的冻结快照结果

p05-crash-nodes/final-audit.json 已核对 87/87：86 passed、1 failed、无 signal 退出。
唯一失败是 GPTNeoXJapanese fullgraph 进入 BaddbmmOutImpl：batch1=(8,1,8)、
stride=(8,0,1)，beta=1、alpha=0.35355339059327373。现有 BMM extern 规范化不覆盖
baddbmm；后续需保留 alpha/beta/out 契约进行独立修复。此轮仍只是末节点定向复验，
不能视为 87 个完整文件按原执行顺序全部通过。


P13 整模型生成编译复验 `p13-production-compile-model.xml` 的三个节点均由上游跳过：
fullgraph/no-recompile 为 “doesn't support compilation without graph breaks”，all_outputs
为 “does not support the static cache format”。未修改这些 skip，不计为通过；算子级
Inductor/capture 的证据不能代替整模型支持。137 项契约最终通过；原六个训练节点的
正式 JUnit 为 6 passed/0 skipped。第一轮 provider 探针拒绝的六个失败仍独立保留。

P13 最终注册/独立性检查为 535 passed；八个相关源码/测试的 Black/Ruff/isort、两个
生产文件的定点 mypy、文档检查及 diff 检查通过。最终源码摘要保存在
p13-production-source-hashes.json。未提交；整体任务尚有 baddbmm 等后续问题和
P06 未完成能力，不以本项通过代替整个计划完成。

## BaddBMM：最后一个崩溃末节点的后续布局修复（2026-10-20）

新增 `torch.inductor.baddbmm.musa-singleton-strides`，仍局限于
`torch._inductor.kernel.bmm` 注册的原生 Python extern，不替换公开 torch.baddbmm，
不将一次 baddbmm 拆成 bmm/add，也不改 alpha/beta。仅普通同设备/同 dtype MUSA
FP32/FP16/BF16 张量的 unused singleton stride 被规范化；逻辑重叠输入需要物化时
沿用已验证的 BMM clone 策略。out 保持原对象、storage offset 和原有 stride 元数据。
CPU、subclass、未知参数/标量、非法调用走原入口，选中执行异常不重试。

BMM 与 BaddBMM 位于同一个上游注册模块，新增 ID 与旧 ID 共用一个 constructor
拦截器，维护各自的 active route 与 owned entries。任一 ID 单独启用均可运行，
撤销其中一个不关闭另一个；最后一个撤销才恢复仍拥有的 constructor。重复原生
注册复用 callable；第三方改写 namespace/constructor 后保留第三方对象，尤其不在
后续注册时覆盖第三方恢复的原生入口。没有跨补丁私有状态依赖或自动启用另一个 ID。

源码对照 `baddbmm-source-audit.json`：Torch v2.7.1 `e2d141db` 与当前官方 v2.9.0
`0fabc3ba` 都通过 ExternKernelChoice(torch.baddbmm, at::baddbmm_out,
op_overload=aten.baddbmm.out) 注册；沿用此前 constructor/动态 namespace 调用契约
审查。范围仍为 Torch/MUSA >=2.9.0,<2.9.1 的 Python extern codegen，C++ wrapper
codegen 未计入支持。

| 证据 | 结果与边界 |
|---|---|
| baddbmm-original-gpt-neox.xml | 正式入口、无插件，GPTNeoXJapanese 原 fullgraph 节点通过 |
| baddbmm-fp32-final.log | 4 组 FP32 报告布局/broadcast/bias-vector/offset 的 CPU 值与梯度、out 对象/元数据；beta=0 忽略 NaN input、真实图重放和选中错误不重试通过 |
| baddbmm-native-parity.log | 三 dtype × 四布局共 12 组，与原生合法 stride 的结果/梯度/out 零容差一致；这不是 CPU 精度验收 |
| baddbmm-bmm-regression.log | 原 BMM 21 组值/梯度/out、graph 与 empty 回归通过 |
| baddbmm-only.log | 新 ID 单独启用真实 MUSA 输出通过，旧 BMM ID 未应用且 namespace.bmm 保持公共原入口 |

严格 CPU 参考的默认 smoke 仍保留：原 baddbmm-device.log 在 FP16 报告布局失败，
未改变其容差。独立 baddbmm-precision-control.json 证明 native canonical 与修复路径
逐位一致；相对 CPU/FP64 的误差在原生路径已经存在（控制输入 FP16 最大绝对误差
0.0009765625，BF16 为0.015625）。将 alpha 预先舍入到低精度不能解释全部差异，
本轮不猜测具体内部累加次序，也不把原生 parity 写成半精度准确性通过。

因此87个记录的末节点已有分两轮的通过证据（冻结快照86、此节点后续通过），但仍
不是87个完整文件执行顺序的验收。模型生产行为只增加上述布局修复；低精度内核
数值差异另列限制，不通过跳过测试或降低断言变成“通过”。

本轮再次解析最终 JUnit：`baddbmm-contracts-final.xml` 为144 passed，
`baddbmm-registration.xml` 为536 passed，`baddbmm-original-gpt-neox.xml` 为1 passed，
三份均无 failure/error/skip。四个相关源码与测试的 Black/Ruff、工作区 diff 检查及
文档检查通过（135份文档、16个示例）；源码摘要保存于
`/tmp/tma-hf29-implementation/baddbmm-source-hashes-final.json`。

## P05 整文件执行顺序回归（2026-10-20，进行中）

为补齐末节点复验无法覆盖的进程内执行顺序，启动原87个 signal11 文件的完整文件回归，
不重跑全部1058个文件。启动前 mthreads-gmi 显示8卡均无设备进程；使用物理卡0–3，
每卡一个文件进程，OMP/MKL/Inductor compile threads均为2，各进程独立租用端口。
沿用正式自动激活，无诊断 pytest 插件，不修改上游测试或选择性跳过失败节点。

本轮使用冻结快照 `/tmp/tma-hf29-implementation/p05-full-files-snapshot/src`，
`manifest.json` 记录118个源码/资源文件摘要，包含 native C++，排除 pycache。
驱动为同目录上级的 `p05_full_files.py`；输出目录 `p05-full-files/` 保存选择清单、
逐文件命令/源码摘要、日志、JUnit、进程PID及最终退出码。每文件10800秒限时；
超时记124，不记为通过。启动后的PID文件仅为定位线索，是否仍运行须检查真实进程。

本条记录启动事实，不代表87个文件已经通过。需要完成后分别统计用例通过/失败/跳过、
文件 signal/timeout/collection 错误，并核对冻结摘要；新失败继续保留原始回溯和归因。
P06的softcap/window/真实packed causal/capture能力仍未完成，整体目标保持进行中。

## P06 dense unequal 原生图捕获（2026-10-20）

后续调查补齐上节列出的 **dense unequal 路线** capture 缺口，其余 P06 能力仍待完成。
先用临时诊断只去掉本地 capture 委派条件，未改原生 provider，16组独立进程全部通过。
随后新增 `tests/fa2_unequal_capture_smoke.py`，正式入口修改前失败于捕获时回到原生
dense 的 unequal 拒绝（`p06-capture-before.log`），确认拒绝来自本地分派边界。

生产变更仅移除 `replace_dense` 的 `is_current_stream_capturing` 拒绝分支；预热、
捕获和重放使用同一布局路线。设备/dtype/shape/provider/参数检查及错误不重试保持，
不修改 flash-attn、MATE 或安装源码，不改变版本 gate。沿用原 HF loader 多版本审计
与精确 vendor build/source digest；本次另检查当前 native varlen 前后向与 layout
调用链，没有为了捕获插入 CPU offsets 读取、kernel 试跑或 provider 切换。

最终正式入口（不是临时替换工厂）验证如下：

| 证据（/tmp/tma-hf29-implementation） | 结果 |
|---|---|
| p06-capture-final-float16.log、p06-capture-final-bfloat16.log | 两dtype × head width12/128 × decode/Q<K/Q>K/noncausal，共16组；每组3次侧流预热后捕获前后向，再2次改变Q/K/V和上游梯度并重放，32次输出及QKV梯度均通过CPU FP64独立参考 |
| p06-capture-contracts.xml | 128 passed，0 failure/error/skip；原provider、调用契约、版本门控与签名覆盖 |
| p06-capture-matrix.log | 修改生产实现前的16组临时诊断全部rc0，仅作为归因证据 |

沿用原FA2 smoke的FP16 0.005/BF16 0.04容差，没有修改断言标准。窄头填充保留原
scale，Q>K的全遮挡行保持零值/零梯度，GQA为4:2、batch为2。最终三文件Black、
Ruff、isort及文档/diff检查通过。这里验证的是预热后的原生MUSAGraph，不能外推为
任意packed offsets、KV-cache、torch.compile训练图或未经预热的捕获支持；
softcap/window/真实packed causal仍未实现，不宣布P06整体完成。

同轮整文件回归已完成9/87个文件，JUnit合计1520 passed、1487 skipped、
0 failed/error，终态均rc0；其余仍在运行。冻结快照早于本节capture变更，故该回归
不能作为新capture行为的验证；捕获证据以本节正式入口smoke为准。

## P06 softcap/window/packed 后向：独立分块内核开发中

新增待集成实现 `backends/flash_attention.py` 及独立参考脚本
`tests/flash_attention_smoke.py`。**尚未注册到任何框架入口，不代表原始模型失败已修复。**
当前 MATE 的 softcap 后向断言及128/256维 TileLang 后向遗漏 window/softcap 参数，
使其不能直接作为这些请求的训练 provider；本轮因此实现独立的分块注意力计算。

前向按query/key tile执行在线softmax，仅保留输出、FP32中间输出及LSE，不物化完整
注意力矩阵；packed offsets在设备读取。softcap位于mask之前，使用右下对齐causal
和左右window。后向分别以query tile和KV tile计算，KV按GQA组固定顺序累加，
不使用atomic梯度归约；Q/K梯度显式包含softcap导数。没有调用eager/Math替代Flash。

临时原型首轮30组为20 passed、10个进程SIGABRT：全部为head width12在内部tile16
触发MTGPU Triton LLVM结构打包断言（`expected 4 but got 8`）。第二版将最小内部
tile改为64，以带mask的零填充加载，仍按原head width计算scale；同一30组全部通过。
每组含三段packed序列、Q<K/Q>K/decode及跨32元素tile边界；另覆盖空query/key段。
五种模式为softcap、window、两者组合、noncausal、empty，dtype为FP16/BF16，
head width为12/64/128；输出、QKV梯度对照CPU FP64，重复后向逐位相同。
沿用FP16 0.005/BF16 0.04验收容差，没有因失败调整标准。

证据位于 `/tmp/tma-hf29-implementation/`：`p06-flash-matrix-driver.log`、
`p06-flash-matrix-driver-v2.log` 及各case日志/退出码，原始失败保留。
格式化后的仓库副本另启动50组回归（增加width4/256），驱动
`p06_flash_repo_driver.py`、会话输出 `p06-flash-repo-driver.log`，本条写入时仍在运行；
源码摘要为 `p06-flash-repo-source-hashes.json`。Black/Ruff/isort及单文件mypy通过。

后续必须完成：仓库副本回归、边界参数与provider门控、正式dense/varlen签名及loader
集成、原始Gemma2/PaliGemma2/T5Gemma失败节点、捕获/checkpoint/编译边界、内存和
性能测量。当前实验backend依赖调用者保证合法shape/offset，尚不是可公开选择的
生产provider；不要据微型数值通过提前打开分派或宣称P06完成。

同轮P05整文件回归已终态27/87，4857 passed、4303 skipped、0 failed/error，
27个退出码均为0；余下任务仍由原驱动继续，无重启。

## P06 feature patch 正式集成与验证（2026-10-20）

上节实验内核现已通过独立 `transformers.flash-attention.fa2-features.musa` 接入
HF `_lazy_imports`。新增分派针对dense softcap/window，以及packed causal、softcap、
window；普通dense请求交回原入口，原dense unequal ID仍独立保留。packed causal
即使实际各段Q/K等长也会选本地内核，避免为选择实现把offsets读回CPU。两种loader
叠加顺序均验证；仅展开本模块已知wrapper的code对象，不信任第三方 `__wrapped__`。

新ID限定HF>=5.16.1,<5.20、Torch/MUSA>=2.9.0,<2.9.1、flash-attn==2.8.3.post1、
Triton==3.2.0且存在MTGPU backend；沿用 `p06-source-audit.json` 的HF5.15.1–5.19
loader/caller审计和vendor build848a04b6、musa.py精确摘要。新增对四个native backend
函数运行时code的递归契约比较，防止文件未变但同模块函数被改写仍被当作已审计provider；
比较不执行源文件。新内核是独立实现，不修改已安装包，后续未知编译器版本不自动放开。

选择边界保留plain MUSA FP16/BF16、相同QKV head width（1–256）、合法GQA和
strided布局，输入元素数小于2^31；地址计算使用64位offset。packed要求同设备int32
连续cu_seqlens、相同batch数、Python正整数max长度。offset内容和max长度仍遵守
原生FA2有效输入契约。dropout、aux返回值、ALiBi、paged block table、未知类型/参数、
CPU/subclass等交原入口，选中后错误不重试。dtype、原始scale、右下causal/window与
QKV梯度保留。新实现不宣称KV-cache、任意higher-order AD或跨硬件支持。

| 最终证据（/tmp/tma-hf29-implementation） | 结果 |
|---|---|
| p06-feature-models-final/*.xml | Gemma2、PaliGemma2、T5Gemma三个原softcap失败节点各1 passed，0 skip，无插件、正式自动激活 |
| p06-flash-repo-int64-driver.log及p06-flash-repo-*.log/json | 最终64位地址版本50/50 passed：5种模式 × FP16/BF16 × width4/12/64/128/256；CPU FP64值/梯度与重复后向逐位一致。逐case文件为最后一轮覆盖，首轮同50组的退出摘要单独保留于p06-flash-repo-driver.log |
| p06-flash-dispatch-modes-final-*.log/json | 正式HF packed入口6/6 passed：两dtype × capture/compile/checkpoint；两次改变输入与上游梯度后，值、QKV梯度及RNG检查通过 |
| p06-features-orders-final.log | 两种loader叠加顺序 × 两dtype × 四场景，16组真实dense值/梯度；额外width3/65/129、scale0.17、softcap50、Q>K全遮挡行，以及unsupported参数/标量透传和选中错误不重试通过 |
| p06-features-contracts-source.xml | 169 passed：含原/new gates、Triton边界、provider源码/bytecode拒绝、第三方wrapper、原生签名、CPU透传及独立性 |
| p06-features-registration.xml | 48 passed：CLI、suite和独立性注册检查 |
| p06-features-only-native-compat.log | 仅启用feature ID、显式调用通用ensure_cuda_compat后，真实capture两次重放通过；旧dense unequal ID未应用 |

ONLY初次诊断 `p06-features-only.log` 保留失败：关闭通用CUDA接口兼容时，HF判定
本地FA2不可用并进入Hub，不存在匹配MUSA的下载build；这是进入feature分派前的
provider前提缺失。没有在新ID中隐式启用其他patch或捕获Hub错误。顺序smoke初次
执行完成了数值检查，却因未导入HF目标模块而在最后的applied断言失败；最终脚本
先触发真实loader，修正测试前提后通过，不将初次失败改写为成功。

性能为S5000、BF16、batch1、Q heads8/KV heads2、width128，5次预热、10次同步
前后向短循环。GPU4无其他测试占用后测量，其他GPU仍有回归任务：
长度128/512的普通native FA2中位耗时约0.73/1.23 ms，同语义tiled约1.27/1.53 ms；
正式HF softcap+window分派约1.14/1.71 ms（单独轮次，不据不同轮次差异声称提速）。
新增峰值allocated内存分别约1.18/4.74 MB，普通native约3.15/12.62 MB。
见 `p06-flash-bench.json`、`p06-flash-dispatch-bench.json`；最初与矩阵测试同卡重叠
的诊断另保留为bench-concurrent-diagnostic，不用于性能结论。这不是模型吞吐验收。

因新patch也影响packed causal，不能只靠三个softcap模型关闭回归。已冻结119个
源码/资源文件于 `p06-feature-snapshot`，记录manifest，启动原97个unequal节点的
针对性回归（`p06_features_unequal_regression.py`，输出p06-features-unequal-regression）。
此轮尚在运行，不能把此前96/97结果移作新实现的结果。最终7个相关文件摘要另存
`p06-features-source-hashes-final.json`；整体目标仍保持进行中。

## P05 完整文件回归中的GPT-OSS依赖API失败

当前回归已完成74/87个文件，仅GPT-OSS文件rc1，未出现signal退出。失败节点为
`test_default_flash_implementation_auto_correction`，不是原崩溃末节点。测试直接调用
`kernels.get_kernel("kernels-community/vllm-flash-attn3")`，kernels0.16.2要求显式
version或revision，在选择build前即抛ValueError。关闭adaptor与device backend自动
加载后直接调用该上游API，同样失败；证据 `p05-gptoss-kernels-baseline.json`。
此对照只证明API前提，不代表CPU整模型测试。保留原失败，不给所有kernel请求静默
补revision、不修改上游断言，也不把整文件计为通过；其余文件继续由原驱动执行。

P06补充 `p06-flash-window-strided-driver.log`：12/12 passed，正式packed分派下
noncausal双向窗口、仅左窗口、仅右窗口 × 两dtype × width12/128；输入为storage
offset1、最后一维stride2的非连续view。CPU FP64输出/QKV梯度与重复后向检查通过。
这补齐了先前causal模式会遮住右窗口效果的覆盖缺口，没有修改内核或容差。

### 临时证据输出路径更正

复制 `p06_originals.py` 时，部分派生驱动的目录字符串替换未命中完整绝对路径，
仍写入 `p06-originals`。因此部分旧逐case临时日志已被后续轮次覆盖，不能继续把
该目录当作完整首轮归档；原始2026-10-19报告目录未修改。已保存
`p06-output-routing-correction.json`，旧目录现场保留为
`p06-originals-before-output-routing-fix`（它是混合现场，不是无损首轮副本）。

三个最终softcap模型的XML已逐一核对为1 passed/0 skip，并连同命令、退出码及日志
复制至 `p06-feature-models-final`。正在运行的97节点轮次以command中的冻结manifest
标记筛选，只迁移已完成的新结果；正在写入的stdout使用硬链接保留后续输出。
旧路径现在是指向 `p06-features-unequal-regression` 的兼容符号链接，原进程继续
运行，没有重启。派生驱动源码也修正了之后执行的输出路径。历史首轮汇总单独保留，
旧名audit-summary.json含明确历史说明；本轮完成后应生成独立final-audit，不能
拿旧汇总或迁移前旧XML计算新通过数。最终源码摘要已随补充测试更新。

P05回归推进到86/87时，新增VaultGemma文件rc1：唯一失败为原continue-generate
节点的softcap50拒绝，回溯明确使用早于feature实现的P05冻结快照。尚未计为新实现
失败或通过；已用P06新冻结快照启动整个VaultGemma文件复验，证据目标为
`p06-vaultgemma-full-final.xml`，驱动 `p06_vaultgemma_full.py`。此时86文件合计
13890 passed、11749 skipped、2 failed（GPT-OSS API和VaultGemma softcap）、
0 error，无signal退出；新版97节点回归目前32个文件/39节点通过，仍在运行。

## 87文件终态及后续完整文件复验

`p05-full-files/final-audit.json` 已按选择清单逐一核对87个文件、全部JUnit和冻结
源码摘要：84个rc0、3个rc1；14040 passed、11890 skipped、3 failed、0 error，
无signal/timeout退出。三个失败为GPT-OSS的kernels API、VaultGemma的softcap，
以及Qwen3-Next的单token/chunk缓存数值差异。不能把大量skip计为通过。

后续完整文件复验：`p06-vaultgemma-full-final.xml` 为153 passed/147 skipped；
`qwen-next-full-production.xml` 为151 passed/141 skipped，均无failure/error。
两文件的原目标节点及fullgraph节点均实际passed，不是skip。它们分别使用P06和
下节FLA修复后的新快照；因此这是跨轮次补充证据，不是一轮最新代码的87文件全绿。
剩余GPT-OSS失败已有adaptor关闭的独立API复现，不作生产语义修改。

## Qwen3-Next FP32 GDN缓存差异与独立2.9 IEEE变体

87文件回归最后暴露的Qwen3-Next失败是eager GDN缓存续算，不是Inductor BMM：
单token与多tokenchunk首token的1/32元素超出原1e-4容差。孤立原节点恰好通过，
不能据此关闭问题。固定Torch、Python及测试独立global_rng的32种子对照中，原
路径22 passed/10 failed，失败种子为0/1/5/10/11/12/15/19/24/26；临时启用既有
FLA IEEE launch规则后32 passed。正式自动激活、新进程相同32种子亦全部通过。
原生/诊断/生产记录分别为 `qwen-next-seeds-0.json`、`-1.json`、`-production.json`。

新增 `triton.fla.fp32-chunk-ieee.torch29`，gate为Torch/MUSA>=2.9.0,<2.9.1、
Triton==3.2.0、fla-core==0.5.2。旧2.7 ID及其十四kernel范围不变；新变体仅选择
八个GDN/common kernel，不包含KDA或GLA专用kernel。复用同一launch工厂的显式
kernel集合参数；只有BT64、plain MUSA FP32 q/k且mudnn.allow_tf32=False才添加
IEEE-only allowed precision和IEEE default，保留用户显式launch/environment选择、
原参数与执行错误，不复制FLA算法、不替换chunk为recurrent、不改变容差。

源码审计 `qwen-next-ieee-source-audit.json`：本机GDN/common四份kernel/caller文件
与官方fla-core0.5.2逐字节相同，0.5.1不同；当前Triton JIT/core与旧2.7栈审过的
3.2 vendor文件逐字节相同。MTGPU compiler文件已变，重新检查其precision字段、
parse_options及hash，不能宣称整个compiler未变。JIT excess kwargs参与specialization
key。MUSA mudnn API在v2.7.1 `5ee0a647`、v2.9.0 `0680da10`、v2.9.1 `a18d871c`
相同，但只开放实际2.9.0.post1设备栈，2.9.1为未验收的保守排除边界。官方Triton
3.1/3.2和FLA0.5.1/0.5.2的历史源码归档仍用于相邻版本对照。

正式验证证据：

- `qwen-next-ieee-contracts.xml`：148 passed，1个重型device测试deselected，另行
  执行下述真实脚本；包括新旧区间无重叠、拒绝不改目标、只选择GDN/common集合。
- `qwen-next-ieee-production-device.log`：长度7/65，CPU独立recurrent参考下输出、
  final state及Q/K/V/g/beta/初始state六类梯度通过，TF32→IEEE缓存切换恢复逐位一致。
  输出最大绝对误差约7.45e-9/2.05e-8，梯度最大约1.79e-7/5.96e-7；正式新ID应用、
  旧ID未应用。冷反向JIT耗时数分钟，采样证实在LLVM转换，不是设备等待，未中断。
- `qwen-next-full-production.xml`：无诊断插件整文件151 passed/141 skipped，
  原数值失败节点、FA2 continue-generate和fullgraph节点均实际passed。
- `p06-flash-dispatch-extended-*.log`：两dtype的真实Dynamo graph计数增长且
  suppress_errors关闭；两dtype的reentrant checkpoint值/梯度/RNG通过。
  新FLA JIT wrapper启用后，同四项又在 `p06-flash-with-fla29-*.log` 全部通过，
  验证非FLA自定义Triton内核的编译入口未被影响。

未测新栈完整训练吞吐；不把旧2.7的性能数据移作2.9结论。新增变体源码冻结于
`qwen-next-ieee-snapshot/manifest.json`；未修改安装包或上游测试。

## P06 Kosmos2.5输入复制停滞与独立复验

97节点轮次中一个Kosmos进程在输入ids_tensor构造时停留于native
muMemcpyHtoDAsync_v2，尚未进入模型/attention。相隔约6分钟的两份native栈位置相同，
进程累计超过18分钟；同物理GPU6上adaptor关闭的新进程HtoD/DtoH对照通过。
在保存两份栈和 `p06-kosmos-interruption.json` 后主动SIGTERM该验证进程，原驱动
记录rc=-15并继续；这是人工中止，不能统计为测试通过或原生signal崩溃。

相同P06冻结快照在独立GPU0重新运行该精确节点，20.88秒终态rc1，XML为
`p06-kosmos-retry-final.xml`，失败回到此前已由CPU控制确认的位置编号差异，而非
复制停滞。保留本轮543/594元素不匹配及全部原始断言；不得以重跑掩盖首次停滞。
复制等待根因仍未定位，当前证据只能把它与本次attention计算区分，不能声称系统层
稳定性问题已解决。原97节点轮次的最终审计应同时列出中止attempt和独立复验结果。

### 新97节点回归终态

SmolVLM随后也在物理GPU6的floats_tensor输入复制处停滞，尚未进入模型；两次native
采样均为muMemcpyHtoDAsync_v2，超过15分钟，同卡独立float-list复制对照通过。
保存 `p06-smolvlm-interruption.json` 与两份栈后主动SIGTERM，并以同一冻结快照在
GPU0独立复验，20.78秒得到1 passed。不能据复制对照通过就断言硬件无故障，也不能
把这两次原生复制等待归因于新attention内核；根因仍待定位。

`p06-features-unequal-regression/final-audit.json` 已逐node核对97个选择项与全部
命令快照、JUnit、退出码及119个源码/资源摘要。首轮95 passed、2 interrupted；
独立复验1 passed/1 failed，最终逐节点结论为96 passed、1 Kosmos位置契约failed，
无skip。另保留两次中止attempt，总计99次尝试，不宣称单轮97节点无停滞。原测试、
容差和安装依赖均未修改。

## P07 checkpoint计数器执行前校验与旧格式恢复

最后的契约核查发现：已有CPU-step修复只处理新分配，native load_state_dict仍可能
留下设备端counter。`p07-loaded-step-before.log` 安全复现了“新state在CPU、载入后
step为musa:0且进入state_steps参数列表”；没有执行这组非法状态的更新内核。

现有 `torch-musa.optim.fused-adamw.cpu-step` 增加每组返回参数列表前的元数据校验：
Tensor counter必须为CPU、float32、strided且numel=1，否则明确RuntimeError。
不读取counter数值、不做device copy、不自动修复已有Tensor状态。原参数/动量
初始化与错误顺序保留，非Tensor异常仍由native处理。校验发生在该组更新前；
不承诺跨参数组step的事务回滚，前面组沿用native非事务行为。

新增独立 `torch-musa.optim.fused-adamw.cpu-step-restore`：仅在native旧格式转换
分支给torch.tensor显式传device=cpu，保留原生格式检测和float转换规则。正常Tensor
格式checkpoint继续原生加载流程，再由更新前校验保护；不新增通用跨优化器迁移。
使用共享的局部AST构建助手服务两个真实目标，严格核对AST、字节码、默认值、
参数数量/种类及closure。构建在临时class作用域生成__class__ cell，再重新绑定
原owner cell，确保zero-arg super与子类正确；不执行任意未知源码或改全局构造器。

`p07-restore-source-audit.json` 核对v2.7.1 `5ee0a647`、v2.9.0 `0680da10`、
v2.9.1 `a18d871c` 及当前vendor `08d66e7`：__setstate__、_init_group、load_state_dict、
value casting四个目标/caller的AST各自相同。新变体仍只开Torch/MUSA2.9.0线；
没有因此开放2.7或2.9.1。

| 证据（/tmp/tma-hf29-implementation） | 结果 |
|---|---|
| p07-state-contracts-final.xml | 202 passed；源码/bytecode/default/参数种类拒绝、原super cell、子类/对象身份、CPU/meta默认设备、非法counter元数据、门控、签名/CLI/suite/独立性 |
| p07-state-device.log | 六类counter（设备端、double、empty、multiple、sparse、meta）在更新functional调用前拒绝，单组参数/动量不变、counter未迁移；两种MUSA默认设备下旧整数恢复、hooks与子类、两次后续更新逐位等同不中断路线 |
| p07-state-default-*-status.json | local/global两种默认设备各自save与新进程resume，共4次rc0；CPU独立AdamW参考、step/动量位置、实际4步及调用者默认设备恢复通过 |
| p07-two-rank-state-guard-audit.json | 两rank × ZeRO2/3 × FP16/BF16，分别独立save/resume进程；16条rank PASS。权重、FP32 master分片、optimizer counter/state、scheduler与loss scaler恢复等价，最终global step=4 |
| p07-empty-group-probe.log | 原生无grad与空参数组两个边界仍通过；不是新增生产分支 |

两rank回归使用 `p07-state-snapshot/manifest.json` 冻结源码，最后新增的参数种类
源码核查只收紧拒绝条件，不改变生成的正常方法体。没有扩大Tensor LR/betas、
capturable/differentiable或跨优化器checkpoint支持声明。新增每组O(N)元数据检查，
无新增数据同步；完整训练吞吐未测。所有改动保留为工作区diff，未提交。
