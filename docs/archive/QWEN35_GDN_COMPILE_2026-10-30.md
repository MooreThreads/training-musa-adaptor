# Qwen3.5 selective GDN compile 开发记录（2026-10-30）

对应[迁移计划](MS_SWIFT_ADAPTED_OPTIMIZATION_MIGRATION_2026-10-29.md)第 6 项。
遗留问题、旧版路径差异和恢复验收顺序集中见[遗留问题审计](MS_SWIFT_ADAPTED_REMAINING_ISSUES_2026-10-30.md)。
HF GDN 仍为开发中实现，不在默认注册表内；mcore-bridge GDN 已默认注册并限定在已验证
的 dense/MoE CP=1、PP=1、EP=1 training scope。HF GDN 的数值/梯度证据已取得，但首次整体
性能对照回退，正在调整编译粒度；mcore-bridge 接入已取得单卡/TP=2 数值和局部性能证据，
单 GDN 的原生 master optimizer 新进程恢复及完整 tiny LM 两步检查已通过；8 rank PP/EP
能完成运行，但最终状态误差未通过，完整任务仍未完成。不能因 standalone helper 可编译
就把整个目标标记为完成。

## 实现与边界

文件：`ops/qwen35_gdn_compile.py`、`patches/transformers/qwen35_gdn_compile.py`。
开发模块显式声明以下 ID，测试使用独立 Engine 注册：

- `transformers.qwen35.gdn.compile-norm` / `.compile-helpers`；
- `transformers.qwen35-moe.gdn.compile-norm` / `.compile-helpers`。

每个 `.compile-helpers` 只 requires 同模块对应 norm 属性补丁。它不隐式启用前置；
暂未加入全局 PATCHES/SUITES，所以普通 CLI ONLY 不能使用这些开发 ID。使用本页测试
即可复现完整隔离选择；不提供新环境开关或另一套配置协议。性能/训练验收通过后才注册。

HF 目标为 GatedDeltaNet.forward 和 RMSNormGated.forward。只改写原方法内一段已核对的
split/reshape、g/beta、GQA 语句，保留其余代码、实际参数声明和 force_accelerate_hooks
closure。norm 仍经过原 Module.__call__，pre/post/backward hook 与权重 materialization
不能被 F.linear/纯 helper 类似的捷径绕过。norm wrapper 仅在当前 GDN 的 ContextVar
作用域内使用编译计算，退出时 finally 恢复，普通 standalone norm 不受影响。

初版逐个编译 QKV、g/beta、norm；微基准发现 HF QKV 整理本来主要是 view/复制，独立
编译带来额外调用开销。当前把相邻 QKV 与 g/beta 合并成一次编译调用，norm 为第二次；
仍覆盖三个计算区域，没有把 FLA/TileLang 主 kernel 纳入图中。

共同 helper 明确区分 HF 和 mcore 的 layout、A_log 精度以及 norm cast 顺序：HF 使用
`A_log.float().exp()`，mcore 当前源码是 `A_log.exp()`；HF norm 在乘 weight 前回输入
精度。当前 mcore helper 分支只做 layout/精度单元检查，**不是 mcore 集成已完成**。

HF 的 Q/K L2 norm 已在原 GDN kernel 内执行，保留 `use_qk_l2norm_in_kernel=True`。
不能为了让 prepare helper 包含 L2 再额外归一化一次。mcore 的显式 FLA l2norm 前后向
有不同的舍入/保存 tensor 契约，仍待独立接入审查与验证。

## 支持检查与缓存

目前仅训练态、梯度开启、plain contiguous MUSA BF16 hidden、head K/V dim 64/128、
合法 GQA 比率、无 cache/attention_mask/packed/padding-free、参数设备和 dtype 符合
源方法契约的调用进入。原始非法调用、CPU/CUDA、非训练/无梯度、compile/tracing、
外层 graph capture、未知 kwargs 都保留原方法。无新增 `.cpu()`、`.item()`、同步或
运行 kernel 探测。

工厂只接受来自真实 torch 安装文件的 `torch.compile` callable；不全局替换 compile。
编译选项 `fullgraph=True, dynamic=False, triton.cudagraphs=False`；编译区间不包含
kernel JIT/通信/graph capture。最多缓存 8 个 shape/architecture/autocast/grad signature
bundle；缓存只含 scalar metadata 与 callable，无模型或输入/输出 tensor。每个 helper
又限制首个实际输入签名，hook 改变内部 tensor 签名时在 compiler 执行前调用同一 eager
helper。超过 bundle 上限走原 forward。**compiler/kernel 执行异常不 catch 后重试**。

编译包装器创建与首次实际编译是两阶段；torch.compile 的 lazy lowering 错误必须在
首次调用原样暴露，不能把“工厂创建成功”写成编译成功。全模型 compile、graph capture
和 dynamic shape 编译均不在当前能力承诺内。

## 源码核查

四个固定 HF tag 的 dense/MoE forward 与 norm、caller 已读取；源码位于
`/tmp/vision-rope-20261029/upstream`。

| tag | commit | 差异 |
|---|---|---|
| v5.15.1 | `550d7b3834670483a4df436541272c055dc364bf` | 无 cache 的 tensor 区域相同；旧 has_previous_state 无 state_idx |
| v5.16.0 | `93d1bcfbd2af5798e2f66bf7955e31a537902b64` | has_previous_state 增加 state_idx=0 |
| v5.16.1 | `93c8b7b485963a10800c91f55304db6be211c2bd` | GDN 和 norm 目标与 5.16.0 AST 相同 |
| v5.17.0 | `856157a2f3e9594954310df18fdccc31ffddebe9` | GDN forward 相同；norm 增加类型注解并删除 gate=None 默认值 |

例如 [HF 5.16.1 Qwen3.5](https://github.com/huggingface/transformers/blob/93c8b7b485963a10800c91f55304db6be211c2bd/src/transformers/models/qwen3_5/modeling_qwen3_5.py)。
HF force_accelerate_hooks 的闭包重绑只接受 integrations.accelerate 所有者及唯一原函数
cell；其余 decorator 拒绝。norm 采用小段 arithmetic AST probe，不使用整文件 SHA 门控。

当前声明是 HF >=5.16,<5.18、Torch >=2.9,<2.10、torch_musa >=2.9.0,<2.9.1。
5.17 的 RMSNormGated gate 参数无默认值，已由同一 factory 保留该实际签名；5.15.1
的无缓存路径虽相同，仍不纳入当前 gate。Torch/MUSA 上下界是当前设备复现窗口，并非
全部由目标首次出现/消失推导，更早发行线、相邻 vendor build 和最终硬件范围仍需补齐。

## 环境与验证

Python 3.12、Torch/torch_musa 2.9.0.post1、Transformers 5.16.1、fla-core 0.5.2、
Triton 3.2.0；当前没有 kernels distribution metadata。设备 MTT S5000 80 GiB，驱动
3.3.5-server。HF baseline 本轮实际执行 FLA Triton，日志明确没有启用其 CUDA TileLang
后端；不要把该结果当作 mcore TileLang kernel 的验证。

独立 probe 验证 g/beta 与 norm 的 fullgraph forward/backward；首次调用时间约 13.49s
和 4.16s（含编译/设备执行），日志 `/tmp/gdn-selective-20261030/probe.log`。
这里的 probe 不代表 model rewrite 或分布式训练通过。

~~~bash
TMA_RUN_INTEGRATION=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 MUSA_VISIBLE_DEVICES=0 \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MAX_JOBS=2 PYTHONPATH=src \
  python3 -m pytest tests/test_qwen35_gdn_compile.py tests/test_patch_signatures.py \
  -q --disable-warnings
~~~

三独立编译调用的版本完成 **165 passed，退出码 0，42.76 秒**：HF dense/MoE GDN
模块，BF16、B=1、hidden=128、K heads=2、V heads=4、K/V head dim=128，sequence
64/65/128；比较输出、输入与全部参数梯度、两次 SGD 更新及更新后第二次前反向，norm
hook 正常执行，重复调用只建立一个 bundle。初始化与输入 seed 固定为 20261030 系列。
误差阈值事先固定为相对 L2 < 0.025，不能在失败后放宽。它不是整个 dense/MoE LM 的
梯度/恢复/训练证明。

首次 FLA baseline 编译耗时较长，py-spy 确认活跃线程位于 prepare_wy_repr_bwd → Triton
make_llir/autotune，主线程等待 autograd；保留现场等待，没有重启或关闭 autotune。
日志中 vendor 打印了 invalid device context 信息但进程最终退出 0；未屏蔽原始日志。

单元覆盖 HF/mcore QKV head 顺序与梯度、A_log 精度差异、norm 独立 FP64 参考、未知
source/compiler 拒绝、compile 执行错误不重试、signature 上限、显式 gate/绑定/撤销和
CPU/CUDA/cache/packed 等 preflight 拒绝。最新合并编译调用后先运行纯单元/签名：
163 passed、2 deselected；未选择真实设备项目不等于硬件通过。合并版本设备结果单独登记。

当前两调用版本再运行 `TMA_RUN_INTEGRATION=1 ... python3 -m pytest
tests/test_qwen35_gdn_compile.py -q --disable-warnings`：**24 passed，退出码 0，51.98 秒**，
包含两类 GDN 各 sequence 64/65/128 的两个参数更新、更新后梯度、norm hook 和全部
preflight/错误/签名边界。日志 `pytest-hf-combined.log`。这是当前计算代码的定向结果，
不覆盖 mcore 或全模型训练。

## 性能结果与调整理由

~~~bash
MUSA_VISIBLE_DEVICES=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 TRAINING_MUSA_ADAPTOR_AUTOLOAD=1 \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MAX_JOBS=2 PYTHONPATH=src \
  python3 tests/qwen35_gdn_compile_bench.py
~~~

固定 B=1/T=128/hidden=128 的完整单 GDN 模块前反向，warmup=5、repeat=20，wall time
分别同步，包含 Python dispatch 和主 kernel，未计首次编译到 warm 中位数。
三独立调用版本的结果（`bench-hf.log`）：

| 路径 | forward ms | backward ms | total ms | peak allocated bytes |
|---|---:|---:|---:|---:|
| eager | 6.436 | 8.587 | 14.993 | 4,226,560 |
| 三独立 compiled helpers | 8.534 | 9.691 | 18.227 | 3,990,528 |

**这是性能回退，不是加速**。因此当前开发补丁不在默认注册表，不能在 README 中宣称
已经提供 GDN 性能优化。helper 拆分 benchmark（`bench-regions.log`）显示 prepare region
单独编译的开销增加、norm region 有收益，促成当前合并相邻 QKV/g-beta 的调整。
最终启用范围必须由后续完整模块/训练实测决定，不能只保留有利的单 helper 数字。

合并相邻区域后的相同 benchmark（`bench-hf-combined.log`，退出码 0）：

| 路径 | forward ms | backward ms | total ms | peak allocated bytes |
|---|---:|---:|---:|---:|
| eager | 6.406 | 8.635 | 15.062 | 4,226,560 |
| 两次 compiled 调用 | 7.246 | 9.271 | 16.511 | 3,990,528 |

开销降低但仍比原路径慢约 9.6%，所以继续保持未默认注册。这不是数值失败，也不是把
不加速的范围删掉就算开发完成；后续须调查调用开销、实际大模型负载及 mcore 显式 L2
路径的收益，才能给出适用方案。

## 明确未完成项

HF 当前合并编译粒度的性能收口；mcore 接入的更多负载/配置/版本审计；HF/mcore 各自
完整模型训练、gradient accumulation 和 checkpoint 重算范围扩展、
新进程 optimizer/RNG 恢复；8 rank PP/EP 与 TileLang JIT/通信重叠；shape/cache 饱和及
复杂 hook 场景的完整拒绝矩阵、完整版本范围。以上均未登记为完成。

## mcore-bridge 接入与精度定位（同日追加）

新增开发模块 `patches/mcore_bridge/qwen35_gdn_compile.py`，声明
`mcore_bridge.qwen35.gdn.compile-helpers`；在该阶段仍未默认注册。
实际 layer spec 构造的 `mcore_bridge.model.modules.gated_delta_net.GatedDeltaNet` 具有
独立 forward，不调用 Core 的 `_prepare_input_for_gated_delta_rule` helper，因此对 Core
同名 helper 加补丁不会覆盖本目标。

当前实际 `_apply_gated_norm` 已由 Core jit_fuser 装饰为 `torch.compile`，通过检查
`_torchdynamo_orig_callable` 及真实 code 文件确认。该入口、out_norm 模块 hook 和
zero_centered_gamma=False 的 bridge postprocessing 均保留，不能重复包装此 norm 并
把原有编译性能算成新增收益。新增区域只处理原 forward 中的 interleaved QKV/L2/GQA
和 g/beta 两段，通过闭包插入；其余 projection、conv、GDN kernel、通信与 return 原样。
当前范围是 MUSA BF16、training+grad、CP=1、无 SP、无 inference/cache/packed/extra
kwargs、非 FP8，TP 分片按实际局部 head dimensions 处理，未经验证的配置仍待验收。

### 版本和实际源码

| mcore-bridge tag | commit | 已核对差异 |
|---|---|---|
| v1.5.2 | `600a5cee6232e6f599e81bc523813c5eceb69764` | 旧无 try/finally 的 forward，不接受当前 rewrite |
| v1.6.0 | `844a74ed62ab60791c31237f6e4828d0297eae5d` | 与 1.5.2 forward 相同 |
| v1.6.1 | `bbffa78b2421609d5d84334c79052cf8ccafa76b` | 同上 |
| v1.6.2 | `f2892964e59c6d33dcdef4f0d8195e60329ecc3a` | 增加 SP 聚合/恢复 try-finally；当前插入结构首次成立 |
| v1.6.3 | `1df8de0ca02c33c05ee5c43b29492e88cd15f925` | saved_linear_sp 从 dict 改为 list；目标两段相同 |
| v1.6.4 | `73d6807a11acd8caf039a27459e3f4c377327a32` | forward 与 1.6.3 AST 相同 |
| v1.6.5 | `44fe216804664352d0bbc222a4445523c842ce2c` | 同上，本机实际版本 |

文件均为 `src/mcore_bridge/model/modules/gated_delta_net.py`。原始 helper、kernel
关键字、g/beta 精度、return 和 cleanup 对照位于
`/tmp/gdn-selective-20261030/upstream/bridge-audit.json` 及相应源码。
当前 gate 为 bridge >=1.6.2,<1.7、Core >=0.19,<0.20、Torch >=2.9,<2.10、
MUSA >=2.9.0,<2.9.1、fla-core ==0.5.2。bridge 下界有结构变化证据；Core/Torch/MUSA
仍仅初始集成窗口，完整发行/build 范围推导尚未关闭。

FLA L2 v0.5.2 固定 commit `9c8e42e762fce087c27b673af4922795d9edb85e` 的
`fla/modules/l2norm.py` 与本机逐字一致；邻接 v0.5.1 为
`2e38c1fab332174d056928feaf29f8c5fd5ac550`。反向保存 rounded BF16 y 和 FP32 rstd，
按 `dy*rstd - sum(dy*y)*y*rstd` 计算，不能以一般自动微分的未舍入 L2 导数替代。
当前 custom autograd 保留这一契约。独立长度 64/65/128 的 MUSA 对照曾前向/反向逐值
相同，复现脚本 `tests/gdn_l2_compile_smoke.py`；主模型仍须独立梯度验收。

### 真实测试与保留的失败

`tests/qwen35_mcore_gdn_compile_smoke.py` 通过真实 HF config→ModelConfig→bridge
loader 的第 1 层 GDN spec 构造，补齐原生要求的 ProcessGroupCollection；不替换 GDN
主算子。B=1、hidden=128、K heads=2/V heads=4、head dims=128、BF16，检查长度
64/65/128，所有参与参数的梯度、更新以及 non-reentrant checkpoint 重算。

首次单步梯度失败相对误差 0.02363（阈值 0.02），保留 `mcore-smoke2.log`。
独立 g/beta probe 证明 Inductor 默认消除 BF16 中间舍入，mcore 的 A_log.exp 中间 dtype
因此改变；仅在本编译调用 options 开启 `emulate_precision_casts=True`，不修改进程全局
精度。`decay-precision.log` 显示 g 误差降至约 3.7e-8，A_log/dt_bias/alpha 梯度一致。

之后单步三个长度通过，warm 单 GDN 前反向 benchmark（5 warmup / 20 repeats）为：

| 路径 | forward ms | backward ms | total ms |
|---|---:|---:|---:|
| 原 mcore tensor regions（原 norm 已编译） | 8.607 | 7.842 | 16.455 |
| fused prepare/decay regions | 7.529 | 6.738 | 14.300 |

日志 `mcore-emulate.log`，退出码 0。**这仅是早期版本局部单步数值与性能结果**：后续
多次更新失败，不能把约 13% 收益写成最终交付提速。

多次更新/重算后，`mcore-updates.log` 在 updated_gradients 约 0.03027 失败。进一步
确认 MUSA eager sigmoid backward 匹配逐 BF16 舍入的 `(grad*y)*(1-y)`，通用 FP32
分解不同；开发 helper 按该反向顺序保留舍入。`prepare-sigmoid-bwd.log` 的 beta 梯度
由误差约 0.00296 变为逐值一致，但单卡更新仍在约 0.020024 失败，TP=2 的 rank 0
也曾在约 0.02594 失败。日志 `mcore-sigmoid-updates.log`、`mcore-tp2.log`，均退出码 1。
没有扩大原 0.02 相对误差上限、skip/xfail、替换主 kernel 或取消 checkpoint 重算。

独立 L2+GQA probe (`l2-repeat.log`) 显示单 L2 的梯度一致，但与 repeat_interleave
融合后出现约 0.0027 误差；当前进一步将 normalized QKV 与 GQA/decay 分成两个
fullgraph 调用，强制梯度在原 BF16 边界落地。native FLA l2norm 直接塞进 fullgraph
会触发其内部 compiler.disable 的 Unsupported（`native-l2-compile.log`），未绕过
上游 decorator，也没有执行失败后重跑其他实现。

此精度问题尚在验收中，当前分离版本结果必须另记。独立单元/签名曾运行
183 passed、3 deselected；共享 helper 修改后 HF 真实回归 167 passed，43.45 秒，
说明 HF 原分支仍通过，但不能代替 mcore 的未通过场景。

### 保留 BF16 L2 梯度边界的当前版本

当前 mcore bundle 将 QKV split/reshape/L2 与 GQA/g-beta 分成两个 fullgraph callable；
两个 callable 的交界输出是 BF16 tensor，反向归约先按原 dtype 落地再进入 L2 backward。
HF 不使用此分离开关，其原 kernel 内 L2 语义仍保留。公共 helper 只存储输入 metadata，
不缓存梯度/训练 tensor；MUSA sigmoid backward 使用只在 mcore bundle 传入的局部
custom autograd，与保留精度转换的 compile options 配合。

独立 combined helper probe：Q/K/V、beta、mixed QKV/A_log/dt_bias/alpha/beta 的梯度
全部逐值相同，g 为 FP32 有约 7.4e-8 相对误差，日志 `prepare-separated-bwd.log`。
这是随机输入的小算子对照，不作为完整训练等价证明。

真实单卡 `tests/qwen35_mcore_gdn_compile_smoke.py --benchmark`（相同启动环境，
`MUSA_VISIBLE_DEVICES=0`）退出码 0，长度 64/65/128 均完成前反向、两次 SGD 参数
更新、更新后梯度以及 non-reentrant checkpoint 重算；所有原始误差断言保留。
输出及 checkpoint 输出相对误差为 0，当前观测的参数更新最大相对误差约 0.000373；
部分普通梯度有微小差异，未宣称所有模型梯度 bitwise 等价。日志 `mcore-separated.log`。
外部 chunk_gated_delta_rule binding 和原生 `_apply_gated_norm` callable identity 均未改写；
原 out_norm 模块 hook 验证执行。此 worker 使用 dense HF config 的实际 GDN spec，未执行
整个 MoE LM、RNG/dropout 恢复或多 rank PP/EP。

当前单卡 warm benchmark（5 次预热、20 次重复、同一 B=1/T=128/hidden=128、BF16、
外部 TileLang kernel，分别同步的 wall time，含原生 norm 编译路径）：

| 路径 | forward ms | backward ms | total ms |
|---|---:|---:|---:|
| 原 mcore regions | 8.510 | 7.912 | 16.453 |
| 分离后的 compiled regions | 7.872 | 7.093 | 14.968 |

该单模块约减少 9.0%，仍不代表整步训练吞吐或更大模型收益。当前在复核 TP=2 与共享 HF
回归，未默认注册；此前融合版本的数值失败及性能结果都保留，不能拿其更好时间替代当前版本。

### 当前版本复核结果

~~~bash
MUSA_VISIBLE_DEVICES=2,3 TORCH_DEVICE_BACKEND_AUTOLOAD=1 TRAINING_MUSA_ADAPTOR_AUTOLOAD=1 \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MAX_JOBS=2 PYTHONPATH=src \
  python3 -m torch.distributed.run --standalone --nproc-per-node=2 \
  tests/qwen35_mcore_gdn_compile_smoke.py
~~~

退出码 0，两个 rank 合计 6 条通过记录（每 rank 的长度 64/65/128），都包含参数更新与
checkpoint 重算。最大相对误差约 0.005724，原 0.02 阈值未改。日志
`/tmp/gdn-selective-20261030/mcore-separated-tp2.log`。这是 TP=2、PP=1、CP=1、无 SP
的单 GDN 模块验证，不是完整 MoE LM/PP/EP 训练。

~~~bash
TMA_RUN_INTEGRATION=1 MUSA_VISIBLE_DEVICES=0 TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MAX_JOBS=2 PYTHONPATH=src \
  python3 -m pytest tests/test_mcore_gdn_compile.py tests/test_qwen35_gdn_compile.py \
  tests/test_patch_signatures.py -q --disable-warnings
~~~

**187 passed，退出码 0，99.17 秒**，日志 `pytest-current.log`，包含当前 HF/mcore
真实设备回归及签名/门控。随后只新增局部 sigmoid 舍入/分离编译边界的单元回归，纯单元
与签名重跑 **186 passed、3 deselected，退出码 0，2.83 秒**；未选择项不计硬件通过。
Ruff、Black 定向检查、本地文档与 diff 空白检查通过；在该阶段两个开发模块仍未默认注册。

## 新进程恢复、完整 LM 与八卡组合（继续验收）

### GDN optimizer/RNG 新进程恢复

新增 `tests/qwen35_gdn_resume_smoke.py`：实际 bridge GDN spec，BF16、T=128，四个更新，
每步两个 microbatch 梯度累积、外部 dropout=0.1 和 non-reentrant checkpoint。第 2 步
保存模型、optimizer、StepLR、Python/NumPy/torch CPU/MUSA RNG 和 Megatron RNG tracker；
新进程重新构造并恢复后完成第 3/4 步。没有仅恢复模型权重或重新设 seed 代替 RNG 恢复。

先使用直接 torch AdamW 比较，单卡同算法连续/恢复的完整状态逐值一致；编译/原生的
最终参数最大相对误差约 2.2e-7，并非两算法所有状态都 bitwise 一致。TP=2 的同算法
恢复也通过，pytest 1 passed、197.76 秒。然后增加 `--master-optimizer`，使用 Megatron
真实 `Float16OptimizerWithFloat16Params` 的 FP32 master 参数和 optimizer 状态，保留
原生复制与 load_state_dict 协议。以下最终 pytest 默认选择此原生 master optimizer：

~~~bash
TMA_RUN_INTEGRATION=1 MUSA_VISIBLE_DEVICES=0 TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MAX_JOBS=2 PYTHONPATH=src \
  python3 -m pytest 'tests/test_mcore_gdn_compile.py::test_new_process_gdn_resume[1]' \
  tests/test_mcore_gdn_compile.py::test_full_dense_moe_lm_with_native_master_optimizer \
  -q --disable-warnings
~~~

2 passed，退出码 0，211.05 秒。单卡恢复用例执行 compiled/base 连续与各自新进程恢复
四个作业，比较模型/master/optimizer/scheduler/RNG 全状态，同算法恢复要求零容差；
另一用例的完整模型范围见下文。日志 `master-acceptance.log`。

TP=2 的相同恢复用例（`MUSA_VISIBLE_DEVICES=4,5`，pytest 参数 `[2]`）：1 passed，
退出码 0，197.37 秒，日志 `master-tp2-restart.log`。这里验证的是单 GDN 模块的恢复，
没有据此宣称完整 PP/EP 模型 checkpoint 已验收。

### 实际 TransformerLayer 调用与完整 LM

发现此前纯 GDN worker 没有暴露的调用边界：Core TransformerLayer 统一向 self_attention
传入 `rotary_pos_emb/cos/sin/cos_sin`，bridge GDN forward 不读取这些 kwargs。初版
preflight 拒绝所有 kwargs，导致完整模型虽显示补丁 applied，但实际不编译。现仅允许
这四个经过源调用链核实的忽略参数，原值继续透传，未知 kwargs 仍拒绝。

`tests/qwen35_gdn_full_model_smoke.py` 从真实 `loader.build_model()` 构造两层完整
Qwen3.5 dense/MoE 语言模型，包含 GDN、full attention、embedding、MLP/experts、输出层
和真实 token cross entropy；语言模型模式，不包含视觉塔。hidden=128、vocab=128、
sequence=128，MoE=4 experts/topk=2。reference 仅在测试实例上固定原 GDN.forward，
其他所有模块/算子一致。每次显式断言候选模型确实构建一次 helper bundle。

用原生 FP32 master optimizer 的 dense/MoE 各两个更新通过：loss 逐值相同，最大参数
梯度相对误差约 0.00061、最大参数更新相对误差约 0.000287（2% 上限未改）；这也是上述
第二个 pytest 用例的范围。日志 `full-lm-master.log`。fixture 同时显式设置 CPU 与
Megatron/MUSA seed，不把随机初始化变化误判为实现变化。

直接 BF16 torch AdamW 的早期对照存在失败：更新或 MoE dt_bias 梯度超出 2%，日志
`full-lm-contract.log`、`full-lm-diagnostic.log`、`full-lm-seeded.log`。两个模型都固定原
GDN 的独立 native-control 同样在 MoE dt_bias 梯度出现约 2.094% 差异，日志
`full-lm-native-control.log`；不能把它单独归因于 selective compile，也不能宣布这个
optimizer 路径通过。该原生波动的具体原因仍待查。脚本保留默认直接 BF16 路径，
`--native-control` 可复现原生对照，`--master-optimizer` 才代表上述 Megatron master
训练验收，未通过改大误差阈值修复失败。

### 八卡 TP/PP/EP/SP

新增 `tests/qwen35_gdn_pp_ep_smoke.py`，真实四层 Qwen3.5-MoE，TP=2、PP=2、EP=2，
4 experts/topk=2，四个 microbatch/step，原生 non-interleaved pipeline schedule、
Megatron DDP/finalize_model_grads、FP32 master optimizer，两步训练。
首次未启用 SP 时原生基线被 Core 拒绝：MoE+TP training 要求 sequence parallel。
保留 `pp-ep-baseline.log`，没有删除断言。随后按真实训练要求设置 sequence_parallel=True。

GDN 原 forward 的 SP gather、临时关闭子 linear SP、scatter 与 finally 恢复不在
编译区域内，AST 改写完全保留这些逻辑；当前 preflight 已允许该已核实 SP 路径，并将
SP 配置加入 signature key。worker 在每个训练步骤后检查 GDN 子模块 SP 状态恢复，
每 rank 检查 helper bundle 实际命中一次。

~~~bash
MUSA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 TORCH_DEVICE_BACKEND_AUTOLOAD=1 \
  TRAINING_MUSA_ADAPTOR_AUTOLOAD=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 MAX_JOBS=2 PYTHONPATH=src \
  python3 -m torch.distributed.run --standalone --nproc-per-node=8 \
  tests/qwen35_gdn_pp_ep_smoke.py --output /tmp/gdn-selective-20261030/pp-ep-sp-enabled
~~~

基线增加 `--baseline` 并另设 output 目录。baseline/enabled 两个作业均退出码 0，
各 8 rank、16 条步骤记录，编译 helper 在 enabled 各 rank 命中，SP 恢复断言通过；
未出现等待不退出。日志 `pp-ep-sp-baseline.log` / `pp-ep-sp-enabled.log`。

**最终状态的严格 2% 相对误差比较尚未通过**。rank 0–3 的 zero-centered
`in_proj.layer_norm_weight` 相对误差约 2.129%、最大绝对差 1.21e-4；rank 4/6 的一个
exp_avg 相对误差约 4.191%、最大绝对差 1.21e-12（参考 norm 2.89e-11）。其他 rank
未超阈值。完整诊断在 `pp-ep-differences.json`。没有扩大阈值或把“8 rank 完成运行”
写成数值验收完成；新增 `test_eight_rank_pp_ep_training_state` 保留此原始检查。
正在用独立 native baseline 重复运行核对原生波动，尚未据 offset 参数的绝对差小就
宣称比较不必要或已通过。

追加独立重复运行已完成（`pp-ep-sp-baseline-repeat.log`，退出码 0）。同一原生配置
两次运行的全状态最大相对差约 0.000838，所有 rank 均低于 0.02；部分 rank 逐值相同。
诊断保存为 `pp-ep-native-repeat-differences.json`。因此目前证据**不能用原生波动解释
selective compile 的超限**。保留严格状态失败，继续定位 SP/PP/EP 负载下的编译数值。
该结论与直接 BF16 单卡 native-control 的波动属于不同负载/optimizer，不能混用。

### 较大 HF 负载的性能仍未关闭

benchmark 现支持 `--length/--hidden/--key-heads/--value-heads`。在 T=2048、hidden=1024、
K heads=8/V heads=16（head dim=128）的 BF16 单 GDN 上也未观察到提速：warm-cache 重跑
eager 总计约 15.71ms，compiled 约 17.14ms，峰值 allocated 257,198,592→240,027,648 bytes。
日志 `bench-hf-2048-warm.log`。该轮有其他设备上的 CPU/JIT 任务，不能作为最终稳定性能
承诺；但没有选择更有利的首次 eager 时间来宣称优化成功。

Python profile (`profile-hf.log`) 显示 compile 增加 AOT/runtime wrapper 和 launch 开销，
FLA 主 kernel 本身仍走相同路径；没有为提速绕过 guard、关闭错误检查或改变 kernel。
补充 hidden=2048、T=1024、K/V heads=16 的同栈 benchmark（20 次 warm repeats）仍为
eager 15.066 ms、compiled 16.952 ms，总耗时回退约 12.5%；峰值显存仅有约 0.06%
差异。HF 负载性能回退、八卡状态误差、更多完整训练/恢复/跨版本审计继续作为未完成项。

本轮新增 worker、测试和参数边界修改完成 Ruff/Black 定向检查、文档检查和 diff 空白检查。
纯单元与签名定向运行 `tests/test_mcore_gdn_compile.py tests/test_patch_signatures.py`
（排除真实设备/恢复/完整模型/八卡项目）为 160 passed、6 deselected，2.60 秒；这些
未选择项不计入该轮通过数。原生 master 的真实恢复及完整 tiny LM 结果分别由上面的
单卡 2 passed、TP=2 1 passed 和原始多进程记录证明。

### 八卡误差的逐区域诊断（同日续）

本轮继续使用上述八卡栈与 TP2/PP2/EP2+SP、FP32 master optimizer、两步/每步四个
microbatch 配置。临时诊断程序和原始日志放在 `/tmp/gdn-selective-20261030`，未修改
上游安装源码，未增加生产配置开关。每个八卡作业都保存逐 rank 模型与 optimizer 全状态。

| 对照 | 结果 |
|---|---|
| helper 改写，但所有 helper 都用 eager 原生 L2/sigmoid | 八卡运行退出码 0；全状态最大相对差约 0.000951，无项超过 0.02 |
| 同上，只改用自定义 sigmoid，仍不编译 | 八卡运行退出码 0；最大相对差约 0.000906，无项超过 0.02 |
| 只编译 normalized_qkv | 作业退出码 0，但全状态比较仍失败，最大约 0.04191 |
| 只编译 expand_decay，L2 保持原生 eager | 作业退出码 0，但全状态比较仍失败，最大约 0.04191 |
| 完整编译，采集全部 helper 调用 | 八卡运行退出码 0；仍复现原来的 0.02129 / 0.04191 状态超限 |

日志分别为 `pp-ep-helper-eager.log`、`pp-ep-sigmoid-eager.log`、
`pp-ep-normalized-only.log`、`pp-ep-decay-only.log`、`pp-ep-captured-all.log`。
各作业的 `*-differences.json` 保留模型与 optimizer 的逐 rank 比较。
这里的“退出码 0”仅说明训练和脚本内检查完成，不替代随后独立状态比较。

针对该诊断结果，当前 mcore factory 已增加明确 preflight：当
`pipeline_model_parallel_size != 1` 或 `expert_model_parallel_size != 1` 时拒绝 selective
compile，保留原 GDN forward。这样 PP/EP 运行仍可用于验证上游不挂起，但不再声称该并行
组合使用编译优化；上述严格差异属于旧 scope。新的 upstream-path 八卡回归已通过：
`test_eight_rank_pp_ep_training_state` 为 **1 passed，183.92 秒**，baseline/enabled 均
完成两步且严格状态对照通过。

对全部 64 次真实 helper 调用保存输入、输入 stride、输出和输出反向梯度，再以相同
输入离线对照原生公式。`captured-replay-all.log` 显示：3 次调用的 Q/K 输出存在少量
BF16 舍入差异（最大绝对差 0.0009765625），2 次 mixed 输入梯度有差异（最大绝对差
9.313225746154785e-10）；64 次 g 输出存在约 1e-6 的 FP32 差异。其余被比较的
值/梯度逐值一致。这些结果缩小了计算差异范围，但**尚未证明八卡状态误差的全部根因**。
独立 sigmoid 扫描在 65,536 个 BF16 输入、五种梯度尺度 1e-12 至 1e3 下，eager/
compiled 自定义反向均与原生逐值一致，日志 `sigmoid-sweep.log`。

增加保存 sqrt 中间值、关闭 persistent reduction 的诊断均未消除上述 L2 差异，未保留
这些无效实现改动。原生 FLA `l2norm_fwd` 的 backend dispatch 使用
`torch.compiler.disable`，直接放入 fullgraph 会明确失败；不能吞掉该失败再声称编译
成功。局部绑定已核实的底层 Triton fwd/bwd 可以在首个样本完成 fullgraph 编译与梯度
对照；扩展到全部 64 个样本后，仍有 3 次 Q/K 输出、3 次 mixed 梯度差异，不能据首个
样本宣布修复。八卡对照随后退出码 0，但全状态仍复现 0.02129 / 0.04191 超限
（`pp-ep-native-l2.log`），尚未作为生产实现采用。若采用此方向，必须核对 backend
选择契约，避免绕过有效的第三方 backend，并重新测量性能及多版本适用范围。

进一步的编译边界控制对照（`pp-ep-clone-boundary.log`）保持全部 helper 原生 eager
计算，只对五个输出执行 fullgraph 编译的 clone，仍使用相同 compile options。八卡作业
退出码 0，全状态最大相对差约 0.001000，无项超过 0.02。这表明“出现 AOT 编译边界”
本身不足以复现原失败，下一步继续核对实际归一化和 g/beta 运算的舍入/归约，而不是据
编译器存在就推断训练调度或 DDP 出错。

新的临时诊断候选通过 `torch.library.custom_op` 边界保留原生 L2 和 softplus 的
前反向调用，其他整理/逐点运算继续编译。它保留 FLA backend dispatch，而不是绕过
backend 直接锁定某个 Triton kernel。`captured-replay-native-ops-v2.log` 的 64 组
输入上，五个输出和五个输入梯度全部与原生逐值一致。候选目前仅在临时测试进程的
`tma_probe_v2` namespace 中注册，未写入本包生产实现或默认注册表。

首个诊断版本的 fake rstd 错写成扁平 shape，真实 FLA 返回 `x.shape[:-1]`；保留
`captured-replay-native-ops.log` 的尺寸断言失败。修正 fake 契约后，旧进程间编译缓存
仍携带原 shape 的 stride（`captured-replay-native-ops-fixed.log`）；新的诊断 namespace
消除了该陈旧缓存，未关闭上游 shape/stride 断言。若最终采用显式算子边界，必须验证
fake/真实元数据、注册生命周期、不可逆注册的记录、编译缓存和新进程行为，并测量额外
调用边界成本。当前逐值一致仅证明这些捕获输入上的数值，仍待八卡训练和性能验收。

该显式原生算子候选的八卡作业 `pp-ep-native-ops.log` 随后退出码 0，所有 rank 的
全状态相对差低于原来的 0.02，最大约 0.001059（`pp-ep-native-ops-differences.json`）。
这是诊断候选的数值进展，不能替代生产实现验收：其单卡 length=64/65/128 的前反向、
两次更新和 checkpoint 重算通过，但固定 length=128、5 次预热/20 次计时的前反向
中位总时间由 16.19 ms 增至 17.53 ms（`bench-native-ops.log`，退出码 0），约回退
8.3%。同一原生调用改用原始 Library 注册的实验为 16.98→17.56 ms
（`bench-native-ops-raw.log`，退出码 0），仍未显示提速。
因此未将这套候选注册迁入正式补丁，也没有将八卡数值结果覆盖原开发模块的失败状态。

保留显式原生 L2 边界后，进一步合并 normalized_qkv 与 expand_decay 为一次 fullgraph
调用。单卡三个 sequence 的前反向/更新/重算检查退出码 0；相同脚本配置的初次基准为
17.32→16.66 ms（`bench-native-ops-merged.log`），约减少 3.8%。这只是临时候选的
单模块单轮结果，尚不能据此宣布稳定收益或完整训练提速；不同轮原生时间也有波动。
合并候选仍须八卡全状态、独立重复基准和正式实现的注册/生命周期/门控验收。

合并候选的八卡作业 `pp-ep-native-ops-merged.log` 已退出码 0，模型与 optimizer 的
全状态最大相对差约 0.000828，所有 rank 均低于原来的 0.02。比较还检查字典 key、
tensor shape/dtype、有限值和序列长度，结果保存于
`pp-ep-native-ops-merged-differences.json`。没有改动生产测试中的容差；该结果仅属于
临时 raw Library + 合并编译候选，当前正式开发模块仍保留原数值失败记录。

独立进程重复相同合并候选基准（`bench-native-ops-merged-repeat.log`，退出码 0）得到
16.39→17.02 ms，方向与前一轮相反。两轮各自的三个 sequence 数值/更新/重算检查均
通过，但不能选择第一轮正收益宣布加速。因此当前收敛结论是：显式原生算子边界已提供
一个通过八卡数值的候选，性能仍未达到稳定验收要求，正式开发模块不据此启用。
下一步需要分析新增边界的调用与 kernel 开销，固定重复基准条件，再决定正式实现形式；
恢复、完整训练、跨版本源码审计及其他性能 patch 的剩余验收仍保持原范围。

本次仅更新诊断证据；尝试过的无效计算修改已恢复，未修改默认注册、既有测试阈值或
上游安装文件。文档本地链接/示例检查和 `git diff --check` 均退出码 0；未以这些文档
检查替代硬件验收，也未提交 commit。

## 原生边界与 Q/K 合并接入开发模块（同日续）

此前通过八卡的原生边界候选现已接入
`patches/mcore_bridge/qwen35_gdn_compile.py`；在该阶段仍是**未默认注册的开发模块**。
进一步将 Q、K 沿 batch 维拼接后调用一次原生逐行 L2，再拆分并展开 GQA。原型在之前
64 组捕获输入上全部输出/输入梯度逐值一致（`paired-replay.log`）；初次原型基准为
16.36→15.44 ms（`bench-paired.log`），这不是当前源码的最终性能验收。

当前实现保留四个内部 dispatcher 边界：

- `training_musa_adaptor::qwen35_gdn_l2_fwd` / `qwen35_gdn_l2_bwd`；
- `training_musa_adaptor::qwen35_gdn_softplus` / `qwen35_gdn_softplus_bwd`。

只在首个符合条件的 MUSA 训练调用构建 helper 时注册，正常 import/install 和非 MUSA
路径不注册。注册捕获原 FLA fwd/bwd dispatcher，继续由 FLA 选择 backend；softplus
保留原生前反向。四个 operator 的 Meta 实现保持真实 shape/dtype，L2 的 rstd 是
`x.shape[:-1]` 的 FP32 tensor，且不可微；autograd 保存的是每次调用的上下文，不存入
调度 cache。注册表只持有函数/Library，不持有模型、参数或训练 tensor。

这些注册为进程生命周期资源：uninstall 恢复 GDN.forward，但为已有编译缓存保留
operator。重复 install/新模型复用同一注册，不覆盖第三方同名 operator；注册部分失败
时清理本 Library 的所有定义/实现。清理失败保留 owner 和有界错误文本并阻止重试，
当前调用原样传播异常。错误记录不保存 traceback，避免间接持有训练调用的 tensor。
这项不可逆的注册资源不计为引擎对整个进程的回滚承诺。

原自定义 `make_fla_l2norm` 及 `separate_l2` 两段编译路径已经删除；统一使用一次
QKV/L2/GQA/g/beta 编译调用。原 CPU 自定义 L2 算法测试随被替代实现移除，其原生契约
由 `gdn_l2_compile_smoke.py` 的真实 FLA 前反向对照及新 operator 的 opcheck 承接；
共同 helper 仍有独立 head-order/梯度测试，新增单次 Q/K normalize 调用与 decay
注入回归。HF 路径使用原默认 helper，不启用这些 mcore 专用 operator。

### 注册 API 源码核查

本机 `torch/library.py` 与 PyTorch v2.9.0 的文件逐字节相同，本地 `/home/pytorch`
HEAD 为 `0fabc3ba44823f257e70ce397d989c8de5e362c1`。另外固定下载并核对了：

| tag | commit | 本次相关 API |
|---|---|---|
| v2.8.0 | `ba56102387ef21a3b04b357e5b183d48f0afefc7` | 已有 FRAGMENT/define/impl/register_autograd 与 Library 清理 |
| v2.9.0 | `0fabc3ba44823f257e70ce397d989c8de5e362c1` | 删除 deploy 特殊退出并调整调用栈定位；本任务调用参数与注册/清理语义保持 |
| v2.9.1 | `d38164a545b4a4e4e0cf73ce67173f70574890b6` | 所核对方法与 2.9.0 相同 |

核对文件为 `torch/library.py` 的 Library 构造、define、impl、_destroy、
register_autograd，以及 `torch/_library/autograd.py`；后者三版文件相同。
源码与签名/AST 对照保存在 `/tmp/gdn-selective-20261030/upstream/torch-library`。
[PyTorch 2.9.0 Library 源码](https://github.com/pytorch/pytorch/blob/0fabc3ba44823f257e70ce397d989c8de5e362c1/torch/library.py)
支持本轮的注册及拥有者清理方式。这不是扩大 Torch/MUSA compile 范围的证据：现有
Torch >=2.9,<2.10、MUSA >=2.9.0,<2.9.1 等 gate 未改变，2.8 的 API 存在不代表其
MUSA compile 能力通过。完整版本范围的未完成审计继续保留。

### 当前定向检查

`native-registration-lifecycle.log`：4 passed、24 deselected、退出码 0，包含真实
partial registration 与第三方同名 schema 保留、清理失败阻止重试、注册复用、Meta
shape/dtype 与一阶 autograd。新增代码 Ruff/Black 通过。

`native-opcheck.log`：退出码 0。两个前向 operator 的 schema、autograd registration、
FakeTensor、AOT dynamic dispatch 四项 opcheck 均成功；sequence 64/65/128 的编译
L2 前向和输入梯度对原生逐值一致。实际软件/硬件沿用本记录的 Torch/MUSA 2.9.0.post1、
FLA 0.5.2、S5000 栈，脚本为 `tests/gdn_l2_compile_smoke.py`。
当前开发实现的完整 mcore 定向验收仍在运行，尚未用临时原型的八卡结果代替它。

当前源码的 mcore 定向测试随后完成：

~~~bash
TMA_RUN_INTEGRATION=1 MUSA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  TORCH_DEVICE_BACKEND_AUTOLOAD=0 TRAINING_MUSA_ADAPTOR_AUTOLOAD=0 \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MAX_JOBS=2 \
  PYTHONPATH=src python3 -m pytest tests/test_mcore_gdn_compile.py -q \
  --disable-warnings --junitxml=/tmp/gdn-selective-20261030/native-paired-acceptance.xml
~~~

`native-paired-acceptance.log`：**27 passed，退出码 0，696.54 秒，无 skip**。
包括当前实现的单模块前反向/更新/重算、单卡及 TP=2 新进程 FP32 master optimizer/
scheduler/RNG 恢复、完整 tiny dense/MoE LM 更新，以及八卡 TP2/PP2/EP2+SP 全状态
比较。八卡继续采用原来的逐 tensor 2% 相对误差上限；同算法的新进程恢复继续要求
逐值相同。随后新增真实部分注册冲突用例及无 traceback 错误记录的 4 项生命周期测试
另行通过，未重复整个硬件矩阵。

`qwen35_mcore_gdn_compile_smoke.py` 另外扩展 reentrant 与 non-reentrant checkpoint，
同时比较输出、输入和全部参数梯度。`native-paired-balanced-bench.log` 中三个 sequence
均通过这两种重算；此前测试仅覆盖 non-reentrant，不能倒推其旧记录已覆盖 reentrant。
该脚本的基准现使用同一个模型/输入，先各预热 5 次，再交替顺序执行 10 组、每组每路径
10 次。计时直接调用捕获的原/新 forward，保留所有子模块调用与 hook，等量排除最外层
GDN Module.__call__；记录前后向同步 wall time 及固定驻留状态下 allocator peak。
第一轮总耗时中位数为 17.36→16.49 ms，10 组中编译路径均更快；仍需独立重复确认。

独立进程重复交替基准（`native-paired-balanced-repeat.log`）也退出码 0：
总耗时中位数 16.76→16.46 ms。两轮分别减少约 5.0% 和 1.8%，合计 20 组中 18 组
编译路径更快；仍有单组波动，不能推广为完整训练吞吐。两轮 allocator peak 分别为
8,936,448→8,935,424 bytes、9,167,872→9,166,848 bytes，只代表这两个驻留模型及
单模块输入的测试状态，不宣称训练显存节省。两轮三个 sequence 的 reentrant 与
non-reentrant 输出/输入梯度/参数梯度对照均通过。

共享 helper 改动后的 HF/签名回归为 `native-paired-hf-regression.log` / `.xml`：
**168 passed，退出码 0，42.89 秒，无 skip**，其中包含真实 HF dense/MoE 六组 GDN
场景。随后新增 batch=1/2 的独立 Q/K 布局与梯度参考用例，2 项单独通过，防止配对时
跨 batch/head 混排；没有把只检查有限梯度当成布局数值证据。

原生边界 opcheck 已纳入 `test_real_mcore_gdn_compile` 的独立参数用例，
`native-opcheck-pytest.log` 为 1 passed、28 deselected、退出码 0，29.91 秒。
上述新增用例以定向检查承接，没有无理由重跑已通过的八卡矩阵。

本轮修复了开发模块的单卡/TP2 精度边界并取得单模块微基准正收益；八卡 PP/EP 状态
超限仍在独立回归中保留，不能写成已修复。总目标仍未完成：HF compile 性能回退、真实
ms-swift 训练入口/AMP 与完整训练吞吐、其余模型/并行负载、版本范围最终推导，以及
其他性能 patch 的剩余实现和验收都继续保留。当时两个 GDN 模块仍未默认注册；后续
mcore patch 已根据真实 shape 基准加入默认套件，但不把局部通过扩展为所有 Qwen3.5
训练配置已兼容。

## BF16 autocast 与真实训练入口核查（同日续）

此前最终纯单元/签名汇总为 `native-paired-final-unit.log`：191 passed、7 deselected、
退出码 0。随后补充 `qwen35_mcore_gdn_compile_smoke.py --autocast`，只在前向进入
BF16 MUSA autocast，反向在上下文外执行；checkpoint 由上游负责保存/恢复 autocast。
新增 `--native-control` 在两侧均调用原生 GDN，验证其 factory 调用数为 0。

在原栈执行 `--autocast` **退出码 1**：原生参考侧 non-reentrant checkpoint 在
replay_ref.backward 抛出 CheckpointError，保存的两个 shape=[4] tensor 为 FP32，
重算变成 BF16。独立执行 `--autocast --native-control` 也以同样元数据不一致失败。
日志为 `mcore-bf16-autocast.log`、`mcore-bf16-autocast-native-control.log`。
未放宽 metadata 检查，也未关闭 autocast/checkpoint 来宣称本场景通过。

独立最小 exp/square MUSA autocast + checkpoint 控制用例的 reentrant/non-reentrant
均通过；前向与重算均报告 MUSA autocast enabled、BF16 target dtype，exp 输出 FP32。
程序/日志为 `/tmp/gdn-selective-20261030/amp_checkpoint_probe.py` 与
`amp-checkpoint-probe.log`。因此目前只能把排查范围收敛到包含模型子模块的原生调用链，
尚不能把它确定归因于 TE、Core 原有 compiled norm 或本包其他补丁。

AMP 回归已纳入 `test_real_mcore_gdn_compile[bf16-autocast]`，不增加 skip/xfail；
它当前是未通过场景。之前 27 passed 的硬件记录不包含 AMP，不可用来覆盖该新缺口。
复现命令为上述模块 smoke 命令附加 `--autocast`，控制对照再附加 `--native-control`。

真实入口定位：当前 ms-swift 为 4.5.3，非 editable，来自
`/usr/local/lib/python3.12/site-packages/swift`；mcore-bridge 1.6.5、Accelerate 1.12.0、
Transformers 5.16.1。用户旧 benchmark 中的模型和数据路径在本机不存在。未修改该
用户脚本或下载大模型；下一步需准备本地 tiny 模型/输入并使用当前 SwiftSft/
Seq2SeqTrainer 入口，同时解决上述 AMP 重算缺口，不能把局部 GDN smoke 作为该
训练入口的完成证据。

## TE 4d33acc2 的 AMP 查询修复（同日续）

进一步定位到 TE 根模块 `patch_after_import_torch` 把公共
`torch.is_autocast_enabled(device_type=None)` 改成恒定 False。真实 autocast dispatcher
仍启用，因此前向 exp 可输出 FP32，而 checkpoint 查询到 False，重算便没有恢复 AMP。
最小 exp 控制进程没有导入 TE，所以不复现；完整模型进程导入了 TE，原生控制同样失败。
运行 trace 记录为 `amp-trace-invoke.log`，未改写安装源码。

既有 `te.musa.runtime-state-probes` 只允许旧 build `2.13.0+213a232e`，当前 build
`2.13.0+4d33acc2` 被门控拒绝。新增独立变体
`te.musa.runtime-state-probes.te2134d33`，复用现有 child exec 边界保护与所有权清理，
保留旧 ID 和 gate。它只恢复被 vendor 的确切嵌套函数身份覆盖的查询，不删除其他 TE
MUSA 适配，不接受未知 build。

该修复又暴露了第二个独立错误：TE 的 `torch_get_autocast_gpu_dtype()` 仍读取 CUDA
状态。`amp-te-dtype-probe.log` 中 MUSA BF16 上下文被读成 CUDA 默认 FP16，断言失败。
新增 `te.musa.autocast-dtype.te2134d33`，仅替换已核实的无参数 helper 和
`transformer_engine.pytorch` 下直接导入的同名别名，读取捕获的 MUSA dtype getter。
不更改全局 CUDA/CPU dtype 状态。模块 smoke 增加实际 in_proj/out_proj activation_dtype
必须为 BF16 的断言，避免“上下文声明 BF16、实际运行 FP16”被算作通过。

### 新变体的源码范围

本机 `/home/TransformerEngine` HEAD 为 `4d33acc2a1db13570cb33def3bffce5aa2162d93`，
安装的根 `__init__.py` 与该 checkout 逐字节相同。根文件自
`1fa7f46ee8a8afcfce7b27665018835848d47605` 至 HEAD 无变化；三个查询覆盖仍存在，且
`patch_before_import_te()` 先进入 `.pytorch`，随后才调用 `patch_after_import_torch()`。
这个顺序使已有 child exec hook 能在破坏性赋值发生前捕获正确查询句柄。

另外核对了前一源码修订 `816c5998bcdc5eb13ee567ad7d49c40335509080`。dtype helper
在这三个修订的签名与 AST 均相同：优先 `torch.get_autocast_dtype("cuda")`，旧 Torch
分支调用 `get_autocast_gpu_dtype()`；实际调用者包含 `pytorch/module/base.py` 及
`pytorch/ops/_common.py` 的直接别名。只有当前发行 build 纳入新 gate，两个较早源码
修订不据此记作已验证发行版本。旧 213a232e 对象在本 checkout 中不存在，本轮没有
重新宣称核实其完整源码；既有旧 build 的核查记录与 gate 保持原样。
Torch/MUSA 仍限定 >=2.9.0,<2.9.1，不把未知 vendor build 或官方 CUDA TE 纳入。

### 验证与后续范围

`te4d-query-dtype-regression.log`：189 passed，退出码 0，覆盖两个 build 变体互斥、
未知 build 拒绝、既有失败清理/第三方所有权/晚安装拒绝、dtype helper 实际签名和
原生异常传播，以及 suite/签名注册检查。

`te4d-runtime-dtype-{torch,te,transformers}.log`：三个新进程均退出码 0，分别覆盖
三种导入顺序，CPU/MUSA/meta 默认设备上下文、AMP enabled/dtype 嵌套、TE helper
别名身份、真实 capture/replay。`mcore-bf16-autocast-dtype-fixed.log` 三个 sequence
的前反向/参数更新/reentrant 与 non-reentrant 重算通过，未改变原容差。

因为恢复真实 default-device/AMP 查询会影响更广调用链，当前正在重新执行整个 mcore
定向矩阵（`te4d-full-gdn-regression.log` / `.xml`），包含新增 AMP 场景、单/双卡
新进程恢复和八卡全状态；未用修复前 27 passed 的结果替代更新后的验收。
真实 ms-swift 入口、HF 性能、PP/EP 编译和其余 patch 验收仍待完成。

### TE 修复后的完整回归结果与原生重复对照

`te4d-full-gdn-regression.log` / `.xml` 已完成：**29 passed、1 failed，退出码 1，
766.05 秒**。新增 AMP/实际 BF16 activation_dtype、两种 checkpoint、单/双卡新进程
恢复及完整 tiny LM 检查通过；八卡全状态比较失败，首先在 rank 0 optimizer state 23
的 exp_avg 出现相对差 0.034699、最大绝对差 2.548844e-6。没有修改 0.02 上限。

新增同配置原生重复作业 `te4d-native-repeat.log` 退出码 0；与该轮原生 baseline
独立比较时，八个 rank 均有状态超过 0.02，最大相对差约 0.09784。详细结果为
`te4d-native-repeat-differences.json`。当前 enabled 与第二次原生对照仍有超限，
见 `te4d-enabled-vs-repeat.log`。这些证据说明不能把本轮差异单独归因于 GDN compile，
但也不能据原生存在波动就宣布严格状态验收通过；波动的 kernel/通信根因仍待定位。
修复前 27 passed 的记录不能覆盖当前软件行为变化后的失败。

本轮另准备了实际 ms-swift 4.5.3 的本地 tiny 多模态 fixture，并完成两步图像 SFT
入口 smoke，见[当前入口验证](MS_SWIFT_TINY_SFT_2026-10-30.md)。该检查尚未审计每个
patch 的实际执行和视觉参数更新，未用于宣称这些 patch 已完成验收。

### 完成审计：区分 PP/EP 拒绝路径与实际编译路径（同日续）

当前 `test_mcore_gdn_compile.py test_qwen35_gdn_compile.py` 在开启
`TMA_RUN_INTEGRATION=1` 后为 **58 passed，805.50 秒，退出码 0**。其中八卡用例仍因
当前 preflight 的 PP/EP 限制而走上游；该结果只能证明拒绝路径保持原行为，不能关闭
实施指导中的 PP/EP selective compile 验收要求。

为验证这一缺口，对当前实现制作独立临时 worker
`/tmp/qwen35_pp_ep_compile_probe.py`：仅在测试进程放行 PP/EP 条件，保留其余 preflight、
原生 L2/softplus 边界、当前 paired Q/K、BF16 精度与严格全状态比较。8×S5000，
Torch/MUSA 2.9.0.post1、bridge 1.6.5、Core 0.19.2；TP2/PP2/EP2、SP、FP32 master
AdamW、两步/每步四个 microbatch，其他配置与正式 worker 相同。

实际 compile 和新运行的 baseline 两侧 launcher 均退出码 0，八个 rank 均完成两步；
compile 侧每 rank 均检查并记录一个编译 bundle。随后比较全部模型/optimizer 状态，
**1260 项 tensor 中 44 项超出既有 0.02 相对误差上限，比较退出码 1**。最大相对误差
约 0.09784（极小 moment、绝对差约 3.46e-12），另有 exp_avg 相对差约 0.04919、
绝对差约 7.59e-6，未调整容差。日志为 `/tmp/gdn-pp-ep-current-{compile,baseline}.log`，
状态目录同名去掉 `.log`，逐项差异在 `/tmp/gdn-pp-ep-current-differences.json`。

此前历史轮次的原生重复曾有较大波动；本轮同配置重新做了更近的 baseline repeat，
结果为 22 个 tensor 有微小差异，最大相对约 0.00100、最大绝对约 9.35e-10，
没有一项超过 0.02。当前 compile 对该 repeat 仍有 990 个 tensor 差异、44 项超过
0.02，最大相对约 0.09784，因此本轮证据不能再用原生波动解释 selective compile 的
PP/EP 状态失败。生产 preflight 未放宽，原八卡拒绝路径没有被记作完成替代品。
当前仍需定位原生/编译状态差异并完成实际 PP/EP 编译验收，以及 HF 性能回退和完整
Swift 训练/恢复验收。基于真实 Qwen3.5 长序列 warm 收益，mcore GDN patch 已加入
`mcore_bridge` 默认套件；它只在当前 gate、MUSA BF16 dense training、CP=1、PP=1、EP=1
等 preflight 全部命中时应用，其他并行/布局/推理条件仍走上游路径。HF selective compile
仍保持开发模块、不默认注册。

临时将 mcore helper 的 `emulate_precision_casts` 关闭后重新跑同一 8-rank worker，
相对 baseline repeat 的差异降为 493 个 tensor、8 项超过 0.02，最大相对约 0.04098，
仍未通过。随后在单卡三长度正式 mcore smoke 中验证该设置：2/3 参数化用例通过，
普通 BF16 用例在 `dt_bias` 梯度处以 0.023626 超过 0.02 阈值。因此该设置没有写入
生产实现，也没有改变正式门控；它说明精度模拟选项是影响因素之一，但不是完整修复。

本轮同时修正新迁移模块及既有 vision RoPE/optimizer 补丁的静态类型问题：AST 节点类型
检查、闭包/缓存注解和厂商动态属性的显式类型边界，不修改版本门控或数值阈值。
在临时提供 mypy 2.4.1 工具的环境中，`mypy src` 已为 **127 个源文件无错误**，完整
`lint.sh` 与 `quick-check.sh` 通过；没有新增全局 ignore。

editable 安装后完整 `pre-push.sh` 收集 4613 项，结果为 **4541 passed、69 skipped、
4 failed**：3 项既有 FLA probe 测试固定期望 metadata `fla=0.5.0` 而当前环境为
`0.5.2`，1 项既有 MATE reduction smoke 超过 180 秒；本轮迁移 patch 的定向回归不在
这四项失败中。随后已将 FLA probe 夹具改为只验证包存在和版本可读，相关 3 项当前
定向回归为 **3 passed**；MATE 超时尚未重跑完整 pre-push。该结果不能替代 GDN 的
性能和 PP/EP 数值验收。

随后用同一 editable 环境、单卡 MUSA、`TRAINING_MUSA_ADAPTOR_ONLY=mate` 独立运行
`tests/mate_reduction_smoke.py`，允许超过测试的 180 秒 subprocess timeout；冷
TileLang 编译完成后输出 `{"dtype": "torch.bfloat16", "width": 128, "status": "passed"}`。
因此 MATE 失败是冷 JIT 超过现有测试 timeout 的环境成本，不是该 smoke 的数值失败；
没有调大生产测试 timeout 来掩盖它。

### 真实 Qwen3.5 GDN shape 的性能复核（同日续）

此前 tiny benchmark 的 `B=1,T=128,H=128,K=2,V=4` 不能代表真实模型。官方 Qwen3.5
配置中，9B 为 `H=4096,K=16,V=32`，35B-A3B 为 `H=2048,K=16,V=32`，122B-A10B
为 `H=3072,K=16,V=64`，三者 GDN head dim 均为 128；仓库训练脚本的 9B/35B/122B
序列长度默认分别覆盖 8K/4K/8K。配置来源为 Qwen 官方 `config.json`，并保留在本轮
固定 shape benchmark 命令中。

当前 checkout 的 `tests/qwen35_gdn_compile_bench.py` 已支持真实 family、batch、长度、
hidden/head 数、交替 block、冷启动和 warm 统计。所有 measured path 使用相同 BF16
输入、外部 GDN kernel、前反向同步；只切换 helper patch。结果如下：

| shape / family | eager warm total | compiled warm total | 结果 |
|---|---:|---:|---:|
| B1/T4096/H4096/K16/V32，Qwen3.5 dense | 31.98 ms | 31.66 ms | 约 1.0% 更快，基本持平 |
| B1/T8192/H4096/K16/V32，Qwen3.5 dense | 60.69 ms | 55.40 ms | 约 8.7% 更快 |
| B1/T16384/H4096/K16/V32，Qwen3.5 dense | 120.83 ms | 108.78 ms | 约 10.0% 更快 |
| B1/T4096/H2048/K16/V32，Qwen3.5-MoE | 30.61 ms | 29.71 ms | 约 2.9% 更快 |

日志为 `/tmp/qwen35-9b-realshape-4096-current.log`、
`/tmp/qwen35-9b-realshape-8192-current.log`、`/tmp/qwen35-9b-realshape-16384-current.log`
和 `/tmp/qwen35-35b-realshape-4096-current.log`。
冷启动分别包含外部 kernel/JIT 和 compile 初始化，不能与 warm 迭代混合；例如 9B/T8192
的 eager/compiled 首次测量约 32.7s/0.58s（当前 TileLang cache 已部分预热），属于首次
JIT/compile 成本，不代表单步训练。
这组结果证明 shape 会改变收益方向：真实 9B 长序列和 35B shape 比 tiny 更有利，但仍是
单层 GDN microbenchmark，不足以关闭完整训练吞吐、checkpoint 或 PP/EP 编译范围。

根据这组真实 shape 结果，mcore patch 已从开发模块改为默认注册。默认入口的新进程检查在
实际导入 `GatedDeltaNet` 后报告 `status=applied`；默认注册后的三组 mcore 单卡
前反向/autocast smoke 为 **3 passed，143.80 秒**，完整 tiny dense/MoE master-optimizer
训练为 **1 passed，51.26 秒**；额外的 default-mode dense master-optimizer worker
两步也通过，两个 step 均记录 `compile_bundles=1`。这些默认入口结果只覆盖当前 gate
与 CP=1/PP=1/EP=1 preflight；dense 和当前 mcore Qwen3.5-MoE loader 都通过同一
`GatedDeltaNet` seam，不能推广到 PP/EP 或 HF selective compile。

默认注册后的新进程恢复也已重跑：`test_new_process_gdn_resume[1]` 为 **1 passed，
171.24 秒**，`[2]` 为 **1 passed，203.84 秒**。两项均比较 enabled/resumed 与
baseline/baseline-resumed 的模型、optimizer、scheduler 和逐 rank RNG 状态；这关闭了
当前默认 dense/MoE seam 的 world=1/2 恢复验收，但不改变 PP/EP 编译失败结论。

整理后的 HF selective compile 与 mcore 普通/AMP/native-L2 定向设备入口共 **4 passed，
186.06 秒，退出码 0**（`/tmp/gdn-typefix-device.log` / `.xml`）；命令选择
`tests/test_qwen35_gdn_compile.py::test_real_hf_selective_compile` 和
`tests/test_mcore_gdn_compile.py::test_real_mcore_gdn_compile`，环境为
`TMA_RUN_INTEGRATION=1 PYTHONPATH=src MUSA_VISIBLE_DEVICES=0`。全迁移定向契约检查
844 passed、19 skipped（显式硬件入口未在该轮启用），quick-check 与文档/diff 检查通过。
这些局部通过不覆盖上述实际 PP/EP 编译失败。
