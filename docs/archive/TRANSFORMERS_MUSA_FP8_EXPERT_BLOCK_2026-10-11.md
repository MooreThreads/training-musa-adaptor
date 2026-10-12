# FP8 专家动态 block 组合实现与验收

[逐 ID 台账](../PATCH_LEDGER.md) · [provider 对照](TRANSFORMERS_MUSA_FP8_PROVIDER_2026-10-11.md)

新增 `transformers.fp8.experts-block-musa`，属于 transformers 套件。此前两个 `expert-forward-musa` / `expert-grouped-musa` 候选仍已撤回，未复用旧 ID。

## 实际调用链与所有权

HF 的 `FP8ExpertsInterface._global_mapping` 在模块初始化时保存 batched/grouped 函数对象。只改模块同名函数会漏掉模型派发。因此本补丁替换该类继承的 `__getitem__(self, key)`：先调用原查询，仅对返回原生函数的两个已知 key 提供适配函数。`use_experts_implementation` 装饰器和实际 FP8Experts 前向已在硬件测试中执行。

不改共享注册字典，不改模块级 helper。局部覆盖即使指向原函数也保留；全局注册不同函数后立即生效；撤销补丁不会丢掉后来写入的注册。非原生 interface 子类保持原查询结果。直接调用模块级 helper 仍是上游路径，本补丁的入口是模型的专家注册表。

工厂拒绝已包装或来源不符的 loader/native 函数；运行时 loader 身份变化或 provider 已加载时，原参数委托。不试加载 Hub 判断资格，不捕获 ImportError/JIT/ABI/执行错误后切换实现。未知 key 和 provider 的原异常保留。

## 计算与适用范围

只支持原生 FP8Experts、dynamic、plain dense MUSA FP16/BF16/FP32 输入、E4M3 权重和 FP32 scale。权重为连续 `[E,N,K]`，scale 为 `[E,N/block_n,K/block_k]`；block 维度从 32/64/128/256 选择且 N/K 整除。full-weight tensor-scale、MXFP8/FP4、静态尺度、空输入及不匹配元数据委托上游。硬件专家测试覆盖 square block=32/128；64/256 的共用投影计算由既有线性回归覆盖，未宣称专家所有组合均验收。

激活接受原始非原地 nn.SiLU/ReLU/GELU/Tanh/Sigmoid 方法，以及已核对的 HF SiLUActivation。自定义/原地激活和自定义 `_apply_gate` 保留原路径，避免非逐元素激活对 sentinel 行和行顺序产生额外语义。保留原类的 `_apply_gate`，不重写 clamp/SwiGLU 公式；当前真实数值用例覆盖 ReLU、SiLU 和有/无 gate。

从现有线性补丁提取无状态 `_make_block_matmul`，三个线性 ID 与专家共享同一量化、FP32 累加及尺度顺序；不依赖某个兄弟补丁被启用。专家对每个 E 使用固定 S 行投影后按 ID 选择，不使用动态 nonzero、主机计数或 CPU tensor 搬运。grouped 路径保留排序、原 gate 调用顺序、逆排列与最终 dtype 内 reshape+sum；所有非本地 sentinel 映射到 E 并在归约前清零。负索引交给原生 index_select 的索引边界检查，不静默当作有效专家。

固定形状让图回放可更新路由值，但计算量随 E×S 增长。它不是原生 grouped/batched GEMM 的性能替代。

## 梯度与数值边界

共用自定义 autograd 边界与官方 opaque triton_op 一样，不提供核心 backward。输入、专家权重和 scale 请求反向时明确拒绝；不静默 detach，也不发明梯度。路由权重 requires_grad 的请求委托原函数，未宣称训练支持。

ReLU 的独立 CPU 参考使用 double 点积、实测的 FP32 倒数尺度舍入与单独的逐 slot 归约。block32/128 分别测试 FP32/FP16/BF16 × batched/grouped × gated/non-gated，共 24 个普通数值场景。固定 seed=319，重复路由、缺席专家、全 sentinel token、dtype/autocast、输入/参数/RNG 保持有检查。零值和极小值另测；极小值放大 up scale，避免绝对容差掩盖零输出。

SiLU 的全 CPU 参考保留了失败反例：FP16 gated up projection 与 CPU 一致，同一输入的 MUSA gate 最大差为 7.62939453125e-6，进而影响下一次 FP8 量化。新专家补丁保持原生 gate；未为通过此测试放宽阈值或修改 gate。另以“CPU double 投影 + 原生 MUSA gate”参考验证 12 个 SiLU 场景，不能将其称为全部使用 CPU 的独立端到端参考。原生 FP16 SiLU 的额外精度修复仍是独立待办。

## 多版本审计

| HF 版本 | 固定提交 | 对照 |
|---|---|---|
| 5.15.1 | `550d7b3834670483a4df436541272c055dc364bf` | registry、装饰器、FP8Experts 相同；专家函数仍有 to_local |
| 5.16.1 | `93c8b7b485963a10800c91f55304db6be211c2bd` | 当前实际调用链与硬件版本 |
| 5.17.0 | `856157a2f3e9594954310df18fdccc31ffddebe9` | 本次专家/registry 目标相同；不据此扩大整套补丁支持范围 |

门控精确为 HF5.16.1、torch/torch_musa2.7.1、kernels0.16.2。官方 kernel v4 `3c8fcc86c0e42b7abe5bcf666d3a3afdce93a0e8` 的 block 对齐、量化、sentinel 与 autograd 契约另行核对。审计 JSON、脚本和日志在相邻报告 `development/20261011-fp8-experts-block/`。

## 性能代价

MTT S5000，16 token、top-k=2、hidden/intermediate=64、BF16、block32。每种路径预热3次，5组各5次，组末同步；表中为含 Python 发射的每调用 wall-time 中位数。额外峰值分配相对常驻输入/权重，统计 eager 模式，不包含图池持久占用。

| E | 实现 | eager | 图回放 | 额外峰值分配 |
|---|---|---:|---:|---:|
| 3 | batched | 5.02 ms | 1.22 ms | 62,464 B |
| 3 | grouped | 5.52 ms | 1.25 ms | 63,488 B |
| 8 | batched | 14.82 ms | 2.76 ms | 62,464 B |
| 8 | grouped | 14.89 ms | 2.78 ms | 63,488 B |

没有匹配的原生 MUSA provider 可作同接口基准，不能宣称加速或完整模型吞吐。大 E/大维度可能明显昂贵；checkpoint 加载、完整模型生成、训练和分布式不由这组局部验收证明。torch.compile/Inductor 仍在排除范围，普通 eager graph 单独验证。

## 最终验收汇总

- 专家注册表、签名与台账联合回归：501 passed、0 skipped。最后收紧工厂来源条件后，专用回归另跑 11 passed、0 skipped，含最终源码的 ONLY 设备测试；它与联合回归重叠，不能相加。
- 共享 helper 的三个已有线性路径：8 passed，包含动态、静态、tensor-scale 的真实设备 smoke。
- block32 ReLU：12 个普通数值场景及 4 个零值/极小值场景；18 类委托边界、原生与组合错误不重试、核心梯度拒绝、两种路由修改 ID/权重后的图回放通过。block128 普通数值场景另有 12 个；SiLU 原生 gate 参考另有 12 个。
- 实际完整小模型接入：Qwen3 MoE，1 层、4 experts、top-k=2、hidden/intermediate=64、vocab=32、ReLU、BF16，使用 HF `replace_with_fp8_linear` 仅替换专家，普通 dense 层保留 BF16。专家由合成 E4M3 权重/FP32 scales 初始化；通过公开 `set_experts_implementation()` 切换 batched/grouped，与全模型中仅专家使用 CPU double 参考的路径比较。两种 logits 最大差均为 0，参考专家输出最大值 0.28515625，排除了专家输出近零导致的无效对照。该实验没有加载 checkpoint，不能称为整个模型全部 FP8 量化验收。
- quick-check（包括文档检查）、mypy（77 个源文件）、git diff --check 通过。源码与测试快照、SHA256 和结果摘要见相邻报告 `development/20261011-fp8-experts-block/accepted-source/`、`final-result.json`。

没有修改原始 Transformers 测试或降低容差，也没有用 skip/xfail 掩盖失败；设备测试只保留缺少硬件时的标准前提检查，本次均实际执行。未将整文件或全量失败标为通过。本轮变更尚未提交 commit。

后续复跑发现：本记录早期 SiLU 原生 gate 对照是在加入激活白名单前运行的，不能代表最终白名单版本；后者漏掉了 HF 的 SiLUActivation，导致回到缺失的 Hub provider。该遗漏现已修复并加入自动回归。新增 FP16 SiLU 精度 ID 后，固定 seed 和原容差的完整 CPU gate 参考通过，详见 [FP16 SiLU 与 HF 激活接入修复](TORCH_MUSA_SILU_FP16_2026-10-11.md)。
