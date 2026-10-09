# Paged FA2 / continuous batching 本地 MATE 接入（2026-10-09）

## 结果

扩展现有 `transformers.flash-attention.fa2-local-mate`，支持标准
`paged|flash_attention_2` 的read/write-index变长路径，保留HF的分页缓存更新。
原始 `ContinuousBatchingWithAcceleratorTest.test_num_return_sequences_0/_1`
两个节点均通过（block sharing开/关）：**2 passed / 0 failed / 0 skipped**。
原图配置、请求数、生成长度和断言均未修改。

桥接回归 **26 passed**；增强后的真实完整前缀命中验收另执行 **1 passed / 25 deselected**。
原普通FA2 **42组前后向通过**，8/12/48维的三步Adam/checkpoint/RNG对照仍通过。
quick-check、mypy53源文件通过。

## 调用链与修复

CB先通过 `set_attn_implementation("paged|flash_attention_2")` 预加载kernel；
原桥接只接受普通 `flash_attention_2`，将paged请求交给不具备MUSA实现的Hub路径，导致加载失败。
实际标准 `flash_paged.paged_attention_forward` 在block_table=None时：

1. 委托原PagedAttentionCache.update执行read/write-index的写入和取出。
2. 得到紧凑或带物理padding的THD K/V，连同cu_seqlens和Python最大长度调用varlen函数。
3. 保留右下对齐causal及module.scaling。

新loader只额外接受该标准paged名字；attention_wrapper必须为空或为HF原paged函数的
同一对象。其他wrapper、FA3和自定义Hub请求仍交原入口。
复用现有MATE varlen桥接，未重写cache、分配器、采样器或model runner，也不提供Hub构建。

## 严格支持边界

| 项目 | 本轮范围 |
| --- | --- |
| Paged输入 | plain FP16/BF16 MUSA THD，head64/128，整数GQA分组 |
| Attention | full attention，原scale/causal，window=(-1,-1)，softcap=0 |
| Offsets | 同设备1D int32 cu_seqlens，匹配batch数量；允许空成员与物理padding |
| 最大长度 | Python int；不在graph中从GPU scalar同步取值 |
| Graph | 先预热，再在no-grad上下文捕获；offset/input内容可在同一shape图上改变 |
| Fused KV更新 | 不提供，返回的flash_attn_with_kvcache仍为None |
| 拒绝 | 非零dropout、sink/辅助概率、未验证宽度、paged窗口/softcap、非Python长度、grad-enabled capture |

普通FA2的既有宽度及eager前后向范围保持；普通入口的capture拒绝也保持。
不是把所有paged调用换成dense，也没有把用户指定的其他后端换成Math。
默认CB按原能力判断选择read/write-index路径；不会伪装存在融合KV更新kernel。
若调用者要求block-table融合更新，需要另行实现和验收，不能由本轮结果推导支持。

HF ModelRunner._capture_graph在capture前执行forward预热；MATE首次导入/JIT必须在capture外。
允许capture不代表冷启动可以发生在graph内，更不代表torch.compile/inductor支持。

## 真实验证

### 桥接graph重放

两dtype × 两head宽度 × 三组offset，共12组。Q物理shape[8,32,D]，K/V为[12,4,D]，
max_q=8、max_k=1024；包括不同有效token数、零长度成员、cu_seqlens最后值小于物理容量。
捕获后改变Q/V内容和offset值，每次有效输出行与eager桥接逐位一致。
只比较有效行；padding尾行由HF丢弃，不宣称其数值为零。
同时覆盖paged预加载后标准lazy_import_paged_flash_attention返回同一varlen对象，
且融合KV函数确实为None。

### 生成与实际前缀共享

本地两层Llama，head64，FP16，vocab64；普通FA2逐请求生成6个token作为独立调用路径参考。
CB显式启用graph、compile等级0，限制32个cache blocks、每block16、max_batch_tokens16。
首波3条不同长度且共享20-token前缀的请求与普通生成逐token相同；第二波重复一个请求
仍相同。sharing=True时实际cache._total_prefix_length至少增加16，sharing=False时不增加。
这验证了真正的完整block复用，而不只是在短输入上切换配置。同步CB在小模型中验证；
原始TinyLlama两个用例保持其默认异步/图配置，另外通过其完整断言。

原普通FA2的CPU double数值、packed/window等旧范围、反向以及checkpoint/Adam/RNG
回归均保留。没有因增加paged窗口而放宽原容差。

## 版本审计

生产gate仍为HF5.16.1 / torch_musa2.7.1 / MATE0.2.6，MTT S5000。
源码核查：

| HF版本 | commit |
| --- | --- |
| v5.15.1 | `550d7b3834670483a4df436541272c055dc364bf` |
| v5.16.0 | `93d1bcfbd2af5798e2f66bf7955e31a537902b64` |
| v5.16.1 | `93c8b7b485963a10800c91f55304db6be211c2bd` |
| v5.17.0 | `856157a2f3e9594954310df18fdccc31ffddebe9` |

lazy_import_paged_flash_attention与paged_attention_forward四版相同。
_lazy_imports在v5.17对非varlen自定义kernel增加识别；标准paged请求契约不变，
补丁保留未知wrapper/仓库的原路径，未扩大运行gate。
MATE实际0.2.6的packed前向和当前MUSA graph经设备矩阵验证；没有宣称其他MATE版本支持。

## Compile范围校正

同文件另一个 `test_continuous_batching_long_generate` 明确使用SDPA和
`default_compile_level=1`。initialization.resolve_compile_configs会构造varlen CompileConfig，
ModelRunner调用torch.compile；原“Request 0 not found”不能把这一路归为普通eager失败。
按任务范围将它标记deferred_compile，**原JUnit failed结果仍保留**，不改成passed/skip。

两个本轮通过的FA2用例默认compile等级为0，MUSA graph本身不等于torch.compile。
该区分已补充AGENTS.md。下轮按实际解析的compile配置和执行入口判定，不能凭CB/graph名称分类。

## 成本、复现与证据

原HF cache.update仍负责index_copy/index_select；没有CPU回退、修改预算或新的图策略。
新增的是loader路由和参数检查，物理padding、缓存及MATE workspace的原成本仍存在。
首次JIT和共享GPU负载不作为稳态吞吐证据，本轮不宣称性能提升。

在adaptor目录：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest tests/test_transformers_local_flash_attention.py -q
TORCH_DEVICE_BACKEND_AUTOLOAD=1 PYTHONPATH=src python tests/transformers_local_flash_smoke.py
bash scripts/ci/quick-check.sh
python -m mypy src
```

相邻 `transformers-musa-report/development/20261009-paged-fa2/`：

- `accepted/` / `models.nodes`：两个原始节点、最终冻结源码、manifest、JUnit。
- `unit-final.log`：26项最终桥接回归，含12组实际桥接graph重放。
- `prefix-sharing.log`：增强后的完整block命中及生成对照，1项通过。
- `ordinary-regression.log`：42组普通FA2及三组checkpoint训练回归。
- `graph_probe.log` / `graph_matrix.log`：接入前的原生MATE graph可行性验证。
- `source-audit.json` / `validation-source.json`：多版本调用方与验收源码hash。
- `../20261009-remaining-eager/scope-overrides.json`：明确compile节点的源码依据。

156节点子集的真实观测是 **79 passed / 75 failed / 2 collection-error**；
75个失败中1个另标deferred_compile，故当前active为79 passed / 74 failed / 2 collection-error。
open.nodes排除该延期项；rechecked.jsonl的outcome保留真实结果，scope独立记录适配范围。
历史09-29 inventory不改写，后续全局选择任务时须同时参考scope-overrides。
全量适配目标尚未完成，其他失败继续保留。
