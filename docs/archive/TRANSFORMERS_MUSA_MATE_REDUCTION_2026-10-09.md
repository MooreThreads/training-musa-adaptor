# MATE reduction 梯度修复及强制 SDPA 后端核查（2026-10-09）

## 本轮实际改动

在现有 `transformers.flash-attention.fa2-local-mate` 的 `_run_mate` 中，为需要梯度的
MATE输出注册一个Tensor梯度hook，只返回 `grad.contiguous()`。MATE backward检查最后
一维stride为1，而 `output.sum().backward()` 会产生stride为0的广播梯度；原桥接会抛
`dout must have contiguous last dimension`。修复仅规范存储，不改变梯度值、dtype、设备、
scale或后端。无梯度输出不注册hook；已连续梯度不需要复制。

该hook绑定到本次桥接新产生的结果，没有全局算子修改、跨调用缓存或输入tensor引用。
退出/禁用patch不会撤销已建立autograd图上的hook；该图继续保持其前向时的梯度契约。
现有窄head补零/裁回路径及拒绝dropout等行为不变，head支持集合和版本gate均未扩大。
这修复普通FA2桥接，不宣称所有直接MATE/TE调用都得到该处理。

## 验证

- `test_transformers_local_flash_attention.py`：**22 passed**。原返回值桩是object，无法表达
  新增autograd边界；现改为带requires_grad=False的最小无梯度返回桩，保留原身份断言。
- 新真实设备smoke：FP16/BF16 × head64/128，GQA，**4 passed**。
  使用非平凡但可精确参考的Q/K/V，检查sum反向的输出及Q/K/V梯度对CPU double默认容差；
  同时与同一MATE原函数、显式连续ones梯度逐位相等，RNG状态不变。
- 原FA2 smoke：**42组前后向通过**，覆盖dense/packed、causal、GQA、decode、window等原范围。
- head8/12/48各三步Adam：checkpoint开关下参数、loss、RNG逐位一致；非零dropout仍拒绝。
- quick-check、mypy53源文件通过。修改后的测试格式再次检查通过。

存储成本：只有非连续输出梯度需要一个同shape同dtype连续副本，最多为输出gradient的
元素数乘element_size。四组smoke输出shape为[1,4,2,D]，Half/BF16副本分别最多1024/2048 bytes。
首次TileLang JIT和共享GPU竞争不作为稳态性能测量；本轮没有训练吞吐提升结论。

## 四个强制后端失败仍未关闭

`TestAttentionImplementation.test_gqa_in_sdpa_uses_a_fused_kernel_*` 显式禁止Math：

| QK/V宽度 | mask | 要求的后端 | 原生探针 |
| --- | --- | --- | --- |
| 256/256，8Q heads / 2KV heads | 无 | Flash | Invalid backend configuration |
| 512/512 | 无 | Efficient | Invalid backend configuration |
| 192/128 | 无 | Efficient | Invalid backend configuration |
| 256/256 | 有 | Efficient | Invalid backend configuration |

厂商 `SDPUtils.h:select_backend` 只有Flash和Math分支，没有Efficient选择分支；
其Flash宽度检查仅允许<=128和特定架构的192/128、160/160。打开Math或将Efficient
请求换成Flash都会改变用户显式选择，未采用。

MATE256维GQA探针前向能执行，原sum反向先遇到上述梯度布局问题。
提供连续随机梯度后，MATE反向能执行，但输出和Q/K/V梯度没有通过本次独立CPU double
默认dtype容差：

| dtype | output最大绝对差 | dQ | dK | dV |
| --- | ---: | ---: | ---: | ---: |
| FP16 | 0.00100847 | 0.00152578 | 0.00151386 | 0.00252069 |
| BF16 | 0.00866907 | 0.00718013 | 0.01079368 | 0.01902885 |

输入为[1,16,8,256] Q、[1,16,2,256] K/V、causal=True、scale=1/sqrt(256)。
这里列的是相对CPU double未舍入结果的最大绝对差；assert消息中的差值来自转换为目标dtype
后的参考，二者不要混淆。本轮没有放宽容差或将形状检查通过当作训练验收。
结果仅说明该候选未达到本轮标准，不宣称MATE完全不能执行256维，也没有注册仅推理的旁路。
TileLang诊断中有data-race checker警告，未通过关闭检查消除警告。

因此156节点复验子集仍为71 passed / 83 failed / 2 collection-error，四个强制后端节点
继续保留失败。生产修改解决的是在已验证FA2范围内新发现的梯度布局缺陷。

## 源码范围与证据

运行组合保持 Transformers5.16.1、torch_musa2.7.1、MATE0.2.6，硬件MTT S5000。
HF loader/caller的四版本审计沿用[本地FA2范围记录](TRANSFORMERS_MUSA_FA2_WIDTHS_2026-10-08.md)，
本轮记录v5.15.1/v5.16.0/v5.16.1/v5.17.0调用文件hash，不扩大gate。
核对已安装MATE `mha_interface.FlashAttnVarlenFunc.backward` 和
`_flash_attention_bwd_common._check_last_dim_stride_one`；当前torch Tensor.register_hook
明确允许返回替代gradient，hook不原地修改传入值。
厂商SDPUtils.h在三个本地release tag另行保存hash；MATE未验证其他发行版本。

相邻报告checkout `development/20261009-gqa-forced/`：

- `probe.py` / `probe.log`：四个原生强制后端和MATE初始广播梯度失败。
- `numerical.py` / `components.log`：256维输出/梯度分项对照。
- `reduction.log`：4组已验证宽度的真实sum反向。
- `regression.log`：42组原FA2和checkpoint训练回归。
- `unit-final.log`：22项桥接测试。
- `source-audit.json` / `validation-source.json`：调用源码核查和验收源码hash。

在adaptor目录复现：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest tests/test_transformers_local_flash_attention.py -q
TORCH_DEVICE_BACKEND_AUTOLOAD=1 PYTHONPATH=src python tests/transformers_local_flash_smoke.py
bash scripts/ci/quick-check.sh
python -m mypy src
```

compile/inductor仍延期；这里的TileLang eager JIT属于当前适配范围。
