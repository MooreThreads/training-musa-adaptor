# 自动 offload 后备分配与 JIT 回归修复（2026-10-09）

## 结果

Qwen4ExpCompositeModelTest 的三个原始失败全部通过：`test_cpu_offload`、
`test_disk_offload_bin`、`test_disk_offload_safetensors`。原预算、模型结构、no-split 类和
上游断言未修改；由原始加载/dispatch 执行实际权重迁移与 offload hooks，没有伪造 hf_device_map。

同时修复了上一轮 FP64 包装器引入的 TorchScript 导入回归。TorchScript 不属于本任务排除的
`torch.compile/inductor`；DeBERTa 导入时的脚本编译恢复，最终 logits processor 文件46项仍通过。

## 后备规划

ID：`transformers.loading.offload-bfs-fallback`，目标
`transformers.integrations.accelerate:_get_device_map`，只对其 modeling_utils 调用别名做有界修复。

原 HF 顺序规划器遇到第一个大模块无法连同预留装入 GPU 时，继续向 CPU/disk 转移，
不再搜索后续可放置的小模块。Accelerate 1.12.0 已提供 `fallback_allocation=True` 的 BFS，
本补丁调用该现有实现，不复制或改写规划器。

只有下列条件同时满足才产生候选：

1. 原规划成功返回且全部为 CPU/disk，用户选择 auto/balanced/balanced_low_0。
   显式 sequential、字典映射、已有 GPU 放置及 CPU-only 预算保持原路径。
2. MUSA 环境、明确包含整数 accelerator 键的预算；无 quantizer、无实际命中参数的
   no-placement 特例。
3. HF 声明的 tied groups 与 Accelerate 按实际参数身份发现的分组等价；
   两套参数/缓冲大小字典逐项一致。否则保留原计划。
4. 调用原 get_balanced_memory 复现相同平衡政策，包括 balanced_low_0，
   不扩大用户预算。使用 `_get_device_map` 原有 clean_result=True/offload_buffers=False
   规划默认值；实际加载的 dispatch 参数保持不变。
5. 候选必须有正字节数的 GPU 模块，零大小占位不算改进。
   后写的大小或平衡 helper 保持其所有权，不在它们改变后继续使用旧估计。

Qwen 类声明了 PLE 大 embedding 的 no-placement 名称，但失败测试配置的 ple_layer_ids 为空。
因此“不存在的参数名”不会阻止后备分配；规则实际命中时仍拒绝这条后备路径。

## 实际映射与预算证据

原模型总大小399520 bytes，首个 projection196736 bytes，下一个不可拆分层95488 bytes。
0.7预算279664不足以同时容纳前两者，所以原计划全 CPU/disk；这不代表所有分配不可行。
后备找到真实的 `visual.pos_embed`（2048 bytes）可驻留 GPU，其余权重经原 hooks offload。

例如0.5预算199760时，GPU的2048加最大 projection196736为198784 bytes，仍在预算内；
磁盘方案为GPU pos_embed、CPU rotary buffer，其余disk。原测试继续验证了加载与前向结果。
这是权重/预留预算，不等同于全部激活与allocator峰值。

独立模型（不复用规划器大小公式）按真实 numel*element_size 计算：

| 场景 | GPU驻留 | CPU驻留 | 最大GPU预留 | 最大CPU预留 |
| --- | ---: | ---: | ---: | ---: |
| CPU offload | 80 | 6632 | 4224 | 0 |
| disk offload | 80 | 8 | 4224 | 4224 |

GPU预算6000，CPU预算分别20000/6000；另保守计入8字节非offload buffer。
带/不带共享权重四种组合均满足预算，tied aliases 同设备，no-split 完整。
规划前后参数 id、data_ptr、所在CPU设备和模块结构不变。

## FP64包装器的 TorchScript 兼容

新 ID：`torch.ops.double.torchscript-builtins`。

FP64桥接将 torch.where/softmax/mean 变成Python callable。JIT的builtin表可能更早建立，
于是尝试解析包装器源码，并在展开 builtin `__wrapped__` 后报 getsource TypeError。
仅修复符号查询还不足以覆盖把算子保存到 nn.Module 属性的情形，因为JIT会先判断是否Python函数。

最终三种**函数API**使用可调用算子对象，保留名称/签名元数据；Tensor方法继续是普通方法包装器。
有界 `_find_builtin` wrapper 只识别本包当前对象的自引用标记，返回原 aten 符号，
已有编译器映射优先，第三方复制标记不能冒用；不直接写builtin表、不改全局inspect。
仅修复 torch.jit 内已绑定的lookup别名。

验证了自由函数、Tensor方法、模块内算子属性、公共算子pickle身份、真实DeBERTa导入，
生成图含 aten::softmax/mean/where，没有 PythonOp。CPU double 与 MUSA fp32执行通过。
脚本图仍使用原生aten；这不宣称MUSA FP64 TorchScript kernel获得CPU桥接支持。

## 版本审计

后备规划 gate：Transformers ==5.16.1 / accelerate ==1.12.0 / torch_musa ==2.7.1。
JIT gate：torch ==2.7.1 / torch_musa ==2.7.1。实际设备MTT S5000。

- HF v5.15.1/v5.16.0/v5.16.1/v5.17.0 的 `_get_device_map` 和 infer_auto_device_map
  均没有BFS选项；v5.16.0/v5.16.1/v5.17.0这两处源码相同，v5.15.1有差异。
  commit与目标/调用者hash保存在 planner-source-audit.json；不扩大运行gate。
- 校验PyPI sdist SHA256后审计Accelerate 1.10.0/1.11.0/1.12.0；三版均有fallback_allocation，
  后备选择保留 max(max_layer_size, module_size_with_ties) 预留。
  仅1.12.0完成设备验收。[发行来源](https://pypi.org/project/accelerate/1.12.0/)。
- PyTorch `_find_builtin` 在v2.6.0（1eba9b3aa3c43f86f4a2c807ac8e12c4a7767340）、
  本地v2.7.1（e2d141dbde55c2a4370fac5165b0561b6af4798b）、
  v2.8.0（ba56102387ef21a3b04b357e5b183d48f0afefc7）均按对象id查表。
  v2.7.1的_recursive调用顺序及别名另行核查；其他版本不宣称设备支持。

## 验证与限制

- 最终auto入口的三个原始offload节点：3 passed / 0 skipped。
- 最终规划/加载守卫与独立预算测试：37 passed。
- FP64/JIT相关测试58项通过；真实模块算子属性及pickle另行验证通过。
- FP64算子表示改变后，logits processor整文件再次46 passed。
- quick-check、mypy（53源文件）及diff whitespace检查通过。

规划仅在加载阶段增加元数据遍历与后备搜索，没有新增前向自定义hook；
实际CPU/disk传输由原dispatch完成。未测完整模型吞吐或多GPU训练，不能把预算证明当作吞吐提升。

证据需相邻checkout：`../transformers-musa-report/development/20261009-offload-fallback/`。
最终节点在 `auto-mode-final/`（冻结源码、manifest、JUnit）；预算证据见budget.log及
mode-unit.log的硬件子进程；JIT见jit-callable.log、all-unit.log；logits见logits-final.xml。
早期original-fixed为守卫拒绝的失败，中间final为infer入口版本，不替代最终auto-mode-final。

复验命令（adaptor仓库）：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest tests/test_offload_fallback.py tests/test_transformers_model_loading.py tests/test_torch_double.py -q
MUSA_VISIBLE_DEVICES=0 TORCH_DEVICE_BACKEND_AUTOLOAD=1 \
  PYTHONPATH="$PWD/src:$PWD/../transformers/src" python tests/offload_fallback_smoke.py
```

全量报告仍未全部关闭。后续应按当前证据重新筛选其他环境/分布式/eager失败，
不把三个offload节点仍列为未解决，也不把TorchScript兼容视为torch.compile支持。
