# 磁盘 offload 的 tied-weight 索引补齐（2026-10-09）

## 结果

新增 `transformers.loading.tied-disk-index`，关闭GLM4V-MoE的原始
`test_disk_offload_bin` 失败：**1 passed / 0 failed / 0 skipped**。
最终相关回归 **78 passed**，包含真实磁盘读取；未修改原测试、预算、权重或容差。

## 根因

原错误发生在Accelerate OffloadedWeightsLoader读取 `lm_head.weight`：索引中没有该键。
HF safetensors预处理路径会按all_tied_weights_keys补齐同一权重的别名；bin路径先生成
空索引，随后转存canonical权重，但缺少同样的别名补齐。
最终模型已经绑定 lm_head.weight 与 model.language_model.embed_tokens.weight，
两者同被映射到disk，dispatch的hook却仍需要按各模块自己的名字查询索引。

修复应补索引，而不是复制embedding、取消weight tying、移动lm_head或改变内存预算。

## 实现条件与保留的契约

普通AttrPatch位于 `transformers.integrations.accelerate:accelerate_dispatch`，
仅在已有证据的 `transformers.modeling_utils` 前缀修复函数别名。
原finalizer先完成真实参数绑定，随后该调用边界：

1. 仅当前MUSA栈（MUSA可用、非CUDA build），且device_map明确包含整数或MUSA目的地；
   纯CPU/disk分配保持原调用。hf_quantizer非None时不处理。
2. 别名在all_tied_weights_keys中声明，target索引缺失，source索引存在；
   source必须明确包含字符串safetensors_file与weight_name。
3. 原get_device helper确认source和target都在disk；
   named_parameters(remove_duplicate=False)确认二者是同一个Parameter对象。
4. 仅满足这些条件时复制顶层index并补入source元数据的副本，交给捕获的原dispatcher。

保留已有target条目，不修改调用者index、device_map或参数绑定；不写文件、不复制tensor。
缺来源、仅值相等但不是真实共享参数、缺参数、跨设备或未知格式均保持原路径及其错误。
尤其不能直接复制旧raw-memmap条目：那种格式按查询key拼接 `.dat` 文件名，和带明确
weight_name的safetensors格式不同。补丁明确不处理它。

原dispatcher仍负责hook、buffer策略、FSDP/ZeRO判断及no-placement上下文，没有新的分配器。
工厂捕获原函数，执行异常不重试或隐藏。补齐仅发生在加载阶段，不增加每步训练操作。
成本为必要的参数名称/身份遍历和小型索引字典复制；未做加载吞吐基准，不宣称提速。

## 验证

- 缺失alias正确补入，但入参index仍只有canonical条目；device_map与参数对象不变。
- existing/untied/source_missing/raw_memmap/target_cpu/source_cpu/quantized/missing_parameter/
  cpu_only等场景均不改原index。
- gate检查覆盖HF相邻版本、rc、vendor后缀，Accelerate上下邻和MUSA上邻；
  工厂拒绝无MUSA或CUDA build。
- 真实小模型：Embedding与Linear共享同一个权重，另有MUSA计算部分；仅保存一个canonical
  safetensors张量，两个模块都disk offload。两次前向与未offload参考逐位一致，
  两个权重在每次前向后仍为meta存储。hook加载器的两个键均指向同一file/weight_name。
  文件数量和SHA256不变，调用者index仍不含alias。
- 原始GLM4V-MoE测试还验证实际模型输出与放置关系，补丁没有替换模型计算。

这是offload加载/推理验收，不等同于所有量化格式或分布式训练恢复已支持。

## 版本核查

运行gate为HF5.16.1 / Accelerate1.12.0 / torch_musa2.7.1，实际torch2.7.1，MTT S5000。

| HF源码版本 | commit |
| --- | --- |
| v5.15.1 | `550d7b3834670483a4df436541272c055dc364bf` |
| v5.16.0 | `93d1bcfbd2af5798e2f66bf7955e31a537902b64` |
| v5.16.1 | `93c8b7b485963a10800c91f55304db6be211c2bd` |
| v5.17.0 | `856157a2f3e9594954310df18fdccc31ffddebe9` |

四版accelerate_disk_offload和offload_weight分别相同：前者仅在safetensors分支补alias，
后者记录明确的safetensors_file/weight_name。accelerate_dispatch存在版本差异：
v5.15.1直接dispatch；v5.16起加入no-placement条件下的skip_device_map_check上下文。
补丁继续调用原dispatcher，保留这项差异，不复制旧实现。

Accelerate1.10/1.11/1.12官方sdist经SHA256校验后，OffloadedWeightsLoader.__getitem__
源码相同，hash为 `e4b39bbcad4832530c9f5db7c69af2d7178bade2134eec79173db0cb3df4043b`。
它按safetensors_file打开文件，再按weight_name而非alias读取张量，支持这里的索引共享。
源码审计不等于跨版本硬件支持，未扩大gate。

## 复现与证据

在adaptor目录：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest \
  tests/test_tied_disk_index.py tests/test_transformers_model_loading.py tests/test_offload_fallback.py -q
bash scripts/ci/quick-check.sh
python -m mypy src
```

相邻报告checkout `development/20261009-tied-disk-index/`：

- `models.nodes` / `accepted/`：最终原始节点，冻结源码、manifest、JUnit。
- `unit-accepted.log`：78项相关回归，含最终真实磁盘smoke。
- `smoke.log`：初次真实单文件双模块读取验证；最终同一测试在unit-accepted再次执行。
- `source-audit.json`及四版HF函数：目标源码差异。
- `accelerate-audit.json`及三版offload.py：官方sdist URL/SHA256和加载器契约。

156节点复验子集更新为 **77 passed / 77 failed / 2 collection-error**。
这不是全项目剩余数；其他预算、后端和数值失败继续保留。compile/inductor仍按当前栈延期。
