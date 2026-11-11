# training_musa_adaptor 在 mcore 0.19 上重复应用 MoE permute 变体导致 TypeError

本文保留原工作区的历史故障证据；路径和行号对应当时版本。当前启动步骤见 [运行说明](how_to_run_sft_with_megatron_bridge_on_musa_platform.md)。

- 日期：2026-11-09
- 现象日志：`outputs/megatron_bridge_sft/logs/20261109-204418/run-node0.log`
- 结论：镜像自带的 `training_musa_adaptor` 把两个**互斥**的版本变体同时应用到了
  `megatron.core.transformer.moe.moe_utils.permute`，内层旧变体不接受
  `tokens_per_expert`，导致 MoE 前向崩溃。与 Megatron-Bridge 补丁、数据集无关。

## 1. 环境

| 组件 | 版本 / 路径 |
|---|---|
| 镜像 | `sh-harbor.mthreads.com/mcctest/training-suite:v2.2.0-rc5-py312-20261105_bundled` |
| 容器 | `yl_megatron_bridge_sft` |
| Megatron-Core | `0.19.1+5be962670`，源码 `/home/Megatron-LM`（**无 pip 元数据**） |
| Megatron-Bridge | `v0.6.2` + 3 个本地补丁（`dev-1188b/v0.6.2`） |
| training-musa-adaptor | `2.2.0`（`/usr/local/lib/python3.12/site-packages/training_musa_adaptor`） |
| torch / torch_musa | `2.9.0.post1` |
| transformers | `5.17.0` |

## 2. 现象

训练进入 MoE 层前向时，所有 rank 报同一个错：

```
TypeError: permute() got an unexpected keyword argument 'tokens_per_expert'
```

调用链（`run-node0.log` 第 ~7400 行）：

```
/home/Megatron-LM/megatron/core/transformer/moe/moe_layer.py:656   custom_forward
/home/Megatron-LM/megatron/core/transformer/moe/moe_layer.py:484   preprocess
/home/Megatron-LM/megatron/core/transformer/moe/token_dispatcher.py:665   permute(..., tokens_per_expert=...)
/usr/local/lib/python3.12/site-packages/training_musa_adaptor/patches/megatron/moe.py:186   return original(...)
TypeError: permute() got an unexpected keyword argument 'tokens_per_expert'
```

`token_dispatcher.py:665` 按 mcore 0.19.1 的契约传入 `tokens_per_expert`，但被 adaptor
的旧变体包装层拒绝。

## 3. 根因

### 3.1 两个互斥的 patch

`training_musa_adaptor/patches/megatron/moe.py` 为 `permute` 注册了两个版本互斥的变体：

| patch id | 注册行 | version_gates |
|---|---|---|
| `megatron.moe.permutation.unfused-musa` | `moe.py:392` | `megatron-core >=0.11,<0.17.0rc0` |
| `megatron.moe.permutation.unfused-musa.core17` | `moe.py:461` | `megatron-core >=0.17.0rc0,<0.20` |

`unpermute` 同理（`moe.py:429` / `moe.py:494`），且旧 `unpermute` 通过
`requires=("megatron.moe.permutation.unfused-musa",)`（`moe.py:437`）依赖旧 `permute`。

### 3.2 版本门禁在「无 pip 元数据」时失效

`training_musa_adaptor/_engine/compat.py` 的 `check_version_gate()`：

```text
version = distribution_version(name)
...
if version is None:
    return False, f"{name} metadata not found (patch probes decide)"
```

容器里的 mcore 是 `PYTHONPATH=/home/Megatron-LM` 直接加载的源码，**没有 `megatron-core`
的 dist-info**（`importlib.metadata.version("megatron-core")` 抛 `PackageNotFoundError`），
于是两个变体的版本门禁都返回「不拦截」，各自的 probe 又都能通过 → **两个都应用**。

### 3.3 证据一：运行期包装链

import `megatron.bridge`（触发 adaptor）后：

```
layer0  training_musa_adaptor/.../moe.py:174   sig=(..., tokens_per_expert, align_size)   ← core17 变体
layer1  training_musa_adaptor/.../moe.py:109   sig=(..., 无 tokens_per_expert)            ← 0.11–0.16 变体
layer2  megatron/core/.../moe_utils.py:337     sig=(..., tokens_per_expert, align_size)   ← mcore 原始
```

`unpermute` 同样是三层：`moe.py:203` → `moe.py:140` → `moe_utils.py:470`。

### 3.4 证据二：adaptor 自报状态

```python
import megatron.bridge, training_musa_adaptor as t
t.report()
```

```
applied  megatron.moe.permutation.unfused-musa
applied  megatron.moe.unpermutation.unfused-musa
applied  megatron.moe.permutation.unfused-musa.core17
applied  megatron.moe.unpermutation.unfused-musa.core17
```

四条全部 `applied`，确认是重复应用而非版本误判。

## 4. 影响范围

- `permute`：**必崩**，所有 MoE 模型（Qwen3-30B-A3B 等）训练进入第一层 MoE 前向即失败。
- `unpermute`：同样被包了旧变体（`moe.py:140`），目前未触发，但同源问题，属潜在风险。
- 其它按版本互斥的 patch 也可能重复应用；本次只在 MoE 处暴露。

## 5. 规避方案（已验证）

adaptor 支持按 patch id 关闭（`_engine/config.py:495`，`TRAINING_MUSA_ADAPTOR_DISABLE`）：

```bash
export TRAINING_MUSA_ADAPTOR_DISABLE=megatron.moe.permutation.unfused-musa
```

旧 `unpermute` 变体因 `requires` 依赖旧 `permute`，会一起被跳过，无需额外配置。

验证结果（同上包装链 dump）：

```
permute  : core17 变体 (moe.py:174) → mcore 原始 (moe_utils.py:337)
unpermute: core17 变体 (moe.py:203) → mcore 原始 (moe_utils.py:470)
```

两层，签名与 `token_dispatcher.py:665` 的调用一致。

启动方式：

```bash
TRAINING_MUSA_ADAPTOR_DISABLE=megatron.moe.permutation.unfused-musa \
  bash "$EXAMPLE_DIR/run_sft_multinodes.sh"
```

## 6. 长期修复建议

1. **adaptor：版本解析兜底。** `check_version_gate()` 在 `distribution_version()` 为
   `None` 时，可回退到已加载模块的 `megatron.core.__version__`
   （运行期为 `0.19.1+5be962670`），而不是直接放行。
2. **adaptor：probe 互斥。** 旧变体的 probe 应显式检查 `permute` 签名是否包含
   `tokens_per_expert`，命中即跳过。
3. **环境：补 mcore 元数据。** 例如把 `/home/Megatron-LM` 以 editable 方式安装
   （`pip install -e /home/Megatron-LM --no-deps`），门禁即可正确解析；
   但会改变镜像的包状态，需评估对其它组件的影响。

## 7. 复现 / 验证命令

```bash
cd /ipfs/rupert/sft_wksp/megatron_bridge_sft_example
export PYTHONPATH=$PWD/Megatron-Bridge/src:/home/Megatron-LM:/home/megatron-lm-musa-patch

# 1) 看包装链（会触发 adaptor）
python3 - <<'PY'
import inspect, megatron.bridge
from megatron.core.transformer.moe import token_dispatcher as td
f = td.permute
for i in range(4):
    code = getattr(f, "__code__", None)
    loc = "%s:%s" % (code.co_filename.split("/")[-1], code.co_firstlineno) if code else "?"
    print("layer%d %s %s" % (i, loc, inspect.signature(f, follow_wrapped=False)))
    if not hasattr(f, "__wrapped__"):
        break
    f = f.__wrapped__
PY

# 2) 看 adaptor 自报状态
python3 -c "import megatron.bridge, training_musa_adaptor as t; print(t.report()['patches'])"

# 3) 加规避变量后重复 1)，应只剩两层
TRAINING_MUSA_ADAPTOR_DISABLE=megatron.moe.permutation.unfused-musa python3 ...
```

## 8. 关键代码位置

| 位置 | 说明 |
|---|---|
| `megatron/core/transformer/moe/token_dispatcher.py:665` | 传入 `tokens_per_expert` 的调用点 |
| `megatron/core/transformer/moe/moe_utils.py:337` | mcore 原始 `permute`（签名正确） |
| `training_musa_adaptor/patches/megatron/moe.py:109` | 旧 `permute` 变体（缺参） |
| `training_musa_adaptor/patches/megatron/moe.py:174-186` | core17 `permute` 变体（转发参数） |
| `training_musa_adaptor/patches/megatron/moe.py:392/461` | 两个变体的注册与版本门禁 |
| `training_musa_adaptor/_engine/compat.py` `check_version_gate()` | 版本未知时放行的逻辑 |
