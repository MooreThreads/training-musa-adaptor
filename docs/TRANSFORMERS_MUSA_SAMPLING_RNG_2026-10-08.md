# 采样 RNG 与 FP64 multinomial 修复（2026-10-08）

## 从 cache 断言到真实根因

上一轮 T5/MT5/UDOP 的 `test_generate_with_past_key_values` 在比较 cached/uncached
采样序列时失败。两次 generate 都设置 `torch.manual_seed(0)`。
逐步诊断发现第一次采样概率逐位相同，MUSA RNG 状态相同，采样结果却不同；
后续 logits 差异是采样分叉的结果，不是第一处错误。

未加载 torchada 的新进程中，原生 uniform、exponential、multinomial 都能重设 seed 重复。
完整框架导入触发 torchada 0.1.86 的 C++ 覆盖后，multinomial 使用
`seed_base ^ counter ^ clock64()`，默认 seed_base 还来自 `clock()`，不消费 MUSA generator 状态。
只禁用该覆盖后，原 T5 诊断四步概率、RNG、输出全部一致，原断言通过。

## 三个普通补丁

### torchada.multinomial.preserve-native-rng

目标 `torchada._cpp_ops:load_cpp_ops`。在扩展首次加载期间暂时设置上游已提供的
`TORCHADA_DISABLE_OP_OVERRIDE_multinomial=1`，保留原生 torch_musa multinomial。
其他 C++ 覆盖仍加载，不复制或修改安装目录的 C++ 源码，不重写采样种子。

- 调用结束或抛错后恢复环境；第三方在调用中写入的不同值保留。
- 同一 wrapper 的调用用 RLock 串行化；传递原始参数和返回值，不捕获异常重试。
- 用户显式设置该环境变量时不覆盖其选择，包括显式 `0`。
- `_cpp_ops_module` 已加载时工厂主动拒绝，不假装环境开关可以撤销 dispatcher 注册。
- 必须让 adaptor 在 torchada 的首次加载前激活。已加载的进程需要新进程；
  卸载 Python wrapper 不会重新执行或逆转外部 C++ 注册。

### torch.ops.multinomial.double-selection / double-tensor-selection

保留原生采样后暴露了 FP64 缺口：无放回路径缺 double topk，有放回路径缺 double cumsum。
为避免把已有 FP64 能力退化为不可用，两个局部 Python API patch 覆盖 functional 与 Tensor 方法。

- 无放回：用 MUSA `exponential_` 和传入/default MUSA generator 产生指数竞赛随机数；
  CPU 上对原始 double 概率/噪声做 double 除法和排名，返回 MUSA int64 索引。
- 有放回：CPU double 计算 CDF，先按最大值缩放避免有限权重求和溢出；
  用 MUSA double uniform 和同一 generator 取样，在 CPU double 中查找区间。
- 没有将概率或噪声降为 FP32；`out` 的对象身份和 MUSA 输出设备保留。
- 非有限、负值或零总质量分布在产生随机数前拒绝。非 MUSA/非 double/不匹配元数据保持原调用。
- FP64 主机选择是 eager 路径，图捕获在主机拷贝和 RNG 消耗前明确拒绝。
- 函数目标经 `torch._tensor:torch.multinomial` 指向同一公共属性，避免 backend autoload 时
  root torch 尚在初始化而漏绑。Tensor 方法目标为 `torch._tensor:Tensor.multinomial`。

这不是对直接 `torch.ops.aten.multinomial` 的 dispatcher 覆盖；该直接入口的缺失 FP64 kernel
不在这两个 Python API patch 的支持声明内。

## 版本与归属审计

实际环境：torch / torch_musa 2.7.1、torchada 0.1.86、Transformers 5.16.1、MTT S5000。
loader gate 精确限定以上三个依赖版本；double API gate 为 torch/torch_musa ==2.7.1。

从 PyPI 下载 sdist 并核验发布 SHA256，读取 `_cpp_ops.py`、根 `__init__.py`、`musa_ops.mu`、`ops.h`：

| torchada | sdist SHA256 | 结论 |
| --- | --- | --- |
| 0.1.84 | 96f4a9fb97aa93318ca77d97511b2cffbf4f15656e379d49bbf3698d7acd2b77 | 已有逐算子开关及自动加载；未出现 clock64 版本的 sampler |
| 0.1.85 | 0a9848eda907776fcf3342d0307f0d7d9a075afdbff511ce3f37aaabbf6c32fc | 引入含 clock64 的 multinomial，仍提供逐算子开关 |
| 0.1.86 | e4f42833002d933e432fa364e968eb8564bf36d971134f03ea4dc4e1e15e24f6 | 相同随机实现问题；本次设备验证版本 |

源码来源为 [torchada 0.1.86 发行包](https://pypi.org/project/torchada/0.1.86/)，
相邻版本仅作源码边界审计，不宣称硬件支持；未知后续版本不扩大 gate。
原生 `torch_musa/csrc/aten/ops/Multinomial.cpp` 在本地 kuae-release-v2.1.4、v2.1.5、v2.1.6-rc1
文本相同，SHA256 `c5df65427db72dc62680c0bcc67eaaaebef4c7365c29408625e5f47c3b04b365`，
使用指数竞赛及 replacement stub；这些 tag 的 commit 见[前轮源码记录](TRANSFORMERS_MUSA_SDPA_BROADCAST_2026-10-08.md)。

## 验证结果

- 原三个 cache 生成失败全部通过，未关闭 cache、未修改 token 等价断言或输入配置。
- 最终冻结源码重新回归关联 50 个历史失败：**50 passed / 0 failed / 0 skipped**：
  BLIP-2 8、Pix2Struct 20、T5 6、MT5 6、UMT5 5、UDOP 5。
- 48 项加载前后矩阵（4 个 dtype × replacement 两值 × default/explicit generator × functional/Tensor/out）：
  36 项原生非 double 调用和 12 项已修复 double 调用，在真实 torchada C++ 扩展加载前后
  样本及最终 RNG 状态逐位一致；状态恢复后继续取样也一致。矩阵 num_samples=4。
- FP64 独立参考用 NumPy 指数竞赛排名及 CDF，与 MUSA 相同随机数对照；覆盖多行分布、
  单/多样本、近邻 double 权重、零概率、三种 API、4096 个 replacement draws。
- 保存概率与 generator state，在新进程导入框架和加载状态后，样本及后续 state 完全一致。
- 无效分布和 graph-capture 拒绝不消耗 RNG。
- 环境清理、显式设置保留、外部写入保留、已加载拒绝、异常、版本边界及算子回归：50 passed；
  最终采样专属复验 14 passed，多行 double 独立脚本另行通过。
- quick-check、mypy（52 源文件）、diff whitespace 检查通过。

初始只禁用覆盖的候选暴露 double topk/cumsum 缺失，相关失败日志保留；
不能把那些早期候选当成最终交付。没有通过删除 FP64 测试或降低精度规避缺口。

## 成本与使用限制

FP32/FP16/BF16 保持原生取样，无新增 host probability 拷贝。FP64 选择有主机同步、
概率和随机数拷贝；5 次预热、20 次同步计时、8 个样本：

| 类别数 | 无放回 µs | 有放回 µs |
| --- | ---: | ---: |
| 1024 | 468.69 | 361.02 |
| 32768 | 786.79 | 660.47 |

只代表当前 eager 算子成本，不是模型吞吐或相对错误时钟采样的加速结论。
FP64 sampling 不再阻挡该公共 API；后续 [FP64算子修复](TRANSFORMERS_MUSA_DOUBLE_OPS_2026-10-09.md)已关闭 SynthID 的 softmax/where/mean 缺口及三个原始统计节点。
其他模型和完整报告仍需继续适配，compile/inductor 继续按既定范围排除。

## 复现与证据

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest tests/test_torchada_sampling.py tests/test_torch_ops.py -q
MUSA_VISIBLE_DEVICES=0 TORCH_DEVICE_BACKEND_AUTOLOAD=1 \
  PYTHONPATH="$PWD/src:$PWD/../transformers/src" python tests/torchada_sampling_smoke.py
MUSA_VISIBLE_DEVICES=0 TORCH_DEVICE_BACKEND_AUTOLOAD=1 \
  PYTHONPATH="$PWD/src:$PWD/../transformers/src" python tests/double_sampling_smoke.py
```

证据需相邻 `../transformers-musa-report/development/20261008-t5-cache/`：
`probe.log`（相同分布/RNG却分叉）、`rng-primitives.log`（原生正常）、`native-proof.log`（单开关因果验证）、
`torchada-source-audit.json` / `native-source-audit.json`、`cache-fixed/`（3节点）、
`related-final/`（最终50节点）、`unit.log` / `unit-final.log`、`double-final.log`、`benchmark.py` / `.log`。
发行源码只下载到证据目录审计，未安装其他版本。

退役应分开验证：torchada 修复 generator/seed 后可退役加载防护；
原生 double topk/cumsum 可用后再退役 double 选择路径。两者都需新进程、状态恢复和原模型节点证据。
