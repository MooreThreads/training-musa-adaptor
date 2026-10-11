# SDPA 全屏蔽行修复与剩余失败复验（2026-10-09）

## 结果与根因

新增 `torch.ops.sdpa.empty-additive-rows`，修复 MuDNN Math SDPA 对 additive mask
整行 `-inf` 返回 NaN 的问题。Parakeet 相对位置 bias 在 padding query 行填入 `-inf`，
NaN 随 attention 输出进入后续 Linear；最早的坏值来自 attention，权重本身仍有限。
Nemotron ASR 的相同调用形态受影响。

最终冻结源码验收：**Parakeet 24 + Nemotron ASR 12 = 36 passed**；此前已通过的
相关 SDPA 原始节点再次执行，**181 passed**。不修改上游测试、容差或模型输入。
这些结果不代表全部 Transformers 失败已关闭。

## 实现及边界

目标为 `torch.nn.functional:scaled_dot_product_attention`，普通 AttrPatch 工厂捕获原函数。
仅处理同 MUSA 设备、同 FP32/FP16/BF16 dtype 的四维 Tensor/Parameter Q/K/V 与
additive mask；batch/head 一致，QK 宽度与 KV 长度匹配，非空且非 causal，mask 可广播。
其他输入以及未知、重复参数交还原函数。

设备上识别全 `-inf` 行，同时验证对应 Q 行及该 head 的 K/V 有限。
以 Q/K 最大绝对值、head 宽度和 scale 计算保守 FP32 溢出界；不能保证点积有限的行不修复。
对满足条件的空行临时将 query 和 mask 置零，原生 SDPA 只执行一次，随后输出置零。
梯度通过 masked_fill 正常回传，空行 Q/mask 梯度为零；K/V 不接收该空行的梯度贡献。
query 置零同时避免半精度点积中间溢出导致零梯度仍被 NaN 污染。

保留有限 bias（包括 -1000）、原 scale、dropout 和后端选择，输出 dtype 不变；
不把 NaN/Inf 输入或可能 FP32 溢出的输入伪装为有效零。
没有 CPU 数据回退、显式主机同步、错误后重试或第二套 attention 公式。
这个补丁位于同目标包装链最内层，外层布局、广播和精度补丁仍观察调用者原始元数据。
仅保证符合上述范围的空行；极端但相消后有限的点积可能被保守界排除。

即使 mask 没有空行，符合元数据的调用仍执行值扫描和副本；这是保持设备侧判定的成本。
当前没有据此承诺 Flash 内核支持或完整训练吞吐。显式 Flash-only 后端开关不会改动，
测试仅验证参数及选择透传；不支持的 kernel 仍保留原异常。

## 版本审计

运行 gate 为 `torch ==2.7.1` / `torch_musa ==2.7.1`，其余版本不放行。

| 源码 | revision | 核查结果 |
| --- | --- | --- |
| PyTorch v2.7.1 | `e2d141dbde55c2a4370fac5165b0561b6af4798b` | `aten/src/ATen/native/transformers/attention.cpp` 的 Math 调用 `_safe_softmax`，全负无穷 logits 行置零；QK 在 matmul 前缩放 |
| torch_musa kuae-release-v2.1.4 | `84708cc8fc1274df8a3cdbf0bc21ea9bd517f81e` | SDP.cpp 通过 MuDNN RunMath，没有 ATen safe-softmax 修复 |
| torch_musa kuae-release-v2.1.5 | `d212062722ce0296690d69339f2e7e11ae5d1a55` | 同上 |
| torch_musa kuae-release-v2.1.6-rc1 | `1569808b657caa95b9c109df88a6a9dac2cba461` | 同上 |

三份厂商 SDP.cpp 的 SHA256 均为
`473c811c2f09e1fe71d8b8a80743e4d7dbf6cfdd44f37f89e359dc3b5502e345`。
内部 tag 不等于 Python 包版本支持声明。相邻 PyTorch tag 不在本地 checkout，未将其记录为
本轮已核查；多版本厂商源码核查与单一运行栈设备验证分别计。未来 gate 扩展必须重新核查。
Transformers 5.16.1 checkout `93c8b7b485963a10800c91f55304db6be211c2bd`，MTT S5000。

## 数值、RNG 与性能

`tests/sdpa_empty_rows_smoke.py` 使用独立 CPU double SDPA 参考，对三种 dtype 的输出、
Q/K/V 和可学习广播 mask 梯度使用默认 dtype 容差；包括全屏蔽行、部分屏蔽、有限 -1000
bias，以及随机 FP32 输入。验证空行零梯度、NaN 保留、FP32 点积溢出保留、半精度大值空行。
dropout=0.25 与原生安全 mask 对照的输出及调用后的 MUSA RNG 状态完全一致。

随机 FP32 加 -1000 bias 的早期实验显示原生数值消减误差；全有限 mask 时 native 与
wrapper 位级一致，native 与 CPU double 最大绝对差约 4.08e-5。没有放宽容差：
保留结构化 -1000 样例，随机梯度样例使用 -4 bias；不能将原生误差写为补丁已解决。

性能探针为 Q/K/V `[13,4,128,16]`，可学习 mask `[13,4,128,128]`，Math，5 次预热后
20 次同步前反向。中间候选测得额外 allocator 峰值 7,675,392 bytes；不作为最终实现峰值。
最终候选一次观测 native 安全 mask 对照约 1.09 ms，patched 约 133.41 ms，早期观测差异很大。
随后确认 8 张设备均有其他训练任务且利用率 100%（`device-load.txt`）；这些时间保留为
受竞争影响的观测，不用于推导补丁倍率或吞吐。值扫描和复制成本真实存在，**性能验收仍未关闭**。
不要终止其他训练来获取基准；设备空闲后用同一脚本重新测量前反向和最终峰值。

最终质量检查：`tests/test_torch_ops.py` **62 passed / 0 skipped**；quick-check
（ruff、black、isort）、mypy（53 源文件）和 `git diff --check` 通过。
`accepted` / `regression-accepted` manifest 的 torch_ops.py SHA256 与当前源码一致。

## 剩余工作与下一轮执行顺序

从 09-29 inventory 的 active 普通用例中选择本轮待复验 156 个节点，初始运行结果为
20 passed / 134 failed / 2 collection-error。合入上述 36 个最终结果后，该子集是
**56 passed / 98 failed / 2 collection-error**；100 个未通过节点写入 `open.nodes`。
这不是全项目剩余数，未纳入的分布式等类型不能据此消账。

1. 优先处理加载规划：12 个 `max() arg is an empty sequence` 和 12 个全 disk offload。
   逐节点读取 traceback，定位空候选/预算来源；保留用户内存预算、显式 device_map、参数绑定
   和 planner 的保留空间。不通过扩大预算或伪造分配来消除失败。
   已确认 DepthPro 栈落在 HF `integrations/accelerate.py:317`：声明的
   `DepthProPreActResidualLayer` 在当前实例中不存在，`all_no_split_modules` 为空，
   `max(module_sizes[k] for k in all_no_split_modules)` 因此抛错。候选应仅规范化
   当前实例未出现的 no-split 类列表并委托原 planner；不能移除真实存在的不可拆分块。
   GPTBigCode 的全 disk 则在 Accelerate dispatch 阶段抛错，需要单独追溯分配结果，
   不能用同一个空集合补丁声称修复。
2. 分开复现 3 个 meta tensor 拷贝失败、3 个 CPU/MUSA 混用及 4 个 backend 配置错误。
   先确定是否由 planner、初始化生命周期或设备别名引起，再设计局部 patch。
3. 3 个 `NameError: device` 位于 FX export 生成图，不能当成普通源码漏导入直接补变量。
   确认 FX 路径与本项目延期的 Dynamo/Inductor 边界，再评估可维护的设备表示修复。
4. 5 个数值不近、3 个 Half 溢出用例建立原生最小复现和 CPU 高精度梯度参考；
   已有空行修复不能替代对这些独立根因的验证。
5. MXFP4、FA2 hub 请求、collection-error 等保留独立节点证据；不把依赖/能力问题计为通过。
   分布式另用正确单 rank zero / 多 rank runner 验证。torch.compile/inductor 继续延期。

## 复现与证据

仓库内：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest tests/test_torch_ops.py -q
bash scripts/ci/quick-check.sh
python -m mypy src
```

相邻 `transformers-musa-report` checkout（非发行包内容）：

- `development/20261009-parakeet/accepted/`：36 个最终原始节点，含冻结源码、manifest、JUnit。
- `development/20261009-parakeet/regression-accepted/`：181 个相关原始回归节点。
- `development/20261009-parakeet/smoke-accepted.log`：独立数值及 RNG/后端/溢出边界。
- `development/20261009-parakeet/source-audit.json`、`pytorch-source-audit.json`：源码审计。
- `development/20261009-parakeet/benchmark-control.py`、`benchmark-accepted.log`、`device-load.txt`：性能观测与负载。
- `development/20261009-remaining-eager/rechecked.jsonl`：逐节点状态和证据路径。
- `development/20261009-remaining-eager/open.nodes`：下一轮准确输入。

从共同父目录复跑 36 节点时使用新的输出目录，始终显式指定 09-29 inventory：

```bash
python transformers-musa-report/run_selected.py \
  --inventory transformers-musa-report/development/20261008-baseline/inventory-20260929.jsonl \
  --nodes-file transformers-musa-report/development/20261009-parakeet/models.nodes \
  --output transformers-musa-report/development/20261009-parakeet/recheck-new \
  --mode ordinary --devices 0,1 --timeout 1200
```

以子进程结果和 JUnit 为准，runner 自身退出码不能替代通过数。
