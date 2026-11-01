# Qwen vision metadata cache 阶段验证（2026-10-29）

对应[开发指导](MS_SWIFT_ADAPTED_OPTIMIZATION_MIGRATION_2026-10-29.md)第 2 项，逐 ID
状态见[台账](../PATCH_LEDGER.md)。本记录区分真实设备上的局部验证与尚未完成的训练验收。

## 实现边界

四个 `transformers.{qwen3-vl,qwen3-vl-moe,qwen3_5,qwen3_5-moe}.vision.shape-cache`
分别包装对应 `VisionModel.forward`，并以 companion wrappers 缓存 rotary frequency table
和 eager attention 的 Python segment lengths，保持 HF 的 config/output decorator chain。
公共 `transformers.vision_utils` helper 及其他模型调用不变。工作区旧的三个全局 helper
原型 ID 已移除，它们未发布；原非 MUSA/precomputed kwargs、LRU 单元覆盖由当前作用域、
实际模型、预计算值和容量/生命周期回归接替。

适用 eager 路径每次 forward 读取一次 `grid_thw.detach().cpu()`，按有序 grid 值、设备、
grid/input dtype、stream、空间合并、interpolation 和 attention 配置查缓存。首次 miss
在 CPU 调用捕获的上游 metadata helper，再将常量复制到 MUSA；hit 复用常量，通过上游
预计算 kwargs 传入，不保存 pos_embed lookup、训练输入/输出、参数或 autograd history。
每模型最多 16 条、64 MiB；model key 和用于 capture 的 grid 身份均为弱引用。缓存值若
被原地修改，会按 version counter 失效。超过容量的单条 metadata 可用于当前调用，但
不存入缓存。

CPU/CUDA、tensor subclass、非整数 grid、compile/tracing、inference grid tensor、
未知配置保留原方法；任何显式预计算 key（包括值为 None 的部分输入）均透传原方法。
非法 grid 保留上游验证，不能用浮点到整数的强制转换改变它的拒绝行为。未知后端或执行
错误不以重跑原方法掩盖。同一 shape entry 还由 companion rotary wrapper 持有对应的
frequency table；standalone rotary 调用和显式 position_ids 仍走原方法。

同目标顺序必须为 RoPE → shape cache。实际组合回归发现 RoPE 的 AST 重建把函数行号
重置成了文件开头，导致后续源码 probe 错读代码并拒绝；已使用原始 source start line
修正 AST 行号。没有扩大 probe 或加入生产 SHA 匹配。

## 图捕获的常量生命周期

只检查 warmup 后 capture/replay 仍不足够：LRU 淘汰或 uninstall 可能释放图中使用的常量
地址。因此另有两个局部 AttrPatch：

- `transformers.qwen-vision.shape-cache.graph-enter`：记录当前 `torch.musa.graph` owner；
- `transformers.qwen-vision.shape-cache.graph-exit`：退出或异常时清理当前上下文，依赖 enter。

捕获时由 MUSAGraph 对象持有实际使用的常量，生命周期与图一致，LRU 和 uninstall 不再
决定这些常量能否释放。owner 不持有训练输入或模型。只选择 enter 而未安装 exit 时不
登记 owner，避免泄漏；消费者会明确拒绝隐式 metadata 捕获。

使用标准 ONLY 选择单个模型 cache 时，若需要隐式 metadata 的捕获，须同时选择上述
两个 graph ID，并在同一 capture stream 用同一个不再修改的 grid 对象完成预热。
现有 `torch.musa-graph.relaxed-capture-allocation` 仍按本栈原有配置负责 allocator
兼容性。冷 capture、变化的 grid、直接调用 capture_begin 未进入 graph context 的
路径会明确拒绝；直接 capture 调用方可以提供原生预计算 kwargs 并自行管理其生命周期。

当前真实 capture 验收使用 **depth=1 的完整 attention consumer**，四类 Qwen VisionModel
均覆盖 patch projection、position embedding、attention、rotary frequency table 和
merger；另有 train-mode graph backward/replay smoke，前向与视觉参数梯度逐值通过。
捕获后改变像素数据、LRU 淘汰、uninstall 的 replay 均属于本轮回归范围。

## 源码证据与版本范围

HF 四个 tag 的四类 VisionModel 均核对了三个 metadata helper 的调用表达式、kwargs
消费方式，以及 config/output decorators。辅助函数 `get_vision_position_ids`、
`get_vision_cu_seqlens`、`get_vision_attention_seqlens`、`get_max_seqlen` 和
`is_flash_attention_requested` 的 AST 在这些 tag 相同。

| HF tag | 固定 commit | 变化 |
|---|---|---|
| v5.15.1 | `550d7b3834670483a4df436541272c055dc364bf` | 已有三个预计算入口 |
| v5.16.0 | `93d1bcfbd2af5798e2f66bf7955e31a537902b64` | interpolation 新增 `padding="border"`，Qwen 调用保持默认 |
| v5.16.1 | `93c8b7b485963a10800c91f55304db6be211c2bd` | 相关 helper 与 5.16.0 相同；本机设备版本 |
| v5.17.0 | `856157a2f3e9594954310df18fdccc31ffddebe9` | 相关 helper 和 Qwen 预计算调用仍成立 |

文件为各模型 `modeling_*.py`、`src/transformers/vision_utils.py` 和
`src/transformers/utils/generic.py`，本轮固定提交副本位于
`/tmp/vision-rope-20261029/upstream`。例如
[HF 5.16.1 vision_utils](https://github.com/huggingface/transformers/blob/93c8b7b485963a10800c91f55304db6be211c2bd/src/transformers/vision_utils.py)。

Torch/MUSA `torch_musa/musa_graph/graphs.py` 的 graph context 源码核对：

| tag | commit | enter/exit 契约 |
|---|---|---|
| 2.7.1.post1 | `15bf95a487ccd9b25ec66c1518631bb20db839b5` | self / self, exc_type, exc_value, traceback |
| v2.9.0 | `086920098161075a865784e5aeb273e8284aec8e` | 与 2.7.1 相同；进入时 capture_begin，退出时 capture_end |
| 2.9.0.post1-rc5 | `f021653db4af6c6b4e3e4fcdecbc5f9f50e69f5b` | 同上；实际 vendor build |
| 2.9.1.post1 | `4c646b659f3f81c189a3f8e626a72713e38cf552` | enter 改为受 `force_cudagraph_gc` 控制的 GC；方法签名仍相同 |

当前 gate 为 HF `>=5.16,<5.18` / MUSA 2.9.0；5.15.1、5.16.0/1 和 5.17.0 的四类
VisionModel、VisionAttention、RotaryEmbedding 目标与三个 helper/唯一 `.tolist()` anchor
均已固定源码核对。5.18 及更早 release/backport 尚未纳入；源码比较不能代替设备验收。

## 环境与验证

Python 3.12、Torch/torch_musa 2.9.0.post1、Transformers 5.16.1；包位于
`/usr/local/lib/python3.12/site-packages`，适配器使用当前 checkout 的 src。
单卡 MTT S5000 80 GiB、驱动 3.3.5-server。其余环境 revision 见
[同日 PatchEmbed 记录](QWEN_VISION_PATCH_EMBED_2026-10-29.md)。

~~~bash
TMA_RUN_INTEGRATION=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src \
  python3 -m pytest tests/test_qwen_vision_shape_cache.py \
  tests/test_patch_signatures.py tests/test_vision_rope.py -q --disable-warnings
~~~

已直接验证四类 BF16 tiny ViT（depth=1、hidden=64）单独 cache 与 cache+RoPE 八种组合，
并新增 temporal grid `[[4,4,4]]` 的真实四塔前反向与 metadata miss/hit：
输出、输入和所有参与计算的参数梯度；每次 eager 恰好一个 grid CPU read；相同值的新
对象命中、不同 shape miss、同对象值修改 miss；部分显式 kwargs 保留原路径；实际
wrapper 签名、非法调用拒绝、公共 helper 未改写、uninstall 恢复。

CPU 单元验证 LRU/字节上限、缓存值原地修改失效、grid 弱引用释放、capture 配置/版本
不匹配、enter/exit 成对使用和异常清理。相关单元与签名/RoPE 定向回归已有 149 项通过，
3 项真实上游用例未选择；这不等于硬件验收。随后运行上述含硬件的完整命令：
**153 passed，退出码 0，耗时 80.74 秒**，包括八种 cache/RoPE 组合、LRU 淘汰与
uninstall 后的 metadata graph replay，以及原有 RoPE 真实设备 smoke。

图回归比较相同缓存算法下的 eager/capture/replay，要求逐值相同。一次测试曾在
uninstall 后改用原生 GPU metadata 重建来做 bitwise 对照，出现 BF16 差异（最大
2.44e-4）；这混淆了 CPU/GPU metadata 运算舍入与图重放。已将严格 bitwise 对照固定为
相同计算路径，原生算法对照仍保留在上面的数值/梯度回归中，没有放宽 graph 的精确断言。

## 固定输入基准

~~~bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 PYTHONPATH=src \
  python3 tests/qwen_vision_shape_cache_smoke.py --benchmark
~~~

退出码 0。BF16，depth=0、hidden=32、patch=(2,2,2)，保留原 PatchEmbed，关闭 autograd。
seed=20261029，每路径预热 5 次、重复 30 次；wall time 包含 Python/host work 和同步。
此基准刻意去除 attention，以观察 metadata 构建和消费路径，不是完整 ViT。

| grid | 原路径 ms | cache hit ms |
|---|---:|---:|
| (1,14,14) | 2.621 | 0.505 |
| (2,14,14) | 2.625 | 0.490 |
| (1,14,14)+(2,28,28) | 2.897 | 0.487 |

三种 grid 的输出先与原路径比较通过。首次 miss/JIT 未计入上述 warm 数字；脚本打印的
peak allocated 包含 reference 输出和先前 shape 的 cache，不能用于宣称完整训练显存下降。

新增 rotary/attention companion 后的硬件复核：

~~~bash
TMA_RUN_INTEGRATION=1 MUSA_VISIBLE_DEVICES=0 TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  TRAINING_MUSA_ADAPTOR_AUTOLOAD=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src \
  python3 -m pytest tests/test_qwen_vision_shape_cache.py::test_real_qwen_cache \
  -q --disable-warnings
~~~

结果为 **4 passed，退出码 0，101.34 秒**：四类完整 attention graph replay、train-mode
backward/replay、LRU eviction 和 uninstall replay 均执行。

## 未完成的验收

实际 mcore-bridge 入口、长视频整步吞吐；
FP32/FP16、autocast、跨设备/stream 和配置切换的完整数值矩阵；多 rank、checkpoint
重算及新进程 optimizer/RNG 恢复；版本范围最终推导及逐 ID 门控拒绝矩阵。不得据本记录
将整组开发目标或后续框架范围标记为完成。

## 当前 Swift 真实训练入口（2026-10-30）

ms-swift 4.5.3 + HF 5.16.1 的 tiny Qwen3.5 单卡图像 full SFT 两步已完成运行审计：
cache 构建一次、命中一次，全部视觉梯度有限、投影权重梯度非零，18 个视觉参数更新。
禁用此 cache 与本包 PatchEmbed ID 的对照保持其他兼容补丁，两侧最终全部 49 个
模型参数逐值相同；两侧投影均使用 Swift 自带 GEMM，未把它计为本包新增收益。
端到端 pytest 1 passed，最近一次 108.75 秒、退出码 0，见[入口记录](MS_SWIFT_TINY_SFT_2026-10-30.md)。
该结果补充了单卡、固定单图 grid、两步 full SFT；恢复、其他模型/视频/并行
以及训练吞吐等剩余项不因此关闭。单卡 full SFT 的 checkpoint round-trip 已在
`tests/test_swift_qwen35_training.py::test_real_swift_image_checkpoint_resume` 通过：
完整 4 步、2 步保存、新进程续训到第 4 步，参数/optimizer/scheduler/RNG 逐值一致；
这只关闭单卡 tiny fixture 恢复，不推广到多卡或长视频。
