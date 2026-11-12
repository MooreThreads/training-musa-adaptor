# accelerate 版本门控扩展核查（1.12.0 → 1.15.0）

- 日期：2026-11-11
- 环境：8×MUSA；Python 3.12；torch 2.9.0；torch_musa 2.9.0.post1+08d66e7；torchada 0.1.105；transformers 5.16.1；accelerate **1.15.0**（本机安装发行包）
- 关联台账：[PATCH_LEDGER.md](../PATCH_LEDGER.md) 各 patch 条目的 2026-11-11 注记
- 先行记录：[ACCELERATE_DDP_BUCKET_VIEW_2026-10-30.md](ACCELERATE_DDP_BUCKET_VIEW_2026-10-30.md)（v1.11.0/v1.12.0 固定 commit 审计与硬件验收）

## 0. 结论

10 个 accelerate 相关补丁的 version_gates 按本轮 1.12.0–1.15.0 逐版本源码核查扩展：

| patch ID | accelerate gate（旧 → 新） | 上界性质 |
|---|---|---|
| `accelerate.seedable-random-sampler.cpu-generator-musa` | `>=1.12,<1.13` → `>=1.12,<1.16` | 保守核查边界 |
| `accelerate.ddp.gradient-as-bucket-view.musa` | `>=1.1,<1.13` → `>=1.1,<1.16` | 保守核查边界 |
| `transformers.timm-wrapper.offload-execution-device` | `==1.12.0` → `>=1.12,<1.16` | 保守核查边界 |
| `transformers.loading.tied-disk-index` | `==1.12.0` → `>=1.12,<1.16` | 保守核查边界 |
| `transformers.loading.offload-bfs-fallback` | `==1.12.0` → `>=1.12,<1.16` | 保守核查边界 |
| `transformers.fp8.offload-read-bytes` | `==1.12.0` → `>=1.12,<1.15` | 有据排除（1.15.0 上游原生恢复 FP8） |
| `transformers.fp8.offload-write-bytes` | `==1.12.0` → `>=1.12,<1.15` | 同上（随 reader） |
| `transformers.loading.nested-buffer-work-queue` | `==1.12.0` → `>=1.12,<1.16` | 保守核查边界 |
| `transformers.loading.accelerate-buffer-work-queue` | `==1.12.0` → `>=1.12,<1.16` | 保守核查边界 |
| `transformers.loading.accelerate-bool-storage-size` | `==1.12.0` → `>=1.12,<1.16` | 保守核查边界 |

下界不变：`>=1.12`（sampler、timm、tied、bfs、fp8、buffer×3）沿用 2026-10 轮
`==1.12.0` pin 时的契约首次成立依据；`>=1.1`（ddp）沿用 HF 最小依赖对齐依据
（见先行记录）。torch / torch_musa 门控本轮不变。

## 1. 核查方法与证据产物

### 1.1 版本来源

| 版本 | 来源 | wheel sha256 |
|---|---|---|
| 1.12.0 | PyPI wheel `accelerate-1.12.0-py3-none-any.whl` | `3e2091cd341423207e2f084a6654b1efcd250dc326f2a37d6dde446e07cabb11` |
| 1.13.0 | PyPI wheel `accelerate-1.13.0-py3-none-any.whl` | `cf1a3efb96c18f7b152eb0fa7490f3710b19c3f395699358f08decca2b8b62e0` |
| 1.14.0 | PyPI wheel `accelerate-1.14.0-py3-none-any.whl` | `e94390c2863b873be18f623f9df48a0d8fe5eff13ea7f1a00092b0a7904888c6` |
| 1.15.0 | 本机安装发行包（本轮无 wheel 下载渠道，代理不可用） | 与 `accelerate-1.15.0.dist-info/RECORD` 比对（见下） |

- 1.13.1 / 1.14.4：pip 查无（`No matching distribution`）——1.13 与 1.14 发布线没有需要单独核查的中间 patch release。
- 1.15.0 完整性：`data_loader.py`、`utils/dataclasses.py`、`utils/modeling.py`、`utils/offload.py`、`hooks.py`、`big_modeling.py` 与 RECORD 内 sha256 逐一比对全部一致（PRISTINE），排除本机修改干扰。
- v1.11.0 / v1.12.0 固定 commit：`9a81156b`、`61ff8339`，两者整个 `data_loader.py` SHA256 相同（`8debfb20c6ae58eff3a466cfd67244a12cc8b8d3de00316a6c1d54b0310ee6ca`），见先行记录与台账 sampler 行。1.12.0–1.14.0 wheel 对应发行 tag 的 commit SHA 本轮未获取（代理不可用），以 wheel sha256 作为固定定位锚，不记为 commit 已核实。

### 1.2 对照方法

- wheel 逐个解包到独立空目录（`python3 -I -m zipfile -e`），核查脚本放独立目录，全部读取用 `python3 -I`；已下载 wheel 与解包树不与本仓库源码混放。
- 整文件 plain diff 记录行数矩阵；对补丁目标用 ast 抽取函数/类，`ast.unparse` 后对 body 与签名分别取 `sha256[:16]`，跨 wheels 1.12.0/1.13.0/1.14.0 与 installed 1.15.0 四棵源码树对照（不受注释、docstring、行号影响）。
- 目标函数 body 的版本间 delta 逐条定性（§1.3、§2），确认与补丁契约的关系，不只比符号名。
- 方法教训：plain diff 矩阵中"文件不存在"会产生假零——本轮顶层 `distributed.py` 的
  0-diff 行即属此类（该文件不存在；`DistributedDataParallelKwargs` 实际位于
  `accelerate/utils/dataclasses.py`）。ddp 结论以下述类级哈希为准，假零行作废。

### 1.3 目标函数/类哈希（`sha256[:16]`，四树 = wheels 1.12.0/1.13.0/1.14.0 + installed 1.15.0）

| 目标 | 哈希 | 结果 |
|---|---|---|
| `data_loader.py:SeedableRandomSampler`（整类） | `334f458e6d2b4964` | 四树全同 |
| `SeedableRandomSampler.__iter__` body / 签名 | `687a163768c51e76` / `06c604b332b386b6` | 四树全同 |
| `utils/modeling.py:infer_auto_device_map` body / 签名 | `4c6bcc97e8800917` / `d316df696786d9c4` | 四树全同 |
| `utils/modeling.py:_init_infer_auto_device_map` 签名 | `13c5d3c587fe431e` | 四树全同；body 1.13→1.14 恰为 no-split 归一化（`elif not isinstance(..., (list, tuple))` → `elif isinstance(..., str)` + `else: list(...)`） |
| `utils/modeling.py:dtype_byte_size` 签名 | `24d5ded74facbcd2` | 四树全同；body 1.13→1.14 恰为 float8 尺寸表扩，bool 分支未动 |
| `utils/dataclasses.py:DistributedDataParallelKwargs`（整类） | `90f3c3ad6a99e943` | 四树全同 |

### 1.4 逐文件 diff 矩阵与定性（plain diff 行数：1.12→1.13 / 1.13→1.14 / 1.14→1.15-inst）

| 文件 | 1.12→1.13 | 1.13→1.14 | 1.14→1.15 | 与补丁目标的关系 |
|---|---|---|---|---|
| `data_loader.py` | 23 | 73 | 16 | 1.13→1.14 变化全部位于 `BatchSamplerShard`（split_batches 校验与 `batch_to_yield` 归一化）；目标类 `SeedableRandomSampler` 类哈希四树全同 |
| `utils/offload.py` | 0 | 0 | 12 | 1.15 恰为 `offload_weight`/`load_offloaded_weight` 的 3 处 float8 原生分支（上游原生恢复 FP8）；磁盘索引格式未变 |
| `hooks.py` | 30 | 28 | 0 | 1.13 增 lazy `_compiler_disable`；1.14 增 int8 SCB `_maybe_get_fp16_statistics`；1.14→1.15 字节同。`AlignDevicesHook` 安装/执行契约未变 |
| `big_modeling.py` | 40 | 0 | 107 | 1.13 为 cpu_offload 文档/`is_neuron`/bnb 8bit（非 hooks 安装逻辑）；1.15 为 `dispatch_model`（`"disk" in devices` hook 条件、main_device set-difference 结果等价、tied meta-skip、disk-only 拒绝变更） |
| `utils/dataclasses.py` | 241 | 63 | 31 | 变化位于其它 dataclass；`DistributedDataParallelKwargs` 类哈希四树全同 |
| `utils/modeling.py` | 52 | 41 | 41 | 目标函数哈希全同或 delta 已定性（§1.3） |

## 2. 逐补丁对照（版本 → 目标/调用方源码 → 契约变化 → 纳入/排除理由 → 实际测试）

### `accelerate.seedable-random-sampler.cpu-generator-musa`

- 目标：`accelerate/data_loader.py:SeedableRandomSampler.__iter__`；调用方：accelerate DataLoader 构造 sampler。
- 契约：`__iter__` body/签名与整类哈希四树全同；v1.11.0 与 v1.12.0 整文件 SHA256 相同（先行记录）。1.13→1.14 的 73 行变化全部在 `BatchSamplerShard`，与目标类无关。
- 纳入 1.13.0/1.14.0/1.15.0：目标源码零变化，无契约变更；`<1.16` 为保守核查边界（未获取 1.16 源码，非证实不兼容）。
- 测试：门控单元（§4）；厂商 getter 五模式设备冒烟为 2026-10 轮范围（台账既有记录），本轮未重复执行。

### `accelerate.ddp.gradient-as-bucket-view.musa`

- 目标：`transformers.trainer:Trainer._build_accelerator_args`（调用方）；上游契约对象：`accelerate/utils/dataclasses.py:DistributedDataParallelKwargs`（含 `to_kwargs` 方法与 `gradient_as_bucket_view` 字段），HF Trainer 经 Accelerate 构建缺省 DDP handler 时传入。
- 契约：整类哈希 `90f3c3ad6a99e943` 四树全同——字段集、默认值、`to_kwargs` 语义零变化。
- 纳入 1.12–1.15：契约对象类级一致；`<1.16` 保守核查边界。
- 测试：门控单元 + 1.15.0 实栈 swift DDP/LoRA 冒烟（§4）；2/8 rank 逐值对照与恢复为先行记录范围。

### `transformers.timm-wrapper.offload-execution-device`

- 目标：HF Timm wrapper 的 meta offload 分派；上游依赖 `accelerate/hooks.py:AlignDevicesHook`（安装/执行边界）。
- 契约：hooks.py 三轮变化（lazy `_compiler_disable`、int8 SCB、1.15 字节同）均不触及 `AlignDevicesHook` 的安装与执行语义；`big_modeling.py` 变化不涉及 wrapper 消费的 offload hook 安装。
- 纳入 1.12–1.15。测试：§4。

### `transformers.loading.tied-disk-index`

- 目标：共享 Parameter 全 disk 的缺失别名读取；上游依赖 `accelerate/utils/offload.py` 的 `.dat` 索引格式。
- 契约：offload.py 1.12–1.14 字节同；1.15 仅 3 处 float8 分支，非 FP8 dtype 的索引格式与 payload 布局未变。
- 纳入 1.12–1.15。测试：§4。

### `transformers.loading.offload-bfs-fallback`

- 目标：BFS fallback 调用 `accelerate.utils.modeling:infer_auto_device_map`。
- 契约：body/签名哈希四树全同（§1.3）。
- 纳入 1.12–1.15。测试：§4。

### `transformers.loading.nested-buffer-work-queue` / `transformers.loading.accelerate-buffer-work-queue`

- 目标：后者直接包装 `accelerate.utils.modeling:_init_infer_auto_device_map`；前者为 HF 侧同型补丁，其 accelerate 门控约束的是 BFS fallback 共用的同一初始化器契约。
- 契约：`_init_infer_auto_device_map` 签名四树全同；1.14 body 恰为 no-split 归一化（`str` 与序列输入统一归一为 `list`），属上游内部实现改进，函数的输入输出契约不变，包装层的队列补齐仍在其上工作。
- 纳入 1.12–1.15。测试：§4（应用参数含 1.15.0）。

### `transformers.loading.accelerate-bool-storage-size`

- 目标：`accelerate.utils.modeling:dtype_byte_size` 的 bool 分支。
- 契约：签名四树全同；1.14 body 恰为 float8 尺寸表扩，bool 分支未动——1.12–1.15 行为一致（bool 计 1 字节）。
- 纳入 1.12–1.15。测试：§4。

### `transformers.fp8.offload-read-bytes` / `transformers.fp8.offload-write-bytes`

- 目标：`accelerate/utils/offload.py:load_offloaded_weight` / `offload_weight`。
- 契约：offload.py 1.12.0–1.14.0 三轮 0 diff（字节同）；1.14→1.15 的 12 行 diff 恰为这两个函数的 3 处 float8 原生分支——上游原生恢复 FP8 读写。
- 排除 1.15.0（有据）：补丁存在的理由（上游丢失 FP8 字节保真）在 1.15.0 消失，继续替换会覆盖上游原生路径。`<1.15` 上界是契约层面的有据排除，不是保守边界。
- 测试：门控单元拒绝参数含 accelerate 1.15.0（断言 skipped、目标未修改、工厂未调用），应用参数含 1.12.0/1.13.0/1.14.0（§4）。

## 3. 边界汇总

- `<1.16`（8 个补丁）：保守核查边界。1.16.0 源码未获取，不记为已核实；不是已证实的不兼容点。
- `<1.15`（fp8 两个）：有据排除——1.15.0 上游原生恢复 FP8（offload.py diff 为证），补丁目标场景消失。
- 下界不变，本轮未引入新下界证据：`>=1.12`（其余 8 个）与 `>=1.1`（ddp）分别沿用 pin 时的契约首次成立依据与 HF 依赖对齐依据。
- torch / torch_musa 厂商门控本轮不变（`torch >=2.7.1,<2.9.1,!=2.8.*`、`torch_musa` 各自区间），不因 accelerate 扩展而变化。

## 4. 实际测试（本轮，2026-11-11，8×MUSA / accelerate 1.15.0 实栈）

门控单元（线程预算 8；`python3 -m pytest tests/test_buffer_planning.py tests/test_fp8_offload.py tests/test_accelerate_sampler.py -q`，exit=0）：

- **80 passed, 1 skipped, 54.70s**。skip 为既有 FP8 硬件验收临时不支持项（`docs/testing.md` FP8 小节），非本轮新增。
- 拒绝边界：buffer 测试含 accelerate 1.16.0/1.11.0 拒绝；fp8 测试含 accelerate 1.11.0/1.15.0、torch 2.8.0、torch-musa 2.8.0 拒绝，均断言 skipped、目标未修改、工厂未调用。
- 应用边界：buffer 应用参数含 1.13.0/1.15.0；fp8 应用参数含 1.12.0/1.13.0/1.14.0。

硬件冒烟（swift 实栈，`tests/test_swift_qwen35_training.py`）：

- `test_real_swift_image_ddp_checkpoint_resume`：1 passed, 4 deselected, 251.75s, exit=0。
- `test_real_swift_lora_keeps_native_bucket_policy`（world 参数化 2 例）：2 passed, 3 deselected, 309.74s, exit=0。

源码核查范围、硬件冒烟范围与完整训练范围分别交付：完整训练范围不在本轮（台账各 ID 既有 ⚠️ 项继续有效）。
