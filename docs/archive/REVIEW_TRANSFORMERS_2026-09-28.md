# Transformers 适配第二轮复审与重构

日期：2026-09-28。审查输入为 HEAD `6b0ec40` 上用户已暂存的 14 个文件，以及相邻
`../transformers-musa-report/REPORT.md` 的 v2 基线（相邻报告需要工作区 checkout）。
本轮修改保留在未暂存区；不改用户 index，不提交，不覆盖上游源码或历史报告。

## 已修复的问题

1. **P1：FA2 把内部依赖缺失当成目标包缺失。** `_fa2_api_present` 原先捕获所有
   ModuleNotFoundError，即使缺的是 einops/扩展依赖，也返回 False 并走 hub fallback。
   现在检查异常的 `name`，仅 `flash_attn` 或正在探测的 `flash_attn.bert_padding`
   真正缺失可返回 False；内部缺依赖、ABI、初始化异常保留原对象传播。
   测试对两个 import 阶段分别覆盖四类异常。旧 missing-padding 测试拦截 builtins
   `__import__`，并没有可靠拦截生产代码的 importlib.import_module，已用实际入口替代。

2. **P2：RandomSampler 失去原有惰性。** 原 wrapper 是普通函数，`iter(sampler)`
   立即替换 generator，而 PyTorch 原实现到首次 next 才读取 RNG；两者之间重新设置
   种子会得到不同结果。改为 `yield from original(self)`，将检查/归一化也延迟到首次
   消费。新增测试先创建 iterator，再改种子，确认消费使用最新种子。

3. **P2：inductor 注册损坏被静默隐藏。** CPU/MPS 的宽泛 except Exception 会把 ABI
   或内部依赖损坏写成 debug 日志后继续激活。现在 CPU 修复失败直接传播；MPS 只允许
   目标模块不存在，内部依赖和 ABI 错误仍传播。持久 registry 副作用保持原设计并在台账
   明确：不声称 unapply 能撤销 torch 的全局注册。

4. **P2：数值论证和测试没有匹配。** “mask 有限 ⇒ 所有 kernel 中间量/梯度有限”
   并不成立，QK 点积自身也可能溢出；原 backward 测试只检查有限，没有检查零梯度或
   对照参考。全遮蔽行现在在进入 kernel 前使用零 bias，避免不必要的极大负归一化常量，
   输出继续按原 bool 语义置零。测试对混合/全遮蔽输入与 CPU bool SDPA 比较前向、Q/K/V
   梯度；全遮蔽输入断言三者梯度精确为零。保留已有部分遮蔽、左 padding、位置参数测试。
   这是对有证据路径的加强，不是对任意 shape、causal/GQA、dropout、compile 的完备证明。

5. **P2：文档错误和伪独立参考。** 英文 README 仍列不存在的 accelerate suite，已改为
   torch_ops；台账删除空 accelerate 表格及失效的旧门控说明。原 seedable 测试在修改
   RandomSampler 后才消费 reference，参考和被测路径实际用了同一个 wrapper；现在先
   消费原实现，再安装 wrapper。CPU 参考显式使用 CPU generator，不依赖 MT-TE 对默认
   设备的副作用；另以真实 MUSA generator 检验连续两个 epoch。

## 重构范围与保留覆盖

- SDPA 非目标输入直接透传，不再无条件把 args tuple 复制为 list；仅在确需替换位置
  mask 时创建新 tuple。未测吞吐，不宣称训练性能提升。
- 把设备层遗留 SDPA 测试并入 torch_ops：fp32 部分/全遮蔽和前反向由现有/扩展测试
  承接，fp16/bf16 的有限值与纯透传分别保留硬件测试，避免把设备 Hook 当作算子补丁所有者。
- seedable 的 replacement/num_samples/epoch 用参数化表达，独立参考在 patch 前计算。
- FA 缺包/内部缺依赖/ABI/初始化用参数化覆盖不同契约，删除重复 setup。
- inductor registry 测试改用 monkeypatch 替换字典，断言失败也能恢复，避免污染后续测试。
- 补 CUDA build flag 的真/假两种构建及恢复测试。
- 公共 ID、版本范围、suite、激活顺序和配置语义不变；没有引入调度抽象或修改引擎。

## 仍不能关闭的审查项

### P1：非 seedable 多 rank RNG 同步和恢复

RandomSampler wrapper 用 MUSA generator.initial_seed() 建立新的 CPU RNG 流，不能
等同于迁移已推进的 MUSA RNG 状态。Accelerate 1.12.0 的 prepare_data_loader 在构造
DataLoaderShard 前捕获 `synchronized_generator = sampler.generator`；随后 wrapper
替换 sampler.generator 不会更新该外部引用。SeedableRandomSampler 每 epoch 显式重播种
的所测路径通过，但据此宣称非 seedable 分布式同步、外部 generator 共享和 checkpoint
恢复等价没有依据。

本轮保留现有单进程/seedable 修复，移除“任意序列逐位等价”的承诺。下一步应在
prepare_data_loader 捕获同步引用之前统一 generator 所有权，并对两 rank 的样本顺序、
不同 rank 初始种子、连续 epoch、保存/新进程恢复进行验收。不能在当前通用 sampler
wrapper 中猜测或扫描所有外部引用，也不能把两个设备的 RNG state 不加验证地互相 set。
这属于后续适配契约扩展，本轮没有新增未经版本核查和多卡验证的补丁。

### P2：版本发布线证据仍不完整

门控已比上一轮收窄，但 `torch_musa >=2.7,<2.8`、`transformers >=5.16,<5.17`
仍不等于已经逐版本核查。当前证据仅覆盖本地 2.7.1、5.16.1；门控字符串的边界单测
只能证明版本选择，不能证明整个发布线源码适用。本轮保持现有 gate，不扩大范围，
台账明确区分当前设备验收与缺少的发布线 tag/SHA 对照。

### 其他未验收范围

- SDPA dropout/RNG、GQA、不等 QK/V head dim、非连续输入、causal 与 mask 组合、compile
  仍需各自的必要设备验收；本次没有用全量模型通过数替代这些契约。
- 算子补丁注册/工厂单测不能证明所有 import 顺序的早期函数别名都被覆盖；真实框架
  边界子进程测试在本轮门禁中运行，但并不代表任意用户预先保存的引用会自动更新。
- REPORT.md 中阶段 C/D（ZeRO、DTensor/多卡、底层 kernel）保留原来的待办状态；本轮
  不升级 vendor 栈，不修改上游测试或放宽既有容差，也未重跑 Transformers 全量 sweep。

## 验证

环境：Python `/usr/bin/python3`，torch/torch_musa 2.7.1，torchada 0.1.86；
MUSA_VISIBLE_DEVICES=7，MTT S5000（80GB），驱动 3.3.5-server。基线运行前八卡均空闲。
安装路径来自 `/usr/local/lib/python3.10/dist-packages`，adaptor 为本工作区 editable。

- 修改前：`tests/test_torch_ops.py tests/test_flash_attention_probes.py tests/test_torch_cuda.py`
  共 104 passed（约60秒），包含硬件用例。
- 修改后局部：`tests/test_torch_ops.py tests/test_flash_attention_probes.py` 共39 passed，
  含上述梯度参考、全遮蔽精确零、真实 MUSA sampler 两 epoch、fp16/bf16 透传。
- 无可见 MUSA 设备：同两文件 `-m "not musa"`，31 passed / 8 deselected；8 项是明确的设备测试。
- `bash scripts/ci/lint.sh`：ruff/black/isort/mypy 全通过，mypy 检查39个源文件。
  本轮同时修复 quick-check 未覆盖的四处类型错误（TF32 闭包、generator 可空值、Dynamo 函数标记）。
- `MUSA_VISIBLE_DEVICES=7 TORCH_DEVICE_BACKEND_AUTOLOAD=0 bash scripts/ci/unit-tests.sh`：
  **797 passed / 13 skipped / 0 failed**，419.47秒，退出码0；包含真实设备 attention、RMSNorm、
  导入边界和本轮算子验收。13项 skip 为既有条件：4项缺 MEGATRON_LM_PATH、6项需
  TMA_RUN_INTEGRATION=1（含两 rank）、3项要求 torch_musa>=2.9 的 graph 验收。
  当前 torch_musa 实际 build 为 2.7.1+1569808，这些 skip 不计为能力已支持。
- 工作区与暂存区 `git diff --check` 均通过。

临时日志位于 `/tmp/tma-review-baseline.log`、`/tmp/tma-review-ops.log`、
`/tmp/tma-review-full.log`，不加入源码提交。
