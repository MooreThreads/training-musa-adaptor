# MUSA DDP gradient_as_bucket_view 开发与验证（2026-10-30）

Patch ID：`accelerate.ddp.gradient-as-bucket-view.musa`，suite：`accelerate`。
目标是 `transformers.trainer:Trainer._build_accelerator_args`，不是 Accelerate 的全局
`to_kwargs`。本项仍在验收中；完整 SFT/LoRA 尚未关闭，八卡恢复保留原生数值行为及其限制。

## 实现与调用契约

Accelerate 的 dataclass 在构造后无法区分缺省 False 与显式 False，`to_kwargs` 又会
过滤等于默认值的字段。因此不能事后把所有 handler 的 False 改为 True。
当前实现只重写 HF Trainer 中唯一的
`DistributedDataParallelKwargs(**ddp_kwargs)` 表达式：在选项未给出该 key 时补充
`gradient_as_bucket_view=True`，原方法其他计算、kwargs 覆盖顺序及返回值保持不变。

启用条件：ordinary distributed、world_size>1、模型所有参数都是同一 MUSA 设备上的
普通且可训练 Parameter，无 DeepSpeed、FSDP、TP 或其他 parallelism 配置。遍历仅发生在
Accelerator 初始化边界，不是每步；不运行 kernel、读取 tensor 值或消耗 RNG。
CPU/CUDA、空模型、分片/子类参数、存在冻结参数（包括典型 LoRA）、尚在 CPU 的模型保留
原路径。只传入 device 名称的伪 tensor 不被作为受支持参数。工厂保留真实签名与注解，
结构 probe 不符合时返回 None；任何构造/执行错误不重试。

- 显式 `gradient_as_bucket_view=False/True` 原样进入 handler。
- caller 提供 `kwargs_handlers` 时，本补丁不注入默认值；它**不修复或改变** HF 自身对
  此字段的覆盖行为。用户在后续公开 handler 上设置 False 仍由原 `to_kwargs` 消费。
- 直接使用 Accelerator/DistributedDataParallelKwargs 不在目标范围内。
- 不引入 per-patch 环境旋钮，使用既有 ONLY/DISABLE；禁用 ID 为上述完整 ID。

ms-swift 4.5.3 的 `swift.trainers.Trainer` 和 `Seq2SeqTrainer` 都继承这个实际 HF 方法。
正常激活环境下已检查两者的方法 identity 与 HF Trainer 相同。关闭 adaptor 的单独
ms-swift 导入在 TE 的 patched_empty TorchScript 编译处失败；这属于本栈原有导入兼容
边界，开启项目正常自动入口后检查通过。没有据此宣称完整 ms-swift SFT 已验收。

## 版本门控核查

HF `>=5.3,<5.18`：v5.1.0 没有此方法；v5.2.0 有方法但尚不在这里创建 DDP handler；
**v5.3.0 首次在该方法包含被改写的构造调用**，因此下界不能仅按方法名存在选择 5.2。
5.3–5.5 的参数构造相同；5.6 加入 ddp_static_graph，补丁保留它；核对到 5.17 的所有
发行/patch tag 都保留该构造。caller `create_accelerator_and_postprocess` 按关键词传入
DataLoader/FSDP/gradient accumulation 配置，捕获方法不改变这些字段。
5.18 起方法增加模型 fsdp_size 与 TP 组合处理，当前按独立集成审查边界排除；不是证明
普通 DDP 已不兼容。5.18–5.22 的目标也已阅读，尚未做相应安装与完整并行配置验收。

Accelerate `>=1.1,<1.13`：1.1 是 HF 5.3 的最低依赖版本，而非 bucket view 的引入版本；
1.1–1.12 所有发行 tag 的 `gradient_as_bucket_view: bool=False` 和 to_kwargs 语义相同。
prepare_model 将 handler kwargs 直接交给 DDP，GPU/MUSA 分支调用契约一致。1.13–1.15
相关字段仍相同，当前上界是尚未进行其余初始化/设备集成审查的保守界限。
MUSA `>=2.9.0,<2.9.1` 仅表示当前已跑设备测试的发布线，邻接栈的完整 DDP 设备/恢复
审计尚未完成，不宣称已按契约破坏点证明 2.9.1 不兼容。

本轮固定提交副本位于 `/tmp/qwen-ddp-20261029/upstream`，核对文件是
`src/transformers/trainer.py`（目标和 caller）、HF 5.3 `utils/import_utils.py`（最低依赖），
`src/accelerate/utils/dataclasses.py` 和 `src/accelerate/accelerator.py`（consumer）。
例如 [HF 5.3 Trainer](https://github.com/huggingface/transformers/blob/aad13b87ed59f2afcfaebc985f403301887a35fc/src/transformers/trainer.py)。

| 包 | tag | 固定 commit |
|---|---|---|
| transformers | v5.17.0 | `856157a2f3e9594954310df18fdccc31ffddebe9` |
| transformers | v5.16.1 | `93c8b7b485963a10800c91f55304db6be211c2bd` |
| transformers | v5.16.0 | `93d1bcfbd2af5798e2f66bf7955e31a537902b64` |
| transformers | v5.15.1 | `550d7b3834670483a4df436541272c055dc364bf` |
| transformers | v5.15.0 | `5eddc12edfaf8cafde8c9bae4ccb12f8a139b4f9` |
| transformers | v5.14.1 | `a08ace4bbd97e721c98751deec37d87b026acadc` |
| transformers | v5.14.0 | `2fa8c195a03938aa148febcc5a696435b4327a47` |
| transformers | v5.13.1 | `4626421dc6b741a329300682a6408246ee465490` |
| transformers | v5.13.0 | `6af945f436d85f2b0c5dff9b14feccd27b1d470b` |
| transformers | v5.12.1 | `ddb849abe009d1089e6c691bfc897f27211c663c` |
| transformers | v5.12.0 | `e0e7504bca2bfd1b85bb0eedb148f7b250226f06` |
| transformers | v5.11.0 | `e7b5b964e6f64923f2770208178f3ed367978895` |
| transformers | v5.10.3 | `89eb876fdd9eca53400fe06e6c1e267dedf2d554` |
| transformers | v5.10.2 | `0dad7b822255a0ae261ec45ae937371e859ffd1a` |
| transformers | v5.10.1 | `90c3ae54d448d4906b6167317ea5a7f5d48a232d` |
| transformers | v5.10.0 | `dd211984bd751c0c7a2a0b9d74e01000359a77dd` |
| transformers | v5.9.0 | `0a2757da521a7a49b8143d9e0c938f08747d682e` |
| transformers | v5.8.1 | `cc832f9055ba11c8c55f918ab4bda9472b910d48` |
| transformers | v5.8.0 | `049d2bf1220747b6d39e2a978b9f5fe0defa1dca` |
| transformers | v5.7.0 | `6ffbb07f93d9e44457450d1150136309b0dc966b` |
| transformers | v5.6.2 | `aa935fb53dc38b56f10cc86b3a74354c2e99412f` |
| transformers | v5.6.1 | `45add8a4444f06d87864cfb3d9d04ee9cc6a5da5` |
| transformers | v5.6.0 | `3e80155a968c1080f11b2710e8b31741ac5ab0ed` |
| transformers | v5.5.4 | `75d3bdcd4b3ba70cee21287218d9764f33da41f0` |
| transformers | v5.5.3 | `c6c8503869367af938666810e01a71866ca4fe93` |
| transformers | v5.5.2 | `52d24b018e7aa12264b68ae2e162f9aadb26005b` |
| transformers | v5.5.1 | `a1b90c4fe2e9cf962bcf2e70339c6021293895b9` |
| transformers | v5.5.0 | `c1c34249fa27deefbd4a377dfbf883a39baf5c6d` |
| transformers | v5.4.0 | `276f1402020831d949c2e1a80574a5603995de23` |
| transformers | v5.3.0 | `aad13b87ed59f2afcfaebc985f403301887a35fc` |
| transformers | v5.2.0 | `7d9754a05193eb79b1d86aa744b622b8068008cd` |
| transformers | v5.1.0 | `3fa4da70f5d1da3ab1a8304bd2339eab7004b157` |
| transformers | v5.0.0 | `08810b1e278938278c50153ee1edfd7a20a759da` |
| accelerate | v1.12.0 | `61ff83394592db1052be9e64ab46beb21d794d69` |
| accelerate | v1.11.0 | `9a81156b4b46943fa64d098701c48c98c5f20243` |
| accelerate | v1.10.1 | `623cc0ba588d192c77758939a6e340adf07edd4f` |
| accelerate | v1.10.0 | `5dcd16e78969a79c65f34b4abbaad7bb0bdc53b4` |
| accelerate | v1.9.0 | `5565412840d1f4c215fe089aee733337f3d57d56` |
| accelerate | v1.8.1 | `f5513f160069c7ed95c518ebf860758b09650f9f` |
| accelerate | v1.8.0 | `d2ced3734ea8c1e8c8c8380dac88680242da5fee` |
| accelerate | v1.7.0 | `9cb1a6b61c6dc64a05f444dadeb9cbd5fea607fc` |
| accelerate | v1.6.0 | `587bc68da4fad8242102fc2489397bfe39dc51de` |
| accelerate | v1.5.2 | `74e08e5205501826c0d4bae5abb7c25cb3da5e15` |
| accelerate | v1.5.1 | `5940bd1c7df34e14ff5d41e476a04e82f8944394` |
| accelerate | v1.5.0 | `d5ed28354bcfcb5adade88c7dd791b1a7aba5070` |
| accelerate | v1.4.0 | `b431d1f02733dfcb1668c7f3cffe1e2f25fb94e7` |
| accelerate | v1.3.0 | `d8f314c1d69a9b8d84a156ca86f77c167bdf384a` |
| accelerate | v1.2.1 | `e3cd1487ae5491550a89246e42080d6677c0f74b` |
| accelerate | v1.2.0 | `32afaa4b2b7fbd1b3a7a52ea956cf2cbf122ce4a` |
| accelerate | v1.1.1 | `cdde654039e6331b1dc9a6da7bea9f615d59eb1c` |
| accelerate | v1.1.0 | `d0e80e51b68a2d39741ee948a9800d8298c8c95d` |

表中版本是源码核查，不等于各版本真实安装与训练验收。当前硬件仅为下面的组合。

## 验证环境与命令

Python 3.12，Torch/torch_musa 2.9.0.post1，HF 5.16.1，Accelerate 1.12.0，ms-swift
4.5.3；Python 包位于 `/usr/local/lib/python3.12/site-packages`，adaptor 使用当前 src。
设备为 8×MTT S5000 80 GiB、驱动 3.3.5-server，通信后端 MCCL。设备检查时均空闲。

当前 worker `tests/accelerate_ddp_musa_smoke.py` 调用真实 Trainer builder 并将其返回值
传给 **真实 Accelerator.prepare_model**，再检查实际 DDP.gradient_as_bucket_view。
普通 512→512→512 FP32 网络，GELU/dropout=0.1，non-reentrant checkpoint；AdamW
foreach=False，StepLR，gradient accumulation=3（两次 no_sync、一次同步），6 次更新。
显式 False、direct handler 默认值、冻结参数不启用同时检查。

~~~bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src \
  python3 -m pytest tests/test_accelerate_ddp.py tests/test_patch_signatures.py \
  -q --disable-warnings -k 'not real'
~~~

153 passed、3 deselected、退出码 0；未选择真实设备用例不能算成该轮硬件通过。
包括工厂未知结构/元数据拒绝、真实参数声明、显式值保留、错误不重试、门控/绑定/撤销。
新增 smoke 的硬件状态见下文，不把本轮全部测试写成通过。

三次新进程 worker 分别运行 enabled、baseline 和 resumed。使用：

~~~bash
MUSA_VISIBLE_DEVICES=2,3 TORCH_DEVICE_BACKEND_AUTOLOAD=0 TRAINING_MUSA_ADAPTOR_AUTOLOAD=0 \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src \
  python3 -m torch.distributed.run --standalone --nproc-per-node=2 \
  tests/accelerate_ddp_musa_smoke.py --output /tmp/ddp-enabled
~~~

baseline 在相同命令增加 `--baseline` 并更换 output 目录；resumed 使用新进程增加
`--resume /tmp/ddp-enabled` 并更换 output。worker 第 3 步保存每 rank 的模型、optimizer、
scheduler、CPU/MUSA RNG；resumed 从第 3 步继续至第 6 步。所有 final 文件在 CPU 用
`torch.testing.assert_close(..., rtol=0, atol=0)` 比较完整嵌套状态。

双卡：三个 worker 退出码均 0；两个 rank 的 enabled/baseline 与 enabled/resumed
模型、AdamW、scheduler 和 CPU/MUSA RNG **逐值相同**。原始日志/状态在
`/tmp/qwen-ddp-20261029/final-{enabled,baseline,resumed}` 及对应 `.log`。

八卡：

~~~bash
TMA_RUN_INTEGRATION=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src \
  python3 -m pytest \
  'tests/test_accelerate_ddp.py::test_real_bucket_views_updates_and_new_process_resume[8]' \
  -q --disable-warnings
~~~

**退出码 1，恢复比较失败**，没有 skip/xfail 或放宽容差。三个阶段运行均正常完成；
八个 rank 的 enabled/baseline 逐值相同，但 enabled/resumed 的模型参数最大绝对差
7.45e-9，AdamW exp_avg 最大绝对差约 1.46e-11；CPU/MUSA RNG 相同。
首次报错字段为 layers.0.bias。状态保留在
`/tmp/pytest-of-root/pytest-10/test_real_bucket_views_updates0`，失败日志
`/tmp/qwen-ddp-20261029/eight-rank.log`。

独立对照随后证明：未启用补丁的八卡 baseline 第二次不间断执行与第一次逐值相同；
baseline 新进程恢复也出现同样的 7.45e-9 差异，且 **baseline 恢复与启用 bucket view 的
恢复完整状态逐值相同**（八个 rank 全部验证）。日志为 `eight-baseline-repeat.log` 和
`eight-baseline-resume.log`，对应状态目录同名去掉 `.log`。差异来自本栈原生恢复路径，
尚未定位到具体 kernel 或 collective，不能把 bucket 重建假设写成根因。

据此修正回归的独立预期：启用与禁用的不间断训练逐值比较，启用与禁用的新进程恢复
逐值比较，恢复后的 CPU/MUSA RNG 和 scheduler 仍要求与不间断结果逐值相同；双卡保留
完整恢复与不间断结果的逐值断言。所有比较仍为 `rtol=0, atol=0`，没有放宽数值容差。
旧断言要求该局部优化额外修复原生八卡恢复的 bitwise 行为，超出了其保持调用契约的
范围。原失败结果保留，新的测试通过也不意味着原生八卡已具有 bitwise 连续恢复能力。

修正参考基线后完整重跑：

~~~bash
TMA_RUN_INTEGRATION=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src \
  python3 -m pytest tests/test_accelerate_ddp.py -q --disable-warnings
~~~

**19 passed，退出码 0，242.03 秒**。包含 2/8 rank 各四个新进程作业（enabled、baseline、
enabled-resume、baseline-resume）；每 rank 的模型/optimizer/scheduler/RNG 完整状态按
上述参考关系逐值比较。最终日志 `/tmp/qwen-ddp-20261029/final-pytest.log`。
Ruff、Black 和文档检查通过，CLI list 已确认注册；未执行全仓重型回归。

## 性能证据与剩余验收

双卡单一 FP32 小网络，6 步中的前 2 步作为 warmup；记录 wall time，循环含同步、
前反向、optimizer、scheduler、checkpoint 重算。两次不同进程执行的 warm 样本较少：
cache/JIT、进程调度和初始通信成本不用于宣称训练提速。

| 路径 | 各 rank 训练阶段 peak allocated bytes |
|---|---:|
| baseline | 12,621,824 |
| bucket view | 11,641,856 |

此输入下减少 979,968 bytes，不能推广成所有模型或完整 SFT 显存比例。原来使用未经
预热的十步 event 时间及同进程载入模型权重的早期 smoke 已被更严格的本测试替代；
它们不是性能/恢复完成证据。

当时尚未完成：八卡原生恢复差异的具体根因定位，真实 ms-swift full SFT 与 LoRA 负路径，跨栈安装，
长序列/大模型峰值显存与稳定吞吐基准；完整训练 checkpoint 恢复不能由小网络结论代替。

同一参数化硬件入口随后在当前工作区再次执行 2/8 rank 回归，结果为 **2 passed，退出码
0，241.69 秒**；仍按本文的 enabled/baseline/resume 参考关系比较，没有把八卡原生恢复
相对不间断运行的微小差异改写成补丁修复。

另用当前 tiny Qwen3.5 fixture 通过真实 `torch.distributed.run` 启动 ms-swift 4.5.3
两卡 full SFT。禁用和启用两侧各完成两步，视觉梯度/更新审计通过；启用侧 callback
确认 `accelerate.ddp.gradient-as-bucket-view.musa` 已应用，禁用侧明确关闭该 ID，49 个
最终模型参数逐值相同。显式按 `LOCAL_RANK` 绑定 `device_map`，并在 worker 退出前恢复
当前 MUSA device 后销毁 process group；最近两侧 launcher 均退出码 0。对应临时目录为
`/tmp/swift-ddp-baseline4` 和 `/tmp/swift-ddp-enabled3`。

## 真实 Swift LoRA 负路径（同日续）

在上述栈新增 PEFT 0.20.0 的真实 LoRA 训练回归，使用
[同一个本地 Qwen3.5 图像 fixture](../../tests/swift_qwen35_fixture.py)，SDPA、BF16、
`target_modules=q_proj v_proj`、rank=8、默认 dropout=0.05，冻结基础模型，
gradient accumulation=2、两次 optimizer update。测试只在禁用侧关闭 DDP bucket-view
ID，其他兼容/视觉补丁、数据、seed 和训练配置相同。

[worker](../../tests/swift_qwen35_lora_ddp_smoke.py)通过真正的 SwiftSft/PEFT/Accelerate/DDP：
检查实际 DDP 对象的 `gradient_as_bucket_view=False`，不拿工厂 applied 状态代替运行行为；
每步检查 LoRA 梯度有限、至少一项非零且不为 bucket view，冻结参数无梯度；结束检查
仅 LoRA 参数更新、所有冻结参数逐值不变。每 rank 保存全部 53 个参数、optimizer 和
CPU/MUSA RNG，对 enabled/baseline 做 `rtol=0, atol=0` 全状态对照。

~~~bash
TMA_RUN_INTEGRATION=1 PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 python3 -m pytest tests/test_swift_qwen35_training.py \
  -k lora -q --junitxml=/tmp/swift-lora-final.xml
~~~

**2 passed、1 deselected，227.29 秒，退出码 0**：2/8 rank 分别运行 enabled/baseline，
全部 rank 的参数/optimizer/RNG 逐值相同；原始日志 `/tmp/swift-lora-final.log`，逐作业
日志与状态在 `/tmp/pytest-of-root/pytest-72/`。单卡 full SFT 未选择，不计入这轮结果。
另一次本轮完整 DDP 局部回归为 `tests/test_accelerate_ddp.py` **19 passed，241.89 秒**。

这些结果补齐当前 tiny fixture 的 LoRA 负路径；长序列/大模型显存和吞吐以及其他发行栈
仍未关闭。构造测试额外检查冻结参数模型实际
生成的 HF handler 保留 False；它不替代本节真实 LoRA 训练。

单卡 Swift full SFT 的 checkpoint round-trip 随后通过：完整 4 步、分段第 2 步保存、
新进程从 `checkpoint-2` 续训至第 4 步，固定 seed、gradient accumulation=2 和
gradient checkpointing=true；参数、optimizer、scheduler 与 CPU/MUSA/Python/NumPy RNG
逐值相同，测试为 **1 passed，156.92 秒**。随后增加两卡 full SFT 的同样三段流程，
逐 rank 比较参数、optimizer、scheduler、CPU/MUSA/Python/NumPy RNG 与 global step，
结果 **1 passed，189.92 秒**。该两卡验收关闭了 activation gradient checkpointing，
因为启用它会在当前 Swift/Transformers 栈的 DDP 重算阶段触发上游
`CheckpointError`（原始前向保存 29 个张量、重算保存 27 个）；这个独立限制仍保留，
不能据此宣称两卡 activation checkpoint 已兼容。大模型与跨发行栈仍待验收。
