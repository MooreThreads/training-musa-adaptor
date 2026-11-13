# Bridge patch series as monkey patches

- `v0.5.1` / `5cb3444c43f7499cf3872b2d46870cf8bc2e00ce`: 4 matching target bodies; 12 differing or missing. Excluded unless v0.6.2; no compatibility claim for other releases.
- `v0.6.0` / `51885cf132b2814188b6855c25a8588254274c2a`: 15 matching target bodies; 1 differing or missing. Excluded unless v0.6.2; no compatibility claim for other releases.
- `v0.6.2` / `c0e164ed2aedac4ad1c877780e2564a19d5d54ec`: 16 matching target bodies; 0 differing or missing. Excluded unless v0.6.2; no compatibility claim for other releases.

## Source-checked function targets

- `megatron.bridge.muon.model_provider.model-provider.provide-distributed-model` → `models/model_provider:ModelProviderMixin.provide_distributed_model`
- `megatron.bridge.muon.model_provider.get-model` → `models/model_provider:get_model`
- `megatron.bridge.muon.config.checkpoint-config.finalize` → `training/config:CheckpointConfig.finalize`
- `megatron.bridge.muon.config.container.validate` → `training/config:ConfigContainer.validate`
- `megatron.bridge.muon.config.validate-and-sync-distributed-optimizer-settings` → `training/config:_validate_and_sync_distributed_optimizer_settings`
- `megatron.bridge.muon.optim.setup-optimizer` → `training/optim:setup_optimizer`
- `megatron.bridge.muon.optim.optimizer-state-is-fp32-adam` → `training/optim:_optimizer_state_is_fp32_adam`
- `megatron.bridge.muon.optim.memory-efficient-fp32-optimizer-state-loading` → `training/optim:memory_efficient_fp32_optimizer_state_loading`
- `megatron.bridge.muon.checkpointing.save-checkpoint` → `training/checkpointing:save_checkpoint`
- `megatron.bridge.muon.checkpointing.load-checkpoint-from-path` → `training/checkpointing:_load_checkpoint_from_path`
- `megatron.bridge.muon.comm_overlap.config.setup` → `training/comm_overlap:CommOverlapConfig.setup`
- `megatron.bridge.muon.setup.setup` → `training/setup:setup`
- `megatron.bridge.muon.setup.build-distributed-model` → `training/setup:_build_distributed_model`
- `megatron.bridge.muon.train.train` → `training/train:train`
- `megatron.bridge.muon.train.force-param-sync` → `training/train:force_param_sync`
- `megatron.bridge.muon.train.save-checkpoint-and-time` → `training/train:save_checkpoint_and_time`

## 实现与使用

迁移工作区 `patch/0001`、`0002`、`0003` 的行为，参考提交分别为
`07bab8fdf`、`ddabb9419`、`e89277e13`；基线是 `v0.6.2`。
普通函数体以 AttrPatch 替换，依赖在调用时从上游模块解析；不读取外部 patch 文件，
不在运行时生成源码，不更改 Bridge 文件。保留原默认对象、参数声明和注解。
两个模型构建入口按原 patch 增加 layer-wise 关键字参数。

所有条目加入 `megatron_bridge` suite，沿用原有自动激活和 ONLY/DISABLE 配置。
完整 ID 见[台账](PATCH_LEDGER.md)。同模块前置补丁用 `requires` 显式声明；
跨模块共同构成训练功能，使用时需启用整个 suite，不能只启用 optimizer 入口。

- 0001：Bridge 执行前补充缺失的 `typing.Self`，保留第三方已有值并支持撤销。
  Python 3.12 上主动拒绝，因为标准库已有该类型。本轮未验证 Python 3.10 完整训练栈。
- 0002：CheckpointConfig 不再独立拒绝 memory-efficient reshard，
  ConfigContainer 根据 `dist.use_gloo_process_groups` 执行交叉校验。
- 0003：增加 optimizer dataclass 字段，归一化 dist_* 名称，贯通模型/DDP layout、
  optimizer factory、融合权重及 FP32 master 标记、保存恢复、comm overlap 和训练同步。
  ConfigContainer 的 dataclass 字段和类型注解随替换的 OptimizerConfig 更新并可撤销。
- DDP 旧接口 shim 保留原 patch 的临时替换策略，并在 finally 中恢复原 staticmethod
  descriptor；多线程同时构建模型不属于该 shim 的验收范围。

版本范围限定发行线 `megatron-bridge >=0.6.2,<0.6.3`：下界为已审计 v0.6.2，上界
`<0.6.3` 是未核查后续版本的保守边界，不是宣称 0.6.3 已证实不兼容；精确构建与
源码漂移由函数摘要探针裁决。v0.6.0 有一处目标函数体不同，不复用当前实现。
本地源码 fork 缺失发行元数据时还会检查函数摘要；已应用源 patch 的函数主动拒绝，
不重复叠加。对部分打补丁或其他 fork，必须查看 report 中各条目的实际状态。

容器中原有安装元数据是 Bridge 0.4.2，仅设置 0.6.2 的 PYTHONPATH 不会改变版本门控。
使用原始 0.6.2 源码时，应在训练环境中先让安装元数据与源码一致，例如在对应源码目录执行：

```bash
python -m pip install --no-deps -e .
```

初次 smoke 在临时原始 0.6.2 源码副本旁提供对应的本地发行元数据。
随后已按用户要求将容器切换为当前 adaptor 和 Bridge 的 editable 安装，并撤销 Bridge
工作树中的物理 patch。Bridge 安装元数据为 `0.6.2+e89277e13`；源码内容与原始 v0.6.2 一致，
本地版本后缀来自保留的 Git HEAD，不表示物理 patch 仍在源码中。

## 验证环境与边界

`yl_megatron_bridge_sft`：Python 3.12.13、torch/torch_musa 2.9.0.post1，
Core 源码 `/home/Megatron-LM` revision `5be9626709af2722333bf54797c954c09edeada3`。
Bridge 原始 v0.6.2 的临时目录 `/tmp/tma-bridge-pristine` 与用户源码分离。
Core 核对了当前 fork 的 emerging optimizer registry、layer-wise layout、Muon 参数标记
及混合精度 wrapper；其他 Core 发行线未验证，不能据 Bridge gate 推断 Core 全版本支持。

真实源码 smoke 入口：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH=src:/tmp/tma-bridge-pristine/src:/home/Megatron-LM OMP_NUM_THREADS=1 \
python tests/bridge_muon_smoke.py
```

该脚本检查 20 个 AttrPatch 全部 applied、新 dataclass/YAML 字段、优化器归一化、
checkpoint 独立校验、FP32 Adam state 判断、参数同步、真实签名及 uninstall。
在容器默认 root 身份执行；以 UID 1000 执行时，MUSA 初始化权限导致上游导入失败，
不能用该次失败判断补丁行为。

单元测试覆盖别名/DDP-only 归一化、非法配置、版本边界与 vendor 后缀、
Self 所有权、源码漂移拒绝、真实调用签名、融合权重/master 标记及 DDP 异常恢复。
初次验收未覆盖真实多 rank 更新和恢复；后续 Adam 运行记录见文末。
Muon 的多 rank 优化器更新、checkpoint 新进程续训、数值/梯度及吞吐仍未验收。

本轮结果（2026-11-11）：

- `tests/test_bridge_muon.py`：21 passed；覆盖 nested FP32 loader 分派/异常恢复及 checkpoint optimizer/state 树检测。
- Bridge 既有测试、suite 和 ledger 回归：766 passed、13 skipped、1 failed。
  唯一失败是基线台账缺少 8 个既有 ID（7 个 modelopt-optional 及
  `mcore_bridge.qwen35.mrope-rope-fusion`），本轮新增 ID 均已登记。
  skip 是既有真实框架/设备测试未提供其要求的环境变量，不能算设备验收。
- 本轮文件 Ruff、Black、isort 检查通过；文档链接及示例检查通过。
  全库 quick-check 被基线 `tests/test_modelopt_optional.py` 的 unused `types` import 阻止；
  独立全库 isort 检查还发现基线 `modelopt_optional.py` 的 import 排序问题。
  未修改这些无关文件。

## 2026-11-11 保存入口回归修复

运行 `outputs/megatron_bridge_sft/logs/20261111-185408/run-node0.log`：
配置为 `async_save=true`、`async_strategy=mcore`、`ckpt_format=torch_dist`（768–776 行）。
9003 行完成 20/20 步，9004–9019 行首次记录最终保存失败：
`muon_checkpointing.save_checkpoint()` 在入口无条件导入 `FileSystemWriterAsync`，
但上游仅在可选 NVRX 导入成功时定义该名字。8 个 rank 同因失败；精确错误字符串共
40 行（16 条错误头、16 条 traceback 终点、8 条 rank 终点），并非 40 个独立故障。

根因是函数移植将分支内才会使用的可选全局符号提前导入；之前 import/config smoke
没有执行保存函数，未覆盖该缺陷。`FileSystemWriterAsync` 和 `save_state_dict_async_plan`
现只在 `fsdp_dtensor && async_save && HAVE_NVRX` 分支导入。审计其余移植函数后，
对 `train()` 的 `OptimizerCudaGraphWrapper`、`PagedStashRunner` 同样恢复原条件边界；
`correct_amax_history_if_needed` 上游已有 None fallback，无需调整。

新增 `tests/bridge_checkpoint_save_smoke.py`：使用容器 editable 安装的实际 Bridge
和 adaptor，修改前复现同一个 ImportError，修改后覆盖 torch_dist/mcore 缺 NVRX、
FSDP 缺 NVRX fallback、FSDP 有 NVRX 三种分派，以及缺可选类型时的训练函数入口。
保存后端用异常哨兵拦截，未创建异步 worker、未执行 collective 或多 rank checkpoint
写盘恢复；NVRX 正向分支使用测试替身，不代表真实 NVRX 已安装或可用。
定向单元测试 21 passed。当前容器为 editable 安装，新进程直接读取修复，无需重装。

后续原工作区运行 `20261111-194201`：Adam 从第 10 步 checkpoint 恢复，完成第 20 步并保存成功。
`20261111-203222`：Adam 从 HF 权重训练 20 步，第 10、20 步均保存成功。
这些日志位于外部工作区 `outputs/megatron_bridge_sft/logs/`，不随仓库分发；
不据此扩展为 Muon 验收，也未验证新生成 checkpoint 的新进程恢复或补丁数值等价。
