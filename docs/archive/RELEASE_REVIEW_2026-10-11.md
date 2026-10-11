# 发布结构与文档审查

日期：2026-10-11。基线：`8b680d1`。范围：项目结构、公开入口、补丁注册、文档、示例和发布产物。
当前使用方法见[文档导航](../README.md)，本记录保存本次变更的验证边界。

## 结论与处理

| 问题 | 处理 |
|---|---|
| 用户入口混入逐轮修复和机器操作记录 | 重写中英文 README，按配置、架构、框架使用、排障、测试和发布分篇；90 份原有日期记录及两份旧 SOP 集中归档 |
| 引擎机制散在包根，声明与运行状态混在一起 | 集中到 `_engine/`，将补丁声明放入 `patch.py`，生命周期与绑定保留在 `registry.py` |
| Torch 实现分散，suite 不易发现 | 9 个模块集中到 `patches/torch/`；新增 CLI suite 列举和筛选；保留 `torch_ops` 配置名及所有成员归属 |
| 自动加载和 apply 的说明与行为不一致 | 明确 AUTOLOAD 默认关闭，apply 主动导入目标但仍按正常配置调度 |
| 贡献示例允许额外参数，与实际签名不一致 | 按现有 RMSNorm 的固定签名修正示例 |
| 两个局部测试硬编码过期的整个 suite 清单 | 未修改 HEAD 上分别复现；改为检查各自补丁注册契约，全局唯一归属由 test_ledger 集中验证 |
| 启动示例使用占位路径与固定解释器 | 必填路径、目录和文件在启动前校验；输入目录规范化；支持 PYTHON_BIN |
| 增量 build 缓存把旧引擎文件装入 wheel | 使用隔离源码构建并核对全部文件；发布指南明确干净构建要求 |
| 文档缺少持续检查 | quick-check / lint 接入离线本地链接、锚点和现行 Python / TOML 示例语法检查 |

`platform` 中的 bool 排序 Hook 仍承担导入前设备准备。Megatron 所有权下的 torch / TE
调用点也保留原 suite。目录归类没有重定义 ONLY / DISABLE 的范围，且没有新增配置别名层。
公开包根 API 保持；外部脚本若使用旧私有 `_config / _compat / _imports / _errors` 或
Torch 模块路径，需要按[架构地图](../design.md)迁移。

## 保持的契约

- 266 个补丁的完整声明、顺序和 suite 映射与基线逐项相同，包括 ID、目标、门控、前置和维护字段。
- 58 个补丁实现模块在去除导入位置与 docstring 后，AST 与基线一致。
- 引擎拆分前后的声明、生命周期和回滚函数体经相同 AST 对照一致。
- 不调整数值算法、上游调用契约、版本门控、默认开关或实现选择顺序。
- 唯一配置输出文案变化是移除 ONLY 优先规则中的历史项目措辞，优先级本身不变。

## 验证环境

Python 3.10.12；torch 2.7.1；torch_musa 发行元数据 2.7.1，运行时版本 `2.7.1+1569808`；
torchada 0.1.86；Transformers 5.16.1；Megatron-Core 0.16.1；
Transformer Engine 2.0.0+651a47b7；DeepSpeed 0.19.7；MATE 0.2.6；Triton 3.2.0。
可见设备为 8 × MTT S5000。源码测试导入本 checkout，wheel 检查导入临时环境中的实际安装路径。

## 检查结果

| 检查 | 结果 |
|---|---|
| 最终公共机制、CLI、suite 与签名专项 | 628 passed，退出 0 |
| 全量 `python3 -m pytest tests -q` | 2461 passed、21 skipped、3 failed，退出 1，1318.31 秒；三项测试问题见下文 |
| 三项失败修复后的 `python3 -m pytest tests --lf --last-failed-no-failures=none -q` | 3 passed，退出 0 |
| `python3 -m pytest tests/test_moe.py -q` | 38 passed、无跳过，退出 0；包含 Core 0.17 permute / unpermute 参数与前置契约 |
| ruff / black / isort / mypy | 通过；mypy 检查 77 个 source files |
| 离线文档检查 | 107 份 Markdown 的本地链接 / 锚点与 8 个现行 Python / TOML 示例通过 |
| 文档、TOML 配置、CLI、launcher | 本地链接和锚点、现行示例语法、默认与样例配置解析、runner --help、shell 语法和缺输入拒绝通过 |
| README 快速上手 | 从仓库外运行实际安装的 wheel，保持文档中的 torch-first 导入顺序，MUSA BF16 RMSNorm 前反向通过，无模型下载 |
| 干净 wheel | 80 个运行文件的集合与字节内容均与最终源码一致，无旧模块残留；entry point、无副作用导入、显式生命周期、真实 torch 自动入口、默认关闭和总开关通过 |

全量测试启动后完成了两处 suite 断言修正和一个回滚测试的内部导入路径修正；该次收集的旧测试
仍记录为失败，随后按原失败 node ID 复验通过。没有用跳过或放宽数值断言掩盖失败。
新增的 suite / bootstrap 用例在上述专项运行中通过；不同运行的通过数有重叠，不能相加当作新覆盖数。

全量跳过范围：4 项需要 MEGATRON_LM_PATH 的退出策略检查，1 项需显式开启的多 rank 控制通信，
3 项受当前 torch_musa 版本限制的 TE 图接口检查，8 项缺少真实 Bridge 导入环境的检查，
以及需显式开启的 RoPE 2 项、SSM 1 项、TE norm 2 项集成检查。

本次没有重新开展大型完整训练、收敛、checkpoint 恢复或性能基准，不提升这些历史验收状态。
门控未修改，因此没有将源码布局重组宣称为新增上游版本兼容。
