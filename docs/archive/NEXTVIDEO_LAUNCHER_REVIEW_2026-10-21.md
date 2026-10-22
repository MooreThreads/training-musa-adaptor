# 12 个 ms-swift 启动脚本检查与整理

范围：[NeXTVideo 示例](../../examples/ms_swift/README.md)中的全部 12 个 `run_*.sh`，
以及文本预处理器。保留独立启动脚本、既有 Trainer/Megatron 入口和上一轮 CLI cleanup patch；
不新增共享训练 runner，不重新引入已移除的 Dynamo 禁用开关。

## 修复的问题

| 问题 | 处理 |
|---|---|
| 六个旧文本脚本过度压缩；追加 CLI 参数被忽略 | 展开命令数组，全部脚本通过 `cmd+=("$@")` 透传参数 |
| 六个旧文本脚本没有 CHECK_ONLY，设置该变量仍可能开始训练 | 统一只准备数据后退出；DRY_RUN/CHECK_ONLY 只接受 0/1，且互斥 |
| 35B / 32B DPO 定义 MAX_STEPS 但始终按 1 epoch 运行 | 正数设置 train_iters 和 lr_decay_iters；-1 保留 epoch 路径 |
| 35B / 32B 视频 SFT 的短程配置只设置 train_iters | 同时设置 lr_decay_iters，避免训练预算和学习率周期分离 |
| 相对模型、数据、reference、Python 路径在 cd 后失效 | 在切换目录前解析；Python 路径保留虚拟环境的符号链接 |
| 文本数据根和缓存根仍指向作者目录，三个路径不能覆盖全部脚本 | 文本 DATA_ROOT 缺省使用 DATASET_ROOT；指定 RUN_DIR 且未另设 RUN_ROOT 时缓存跟随该运行目录 |
| worker/并行/batch 校验缺失或晚于数据转换；部分脚本限制 DP=1 | 全部提前检查正整数、worker 数及端口；Megatron 按 TP×PP 和 micro batch×DP 整除关系检查 |
| reference model 的相对路径解析过晚，部分 DPO 脚本只能用 policy 路径 | 全部 DPO 支持 REF_MODEL_DIR，并在准备数据前检查 config.json |
| DPO 空 rejected 或非字典 response 导致异常，部分脚本保留相同回答 | 拒绝无效或相同的 chosen/rejected，按有效对数量截取；输出统一 UTF-8 |

## 保留的默认配置

以修改前的 12 份工作区脚本为基线，用同一批本地模型与数据分别执行 dry-run，对比完整训练参数：
模型类型、模板、BF16、并行、batch、学习率、offload、fusion/overlap、冻结、保存等原有参数值一致。
只有 9B 文本 CPT/DPO 将 Transformers `TrainingArguments` 原有默认的 **3 epochs** 显式写入命令；
其他任务继续默认 1 epoch。正的 MAX_STEPS 优先，Megatron 不同时传入 num_train_epochs。
统一提供常用环境变量入口，环境变量或追加 CLI 参数造成的主动覆盖不属于默认配置比较。

`DATA_ROOT` 仍可显式覆盖文本数据根；PT_SOURCE/DPO_SOURCE 优先指定源文件。
RUN_ROOT/HF_HOME 等显式缓存设置保留。新环境只填 MODEL_DIR、DATASET_ROOT、RUN_DIR 即可；
需跨运行复用编译/模型缓存时，可设置共同的 RUN_ROOT。
新增 PYTHONUNBUFFERED=1，使被 tee 捕获的 Python 输出及时显示；文本脚本默认 OMP 线程预算为 1，允许环境覆盖。

默认数据比较：四份 SFT 的 32 条输入、四份 CPT 的 256 条输入与 Qwen3.8 DPO 的 256 对保持一致。
旧 9B、32B、35B DPO 的前 256 对中各有 **2 对 chosen/rejected 完全相同**；现在先过滤再补足
256 个有效对，因此这三份 DPO 的切片及最终步数可能变化，不宣称训练输入逐字不变。

## 验证

- 修改前，12 个相对路径/三个路径配置用例均复现失败。
- [启动脚本测试](../../tests/test_nextvideo_launchers.py)：**73 passed**。
  覆盖全部脚本的路径/参数透传、9 个 Megatron 脚本的步数与 DP/batch、8 个文本脚本的 CHECK_ONLY、
  非法控制参数、DPO 无效样本与 reference 路径，以及两个后端经 tee 后保留失败退出码。
- 全部 12 个脚本使用现有真实本地模型配置和原始数据完成 dry-run，默认训练参数已与基线逐项比较。
- `bash -n` 覆盖 12 个脚本，6 段内嵌 Python 经 AST 解析；quick-check 和文档检查通过。

证据在 `/tmp/tma-twelve-launchers-gljbdi6r/`：`before.xml`、`final.xml`、
`command-comparison.json`、`data-comparison.json` 及逐脚本 dry-run 日志。
本轮验证脚本与预处理契约，**没有启动模型训练、测吞吐或重新验收新的并行拓扑**。
既有暂存内容未改写，其他模块的未提交工作保持不变。
