# 单设备加载 metadata 的公共导入边界

原始 Higgs、PE Video、Xcodec、SeamlessM4T CPU-offload 节点在 framework-first 导入时，
modeling_utils 可能早于 Torch 自动激活进入初始化，标准 metadata 补丁保持 pending。
Qwen4 专用别名边界也不会在这些模型的调用链上触发，成功加载后缺失 hf_device_map。

新增 `transformers.loading.single-device-map-layers-boundary`，在已完成的 modeling_layers 模块中，
通过其真实 PreTrainedModel 别名应用已有 replace_finalize_device_map。保持 staticmethod、相同
工厂的防重复标记、正常 AttrPatch 所有权和撤销；不修改引擎、不扫描所有模块、不强制导入框架。
仅在原 finalizer 成功后发布真实解析的非空单个非disk设备映射；不覆盖既有 metadata，也不添加
不必要的 hooks 或伪造混合放置。旧 ID 保留，ONLY 各边界可以独立选择。

固定 HF v5.15.1/v5.16.0/v5.16.1/v5.17.0 均有 modeling_layers→modeling_utils.PreTrainedModel
真实导入。四版 source SHA256、commit 和 import 语句记录在相邻报告
`development/20261012-loading-boundary/source-audit.json`。finalizer 多版本核对沿用
[既有审计](TRANSFORMERS_MUSA_OFFLOAD_ANALYSIS_2026-10-08.md)，门控仍是 HF5.16.1/MUSA2.7.1。

## 真实原入口结果

冻结源码执行原始 Higgs test_cpu_offload：新 ID applied（trigger=import），旧 metadata 与
Qwen4 ID 均 pending。错误从缺少 hf_device_map 变为真实映射未包含 GPU 0 的断言。
随后 PE Video Encoder、Xcodec、SeamlessM4T Speech 三节点也越过原 metadata 缺失点，仍未
满足原始混合放置断言。四项均保留 failed；metadata 修复不意味着预算或 offload 验收全部通过。
Higgs 原预算不足的精确证据见[先前分析](TRANSFORMERS_MUSA_HIGGS_OFFLOAD_AUDIT_2026-10-10.md)，
不能据 Higgs 尺寸推导另外三种模型预算也以相同原因不足。

## 契约验证

扩展原有门控测试覆盖新 ID，三个 alias 同指一类时只包装一次，卸载恢复原 staticmethod。
既有单设备加载回归（含真实设备程序）37 passed。另行 ONLY 新边界 + CUDA 兼容层，真实 Bert
CPU/MUSA/整数/auto-CPU 四种映射、保存重载和混合CPU/MUSA dispatch 的映射/参数位置/输出检查通过。
首次独立 smoke 最后仍固定断言旧 ID applied，因此进程失败；已把期望 ID 做为显式参数，要求
新 ID applied，所有数值、权重和放置断言保持不变后重跑。首轮失败日志保留，不当作完整通过。

证据：相邻报告 `development/20261012-loading-boundary/` 下 `higgs/`、`other/` 为冻结原节点，
`contracts.log`、`independent.log` 与 `independent-final.log` 为契约和独立加载检查。
本轮不承诺任意模型/任意导入顺序均覆盖；未经过 modeling_layers 的路径仍需独立验证。

最终加载与台账联合回归448 passed，代码lint/black/isort和git diff --check通过；全仓文档检查仍因并行新增的docs/README.md链接目标缺失失败。本轮未提交，整体目标未完成。

## Xcodec / PE Video 原预算的进一步核查

在原 `test_cpu_offload` 入口，仅包装实际被 modeling_utils 调用的 `_get_device_map` 记录输入/返回值，
不改变参数或返回映射；两项原测试仍 failed。记录真实模块与 buffer 尺寸后得到：

| 模型 | 总大小（字节） | 首个 GPU 预算 | 最大 no-split 模块 | 模块大小 | 超出预算 |
|---|---:|---:|---|---:|---:|
| XcodecModel | 3,639,748 | 2,547,823 | quantizer / XcodecResidualVectorQuantization | 3,170,328 | 622,505 |
| PeVideoEncoder | 849,392 | 594,574 | embedder.vision_model / TimmWrapperForImageClassification | 752,944 | 158,370 |

两者原始 CPU 预算分别是模型大小的两倍，实际映射均为 {"": "cpu"}。测试的首个 GPU 预算为
模型大小的70%，在该次断言失败后没有继续验证后续比例，不能声称所有比例都已复跑。
即使暂不考虑其它驻留权重，最大不可拆分模块本身也放不进这一 GPU 预算。HF 分配契约还要求
为 offload 后待执行的最大层保留空间，因此不能把全 CPU 映射简单归因于贪心顺序，也不能强迫
已有 BFS fallback 塞入一个小层来伪造“包含 GPU”的结果。

修复归属：上游测试需要满足实际 no-split 层及临时执行需求的预算；生产侧保持调用者预算。
若要降低真实显存需求，应独立证明 quantizer/timm 模块可以拆分及其参数、buffer、直接方法访问、
hooks、数值和内存契约，不能仅删除 _no_split_modules。本轮没有修改预算或模型声明，也没有
新增分配 workaround。单设备 metadata 的上一轮修复有效，但这两项原测试仍未通过。

证据在相邻报告 `development/20261012-offload-budgets/`：budget_probe.py、probe.log、report.xml、
result.json 和 conclusion.json。该观察程序复用先前 Higgs 的实际调用绑定方法，pytest退出码1，
2 failed；它是诊断运行，不冒充新的冻结生产回归。整体目标仍未完成。

## 原始 pipeline device_map 冲突用例恢复

后续冻结复跑 `PipelineUtilsTest.test_pipeline_no_device`，现为 **1 passed**。该测试依次验证
手动搬移模型、device_map加载模型保留设备，以及同时给已有device_map模型指定pipeline device
应抛ValueError。新modeling_layers边界applied，原metadata和Qwen4边界仍pending；发布真实
hf_device_map后，Pipeline原生冲突检查恢复工作。没有改写Pipeline检查或测试断言。
证据在相邻报告 `development/20261012-pipeline-common/current/`。这是一项真实原始节点通过，
不同于前述预算不足的offload节点；不能因这些offload节点仍失败而忽略metadata修复的实际效果。

## GPTBigCode 磁盘用例与 buffer 计数的新缺口

当前冻结复跑 MQA/MHA × bin/safetensors 四个原始节点：**1 passed、3 failed、0 skipped**。
新 metadata 边界使 `GPTBigCodeMHAModelTest.test_disk_offload_safetensors` 通过；MQA 两项仍拒绝
全disk，MHA bin仍在“应抛ValueError”的阶段失败。但不能仅把后者归为旧断言，进一步观察发现
任务头模型存在实际buffer预算问题。

原调用绑定处只记录 `_get_device_map`，不改输入/结果，主要观察如下：

| 对象/预算阶段 | 总大小 | 每设备预算 | 返回映射 |
|---|---:|---:|---|
| MQA GPTBigCodeModel，70% | 382,248 | 267,573 | 全disk |
| MHA GPTBigCodeModel，50% | 394,920 | 197,460 | 全disk |
| MHA GPTBigCodeModel，70% | 394,920 | 276,444 | wte在GPU0，其余主要在disk |
| MHA GPTBigCodeForCausalLM，50% | 394,920 | 197,460 | 全GPU0 |
| MHA GPTBigCodeForCausalLM，70% | 394,920 | 276,444 | 全GPU0 |

独立真实加载复现最后一种任务头结构的50%预算：显式max_memory={0:197460,cpu:197460}，
实际hf_device_map={"":0}，参数和buffer逻辑字节共394,920全在musa:0。非持久buffer
transformer.bias本身262,144字节，已大于GPU预算，无须依赖allocator峰值估算即可确认违反预算。
该probe使用safetensors，说明并非仅bin序列化路径导致。

源码线索：GPTBigCodeModel在根部注册512×512 bool causal-mask buffer。HF分配器初始化队列
包含根buffer，但递归拆分子模块时使用直接parameters+children，未加入直接buffers；当前
Accelerate分配器也有类似写法。因此裸主干与嵌在任务头内的主干会出现不同的buffer处理。
目前这是已复现的实际分配计数缺口，**尚未修复**；不能把所有GPTBigCode剩余失败归为无效预算，
也不能通过删除buffer、扩大预算、伪造映射或复用同样漏计的planner宣布修复。

下一步需建立不依赖GPTBigCode名称的最小buffer分配反例，并验证替代规划如何处理递归buffer、
no-split、ties、offload_buffers以及实际驻留/临时执行空间，保留显式device_map与量化策略。
仅补一个“应抛错”的检查不足以证明能找到合法映射；本轮未增加生产planner旁路。

证据在相邻报告 `development/20261012-bigcode-offload/`：current/保存四原节点，budget_probe.py、
budget.log、budgets.json记录原分配调用，footprint.py/log、footprint.json记录真实加载后的设备和
字节。footprint程序退出码0表示诊断完成，不表示预算检查通过。观察运行3节点为1passed/2failed，
不与冻结四节点重复累计。整体目标继续开放。

## buffer 规划最小反例与候选评估

进一步用普通nn.Module构造最小反例：嵌套Block含一个8×8 FP32 Linear权重（256字节）和一个
1024元素FP32非持久buffer（4096字节），GPU预算512、CPU预算100000。HF与Accelerate原生
planner均只返回block.proj→GPU0，dispatch后buffer也在MUSA，实际GPU逻辑字节为4352。
这证明问题不依赖GPTBigCode名字或其特定权重。显式诊断映射额外给block.state→CPU后，
实际GPU字节为256；该手工映射仅作反例，不作为通用生产修复。

评估了不修改原模型、不复制tensor的只读结构视图：复用原参数/buffer引用，仅让规划遍历看到
嵌套直接buffer。首版放入参数迭代会改变顺序并过度转为全CPU，未采用。改为保留原参数/子模块/
buffer顺序后，两种planner在无no-split时返回GPU权重+CPUbuffer；指定Block为no-split时整块
留CPU。四组均满足实际GPU预算、原参数/buffer身份不变，并通过真实前向参考比较。

但最小反例通过不足以发布。隔离进程将该候选接入两个planner后，GPTBigCode MHA原bin测试
仍failed，safetensors测试passed。真实50%预算加载又发现：返回映射将transformer.bias标为disk，
实际非持久buffer留在CPU。GPU驻留132776字节已小于197460预算，但CPU驻留262144字节仍超出
同样的197460预算。因此这只是将漏计问题转移了位置，不能宣布预算契约已修复。

当前候选**未纳入training-musa-adaptor生产代码**。后续须联合处理buffer遍历、非持久buffer不能
仅按checkpoint文件卸载的事实、dispatch实际执行位置、CPU/GPU预算及临时层回迁空间；并覆盖
共享buffer、ties、no-split、offload_buffers、自定义模块遍历和失败清理。不能删除buffer或增加
预算来使原测试变绿，也不能把简单映射/驻留检查当成完整可行规划算法。

证据在相邻报告 `development/20261012-buffer-planner/`：probe.py/log、result.json为原生反例；
view_probe.py与view_children.py及对应结果记录两版候选；candidate.py/candidate_hook.py仅用于
诊断进程，candidate-model.log记录1passed/1failed；candidate_footprint.py/log/json记录实际
CPU预算越界。诊断程序退出码0仅表示观测完成，所有原始失败状态保留，整体目标仍开放。

后续已采用更小的原生初始化队列补齐方案，加入非持久buffer不可行预算拒绝与bool实际字节计数；生产验收及仍未关闭的范围见[buffer规划修复](TRANSFORMERS_MUSA_BUFFER_PLANNING_2026-10-12.md)。以上候选失败记录保留，不混作最终结果。
