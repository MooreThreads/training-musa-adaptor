# ASR 输入字典复用修复

原始 `AutomaticSpeechRecognitionPipelineTests.test_pipeline_assisted_generation` 先用 num_beams=1，
再用 num_beams=2 调用同一个音频字典。当前 ASR preprocess 原地 pop stride、raw/array、path、
sampling_rate，第一次调用后字典缺少必需字段，第二次在进入模型前抛 ValueError。
本轮冻结源码的修复前复跑确认该问题仍存在，不是 TorchCodec 或 MUSA 音频算子错误。

新增 `transformers.asr.preserve-input-dict`，目标为原生 ASR preprocess。仅对 plain dict 在生成器
开始迭代时做浅复制，随后 yield from 捕获的原方法；不复制音频数组或 tensor，不改 chunk、stride、
重采样、特征提取和生成参数。保留生成器返回值、send/close、惰性校验与原异常；非 dict 和 dict
子类保留原调用，预先替换或包装过的自定义 preprocess 不被本补丁再次包装。

## 源码与验证范围

固定 HF v5.15.1 / v5.16.1 / v5.17.0，commit 分别为
550d7b3834670483a4df436541272c055dc364bf、93c8b7b485963a10800c91f55304db6be211c2bd、
856157a2f3e9594954310df18fdccc31ffddebe9。三版 preprocess 签名均为
`(self, inputs, chunk_length_s=0, stride_length_s=None)`，都有五个字典 pop 调用。
函数体并不完全一致：较新版本加入 downmix 等逻辑，因此保留捕获的完整原生实现，门控只覆盖
已实测 Transformers 5.16.1 / torch_musa 2.7.1，不因签名相同而扩大到其它版本。

单元回归覆盖输入复用、引用身份、开始迭代前的调用方修改、部分消费后关闭、send/返回值、
异常传播、字典子类、自定义实现和版本拒绝。真实预处理使用本地 Wav2Vec2 CTC 小模型与原生
feature extractor，在 CPU 预处理路径验证 raw/array 两种字典、chunk/非 chunk、stride、元数据、
重复调用、部分消费和错误输入；8 次成功调用的特征与未包装方法对独立字典的结果逐位一致。
音频原数组和调用方字段保持不变。真实 Whisper 原用例在 MUSA 上继续执行完整前向/生成。

## 原始节点仍失败的原因

修复后的原始节点不再发生字典缺字段错误，第二次模型调用也完成，但仍以
`AssertionError: TypeError not raised` 失败。当前原生 GenerationConfig.get_generation_mode
在 assistant_model 配合 beam_search 时发出警告并保留 beam_search，而不是抛 TypeError；
修复后日志确实包含该警告。本补丁没有修改生成模式、警告或异常，不能为旧断言制造 TypeError。
因此原始节点继续记 failed，不将输入所有权修复等同于该节点全部关闭。

同期 torchvision 视频节点也仍失败：当前 read_video_torchvision 显式请求 `output_format="TCHW"`，
返回 (243,3,360,640)，原测试期待 (243,360,640,3)。本轮只保留复现及源码证据，没有擅自转置结果
或把布局差异归为 MUSA kernel 缺失；该项还需对照上游各后端与调用方契约。

## 证据

相邻报告 `development/20261012-asr-input/`：`before/` 和 `after/` 保存冻结源码、原始 pytest 日志、
JUnit 和补丁事件；`source-audit.json` 保存多版本签名、pop 位置、函数源码与哈希。
`contracts.log` 为首轮单元/签名 120 passed；`native-contracts.log` 为加入真实预处理后的专项
14 passed（两组有重叠，不相加）；最终联合回归另记。原始测试、断言及第三方安装源码均未修改。

最终联合回归（专项、签名、逐 ID 台账）527 passed；quick-check、mypy 80 个源文件及 git diff --check 通过。源码指纹和结果见同目录 final-result.json。原始节点的 failed 状态保留，本轮改动未提交。

## torchvision 视频布局的后续核查

该视频节点的形状差异是当前上游实现与旧断言/返回说明的不一致，不是本轮观察到的解码数据错误。
上游提交 `f690a2a1e09e8a8c7b04cc050ef24838c609060b` 明确将 torchvision 解码从 THWC NumPy
改为 TCHW Torch tensor，并去掉返回前的 numpy 转换；但 docstring 的形状说明仍沿用 THWC。
固定 v5.15.1 / v5.16.1 / v5.17.0 都显式请求 `output_format="TCHW"`。
下游 BaseVideoProcessor._prepare_input_videos 会推断通道位置，并将输入统一为通道优先布局。

使用原测试缓存视频 `raushan-testing-hf/videos-test/sample_demo_1.mp4`，抽取索引
[0,60,120,180] 四帧：torchvision 为 (4,3,360,640)，PyAV 为 (4,360,640,3)。
仅在独立比较中对齐轴后，RGB 字节逐位相同；核对的 metadata 字段为帧索引、总帧数、宽和高，
这些字段一致，未将该断言扩大为所有 metadata 属性均已逐项比较。

VideoMAEVideoProcessor 将两份解码结果分别 resize/crop 至 32×32，输出 pixel_values 均为
(1,4,3,32,32)。CPU 上两后端输出逐位相同，MUSA 上两后端输出也逐位相同；另作 CPU/MUSA
比较，最大绝对误差为 5.960464477539063e-8，通过预先指定的 atol=rtol=1e-5。
两个独立验证程序均退出码 0。没有修改生产返回布局、原测试形状断言或新增 skip。

修复归属：上游应统一 torchvision/torchcodec 后端的文档、类型/布局说明及对应测试，不能仅为
旧 THWC 断言将 MUSA 适配器改成另一套视频返回约定。原节点仍 failed；本轮只验证该视频四帧和
单视频预处理，不代表全部帧/codec、混合布局 batch、视频模型前向或训练均已验收。

证据在相邻报告 `development/20261012-video-layout/`：`source-audit.json` 保存三版函数源码和
固定 commit/哈希；`probe.py/log`、`result.json` 为后端字节及处理器比较；`cross_device.py`、
`cross-device.log`、`cross-device-result.json` 为跨设备数值比较。该轮未新增生产补丁。
