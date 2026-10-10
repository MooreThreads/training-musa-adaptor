# MATE 可学习 attention sink 梯度修复（2026-10-10）

## 问题与补丁

本地 MATE 0.2.6 / flash-attn-3 0.2.6+musa 的 BF16 sink attention 前向可执行，
但 `FlashAttnVarlenFunc.backward` 对 learnable_sink 返回 None。实际 CPU double
参考的两个 sink 梯度为 -1.16765、7.19822；原生接口返回 None。仅 sink 需要梯度时，
原生 forward 还不会保存 Q/K/V backward context，不能调用该空上下文。

新增独立 `mate` 套件及 ID `mate.attention.learnable-sink-gradient`，目标为
`mate.mha_interface:flash_attn_varlen_func`。普通 AttrPatch 保留实际 31 个参数的
名称、顺序、默认值和返回形态；不改安装包源码，不改变 Hub 仓库或模型后端策略。

当普通 MUSA BF16 dense/packed Q/K/V 与可训练的逐 head BF16 sink 匹配，且为
单 rank、默认 tensor-only 返回时，请求原生 LSE，保留原生 forward 和 Q/K/V backward，
额外连接以下导数：

`ds_h = -sum_samples(sum_features(dO * O) * exp(s_h - LSE))`

点积与每 head 的样本归约均以 FP32 连续末轴计算，最后恢复 sink dtype。输出与原生
forward 逐位一致；传给原生 backward 的梯度连续化，兼容 sum() 的零 stride 梯度。
当 Q/K/V 全冻结时切断原生的空-context grad_fn，仅连接正确的 sink 梯度。

CP、多 rank、page table、seqused、Qv/descale、输出 buffer、softcap、attention_chunk、
显式 LSE tuple 输出等未覆盖组合原样委托原函数。FP16 sink 在本地原生实现被拒绝
（要求 BF16），不通过静默转换 dtype 消除错误。本补丁不承诺高阶梯度、上述高级组合
或所有形状的完整支持；不因当前 kernel 有 sink 参数就宣称全模型训练适配完成。

独立禁用：`TRAINING_MUSA_ADAPTOR_DISABLE=mate.attention.learnable-sink-gradient`；
套件选择也支持 `TRAINING_MUSA_ADAPTOR_ONLY=mate`。自动激活需按 README 显式开启；
`import mate` 为惰性根包，真实导入 `flash_attn_varlen_func` 时才进入目标应用边界。

## 版本与源码证据

门控仅 mate 0.2.6、torch 2.7.1、torch_musa 2.7.1。读取公开 MATE 源码：

| tag | commit |
| --- | --- |
| v0.2.5 | `e3e10c32545931024565efb80ef5712ed9d1e0c8` |
| v0.2.6 | `bbcd8b8c715eabddf663a30e000e0f2ebcb39bc3` |

两版 public function 的实际签名/实现相同，backward 实现相同，均缺 sink 导数。
forward 有版本差异，已分别保存并核查参数传递、返回值与 context 保存路径。
本地 wheel 元数据的 build commit 为 `74025081d24b240515ed3fa2d3dc06bcd6055afb`，
与公开 tag 的 commit 不同，但 public function、forward、backward 三个目标体
SHA256 均与公开 v0.2.6 相同，不能把这两个源码身份写成同一个 commit。
相邻版本仅完成源码核查，不扩大设备支持范围。

相邻报告 checkout 证据目录：
`transformers-musa-report/development/20261010-attention-remaining/`。
`mate-release-source.json`、`mate-release-commits.json` 和 `mate-target-audit.json`
保存 URL、提交、源文件及各目标哈希。

## 验证

设备 MTT S5000，BF16 head width 64，torch/torch_musa 2.7.1，MATE 0.2.6。

- 原生失败证据：`sink-probe.log`（BF16 缺 sink 梯度；FP16 sink 被拒绝）。
- 五组真实设备前向/反向：dense、packed+GQA、滑窗、dense sink-only、packed sink-only；
  packed 长度 3/4，GQA 比例 2，窗口 (2,0)，Q/K/V/sink 梯度均对照独立 CPU double
  数学实现，检查 RNG 不变及输出与原生逐位相同。
- 首轮采用默认逐元素 BF16 assert_close，对近零参考值的绝对阈值 1e-5 过严，原生
  forward 自身也有该舍入误差。保留 `sink-gradients.log`；最终以参考张量尺度上的
  一个 BF16 epsilon 限制最大误差，并单独要求补丁/原生前向逐位相同，未修改上游断言。
  五组 forward 最大绝对误差约 0.0040–0.0078，见设备日志。
- TileLang 编译原生 packed backward 时发出 data-race 静态分析警告；未关闭检查。
  此处数值用例通过不能证明所有原生 kernel 都不存在竞争，该厂商限制继续保留。
- `sink-unit.log`：11 项通过，覆盖完整调用参数声明、非 MUSA 透传、原异常和未知参数
  拒绝、精确版本门控与独立套件。
- `activation.log` 的第一次检查只导入惰性根包，因此目标 pending；后续
  `activation-final.log` 改为真实函数入口验证 torch-first / mate-first。

```bash
# adaptor 根目录
MUSA_VISIBLE_DEVICES=2 TORCH_DEVICE_BACKEND_AUTOLOAD=1 \
  PYTHONPATH=src python tests/mate_sink_smoke.py
PYTHONPATH=src python -m pytest tests/test_mate_sink.py -q
```

## 本轮八个历史 attention 节点的结论

原始 `current/` 为 7 failed / 1 skipped；SAM3 经 CUDA 兼容接口再次执行仍失败。
这些结果未因本地算子梯度修复而改计为通过：

- ESM 的原始测试设置普通 `config.attn_implementation` 属性，但运行时后端仍是 SDPA。
  其 packed 参数没有形成 FA2 分段计算。独立诊断使用正式 `set_attn_implementation`
  接口后，原始 packed/batched 数值断言通过（`esm_corrected_probe.json`）；不修改上游测试。
- GPT-OSS、Granite SWA、GraniteMoE SWA 被上游路由到指定 Hub FA3 仓库；当前仓库
  无 MUSA build。MiMoV2Flash 要求 FA4，本地包缺失。不能将用户/模型指定实现静默替换。
- 内核 publisher trust 测试遇到指定 Hub FA2 仓库无本机 build；不绕过信任校验。
- Sam3LiteText 明确不支持 FA3；兼容接口复测保留原始拒绝。
- stripped distribution map 的可用性测试与本地 MUSA provider 探针语义不同，仍失败。

本补丁只补齐本地算子的训练导数，是后续评估本地 FA3 模型路由的前置条件；尚未新增
HF FA3 导入桥接、修改模型兼容列表、接管 Hub 指定仓库或宣称上述模型端到端训练通过。
本轮结束后按用户要求暂停，整体适配目标未完成。

收尾结果：`sink-accepted.log` 的五组设备场景与三组边界透传通过，
`activation-final.log` 的 torch-first/mate-first 均 applied，
`maintenance-final.log` **374 passed**（局部单元与台账合计）。quick-check、
diff 检查通过，mypy **68 个源文件通过**。最终实现副本及 SHA256 保存于
`final-mate.py` / `final-evidence.json`；原生缺梯度证据另存 `sink-before.json`。
本轮未进行 commit/push，完成收尾后按用户指令暂停。
