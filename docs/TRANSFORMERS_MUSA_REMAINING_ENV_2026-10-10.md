# 剩余环境与测试契约复验（2026-10-10）

本轮复验了原清单中最后一批未观察用例，并为两个纯 Python 可选依赖建立隔离验证环境。新增结果是：共享环境的分块音频 pipeline 1 项通过；隔离环境的翻译训练/评估和 Quanto 配置拒绝测试各 1 项通过。没有通过修改测试预期、伪造权限或移除版本约束使其它失败变绿。

## 当前原始结果

报告根目录为相邻 `transformers-musa-report/development/`：

| 证据目录 | 结果 | 原因/范围 |
|---|---|---|
| 20261010-last-public-nodes/current | 1 passed / 5 failed | 分块 Wav2Vec2 pipeline 已通过；其余见下表 |
| 20261010-gated-retest/current | 7 failed | Meta Llama/Gemma 文件请求实际返回 401 |
| 20261010-optional-deps/with-extras | 2 passed / 0 skipped | 保留原 Torch/MUSA 的隔离测试环境 |

共享环境五项失败：

| 节点 | 事实与处理 |
|---|---|
| token classification test_chunking_fast | 上游 Expectations 表只有 CUDA/XPU/ROCm 条目，MUSA 没有匹配预期；不能将设备伪装成 CUDA 或把结果列表写进生产 patch |
| text-to-audio test_forward_model_kwargs | phonemizer 未安装；默认系统库搜索也未找到 espeak/espeak-ng，单装 Python 包仍不足以验收 |
| translation test_run_seq2seq_no_dist | evaluate 的 sacrebleu 可选依赖缺失；隔离环境已验证通过 |
| Quanto test_quantize_activation | optimum-quanto 缺失，先触发 ImportError；补齐可选依赖后，按原断言抛出“不支持激活量化”的 ValueError |
| load image URL timeout | 当前得到 httpx.ReadTimeout，测试仅接受 ConnectTimeout；实际网络阶段不同，不是 MUSA 算子错误，不重写异常类型 |

## 隔离环境与复现

通过现有 pip 模块安装 `scripts/ci/transformers-test-extras.txt` 中的三个版本：sacrebleu 1.5.1、portalocker 2.0.0、optimum-quanto 0.2.7。

HF setup.py 规定 sacrebleu>=1.4.12,<2.0.0；官方 PyPI 元数据要求 sacrebleu 1.5.1 搭配 portalocker==2.0.0。Quanto 0.2.7 要求 torch>=2.6.0，当前 2.7.1 符合。元数据见 `20261010-optional-deps/requirements-audit.json`。

实际环境 `/tmp/tma-hf-extras-_559pzzj`，启用 system-site-packages，Torch、torch_musa、torchada、Transformers、DeepSpeed 分别仍是 2.7.1、2.7.1、0.1.86、5.16.1、0.19.7。共享解释器再次检查，三个可选包仍未安装；安装未修改共享训练环境。

系统缺少 ensurepip，因此采用不创建独立 pip 副本的 venv，复用系统 pip 模块进行隔离安装。复现示例：

```bash
python -m venv --without-pip --system-site-packages /tmp/tma-validation
/tmp/tma-validation/bin/python -m pip install --no-deps \
  -r scripts/ci/transformers-test-extras.txt
```

然后从相邻报告 checkout，用该解释器运行 run_selected.py，选择 `20261010-optional-deps/nodes.txt`，使用新的 output 目录。完整原命令、冻结源码、JUnit 与依赖信息在 with-extras/。本轮 runner 新增 optional_packages 和 python_environment 记录；后续结果可区分隔离环境与共享解释器，不能宣称共享环境的依赖缺失已经消失。

翻译节点实际执行 tiny mBART 训练/评估并检查 eval_bleu；Quanto 节点只验证不支持配置的拒绝行为，不证明 Quanto 量化训练/推理可用。

## 权限与账号

七项 gated 用例实际访问的受限仓库为 Meta Llama-2-7b、Gemma-3-270m-it、Gemma-3-1b-it；本轮得到 401，原始日志保留。需要在运行环境配置已获授权的访问方式后重跑，不能靠 patch 绕过仓库访问控制。

W&B hyperparameter search 原报告是 No API key configured。本轮只通过 SDK 本地接口检查：环境变量 key、netrc key、identity token file 配置均未发现，见 `20261010-last-public-nodes/wandb-local-auth.json`；没有输出凭据，也没有创建在线 sweep。该原始节点本轮仍未观察，不计通过，后续需要可用测试账号/项目。

混合模型 block-sharing 虽位于 continuous batching 测试中，但配置是默认 default_compile_level=0；当前源码没有给该调用启用 compile，仍属于 active 范围，不因名称相似而延期。此前明确 default_compile_level=1 的另一个节点仍按原证据 deferred_compile。

## 后续工作

继续处理剩余 production 兼容缺口；对 phonemizer/eSpeak 可研究隔离的系统依赖验证，对 gated/W&B 条件保留真实外部阻碍。测试表缺项和网络异常类别差异应提交具体上游测试修正方案，不能通过修改生产数值或设备语义迎合断言。

Higgs CPU offload 的[后续尺寸诊断](TRANSFORMERS_MUSA_HIGGS_OFFLOAD_AUDIT_2026-10-10.md)区分了元数据补丁 pending 与原 GPU 预算小于不可拆分模块两个问题；原节点未关闭。
