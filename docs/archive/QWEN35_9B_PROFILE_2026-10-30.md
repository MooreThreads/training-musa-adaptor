# Qwen3.5-9B 吞吐口径修正与首轮 profile（2026-10-30）

本轮任务：在完整 NeXTVideo 上分析当前 adaptor 与历史 18.13 samples/sec 的差距，
再依据测量决定 patch；尚未完成性能优化目标。

## 统计修正

Swift 4.5.3 `swift/trainers/patcher.py:add_train_message` 的 `train_speed(s/it)`
是 `(time.time() - start_time) / completed_steps`，不是当步耗时。此前将其直接取倒数
并平均，错误地保留了首步 JIT 开销。此前 3.1739/5.4663 samples/sec 及慢约六倍/三倍
的结论作废。脚本现还原 `T_i = i * train_speed_i`，用 `T_i - T_(i-1)` 计算各步耗时，
仅取 loss 行、检查完整且唯一的 1–30 步，排除最终 summary 重复行。

完整数据集未开启 profiler 的 30 步结果：

- 数据：`/mnt/his_test/datasets/NeXTVideo/train.jsonl`，34,132 条；只转换格式与绝对路径。
- 配置：8 卡，BF16，batch/rank=2，GA=1，GC=false，ZeRO-1，SDPA，最大长度8192，
  固定8帧，像素上限501760，TorchCodec线程2、workers2、prefetch1。
- 第6–30步瞬时 samples/sec 的算术平均：**14.9459**。
- 同窗口400 samples / 26.864060秒：**14.8898 samples/sec**。
- 前者相对历史18.13低约17.6%；历史数据/reader/计时口径尚需核对，不能算严格A/B。
- 训练runtime 63.5283秒，显存日志最大55.01 GiB（Swift reserved口径）。
- 日志：`outputs/qwen35_9b_musa_bench/outputs/9b_1n8g_gcfalse_20261030_215536/logging.jsonl`。

解析器的合成回归用50秒启动成本加每步1秒，正确恢复第6–30步16 samples/sec。
32条 subset 的旧测量不作为完整数据集的性能基线。

## Profile

不修改框架安装源码，通过 Swift external_plugins callback 在 rank0 采集第9–10步
CPU/PrivateUse1 profiler，record_shapes=True。仍运行30步，launcher退出0。
profile开销和trace导出会阻塞其他rank，因此该作业吞吐不能代替无profile基线。

临时产物：

- `/tmp/tma-perf-profile/plugin.py`、`run.sh`：callback和启动脚本；
- `/tmp/tma-perf-profile/rank0.json`：Chrome trace；
- `/tmp/tma-perf-profile/operators.txt`、`cpu.txt`：算子汇总；
- `/tmp/tma-perf-profile/launch.log`：启动与训练日志。

rank0两步观测（聚合归属可能重叠，不能把所有行相加当wall time）：

| 项目 | 时间 | 解释 |
|---|---:|---|
| AllReduce BF16 ring kernel | 338.16 ms | 86次 |
| AllGather int8 ring kernel | 140.93 ms | 9次 |
| aten::mm | 315.13 ms device | 1494次CPU调用 |
| GDN forward/backward | 68.54 / 112.13 ms device total | 各48次 |
| AdamW step | 235.23 ms device | 4次 |
| aten::_copy_from | 225.14 ms self device | 包含不同归属的数据复制，需追溯caller |
| musaDeviceSynchronize | 396.61 ms CPU | 5次，含profiler边界成本 |
| musaStreamSynchronize | 335.83 ms CPU | 70次 |

trace中所有kernel duration累计约1906.50ms，以上两类通信kernel约占25.1%。
时间重叠/多stream使累计kernel时间不等于关键路径。
GDN中可见 `ChunkGatedDeltaRuleFunction` 和 `chunk_gated_delta_rule_fwd_kkt_solve_kernel`，
不是仅凭HF公开函数名就可认定的纯Torch reference。旧环境变量未被当前Swift读取，
但这也不能证明当前没有加速kernel，更不能单独证明性能差距根因。

## 后续实验

1. 固定完整数据、seed、视频预算、optimizer语义及计时方法，检查实际ZeRO通信关键路径；
   测试overlap/bucket候选前先核对CPU同步和多rank行为。
2. 检查当前AdamW foreach开销，与已有MUSA fused路径对照，验证参数更新和FP32状态。
3. 比较当前FLA GDN和厂商TileLang实现；保留QK归一化、梯度、变长支持与Hub所有权。
4. 只有候选在无profile的30步后三25步实测有稳定收益且数值验收通过，才进入生产patch。

本轮仅修正benchmark统计并收集profile，未为了获得吞吐修改精度、视频预算、batch或并行计划。

## FusedAdamW 首次对照

复用已有 `transformers.trainer.fused-adamw.musa` patch，benchmark增加 `OPTIM` 参数，
默认仍为 `adamw_torch`。`OPTIM=adamw_torch_fused` 会选择厂商FusedAdamW，不需要
新增全局optimizer替换。当前定向更新、AMP跳步和新进程恢复测试24 passed（52.30秒）。

完整NeXTVideo、相同8卡/ZeRO-1/GC=false/B2/GA1/30步配置：8个rank的callback确认
`DeepSpeedOptimizerWrapper → DeepSpeedZeroOptimizer → torch_musa.optim.fused_adamw.FusedAdamW`。
本轮训练退出0，后25步瞬时吞吐均值8.0260 samples/sec，窗口吞吐8.0251，窗口49.843530秒，
显存日志最大55.01 GiB。日志位于 `/tmp/tma-fused-benchmark/launch.log`，配置与审计callback
分别是同目录的 `run.sh`、`audit.py`。这一轮未显示收益，尚需紧邻原AdamW控制运行排除
环境干扰，并用profile定位大ZeRO分片上的更新成本；不能因名称为fused就默认替换。

紧邻的原AdamW控制运行随后退出0：后25步瞬时吞吐14.6543 samples/sec、窗口吞吐14.4502、
窗口27.681260秒。日志 `/tmp/tma-fused-benchmark/control.log`。对照仍接近原14.9459基线，
本轮FusedAdamW回退约45.2%，未采用为默认；具体原因仍需要对FusedAdamW做设备profile，
不能将小张量正确性测试外推为大ZeRO分片性能结论。

## FusedAdamW 设备 profile 结论

相同callback在FusedAdamW运行的rank0第9–10步采集CPU/MUSA trace，30步launcher退出0。
产物 `/tmp/tma-fused-profile/{rank0.json,operators.txt,cpu.txt,launch.log}`。

| 两步device时间 | AdamW | FusedAdamW |
|---|---:|---:|
| optimizer更新 | 235.23 ms | 2036.06 ms |
| aten::mm | 315.13 ms | 313.95 ms |
| GDN forward/backward total | 180.67 ms | 181.24 ms |
| AllReduce BF16 ring kernel | 338.16 ms | 338.00 ms |

FusedAdamW的56次 `musa_extension::multi_tensor_apply_kernel` 累计2035.96ms，
对应 `FusedAdamMathFunctor<float,4,ADAMW,false>`。因此本负载的主要回退位于实际更新
kernel，不是模型计算或Python选择开销。源码中存在double标量运算和chunk发射机制，
但尚无指令级证据区分两者影响；不据此修改vendor源码或引入近似数学实现。

按用户要求，厂商FusedAdamW底层优化不在本项目工作范围，保留上述定位，不修改其kernel。

## ZeRO-1 通信重叠对照

仅将安装版zero1.json复制到任务临时目录，并将 `overlap_comm` 从false改为true，
其余模型、数据、optimizer、batch和视频预算不变。30步退出0，后25步瞬时吞吐
14.4683 samples/sec、窗口14.3377、窗口27.898455秒、日志显存53.72 GiB。
日志 `/tmp/tma-overlap-benchmark/launch.log`；配置同目录 `zero1_overlap.json`。
与紧邻原AdamW控制14.6543相比未观察到吞吐收益，不修改默认通信策略。

## HF compile 实际负载与稳态要求

显式通过临时external plugin注册现有HF compile候选，原始软件栈/视频预算不变。
8个rank均执行完30步，但结束审计要求每rank helper调用数非零，4个rank未命中而失败。
各rank计数的无序汇总为：1/48、1/48、0/0、0/0、2/96、1/48、0/0、0/0
（bundle数/helper调用数）。不能据applied状态认定实际持续加速。
日志 `/tmp/tma-hfcompile-benchmark/launch.log`，插件同目录 `plugin.py`。

还原step时间后，step2/7/9/20/21分别约14.3/13.4/14.6/12.5/13.8秒，
其他多数步约1.0–1.1秒。该轮尚无连续20步无编译停顿的稳态窗口，不作为加速结果；
需要定位mask等preflight拒绝条件和实际shape specialization，不能挑快步或直接移除guard。

用户允许采用最后20步，目的是获得足够长的稳态窗口。benchmark现支持
`MEASURE_STEPS`（默认20、至少20），训练步数仍由第二个参数指定（默认30）；
必须有预热区间、全部step完整且唯一。存在晚期JIT时延长运行，而非任意剔除慢步。
合成50秒启动成本的30/20和50/25两种计时配置均正确恢复16 samples/sec。

## 真实负载 preflight 统计及后续筛选范围

诊断插件仅记录hidden/mask元数据并让实际计算保持eager，没有移除mask或放宽guard。
完整NeXTVideo 8卡30步退出0，各rank均记录720次GDN调用，总5760次。
5640次（97.92%）携带padding mask而被现有HF compile preflight拒绝；120次无mask
且满足条件。无额外kwargs。各rank明细 `/tmp/tma-hf-preflight/rank-*.json`，
启动日志同目录 `launch.log`。最后20步14.6306 samples/sec（带诊断开销，不替代基线）。
已核对本地HF5.16.0/5.16.1/5.17.0 dense/MoE源码：mask在GDN forward开头处理，
早于候选编译region；但仅这一事实不构成可直接扩大支持范围的训练/性能证据。

用户明确本goal只需要少数收益较大、可泛化、便于维护的performance patches。
据此不为通信重叠的无收益结果新增patch，不修改厂商FusedAdamW底层；也不以提升
HF compile命中率本身作为交付目标。后续候选须先用真实负载证明收益上限与稳定收益，
再做最小实现及正确性验收。小幅噪声收益、单shape特判、复杂且低命中的候选仅记录实验，
不进入默认注册。GDN原生前反向约180.67ms/1906.50ms kernel累计时间，且compile仅
覆盖周边tensor区域；该占比是筛选线索，不等同wall-time加速上限或性能承诺。

## 普通 RMSNorm 候选筛选

Qwen3.5普通RMSNorm未复用Qwen3-VL融合patch，其零中心权重语义不同。
仅在临时插件中使用 `torch.rms_norm(x.float(), (H,), 1 + weight.float(), eps).to(x.dtype)`，
保留FP32归一化与权重乘法，再还原dtype。256/4096宽度、BF16/FP32输出及输入/权重梯度
与原方法比较通过；最大观测relative L2约1.98e-5（脚本预先固定BF16阈值.01、FP32为1e-5）。
这只是初步算子检验，不代表全版本、全部stride/dtype或完整训练正确性验收。

完整NeXTVideo、同8卡/ZeRO-1/B2/GA1/GC=false配置跑30步，launcher退出0，
每rank审计2430次调用。后20步瞬时均值15.2348 samples/sec、窗口总吞吐14.9353，
窗口21.425750秒，显存54.89 GiB。原基线同口径后20步14.8581/窗口14.7919，
紧邻控制14.5915/窗口14.3430。候选仅小幅改善且无重复确认，按用户优先少量大收益
patch的要求，不进入生产注册。

产物 `/tmp/tma-qwen-rms/{check.py,check.log,plugin.py,run.sh,launch.log}`。
没有修改上游安装文件，也没有新增生产patch；后续优先筛选通信/数据搬运中的较大开销。

## 旧版 AdamW foreach 选择的独立对照

对照旧 checkout `swift/optimizers/base.py:_configure_musa_adamw`，旧 runner设置的
`SWIFT_MUSA_ADAMW_FOREACH=0` 会修改原AdamW各组foreach=False。当前默认采用foreach。
临时Trainer选择插件仅加foreach=False，不拆参数组、不修改优化器数学实现。
8rank均审计为原torch.optim.AdamW，两组ZeRO FP32本地numel为1119191136和34272。

同一完整数据/8卡/ZeRO-1/GC=false/B2/GA1跑30步退出0，后20步瞬时吞吐15.3989、
窗口吞吐15.0525 samples/sec，窗口21.258910秒，显存55.01 GiB。
产物 `/tmp/tma-adam-single/{plugin.py,run.sh,launch.log}`。
相对原20步基线14.8581约3.6%的单轮差距，尚不足以归因历史18.13差距或作为大收益patch。
不恢复参数组拆分/int32历史workaround，也不增加生产foreach强制替换；先保留实验结论。

## 厂商 GDN 主 kernel 对照准备

当前HF5.16.1/Torch-MUSA2.9组合不命中既有HF TileLang dispatcher版本范围。
厂商包实际为torch-musa-op-extension0.1.0，checkout `/home/torch_musa_op_extension`，
revision `bbc7be6`；未修改该checkout。现有dispatcher仍保留shape支持检查。
临时单卡对照 `/tmp/tma-gdn-native/check.py` 固定B2/H32/D128，长度256/371，
检查QK归一化开启时输出及q/k/v/g/beta五类梯度，事前固定relative L2<.025。
首次JIT进行中，尚不记通过；未扩大生产gate。待数值通过后再测实际8卡稳态吞吐。

上述厂商GDN单卡检查已结束，退出1。首次kernel JIT约191秒，另一个kernel约39秒。
在B2/S256/H32/D128、QK L2开启条件下，相对当前FLA的relative L2为：
输出0.004396、dq0.004801、dk0.008894、dv0.007266、dg0.006847，dbeta约0.0598，
未通过事前固定0.025。S371尚未执行。差异不能单凭两实现对照判定哪方正确；
需要独立高精度参考才可归因。按少量大收益且低维护成本的范围，不放宽阈值或修改
厂商kernel，暂不扩大HF生产dispatcher gate，不运行该候选8卡吞吐。
失败日志 `/tmp/tma-gdn-native/check.log`；此前“首次JIT进行中”为历史阶段记录。

## 数据搬运归属筛选

以trace External id关联CPU op与device kernel，`aten::_copy_from`两步累计中：
BF16→BF16约80.66ms，BF16→FP32约69.99ms，FP32→BF16约35.80ms，BF16→FP64约20.58ms。
当前DeepSpeed为0.19.3+ee8b3685，stage_1_and_2.get_grad_norm_direct包含inline double
转换；既有get_norm_dtype补丁只适用于较新API。此处没有直接套用旧补丁或降低精度：
20.58ms占本次kernel累计约1.1%，不符合优先大收益改动的筛选要求。

完整训练annotation SHA256：
`8e121f1fe518dfabd9d8d6e1c3f1fd88d818ccb3a235c2458f8e873d212335b8`。
历史18.13的原始日志位置已向用户询问，未取得前保留reader/计时/负载一致性的不确定性。

## 更大通信 bucket 对照

临时将原ZeRO-1的reduce/allgather bucket从2e8调至1e9元素，其余参数不变。
完整30步退出0，后20步瞬时14.6026 samples/sec、窗口14.4092、22.208090秒，
显存日志63.23 GiB。日志 `/tmp/tma-large-bucket/launch.log`，配置同目录zero1.json。
未显示吞吐改善且显存增加，不修改默认配置，也不为bucket选择新增patch。

当前筛选没有找到经验证的大收益低维护成本生产改动：融合RMSNorm与foreach=False
仅小幅单轮改善；通信overlap/更大bucket无收益；HF compile命中低且有晚期JIT；
厂商FusedAdamW更新kernel明显回退；厂商GDN候选beta梯度对照未通过。
继续工作的关键证据是历史18.13原始日志中的计时窗口、软件版本和真实样本/视频负载。
不把统计修正视作算子提速，也不为凑patch数量引入以上未达到收益门槛的改动。


## 全 rank profile 复核

所有rank同时采集第9–10步CPU/MUSA事件，完整30步launcher退出0；产物位于
`/tmp/tma-allrank-profile/rank-{0..7}/`，每目录含rank0.json（文件名固定但内容对应目录rank）、
operators.txt与cpu.txt；汇总脚本analyze.py、启动记录launch.log位于父目录。
只分析profile，不用带trace导出停顿的吞吐与baseline比较。

按实际kernel名称分类（ms，两步累计，含多stream重叠）：

| rank | GEMM | MCCL | 其他kernel |
|---|---:|---:|---:|
| 0 | 367.88 | 701.40 | 1035.49 |
| 1 | 349.75 | 631.81 | 1051.43 |
| 2 | 360.64 | 657.46 | 1068.12 |
| 3 | 368.20 | 489.02 | 1056.35 |
| 4 | 370.39 | 695.18 | 1056.50 |
| 5 | 366.88 | 631.32 | 1061.79 |
| 6 | 373.68 | 667.27 | 1064.91 |
| 7 | 349.14 | 597.76 | 1032.64 |

没有发现某个rank的累计计算量远超其余rank。MCCL时间有差异，但kernel时长包含等待，
且多rank profiler会扰动调度，不能直接将差异归因为网卡/硬件问题；此前无profile的
overlap和大bucket实验均无收益。原单rank trace仅捕获一次DataLoader next，约0.126ms，
不足以支持盲目增加解码线程，也不能证明所有rank/所有数据都无等待。
本地定向查找旧checkout outputs及sam.chen/runs的相关日志尚未找到历史18.13记录。

## 统一最后20步口径汇总

以下均为完整NeXTVideo、30步训练的第11–30步；排除profile及诊断计数作业。
算术均值按用户要求报告；窗口吞吐=320 samples/该20步耗时，避免短step倒数平均的偏差。

| 候选 | 瞬时吞吐均值 samples/sec | 窗口吞吐 samples/sec | step中位数秒 |
|---|---:|---:|---:|
| 原基线 | 14.8581 | 14.7919 | 1.0580 |
| 原AdamW复跑 | 14.5915 | 14.3430 | 1.0713 |
| FusedAdamW | 8.0302 | 8.0293 | 1.9920 |
| 通信重叠 | 14.4943 | 14.3429 | 1.0769 |
| 更大bucket | 14.6026 | 14.4092 | 1.0722 |
| 融合普通RMSNorm | 15.2348 | 14.9353 | 1.0284 |
| AdamW foreach=False | 15.3989 | 15.0525 | 1.0160 |

没有将多个小收益候选叠加后宣称各自具有大收益，也未宣称达到18.13。
当前benchmark默认保留原AdamW及ZeRO配置。默认DATA会在本次输出目录通过已有
prepare_dataset.py转换完整NeXTVideo为绝对路径messages/videos格式；显式DATA保持调用方
输入不变。MEASURE_STEPS在训练前校验，解析器已验证排除启动成本、拒绝缺失或重复step。

复现基线：

~~~bash
bash bench_qwen35_9b_musa.sh 9b_1n8g_gcfalse 30
~~~

需要更长预热时可运行50步、设置MEASURE_STEPS=20。仅扩大训练长度，不改变视频预算或数据。

## TorchCodec MUSA/VAAPI 对照（2026-10-31）

用户将环境中的 TorchCodec 替换为 MUSA 驱动版本，并设置：

```bash
LD_LIBRARY_PATH=/tmp/ffmpeg-musa-install/lib:/usr/lib/x86_64-linux-gnu:/usr/local/musa/lib:$LD_LIBRARY_PATH
LIBVA_DRIVER_NAME=mtgpu
LIBVA_DRIVERS_PATH=/tmp/musa-dri
TORCHCODEC_MUSA_BACKEND=vaapi
TORCHCODEC_VAAPI_DEVICE=/dev/dri/renderD128
```

先用 `VideoDecoder(device="musa")` 验证单视频解码，帧设备为 `musa:0`。随后使用完整
`/mnt/his_test/datasets/NeXTVideo/train.jsonl`、8卡、B2/GA1、GC=false、固定8帧、
30步和最后20步稳态统计重跑：

- MUSA TorchCodec：瞬时 samples/sec 均值 **15.1320**；窗口吞吐 **14.9404**；
  21.418410秒；峰值55.01 GiB。
- 之前 CPU TorchCodec 同配置：瞬时均值 **14.9459**；窗口吞吐 **14.7919**。
- MUSA TorchCodec 提升约 **1.25%**（窗口口径），远小于历史18.13的差距。

日志：`outputs/qwen35_9b_musa_bench_logs/9b_1n8g_gcfalse_20261031_172050.log`。
结论：MUSA视频解码带来小幅收益，但不是当前主要瓶颈；不新增专门视频解码patch，
保留用户提供的环境变量由启动脚本外部设置。
