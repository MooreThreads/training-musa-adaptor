# Qwen3-VL / Qwen3.5 ms-swift ViT RoPE（2026-10-29）

ms-swift 4.5.3 的 Qwen3-VL、Qwen3.5 视觉塔复用 Transformers 5.16.1 的
`Qwen*VisionModel` / `Qwen*VisionAttention`。原实现每层把角度变成 `cos/sin`，
再用 FP32 rotate/multiply/add；Torch/MUSA 2.9.0.post1 的 `torch.rope` 接收原始角度。
本补丁在单次视觉 forward 中保留角度，让每层直接调用 `torch.rope`，同时保留原
`cos/sin` tuple 和非 MUSA 路径。

覆盖 Qwen3-VL、Qwen3-VL-MoE、Qwen3.5、Qwen3.5-MoE 四个 HF vision 入口。mcore-bridge
和 ms-swift 都构造这些 HF vision classes，因此不复制或修改 ms-swift 源码。

只在普通 MUSA Tensor、BF16/FP16/FP32、无角度梯度、未编译的 eager ViT 调用中使用融合核；
原函数的 FP32 计算和输出 dtype 保持。角度 tuple 限制在单次 forward，不建立跨 batch
缓存，不插入设备同步。编译、推理模式、Tensor subclass、被修改的 tuple 和其他设备仍
走上游实现；kernel 异常原样传播。

源码核对：Transformers v5.15.1 `550d7b3834670483a4df436541272c055dc364bf`、
v5.16.0 `93d1bcfbd2af5798e2f66bf7955e31a537902b64`、v5.16.1
`93c8b7b485963a10800c91f55304db6be211c2bd` 的 VisionAttention body 相同；v5.17.0
`856157a2f3e9594954310df18fdccc31ffddebe9` 的 VisionModel body 改变，故 gate 排除。
ms-swift v4.5.2/v4.5.3 和 mcore-bridge v1.6.4/v1.6.5 的 Qwen loaders 均从
Transformers 构造 vision model。Torch/MUSA 2.9.0.post1 的 schema 是
`aten::rope(input, freq_cis, rotary_interleaved, batch_first, multi_latent_attention=False)`。

实现使用版本门控作为主要范围控制；运行时只检查结构化契约（attention 中唯一的
`apply_rotary_pos_emb_vision(query_states, key_states, ...)` 调用，以及 vision model
中唯一的 `position_embeddings = (emb.cos(), emb.sin())` 赋值）。没有把完整函数 AST
SHA 作为硬拒绝条件，因此同一 5.16 发布线的文档变化、vendor backport 和 patch release
只要保持调用契约仍可应用；结构漂移则主动拒绝并保留上游实现。

单元入口：`PYTHONPATH=src TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -m pytest tests/test_vision_rope.py -q`。
真实入口：`TMA_RUN_INTEGRATION=1 python3 -m pytest tests/test_vision_rope.py -q`，需要空闲
MUSA 卡，检查 Qwen3-VL/Qwen3.5 tiny ViT 的 BF16 前向、反向和梯度有限性。尚未记录完整
模型吞吐数字。
