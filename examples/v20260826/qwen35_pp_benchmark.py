"""专用于 PP 示例的随机初始化性能测试；不保存 checkpoint。

旧 Swift 的 perform_initialization=True 会跳过 HF 权重加载。当前 Swift
仍无条件加载，故只在本插件的 full/random-init 测试中跳过这一调用。
安装包与普通训练入口不变；finetune=True 委派原实现。
"""

import functools
import json
import os
from pathlib import Path

import torch
from swift.megatron.callbacks import megatron_callbacks_map
from swift.megatron.callbacks.base import MegatronCallback
from swift.megatron.callbacks.default_flow import DefaultFlowCallback
from swift.megatron.trainers.base import BaseMegatronTrainer


_prepare = BaseMegatronTrainer._prepare_peft_model


@functools.wraps(_prepare)
def _prepare_random_benchmark(self, models):
    args = self.args
    if args.finetune or not args.perform_initialization:
        return _prepare(self, models)
    if args.tuner_type != "full" or args.mcore_model or args.adapters:
        raise ValueError("随机初始化 benchmark 只接受 full、无恢复、无 adapter 的配置")
    bridge = self.bridge
    original_load = bridge.load_weights
    prior = vars(bridge).get("load_weights")
    had_instance_binding = "load_weights" in vars(bridge)

    def skip_pretrained(
        mg_models, hf_model_dir, peft_format=False, adapter_name="default", converter=None
    ):
        if hf_model_dir != args.model_dir or peft_format or converter is not None:
            raise ValueError("随机初始化 benchmark 收到了非预期的权重加载请求")
        print(
            "[pp-benchmark] skip pretrained HF weights; retain random initialization",
            flush=True,
        )

    bridge.load_weights = skip_pretrained
    try:
        return _prepare(self, models)
    finally:
        if had_instance_binding:
            bridge.load_weights = prior
        else:
            del bridge.load_weights
        assert bridge.load_weights == original_load


BaseMegatronTrainer._prepare_peft_model = _prepare_random_benchmark


class BenchmarkFlow(DefaultFlowCallback):
    def on_step_end(self):
        super().on_step_end()
        self.state.should_save = False


class BenchmarkEvidence(MegatronCallback):
    def on_train_begin(self):
        self.trainable = [
            {"name": name, "numel": param.numel()}
            for model in self.trainer.unwrapped_models
            for name, param in model.named_parameters()
            if param.requires_grad
        ]

    def on_train_end(self):
        import training_musa_adaptor as tma
        from training_musa_adaptor.ops import gated_delta_rule

        rank = int(os.environ.get("RANK", 0))
        evidence = {
            "rank": rank,
            "iteration": self.state.iteration,
            "max_reserved_gib": torch.musa.max_memory_reserved() / 1024**3,
            "max_allocated_gib": torch.musa.max_memory_allocated() / 1024**3,
            "trainable": self.trainable,
            "gdn_tilelang_executed": gated_delta_rule._dispatch_noted,
            "patches": [
                {key: p[key] for key in ("id", "status", "detail")}
                for p in tma.report()["patches"]
                if any(s in p["id"] for s in ("gdn", "gated-delta", "rope"))
            ],
        }
        path = Path(self.args.output_dir) / f"benchmark-rank{rank}.json"
        path.write_text(json.dumps(evidence, indent=2) + "\n")


megatron_callbacks_map["default_flow"] = BenchmarkFlow
megatron_callbacks_map["qwen35_pp_benchmark"] = BenchmarkEvidence
