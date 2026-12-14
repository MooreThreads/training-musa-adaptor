"""LF 0.9.5 text LoRA reward/value scorer bridge for native TRL PPO."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn


class Scorer(nn.Module):
    """LF reward/value head, imported only by the native PPO workflow."""

    base_model_prefix = "backbone"

    def __init__(
        self, backbone: Any, head_state: dict[str, Any], *, trainable: bool
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.config = backbone.config
        hidden = getattr(self.config, "hidden_size", None)
        weight = head_state["v_head.summary.weight"]
        bias = head_state["v_head.summary.bias"]
        if (
            hidden is None
            or tuple(weight.shape) != (1, hidden)
            or tuple(bias.shape) != (1,)
        ):
            raise ValueError(
                f"invalid LF value head for hidden_size={hidden}: {weight.shape}, {bias.shape}"
            )
        if not weight.is_floating_point() or not bias.is_floating_point():
            raise TypeError("LF value head tensors must be floating point")
        self.summary = nn.Linear(hidden, 1, dtype=weight.dtype)
        self.summary.load_state_dict({"weight": weight, "bias": bias}, strict=True)
        self.summary.to(device=next(backbone.parameters()).device)
        if trainable:
            if not any(
                parameter.requires_grad for parameter in self.backbone.parameters()
            ):
                raise ValueError("critic requires trainable adapter parameters")
            self.train()
        else:
            self.requires_grad_(False).eval()

    def score(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.summary(hidden.to(self.summary.weight))


def build_scorer(backbone: Any, head_state: dict[str, Any], *, trainable: bool) -> Any:
    """Wrap a PEFT backbone and LF value-head tensors for native TRL reward scoring."""
    return Scorer(backbone, head_state, trainable=trainable)


def load_scorer(
    base_lm: Any, adapter_dir: str | Path, *, trainable: bool = False
) -> Any:
    """Load LF adapter/value-head tensors onto an independent, bare base LM."""
    from peft import PeftModel
    from safetensors.torch import load_file

    path = Path(adapter_dir)
    if isinstance(base_lm, PeftModel):
        raise ValueError("expected an independent base LM without an existing adapter")
    if not (path / "adapter_config.json").is_file():
        raise ValueError(f"expected local LF reward adapter in {path}")
    head = load_file(str(path / "value_head.safetensors"), device="cpu")
    return build_scorer(
        PeftModel.from_pretrained(base_lm, str(path), is_trainable=trainable),
        head,
        trainable=trainable,
    )


def save_critic(critic: Any, output_dir: str | Path) -> None:
    """Save critic adapter and LF-compatible value head."""
    from safetensors.torch import save_file

    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    critic.backbone.save_pretrained(str(path), safe_serialization=True)
    save_file(
        {
            f"v_head.summary.{name}": tensor.detach().cpu().contiguous()
            for name, tensor in critic.summary.state_dict().items()
        },
        str(path / "value_head.safetensors"),
    )
