from types import FunctionType, SimpleNamespace
from unittest.mock import Mock

import torch

from training_musa_adaptor.patches.megatron import training


def test_fused_l2_admission_preserves_dtype_layout_and_subclass_checks(monkeypatch):
    class Tensor:
        device = SimpleNamespace(type="musa")
        dtype = "bf16"
        count = 8
        contiguous = True

        def numel(self):
            return self.count

        def is_contiguous(self):
            return self.contiguous

    class Subclass(Tensor):
        pass

    def upstream(x):
        return type(x) is torch.Tensor and x.device.type == "cuda"

    caps = Mock(return_value=(3, 1))
    raw = FunctionType(
        upstream.__code__,
        {
            "torch": SimpleNamespace(
                Tensor=Tensor, musa=SimpleNamespace(get_device_capability=caps)
            ),
            "_FUSED_L2_NORM_DTYPES": {"bf16", "fp16", "fp32"},
        },
    )
    eligible = training._accept_fused_musa_l2(raw)
    tensor = Tensor()
    assert eligible(tensor)
    assert not eligible(Subclass())
    tensor.dtype = "fp64"
    assert not eligible(tensor)
    tensor.dtype = "fp32"
    tensor.count = 0
    assert not eligible(tensor)
    tensor.count = 1
    tensor.contiguous = False
    assert not eligible(tensor)
    tensor.contiguous = True
    caps.return_value = (3, 5)
    assert not eligible(tensor)
    tensor.device = SimpleNamespace(type="cuda")
    assert eligible(tensor)
    tensor.device = SimpleNamespace(type="cpu")
    assert not eligible(tensor)
