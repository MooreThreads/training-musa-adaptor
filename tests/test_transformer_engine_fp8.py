from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor.patches import transformer_engine_fp8 as fp8


class Quantizer:
    def __init__(self, scale, rowwise=True, columnwise=False):
        self.scale = scale
        self.rowwise_usage = rowwise
        self.columnwise_usage = columnwise

    def copy(self):
        return Quantizer(self.scale, self.rowwise_usage, self.columnwise_usage)

    def set_usage(self, rowwise, columnwise):
        self.rowwise_usage, self.columnwise_usage = rowwise, columnwise


def test_fp8_row_cast_and_norm_share_scale_restore_requested_layout(monkeypatch):
    monkeypatch.setattr(
        fp8, "_row_only", lambda q, x: q is not None and not q.columnwise_usage
    )
    request = Quantizer(object())
    stored = SimpleNamespace(
        update_usage=Mock(), _quantizer=Quantizer(request.scale, True, True)
    )
    native = Mock(return_value=stored)
    x = object()
    out = fp8._quantize_row(native)(request, x)
    dual, value = native.call_args.args
    assert dual is not request and dual.scale is request.scale and value is x
    assert dual.rowwise_usage and dual.columnwise_usage and not request.columnwise_usage
    assert (
        out is stored
        and out._quantizer.rowwise_usage
        and not out._quantizer.columnwise_usage
    )
    out.update_usage.assert_called_once_with(rowwise_usage=True, columnwise_usage=False)
    mean, inv = object(), object()
    fused = Mock(return_value=(stored, mean, inv))
    norm = fp8._normalized_row(fused)
    assert norm(x, None, 2, 3, 0.001, request, 7, "LayerNorm", 9, True) == (
        stored,
        mean,
        inv,
    )
    assert fused.call_args.args[5].columnwise_usage
    assert norm(x, stored, 2, 3, 0.001, request, 7, "LayerNorm", 9, True) == (
        stored,
        mean,
        inv,
    )
    assert fused.call_args.args[5] is request
    assert stored.update_usage.call_count == 2


def test_fp8_weight_gradient_transpose_reuses_only_valid_cache():
    data = torch.arange(15, dtype=torch.uint8).reshape(3, 5)
    cache = data.T.contiguous()
    z = SimpleNamespace(_data=data, _transpose=cache, _transpose_invalid=False)
    assert fp8._row_bytes_for_transpose(z) is cache
    z._transpose_invalid = True
    assert torch.equal(fp8._row_bytes_for_transpose(z), data.T)
    z._data = None
    assert fp8._row_bytes_for_transpose(z) is None
    z._transpose_invalid = False
    z._transpose = cache.view(5, 3, 1)
    packed = fp8._row_bytes_for_transpose(z)
    assert packed.data_ptr() == cache.data_ptr() and torch.equal(packed, cache)
    z._transpose_invalid = True
    z._data = data.view(3, 1, 5)
    assert torch.equal(fp8._row_bytes_for_transpose(z), cache)
    z._data = data.flatten()
    assert fp8._row_bytes_for_transpose(z) is None


def test_fp8_factories_preserve_ordinary_gemm_arguments():
    native = Mock(return_value=("out", None, None, None))
    call = fp8._fp8_wgrad(native)
    a, b, out, bias = [object() for _ in range(4)]
    assert call(a, b, layout="NT", out=out, bias=bias, grad=True) is native.return_value
    native.assert_called_once_with(
        a,
        b,
        None,
        None,
        False,
        None,
        1.0,
        None,
        False,
        "NT",
        out,
        bias,
        False,
        True,
        None,
        None,
        None,
        False,
    )


@pytest.mark.parametrize("grad_dtype", ["bf16", "fp16", "fp32"])
def test_delayed_bias_gradient_preserves_quantizer_and_parallel_modes(
    stub_module, monkeypatch, grad_dtype
):
    quantized = object()

    class Tensor:
        device = SimpleNamespace(type="musa")
        dtype = grad_dtype
        shape = (4, 8, 16)

        def numel(self):
            return 512

        def reshape(self, *shape):
            assert shape == (-1, 16)
            return self

        def contiguous(self):
            return self

        def sum(self, dim):
            assert dim == 0
            return "bias"

    class Delayed:
        dtype = 5

        def __call__(self, flat):
            assert flat is x
            return quantized

    stub_module(
        "torch",
        Tensor=Tensor,
        bfloat16="bf16",
        float16="fp16",
        float32="fp32",
        musa=SimpleNamespace(get_device_capability=lambda d: (3, 1)),
    )
    stub_module(
        "transformer_engine.pytorch.tensor.float8_tensor", Float8Quantizer=Delayed
    )
    stub_module(
        "transformer_engine_torch", DType=SimpleNamespace(kFloat8E4M3=4, kFloat8E5M2=5)
    )
    native = Mock()
    fn = fp8._delayed_bias_gradient(native)
    ctx = SimpleNamespace(fp8=True, debug=False, use_bias=True, sequence_parallel=True)
    x = Tensor()
    q = Delayed()
    assert fn(ctx, x, False, q) == (quantized, "bias")
    assert fn(ctx, x, True, q) is native.return_value
    ctx.use_bias = False
    assert fn(ctx, x, False, q) is native.return_value
    ctx.use_bias = True
    ctx.debug = True
    assert fn(ctx, x, False, q) is native.return_value
    ctx.debug = False
    assert fn(ctx, x, False, object()) is native.return_value
    x.dtype = "fp64"
    assert fn(ctx, x, False, q) is native.return_value


def test_grouped_weight_grad_preflights_all_experts_and_preserves_empty_destination(
    monkeypatch,
):
    from types import FunctionType

    def original(
        A,
        B,
        out,
        quantization_params,
        out_dtype,
        layout="TN",
        m_splits=None,
        gelu=False,
        grad=False,
        accumulate=False,
        bias=None,
        use_bias=False,
        use_split_accumulator=False,
        D_dtype=None,
        single_output=False,
    ):
        return layout, out, grad, accumulate

    def gemm(a, b, *, out, accumulate, **kwargs):
        assert (
            kwargs["layout"] == "NT"
            and kwargs["grad"]
            and kwargs["use_split_accumulator"]
        )
        if accumulate:
            out.add_(2)
        else:
            out.fill_(2)

    source = FunctionType(
        original.__code__,
        {
            "general_gemm": gemm,
            "_empty_tensor": lambda: torch.empty(0),
        },
        argdefs=original.__defaults__,
    )
    monkeypatch.setattr(
        torch,
        "musa",
        SimpleNamespace(is_current_stream_capturing=lambda: False),
        raising=False,
    )
    validator = Mock(return_value=True)
    monkeypatch.setattr(fp8, "_fp8_expert_wgrad_inputs", validator)
    grouped = fp8._grouped_fp8_wgrad(source)
    dests = [torch.ones(4, 4), torch.ones(4, 4)]
    inputs = [object(), object()]
    kwargs = dict(layout="NT", m_splits=[16, 0], grad=True, use_split_accumulator=True)
    reported, bias, gelu = grouped(
        inputs, inputs, dests, [None, None], torch.float32, accumulate=True, **kwargs
    )
    assert reported is dests and len(bias) == len(gelu) == 2
    assert torch.all(dests[0] == 3) and torch.all(dests[1] == 1)
    grouped(inputs, inputs, dests, [None, None], torch.float32, **kwargs)
    assert torch.all(dests[0] == 2) and torch.all(dests[1] == 0)
    validator.return_value = False
    dests[0].fill_(9)
    layout, unchanged, grad, accumulate = grouped(
        inputs, inputs, dests, [None, None], torch.float32, **kwargs
    )
    assert layout == "NT" and unchanged is dests and grad and not accumulate
    assert torch.all(dests[0] == 9)


@pytest.mark.parametrize("width", [16, 128])
def test_grouped_split_extension_uses_native_for_host_and_offload(
    stub_module, monkeypatch, width
):
    from training_musa_adaptor import backends

    native = Mock()
    monkeypatch.setattr(backends, "musa_available", lambda: True)
    stub_module(
        "transformer_engine.pytorch.tensor.float8_tensor",
        Float8Quantizer=type("Quantizer", (), {}),
    )
    stub_module(
        "transformer_engine_torch", DType=SimpleNamespace(kFloat8E4M3=1, kFloat8E5M2=2)
    )
    wrapped = fp8._grouped_split_quantize(native)
    q = object()
    source = torch.zeros((16, width), dtype=torch.bfloat16)
    assert (
        wrapped.split_quantize(source, [16], [q]) is native.split_quantize.return_value
    )
    native.split_quantize.assert_called_once_with(
        source, [16], [q], disable_bulk_allocation=False
    )
    assert wrapped.other is native.other
    wrapped.split_quantize(source, [16], [q], disable_bulk_allocation=True)
    assert native.split_quantize.call_args.kwargs["disable_bulk_allocation"]
