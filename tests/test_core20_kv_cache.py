"""Paged KV launch guards can be checked without allocating device memory."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor.patches.megatron import inference


def test_kv_append_preserves_other_devices_and_skips_empty_launch(
    stub_module, monkeypatch
):
    kernel = Mock()
    ops = SimpleNamespace(HAVE_TRITON=True, _append_kv_cache_kernel=kernel)
    stub_module("megatron.core.inference.contexts", fused_kv_append_kernel=ops)
    native = Mock()

    def native_fn(layer, k, v, buf, count, block_idx, pos, dummy):
        return native(layer, k, v, buf, count, block_idx, pos, dummy)

    append = inference._paged_kv_append(native_fn)
    cpu = SimpleNamespace(device=SimpleNamespace(type="cpu"))
    args = (1, cpu, cpu, cpu, 0, None, None, 2)
    assert append(*args) is native.return_value
    native.assert_called_once_with(*args)
    musa = SimpleNamespace(device=SimpleNamespace(type="musa"), size=lambda dim: 1)
    assert append(1, musa, musa, musa, 0, None, None, 2) is None
    with pytest.raises(ValueError, match="share a device"):
        append(1, musa, cpu, musa, 0, None, None, 2)
    with pytest.raises(ValueError, match="indices"):
        append(1, musa, musa, musa, 3, cpu, cpu, 2)
    kernel.assert_not_called()


def test_kv_append_declines_without_upstream_triton(stub_module, monkeypatch):
    ops = SimpleNamespace(HAVE_TRITON=False)
    stub_module("megatron.core.inference.contexts", fused_kv_append_kernel=ops)
    assert inference._paged_kv_append(lambda a, b, c, d, e, f, g, h: None) is None


def test_kv_append_declines_changed_source():
    assert inference._paged_kv_append(lambda *args: None) is None


@pytest.mark.parametrize(
    "policy,implementations",
    [("auto", ()), ("force", ("mate",)), ("force", ("te_unfused",)), ("upstream", ())],
)
def test_prefill_preserves_normal_calls_and_respects_forced_provider(
    monkeypatch, policy, implementations
):
    from training_musa_adaptor import activation
    from training_musa_adaptor.ops.attention import NoCompatibleImplementation

    monkeypatch.setattr(inference.compat, "module_source_contains", lambda *args: True)
    selection = SimpleNamespace(policy=policy, implementations=implementations)
    get_attention = Mock(return_value=selection)
    monkeypatch.setattr(
        activation,
        "ENGINE",
        SimpleNamespace(
            config=SimpleNamespace(config=SimpleNamespace(attention=get_attention))
        ),
    )
    native = Mock()
    wrapper = inference._paged_prefill(native)
    assert wrapper is not None
    # Factory must not read or freeze config before the first real call.
    get_attention.assert_not_called()
    cpu = torch.empty(0)
    args = (cpu, cpu, cpu, None, None, 0, 0)
    assert wrapper(*args, block_table=cpu) is native.return_value
    native.assert_called_once_with(
        *args, 0.0, None, False, (-1, -1), 0.0, None, False, False, cpu
    )
    q = SimpleNamespace(
        device=SimpleNamespace(type="musa"),
        dtype=torch.bfloat16,
        shape=(1, 8, 32),
        requires_grad=True,
    )
    with torch.inference_mode(False):
        if policy == "force":
            with pytest.raises(NoCompatibleImplementation, match=implementations[0]):
                wrapper(
                    q, q, q, None, None, 1, 1, return_attn_probs=True, block_table=q
                )
        else:
            assert (
                wrapper(
                    q, q, q, None, None, 1, 1, return_attn_probs=True, block_table=q
                )
                is native.return_value
            )
            assert native.call_args.args[-2:] == (True, q)


def test_paged_prefill_targets_flash_attn_and_rebinds_megatron():
    spec = next(
        p for p in inference.PATCHES if p.id == "megatron.inference.paged-prefill.mate"
    )
    assert spec.target == "flash_attn.flash_attn_interface:flash_attn_varlen_func"
    assert "flash_attn" in spec.rebind_prefixes
    assert "megatron.core.transformer.attention" in spec.rebind_prefixes


def test_paged_prefill_declines_unknown_vendor_source(monkeypatch):
    monkeypatch.setattr(inference.compat, "module_source_contains", lambda *args: None)
    assert inference._paged_prefill(Mock()) is None


def test_paged_decode_preserves_other_backends_and_native_arguments(monkeypatch):
    from types import FunctionType

    from training_musa_adaptor import activation

    def native(
        q,
        k_cache,
        v_cache,
        k=None,
        v=None,
        rotary_cos=None,
        rotary_sin=None,
        cache_seqlens=None,
        cache_batch_idx=None,
        cache_leftpad=None,
        block_table=None,
        softmax_scale=None,
        causal=False,
        window_size=(-1, -1),
        softcap=0.0,
        rotary_interleaved=True,
        alibi_slopes=None,
        num_splits=0,
        return_softmax_lse=False,
    ):
        return q, k_cache, v_cache, k, block_table

    state = {"flash_attn_cuda": object()}
    raw = FunctionType(native.__code__, state, argdefs=native.__defaults__)
    raw.__kwdefaults__ = native.__kwdefaults__
    monkeypatch.setattr(inference.compat, "source_digest_matches", lambda *args: True)
    settings = SimpleNamespace(policy="auto", implementations=())
    get_attention = Mock(return_value=settings)
    monkeypatch.setattr(
        activation,
        "ENGINE",
        SimpleNamespace(
            config=SimpleNamespace(config=SimpleNamespace(attention=get_attention))
        ),
    )
    assert inference._paged_decode(raw) is None
    state["flash_attn_cuda"] = None
    wrapped = inference._paged_decode(raw)
    assert wrapped is not None
    # Factory must not read or freeze config before call time.
    get_attention.assert_not_called()
    cpu = torch.zeros(1)
    marker = object()
    settings.policy = "upstream"
    result = wrapped(cpu, None, None, k=marker, block_table=cpu)
    assert result[0] is cpu and result[3] is marker and result[4] is cpu
    settings.policy = "auto"
    result = wrapped(cpu, None, None, k=marker, block_table=cpu)
    assert result[0] is cpu and result[3] is marker and result[4] is cpu
    with pytest.raises(TypeError):
        wrapped(cpu, None, None, unexpected=True)
