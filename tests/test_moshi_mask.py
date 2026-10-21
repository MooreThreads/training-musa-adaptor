"""Only missing eager masks are synthesized; embeddings execute exactly once."""

import types
from unittest.mock import Mock

import pytest

from tests.conftest import integration_env
from training_musa_adaptor.patches.transformers import model_shapes as patch


@pytest.fixture
def setup_mask(stub_module):
    class Tensor:
        def __init__(self, device="musa"):
            self.device = types.SimpleNamespace(type=device)

    stub_module("torch", Tensor=Tensor)
    embeds = Tensor()
    model = types.SimpleNamespace(
        config=types.SimpleNamespace(_attn_implementation="eager"),
        embed_tokens=Mock(return_value=embeds),
    )
    mask = object()
    builder = Mock(return_value=mask)
    calls = []

    def original(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        **kwargs,
    ):
        calls.append(
            dict(
                self=self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                **kwargs,
            )
        )
        return attention_mask

    original = types.FunctionType(
        original.__code__,
        dict(original.__globals__, create_causal_mask=builder),
        argdefs=original.__defaults__,
        closure=original.__closure__,
    )
    return types.SimpleNamespace(
        Tensor=Tensor,
        model=model,
        embeds=embeds,
        mask=mask,
        builder=builder,
        calls=calls,
        call=patch.replace_moshi_eager_missing_mask(original),
    )


@pytest.mark.parametrize("provided_embeds", [False, True])
def test_missing_mask_preserves_packing_inputs_and_embedding_count(
    setup_mask, provided_embeds
):
    s = setup_mask
    ids, positions, cache = s.Tensor(), object(), object()
    kwargs = {"inputs_embeds": s.embeds} if provided_embeds else {"input_ids": ids}
    assert (
        s.call(
            s.model, position_ids=positions, past_key_values=cache, marker=7, **kwargs
        )
        is s.mask
    )
    s.builder.assert_called_once_with(
        config=s.model.config,
        inputs_embeds=s.embeds,
        attention_mask=None,
        past_key_values=cache,
        position_ids=positions,
    )
    if provided_embeds:
        s.model.embed_tokens.assert_not_called()
    else:
        s.model.embed_tokens.assert_called_once_with(ids)
    assert s.calls[0]["inputs_embeds"] is s.embeds
    assert (
        s.calls[0]["position_ids"] is positions
        and s.calls[0]["past_key_values"] is cache
    )
    assert s.calls[0]["marker"] == 7


@pytest.mark.parametrize("case", ["cpu", "mask", "sdpa", "subclass"])
def test_other_calls_stay_original(setup_mask, case):
    s = setup_mask
    value, mask = s.Tensor(), None
    if case == "cpu":
        value = s.Tensor("cpu")
    elif case == "mask":
        mask = object()
    elif case == "sdpa":
        s.model.config._attn_implementation = "sdpa"
    else:
        value = type("Subclass", (s.Tensor,), {})()
    assert s.call(s.model, input_ids=value, attention_mask=mask) is mask
    s.builder.assert_not_called()
    s.model.embed_tokens.assert_not_called()
    assert s.calls[0]["input_ids"] is value


def test_builder_error_propagates_once(setup_mask):
    s = setup_mask
    error = ValueError("invalid mask configuration")
    s.builder.side_effect = error
    with pytest.raises(ValueError) as caught:
        s.call(s.model, input_ids=s.Tensor())
    assert caught.value is error and not s.calls
    assert s.builder.call_count == s.model.embed_tokens.call_count == 1


@pytest.mark.musa
def test_real_moshi_mask_gradients_and_cache():
    import importlib.util
    import subprocess
    import sys
    from pathlib import Path

    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    script = Path(__file__).with_name("moshi_mask_smoke.py")
    env = integration_env()
    result = subprocess.run(
        [sys.executable, str(script)],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    if result.returncode == 77:
        pytest.skip("no visible MUSA device")
    assert result.returncode == 0, result.stdout + result.stderr
    assert '"status": "passed"' in result.stdout


@pytest.mark.parametrize(
    "version,accepted",
    [
        ("5.16.0", False),
        ("5.16.1", True),
        ("5.17.0", True),
        ("5.18.0", False),
    ],
)
def test_mask_patch_stops_where_upstream_builds_the_mask(
    version, accepted, monkeypatch
):
    """5.18.0 calls ``create_causal_mask`` unconditionally.

    The wrapper exists for the 5.16/5.17 guard that skipped mask creation when
    ``attention_mask`` was None; from 5.18.0 on it must not be applied at all.
    """
    from training_musa_adaptor._engine import compat as _compat

    spec = next(
        item
        for item in patch.PATCHES
        if item.id == "transformers.moshi.eager.missing-causal-mask"
    )
    assert spec.version_gates == (
        "transformers >=5.16.1,<5.18",
        "torch_musa >=2.7.1,<2.9.1,!=2.8.*",
    )
    monkeypatch.setattr(_compat, "distribution_version", lambda _: version)
    blocked, detail = _compat.check_version_gate(spec.version_gates[0])
    assert blocked is (not accepted), detail
