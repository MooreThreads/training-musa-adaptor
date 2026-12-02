"""Configuration planning stays on CPU; projector batches represent windows."""

from types import SimpleNamespace

import pytest
import torch

from training_musa_adaptor.patches.transformers import model_shapes as patch


def test_plan_respects_cpu_device_inside_meta_context(stub_module):
    # Model the device-context contract without inheriting unrelated vendor
    # factory wrappers installed by earlier integration tests in this process.
    contexts = ["meta"]

    class Device:
        def __init__(self, kind):
            self.type = kind

        def __enter__(self):
            contexts.append(self.type)
            return self

        def __exit__(self, *exc):
            contexts.pop()

    stub_module("torch", musa=SimpleNamespace(is_available=lambda: True), device=Device)

    def original(temporal_patch_size, patch_size, n_layers, n_channels, device="cpu"):
        return contexts[-1], device

    wrapped = patch.replace_scale_plan(original)
    assert wrapped(2, 4, 3, 3) == ("cpu", "cpu")
    assert contexts == ["meta"]
    assert wrapped(2, 4, 3, 3, device="meta") == ("meta", "meta")
    assert contexts == ["meta"]


@pytest.mark.parametrize(
    "batch,length,window,queries", [(2, 7, 3, 1), (3, 11, 5, 2), (1, 4, 4, 2)]
)
def test_projector_matches_independent_window_reference_and_gradients(
    batch, length, window, queries
):
    x = (
        torch.arange(batch * length * 2, dtype=torch.float32)
        .reshape(batch, length, 2)
        .requires_grad_()
    )
    query = torch.nn.Parameter(torch.ones(1, queries, 2))

    def qformer(query_embeds, encoder_hidden_states, **kwargs):
        assert query_embeds.shape[0] == encoder_hidden_states.shape[0]
        return SimpleNamespace(
            last_hidden_state=query_embeds + encoder_hidden_states.mean(1, keepdim=True)
        )

    model = SimpleNamespace(
        query=query, window_size=window, qformer=qformer, linear=torch.nn.Identity()
    )
    result = patch.project_windows(model, x)
    expected = []
    for sample in x.detach():
        pieces = []
        for start in range(0, length, window):
            mean = sample[start : start + window].sum(0) / window
            pieces.append((mean + 1).repeat(queries, 1))
        expected.append(torch.cat(pieces))
    torch.testing.assert_close(result, torch.stack(expected))
    result.sum().backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, queries / window))
    blocks = (length + window - 1) // window
    torch.testing.assert_close(query.grad, torch.full_like(query, batch * blocks))


def test_projector_cpu_calls_original():
    x = torch.ones(2, 3, 4)
    sentinel = object()
    assert patch.replace_projector(lambda self, t: sentinel)(object(), x) is sentinel


def test_mae_only_moves_explicit_double_noise(stub_module):
    class Tensor:
        def __init__(self, dtype="fp64", device="musa"):
            self.dtype = dtype
            self.device = SimpleNamespace(type=device)
            self.ndim = 2
            self.transfers = 0

        def cpu(self):
            self.transfers += 1
            return "cpu-double"

    capture = [False]
    stub_module(
        "torch",
        Tensor=Tensor,
        float64="fp64",
        musa=SimpleNamespace(is_current_stream_capturing=lambda: capture[0]),
    )
    received = []
    wrapped = patch.replace_mae_noise_sort(
        lambda owner, seq, noise=None: received.append((seq, noise))
    )
    seq, noise = Tensor("fp16"), Tensor()
    wrapped(None, seq, noise)
    assert received[-1] == (seq, "cpu-double") and noise.transfers == 1
    for other in [None, Tensor("fp32"), Tensor(device="cpu")]:
        wrapped(None, seq, other)
        assert received[-1] == (seq, other)
    capture[0] = True
    with pytest.raises(RuntimeError, match="eager"):
        wrapped(None, seq, noise)
    assert noise.transfers == 1


def test_topk_index_promotion_is_local(stub_module):
    class Tensor:
        def __init__(self, dtype="int32", device="musa"):
            self.dtype = dtype
            self.device = SimpleNamespace(type=device)

        def to(self, *, dtype):
            return ("promoted", self, dtype)

    stub_module("torch", Tensor=Tensor, int32="int32", int64="int64")
    query = object()
    owner = object()
    wrapped = patch.replace_topk_mask_indices(lambda *args: args)
    indices = Tensor()
    assert wrapped(owner, indices, query, 9) == (
        owner,
        ("promoted", indices, "int64"),
        query,
        9,
    )
    cpu = Tensor(device="cpu")
    assert wrapped(owner, cpu, query, 9)[1] == ("promoted", cpu, "int64")
    for untouched in [Tensor("int64"), Tensor(device="cuda")]:
        assert wrapped(owner, untouched, query, 9) == (owner, untouched, query, 9)


def test_zaya_norm_preserves_cpu_inputs_arguments_and_failure(monkeypatch):
    from torch.overrides import _get_current_function_mode_stack

    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    q = torch.arange(48, dtype=torch.float32).reshape(2, 2, 4, 3).permute(0, 3, 1, 2)
    k = q + 1

    def original(owner, query_states, key_states):
        assert query_states is q and key_states is k
        return query_states.norm(p=2, dim=-1, keepdim=True), key_states.norm(
            p=2, dim=-1, keepdim=True
        )

    wrapped = patch.replace_zaya_qk_norm(original)
    before = _get_current_function_mode_stack()
    actual = wrapped(None, query_states=q, key_states=k)
    for a, b in zip(actual, original(None, q, k), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)

    def fail(*args, **kwargs):
        raise ValueError("norm failed")

    with pytest.raises(ValueError, match="norm failed"):
        patch.replace_zaya_qk_norm(fail)(None, q, k)
    assert _get_current_function_mode_stack() == before
    monkeypatch.setattr(torch.musa, "is_available", lambda: False)
    assert patch.replace_zaya_qk_norm(original) is None


@pytest.mark.parametrize("wrapped_public_method", [False, True])
def test_qwen_cpu_scatter_scope_preserves_indices_and_global_error(
    monkeypatch, wrapped_public_method
):
    import functools

    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    native = torch.Tensor.scatter
    if wrapped_public_method:

        @functools.wraps(native)
        def existing(self, *args, **kwargs):
            return native(self, *args, **kwargs)

        monkeypatch.setattr(torch.Tensor, "scatter", existing)
    indices = torch.tensor([[[0, 2, 3], [1, 1, 3]]], dtype=torch.int32)
    mask = torch.zeros(1, 2, 4, dtype=torch.bool)

    def original(
        owner, hidden_states, position_embeddings, attention_mask, past_key_values
    ):
        assert hidden_states is mask
        return mask.scatter(-1, indices, True)[..., :3]

    from torch.overrides import TorchFunctionMode

    class LegacyScatter(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            if (
                func in (native, torch.Tensor.scatter)
                and len(args) >= 3
                and args[2].dtype == torch.int32
            ):
                raise RuntimeError("scatter(): Expected dtype int64 for index")
            return func(*args, **(kwargs or {}))

    with LegacyScatter():
        expected = torch.tensor([[[True, False, True], [False, True, False]]])
        with pytest.raises(RuntimeError, match="int64"):
            original(None, mask, None, None, None)
        actual = patch.replace_qwen4_cpu_scatter(original)(None, mask, None, None, None)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert indices.dtype == torch.int32 and not mask.any()
        with pytest.raises(RuntimeError, match="int64"):
            original(None, mask, None, None, None)
        monkeypatch.setattr(torch.musa, "is_available", lambda: False)
        assert patch.replace_qwen4_cpu_scatter(original) is None


def test_qwen_eager_cpu_passthrough_and_factory_decline(monkeypatch):
    from unittest.mock import Mock

    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    original = Mock(return_value=object())
    wrapped = patch.replace_qwen4_eager_masked_rows(original)
    owner = object()
    q = torch.ones(1, 1, 2, 4)
    mask = torch.full((1, 1, 2, 2), -torch.inf)
    softmax = torch.nn.functional.softmax
    assert wrapped(owner, q, q, q, mask, 0.5, dropout=0.2) is original.return_value
    original.assert_called_once_with(owner, q, q, q, mask, 0.5, dropout=0.2)
    assert torch.nn.functional.softmax is softmax
    monkeypatch.setattr(torch.musa, "is_available", lambda: False)
    assert patch.replace_qwen4_eager_masked_rows(original) is None


@pytest.mark.musa
def test_qwen_eager_masked_row_device_reference():
    import importlib.util
    import os
    import subprocess
    import sys
    from pathlib import Path

    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    script = Path(__file__).with_name("qwen4_masked_rows_smoke.py")
    env = dict(os.environ, TORCH_DEVICE_BACKEND_AUTOLOAD="0")
    env["PYTHONPATH"] = (
        str(script.parents[1] / "src") + os.pathsep + env.get("PYTHONPATH", "")
    )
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


def test_patchtst_bn_cpu_delegates_and_factory_declines(monkeypatch):
    from unittest.mock import Mock

    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    original = Mock(return_value=object())
    owner = object()
    value = torch.ones(2, 3, 4)
    assert (
        patch.replace_patchtst_batchnorm_layout(original)(owner, value)
        is original.return_value
    )
    original.assert_called_once_with(owner, value)
    monkeypatch.setattr(torch.musa, "is_available", lambda: False)
    assert patch.replace_patchtst_batchnorm_layout(original) is None


@pytest.mark.parametrize(
    "version,expected",
    [
        ("2.7.1", "transformers.patchtst.batchnorm.contiguous-input"),
        ("2.7.2", None),
        ("2.8.0", None),
        ("2.9.0.post1", "transformers.patchtst.batchnorm.contiguous-input.torch29"),
        ("2.9.1", "transformers.patchtst.batchnorm.contiguous-input.torch29"),
        # The torch_musa window is <2.14 (device probes on 2.13.0.post1);
        # 2.14.0 stays refused.
        ("2.10.0", "transformers.patchtst.batchnorm.contiguous-input.torch29"),
        ("2.13.0.post1", "transformers.patchtst.batchnorm.contiguous-input.torch29"),
        ("2.14.0", None),
    ],
)
def test_patchtst_layout_variants_are_disjoint(monkeypatch, version, expected):
    from training_musa_adaptor._engine import compat

    versions = {"transformers": "5.16.1", "torch-musa": version}
    monkeypatch.setattr(compat, "distribution_version", versions.get)
    enabled = [
        spec.id
        for spec in patch.PATCHES
        if spec.id.startswith("transformers.patchtst.batchnorm.contiguous-input")
        and not any(compat.check_version_gate(gate)[0] for gate in spec.version_gates)
    ]
    assert enabled == ([] if expected is None else [expected])


@pytest.mark.musa
def test_patchtst_bn_device_statistics_and_gradients():
    import importlib.util
    import os
    import subprocess
    import sys
    from pathlib import Path

    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    script = Path(__file__).with_name("patchtst_batchnorm_smoke.py")
    env = dict(os.environ, TORCH_DEVICE_BACKEND_AUTOLOAD="0")
    env["PYTHONPATH"] = (
        str(script.parents[1] / "src") + os.pathsep + env.get("PYTHONPATH", "")
    )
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


def test_deepseek_router_cpu_delegates_and_factory_declines(monkeypatch):
    from unittest.mock import Mock

    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    original = Mock(return_value=object())
    owner = SimpleNamespace(num_experts=8)
    value = torch.ones(2, 3, 4)
    assert (
        patch.replace_deepseek_router_topk(original)(owner, value)
        is original.return_value
    )
    original.assert_called_once_with(owner, value)
    monkeypatch.setattr(torch.musa, "is_available", lambda: False)
    assert patch.replace_deepseek_router_topk(original) is None


@pytest.mark.musa
def test_deepseek_router_device_weights_and_gradients():
    import importlib.util
    import os
    import subprocess
    import sys
    from pathlib import Path

    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    script = Path(__file__).with_name("deepseek_router_smoke.py")
    env = dict(os.environ, TORCH_DEVICE_BACKEND_AUTOLOAD="0")
    env["PYTHONPATH"] = (
        str(script.parents[1] / "src") + os.pathsep + env.get("PYTHONPATH", "")
    )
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
    assert result.stdout.count('"status": "passed"') == 18


def test_kimi_position_cpu_delegates_and_factory_declines(monkeypatch):
    from unittest.mock import Mock

    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    original = Mock(return_value=object())
    owner, value, grid = object(), torch.ones(2, 8), torch.tensor([[1, 1, 2]])
    assert (
        patch.replace_kimi_position_embedding_bag(original)(owner, value, grid)
        is original.return_value
    )
    original.assert_called_once_with(owner, value, grid)
    monkeypatch.setattr(torch.musa, "is_available", lambda: False)
    assert patch.replace_kimi_position_embedding_bag(original) is None


@pytest.mark.musa
def test_kimi_position_device_values_and_gradients():
    import importlib.util
    import os
    import subprocess
    import sys
    from pathlib import Path

    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    script = Path(__file__).with_name("kimi_position_smoke.py")
    env = dict(os.environ, TORCH_DEVICE_BACKEND_AUTOLOAD="0")
    env["PYTHONPATH"] = (
        str(script.parents[1] / "src") + os.pathsep + env.get("PYTHONPATH", "")
    )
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
    assert result.stdout.count('"status": "passed"') == 8
    assert result.stdout.count("image/video position outputs and gradients passed") == 2


def test_eomt_sdpa_cpu_delegates_and_factory_declines(monkeypatch):
    from unittest.mock import Mock

    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    original = Mock(return_value=object())
    owner, value = object(), torch.ones(2, 8)
    assert (
        patch.replace_eomt_sdpa_mask_dtype(original)(owner, value)
        is original.return_value
    )
    original.assert_called_once_with(owner, value, attention_mask=None)
    monkeypatch.setattr(torch.musa, "is_available", lambda: False)
    assert patch.replace_eomt_sdpa_mask_dtype(original) is None


@pytest.mark.musa
def test_eomt_sdpa_device_values_gradients_and_backend_ownership():
    import importlib.util
    import os
    import subprocess
    import sys
    from pathlib import Path

    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    script = Path(__file__).with_name("eomt_mask_smoke.py")
    env = dict(os.environ, TORCH_DEVICE_BACKEND_AUTOLOAD="0")
    env["PYTHONPATH"] = (
        str(script.parents[1] / "src") + os.pathsep + env.get("PYTHONPATH", "")
    )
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
    assert result.stdout.count('"status": "passed"') == 16
    assert "OWNERSHIP:" in result.stdout


def test_bark_cache_cpu_and_absent_cache_delegate():
    calls = []

    def original(
        self,
        hidden_states,
        attention_mask=None,
        past_key_values=None,
        use_cache=False,
        output_attentions=False,
        **kwargs,
    ):
        calls.append((self, hidden_states, past_key_values, kwargs))
        return hidden_states

    wrapped = patch.replace_bark_flash_cache_layout(original)
    value = torch.ones(1, 3, 8)
    cache = object()
    assert wrapped(None, value, past_key_values=cache, marker=9) is value
    assert calls == [(None, value, cache, {"marker": 9})]


@pytest.mark.musa
def test_bark_cache_real_layout_and_gradients():
    import importlib.util
    import os
    import subprocess
    import sys
    from pathlib import Path

    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    script = Path(__file__).with_name("bark_cache_smoke.py")
    env = dict(os.environ, TORCH_DEVICE_BACKEND_AUTOLOAD="0")
    env["PYTHONPATH"] = (
        str(script.parents[1] / "src") + os.pathsep + env.get("PYTHONPATH", "")
    )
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
    assert result.stdout.count('"status": "passed"') == 3
    assert "STATIC:" in result.stdout


@pytest.mark.parametrize(
    "version,expected",
    [
        ("2.7.1", "transformers.deepseek-v3.router.valid-topk-indices"),
        ("2.7.2", None),
        ("2.8.0", None),
        ("2.9.0.post1", "transformers.deepseek-v3.router.valid-topk-indices.torch29"),
        ("2.9.1", "transformers.deepseek-v3.router.valid-topk-indices.torch29"),
        # 2.14.0 refused.
        ("2.10.0", "transformers.deepseek-v3.router.valid-topk-indices.torch29"),
        ("2.13.0.post1", "transformers.deepseek-v3.router.valid-topk-indices.torch29"),
        ("2.14.0", None),
    ],
)
def test_router_variants_are_disjoint(monkeypatch, version, expected):
    from training_musa_adaptor._engine import compat

    versions = {"transformers": "5.16.1", "torch-musa": version}
    monkeypatch.setattr(compat, "distribution_version", versions.get)
    enabled = [
        spec.id
        for spec in patch.PATCHES
        if spec.id.startswith("transformers.deepseek-v3.router.valid-topk-indices")
        and not any(compat.check_version_gate(gate)[0] for gate in spec.version_gates)
    ]
    assert enabled == ([] if expected is None else [expected])


@pytest.mark.parametrize(
    "version,allowed",
    [("5.16.0", False), ("5.16.1", True), ("5.19.0", True), ("5.20.0", False)],
)
@pytest.mark.parametrize(
    "patch_id",
    [
        "transformers.deepseek-v3.router.valid-topk-indices.torch29",
        "transformers.eomt.sdpa.fp32-additive-mask.torch29",
    ],
)
def test_model_shape_torch29_hf_gate(
    engine, stub_module, monkeypatch, version, allowed, patch_id
):
    from dataclasses import replace
    from unittest.mock import Mock

    from training_musa_adaptor._engine import compat

    versions = {"transformers": version, "torch-musa": "2.9.0.post1"}
    monkeypatch.setattr(compat, "distribution_version", versions.get)
    before, after = object(), object()
    target = stub_module("router29_gate", forward=before)
    factory = Mock(return_value=after)
    spec = next(p for p in patch.PATCHES if p.id == patch_id)
    engine.register([replace(spec, target="router29_gate:forward", replace=factory)])
    engine.install()
    record = engine.report()["patches"][0]
    if allowed:
        assert record["status"] == "applied" and target.forward is after
        factory.assert_called_once_with(before)
    else:
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        assert target.forward is before
        factory.assert_not_called()


@pytest.mark.parametrize(
    "version,expected",
    [
        ("2.7.1", "transformers.eomt.sdpa.fp32-additive-mask"),
        ("2.7.2", None),
        ("2.8.0", None),
        ("2.9.0.post1", "transformers.eomt.sdpa.fp32-additive-mask.torch29"),
        ("2.9.1", "transformers.eomt.sdpa.fp32-additive-mask.torch29"),
        # 2.14.0 refused.
        ("2.10.0", "transformers.eomt.sdpa.fp32-additive-mask.torch29"),
        ("2.13.0.post1", "transformers.eomt.sdpa.fp32-additive-mask.torch29"),
        ("2.14.0", None),
    ],
)
def test_eomt_variants_are_disjoint(monkeypatch, version, expected):
    from training_musa_adaptor._engine import compat

    versions = {"transformers": "5.16.1", "torch-musa": version}
    monkeypatch.setattr(compat, "distribution_version", versions.get)
    enabled = [
        spec.id
        for spec in patch.PATCHES
        if spec.id.startswith("transformers.eomt.sdpa.fp32-additive-mask")
        and not any(compat.check_version_gate(gate)[0] for gate in spec.version_gates)
    ]
    assert enabled == ([] if expected is None else [expected])
