"""CPU contracts for the functional LayerNorm/RMSNorm fallback."""

from types import SimpleNamespace

import pytest

from training_musa_adaptor.patches.megatron import layer_norm as _layer_norm


@pytest.fixture(autouse=True)
def _musa_factory_environment(monkeypatch):
    # CPU contract tests exercise the replacement independently of host hardware.
    monkeypatch.setattr(_layer_norm, "_musa_live", lambda: True)


torch = pytest.importorskip("torch")


def _config(normalization="LayerNorm", zero_centered=False, sequence_parallel=True):
    return SimpleNamespace(
        normalization=normalization,
        layernorm_zero_centered_gamma=zero_centered,
        sequence_parallel=sequence_parallel,
        persist_layer_norm=True,
    )


@pytest.fixture()
def norm_class():
    return _layer_norm._pure_torch_layer_norm(object())


@pytest.mark.parametrize("normalization", ["LayerNorm", "RMSNorm"])
@pytest.mark.parametrize("zero_centered", [False, True])
@pytest.mark.parametrize("hidden_size", [4, (2, 4), torch.Size([4])])
def test_forward_backward_matches_reference(
    norm_class, normalization, zero_centered, hidden_size
):
    config = _config(normalization, zero_centered)
    # Deliberately omit the normalization keyword, exactly as TransformerBlock does.
    norm = norm_class(config, hidden_size, eps=1e-5).double()
    shape = norm.hidden_size
    assert isinstance(shape, torch.Size)
    x = torch.randn((3, *shape), dtype=torch.float64, requires_grad=True)
    reference_x = x.detach().clone().requires_grad_(True)
    with torch.no_grad():
        norm.weight.uniform_(-0.25, 0.25)
        if norm.bias is not None:
            norm.bias.uniform_(-0.25, 0.25)
    reference_weight = norm.weight.detach().clone().requires_grad_(True)
    reference_bias = (
        norm.bias.detach().clone().requires_grad_(True)
        if norm.bias is not None
        else None
    )
    gamma = reference_weight + 1 if zero_centered else reference_weight
    if normalization == "LayerNorm":
        reference = torch.nn.functional.layer_norm(
            reference_x, shape, gamma, reference_bias, 1e-5
        )
    else:
        dimensions = tuple(range(-len(shape), 0))
        reference = reference_x * torch.rsqrt(
            reference_x.square().mean(dimensions, keepdim=True) + 1e-5
        )
        reference = reference * gamma
    output = norm(x)
    torch.testing.assert_close(output, reference)
    assert (
        output._base is None
    ), "pipeline output deallocation requires a viewless tensor"
    gradient = torch.randn_like(output)
    output.backward(gradient)
    reference.backward(gradient)
    torch.testing.assert_close(x.grad, reference_x.grad)
    torch.testing.assert_close(norm.weight.grad, reference_weight.grad)
    if reference_bias is not None:
        torch.testing.assert_close(norm.bias.grad, reference_bias.grad)


@pytest.mark.parametrize("normalization", ["LayerNorm", "RMSNorm"])
@pytest.mark.parametrize("zero_centered", [False, True])
def test_initialization_state_dict_and_optimizer_markers(
    norm_class, normalization, zero_centered
):
    config = _config(normalization, zero_centered)
    # Config wins over the legacy constructor hints, like upstream's implementation.
    norm = norm_class(config, 4, zero_centered_gamma=not zero_centered)
    torch.testing.assert_close(
        norm.weight, torch.full((4,), 0.0 if zero_centered else 1.0)
    )
    assert norm.weight.sequence_parallel is True
    assert norm.sequence_parallel is True
    assert norm.persist_layer_norm is False
    assert norm.config is config
    if normalization == "RMSNorm":
        assert norm.bias is None
        assert set(norm.state_dict()) == {"weight"}
    else:
        torch.testing.assert_close(norm.bias, torch.zeros(4))
        assert norm.bias.sequence_parallel is True
        assert set(norm.state_dict()) == {"weight", "bias"}
    clone = norm_class(config, 4)
    clone.load_state_dict(norm.state_dict(), strict=True)
    x = torch.randn(2, 4)
    torch.testing.assert_close(norm(x), clone(x))
    with torch.no_grad():
        norm.weight.fill_(9)
    norm.reset_parameters()
    torch.testing.assert_close(norm.weight, clone.weight)


def test_unknown_normalization_fails_instead_of_silently_using_layernorm(norm_class):
    with pytest.raises(ValueError, match="Unsupported normalization"):
        norm_class(_config("TypoNorm"), 4)


def test_config_normalization_overrides_constructor_default(norm_class):
    norm = norm_class(_config("RMSNorm"), 4, normalization="LayerNorm")
    assert norm.normalization == "RMSNorm"
    assert norm.bias is None


def test_constructor_normalization_is_fallback_for_older_config(norm_class):
    config = _config()
    del config.normalization
    norm = norm_class(config, 4, normalization="RMSNorm")
    assert norm.normalization == "RMSNorm"
    assert norm.bias is None


def test_block_norm_uses_current_local_class(stub_module, norm_class):
    stub_module("megatron.core.fusions.fused_layer_norm", FusedLayerNorm=norm_class)
    assert _layer_norm._block_layer_norm_impl(object()) is norm_class


@pytest.mark.parametrize("installed", [False, True])
def test_availability_flags_require_installed_fallback(
    stub_module, norm_class, installed
):
    local_class = norm_class if installed else type("UpstreamNorm", (), {})
    stub_module("megatron.core.fusions.fused_layer_norm", FusedLayerNorm=local_class)
    assert _layer_norm._fallback_available_flag(False) is (True if installed else None)
    assert _layer_norm._persistent_available_flag(True) is (
        False if installed else None
    )


@pytest.mark.parametrize(
    ("patch_id", "expected"),
    [
        (
            "megatron.te.layer-norm-linear.unfused",
            ("megatron-core >=0.9,<0.20", "transformer_engine >=2.0,<2.1"),
        ),
        (
            "megatron.transformer-block.layer-norm.impl-local",
            ("megatron-core >=0.8,<0.20", "transformer_engine >=2.0,<2.1"),
        ),
        (
            "megatron.te.norm.unfused-musa",
            ("megatron-core >=0.9,<0.17.0rc0", "transformer_engine >=2.0,<2.1"),
        ),
        (
            "megatron.te.norm.unfused-musa.core17",
            ("megatron-core >=0.17.0rc0,<0.21", "transformer_engine >=2.0,<2.1"),
        ),
    ],
)
def test_layer_norm_te_patches_declare_version_gates(patch_id, expected):
    """TE-abort fallbacks carry the megatron-core envelope of their Megatron
    target alongside the declarative 2.0.x TE gate."""
    gates = {p.id: p.version_gates for p in _layer_norm.PATCHES}
    assert gates[patch_id] == expected


def _norm_fallback_stub(config, hidden_size, eps):
    return ("fallback", hidden_size, eps)


def _tenorm_core17_upstream(config, hidden_size, eps=1e-5, has_residual=False):
    return ("upstream", hidden_size, eps, has_residual)


def test_te_norm_core17_keeps_upstream_only_for_fused_residual(monkeypatch):
    monkeypatch.setattr(
        _layer_norm, "_te_norm_unfused", lambda original: _norm_fallback_stub
    )
    tenorm = _layer_norm._te_norm_unfused_core17(_tenorm_core17_upstream)
    fused = SimpleNamespace(fused_residual_rmsnorm=True)
    plain = SimpleNamespace(fused_residual_rmsnorm=False)

    # Both opt-ins set: upstream builds TEFusedResidualRMSNorm (not emulated).
    assert tenorm(fused, 8, 1e-6, has_residual=True) == ("upstream", 8, 1e-6, True)
    # Either opt-in missing: the functional fallback, as below core 0.17.
    assert tenorm(fused, 8, 1e-6) == ("fallback", 8, 1e-6)
    assert tenorm(plain, 8, 1e-6, True) == ("fallback", 8, 1e-6)
    assert tenorm(SimpleNamespace(), 8) == ("fallback", 8, 1e-5)
    assert tenorm._tma_fallback


def test_te_norm_core17_declines_with_its_base_factory(monkeypatch):
    monkeypatch.setattr(_layer_norm, "_te_norm_unfused", lambda original: None)
    assert _layer_norm._te_norm_unfused_core17(_tenorm_core17_upstream) is None


def test_te_norm_gates_split_at_core_0_17():
    """Exactly one TENorm drop-in applies per checked release line, so the
    three-argument one never meets a has_residual caller."""
    from packaging.specifiers import SpecifierSet
    from packaging.version import Version

    gates = {
        p.id: [g for g in p.version_gates if g.startswith("megatron-core")]
        for p in _layer_norm.PATCHES
        if p.id.startswith("megatron.te.norm.unfused-musa")
    }
    expected = {
        "0.16.1": "megatron.te.norm.unfused-musa",
        "0.17.0rc0.dev5": "megatron.te.norm.unfused-musa",
        "0.17.0rc0": "megatron.te.norm.unfused-musa.core17",
        "0.17.0": "megatron.te.norm.unfused-musa.core17",
        "0.18.0": "megatron.te.norm.unfused-musa.core17",
        "0.19.1": "megatron.te.norm.unfused-musa.core17",
        # core_v0.20.0 and core_v0.20.1 keep the four-argument TENorm.__new__
        # unchanged (verified in /home/Megatron-LM-v0.20.1
        # extensions/transformer_engine.py:1171-1192; the 0.20.0 tag differs
        # only outside TENorm), so the core17 variant still owns the 0.20
        # release lines. <0.21 is the check boundary.
        "0.20.0": "megatron.te.norm.unfused-musa.core17",
        "0.20.1": "megatron.te.norm.unfused-musa.core17",
    }
    for version, owner in expected.items():
        hits = [
            pid
            for pid, specs in gates.items()
            if all(
                SpecifierSet(spec.split(" ", 1)[1], prereleases=True).contains(
                    Version(version)
                )
                for spec in specs
            )
        ]
        assert hits == [owner], (version, hits)


def test_gated_norm_uses_original_general_offsets(stub_module, monkeypatch):
    import textwrap

    def gated_norm_fwd():
        pass

    prefix = "def gated_norm_fwd():\n"
    branch = f"    if {_layer_norm._FLAT_STRIDES}:\n        xoff = off\n    else:\n"
    tail = "    return xoff, GATE_STRIDES[3]\n"
    source = prefix + branch + textwrap.indent(_layer_norm._X_OFFSETS, "    ") + tail
    original = SimpleNamespace(fn=gated_norm_fwd, src=source)
    stub_module("triton", jit=lambda fn: SimpleNamespace(fn=fn, src=source))
    patched = _layer_norm._gated_norm_strided_kernel(original)
    assert original.src == source and patched.fn is original.fn
    expected = prefix + _layer_norm._X_OFFSETS + tail
    assert patched.src == expected.replace("X_STRIDES[", "X_STRIDES.value[").replace(
        "GATE_STRIDES[", "GATE_STRIDES.value["
    )
    original.src += "# another owner\n"
    assert _layer_norm._gated_norm_strided_kernel(original) is None
