"""CPU dispatch keeps the native Hub wrapper and explicit replacements intact."""

import functools
import inspect
from types import SimpleNamespace

import pytest
import torch

from training_musa_adaptor.patches.transformers import hub_kernels as patch


@pytest.mark.parametrize("module", [False, True])
def test_cpu_reference_gradients_and_kernel_ownership(monkeypatch, module):
    if module:
        pytest.importorskip("kernels", reason="the Hub-module case needs kernels")
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    created, dispatched = [], []
    marker = object()

    def original_factory(name, package, internal_path=None):
        assert package == "fla" and internal_path == "ops.gated_delta_rule"

        def decorate(function):
            @functools.wraps(function)
            def accelerated(*args, **kwargs):
                dispatched.append((args, kwargs))
                return marker

            result = accelerated
            if module:
                from kernels import use_kernel_forward_from_hub

                result = use_kernel_forward_from_hub(name)(accelerated)
            created.append(result)
            return result

        return decorate

    def reference(query, *, multiplier=2.0, **kwargs):
        return query.square() * multiplier

    decorate = patch.replace_fla_cpu_fallback(original_factory)(
        "chunk_gated_delta_rule", "fla", internal_path="ops.gated_delta_rule"
    )
    wrapped = decorate(reference)
    query = torch.tensor([1.5, -0.75], requires_grad=True)
    actual = wrapped(query=query, multiplier=3.0)
    actual.sum().backward()
    torch.testing.assert_close(actual, query.detach().square() * 3, rtol=0, atol=0)
    torch.testing.assert_close(query.grad, query.detach() * 6, rtol=0, atol=0)
    assert not dispatched
    # Keep original dispatch for non-CPU and unsupported packed/scale requests.
    other = torch.empty(2, device="meta")
    assert wrapped(other, multiplier=3) is marker
    assert dispatched[-1] == ((other,), {"multiplier": 3})
    assert wrapped(query, scale=0.25) is marker
    assert wrapped(query, cu_seqlens=torch.tensor([0, 2])) is marker
    if module:
        try:
            from kernels.layer.layer import _replace_forward
        except ImportError:
            # kernels 0.19 relocated layer internals under _internals.
            from kernels._internals.layer.layer import _replace_forward

        assert wrapped is created[0]
        assert wrapped.kernel_layer_name == "chunk_gated_delta_rule"
        assert inspect.signature(wrapped.forward) == inspect.signature(reference)
        original_class = type(wrapped)

        class ExplicitKernel(torch.nn.Module):
            def forward(self, *args, **kwargs):
                return "explicit kernel"

        _replace_forward(wrapped, ExplicitKernel)
        assert wrapped(query) == "explicit kernel"
        # Kernelize's own fallback restores the generated class implementation.
        _replace_forward(wrapped, original_class)
        torch.testing.assert_close(wrapped(query), reference(query))
    else:
        assert inspect.signature(wrapped) == inspect.signature(reference)


def test_other_packages_decline_and_exceptions(monkeypatch):
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    decorate = object()
    factory = patch.replace_fla_cpu_fallback(lambda *args, **kwargs: decorate)
    assert factory("causal_conv1d_fn", "causal_conv1d") is decorate
    assert factory("unknown_kda", "fla") is decorate
    error = RuntimeError("original import failure")

    def fail(*args, **kwargs):
        raise error

    with pytest.raises(RuntimeError) as caught:
        patch.replace_fla_cpu_fallback(fail)("chunk_gated_delta_rule", "fla")
    assert caught.value is error
    monkeypatch.setattr(torch.musa, "is_available", lambda: False)
    assert patch.replace_fla_cpu_fallback(fail) is None


@pytest.mark.parametrize(
    "package,value,applied",
    [
        ("transformers", "5.16.0", False),
        ("transformers", "5.16.1", True),
        ("transformers", "5.20.0", False),
        # The kernels window is ">=0.16,<0.20"; boundaries are probed just
        # outside that interval and
        # in-window lines are probed for acceptance.
        ("kernels", "0.15.9", False),
        ("kernels", "0.20.0", False),
        ("kernels", "0.17.0", True),
        ("kernels", "0.19.1", True),
        # The fla-core clause bounds the audited 0.5 line: the positional
        # displacement (gk/gv between g and beta) and the unimplemented
        # recurrent backward are only evidenced there.
        ("fla-core", "0.4.9", False),
        ("fla-core", "0.5.0", True),
        ("fla-core", "0.5.2", True),
        ("fla-core", "0.6.0", False),
    ],
)
def test_fallback_gate_boundaries(
    engine, stub_module, monkeypatch, package, value, applied
):
    from dataclasses import replace
    from unittest.mock import Mock

    from training_musa_adaptor._engine import compat as _compat

    versions = {"transformers": "5.16.1", "kernels": "0.16.2", "fla-core": "0.5.2"}
    versions[package] = value
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    original = object()
    target = stub_module("cpu_fallback_gate_target", decorator=original)
    replacement = object()
    factory = Mock(return_value=replacement)
    spec = next(
        p for p in patch.PATCHES if p.id == "transformers.hub-kernels.fla-cpu-fallback"
    )
    engine.register(
        [replace(spec, target="cpu_fallback_gate_target:decorator", replace=factory)]
    )
    engine.install()
    record = engine.report()["patches"][0]
    if applied:
        assert record["status"] == "applied"
        assert target.decorator is replacement
        factory.assert_called_once_with(original)
    else:
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        assert target.decorator is original
        factory.assert_not_called()


@pytest.mark.parametrize("name", ["chunk_kda", "fused_recurrent_kda"])
def test_kda_cpu_shared_contract_only(monkeypatch, name):
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    calls = []
    marker = object()

    def factory(*args, **kwargs):
        def decorate(reference):
            def accelerated(*args, **kwargs):
                calls.append((args, kwargs))
                return marker

            return accelerated

        return decorate

    def reference(query, key, value, g, beta, **kwargs):
        return query * key + value

    wrapped = patch.replace_fla_cpu_fallback(factory)(name, "fla")(reference)
    query = torch.tensor([2.0], requires_grad=True)
    args = (query, torch.tensor([3.0]), torch.tensor([4.0]), None, None)
    result = wrapped(
        *args,
        output_final_state=True,
        input_ids=torch.tensor([7]),
        output_router_logits=False,
    )
    result.sum().backward()
    assert result.item() == 10 and query.grad.item() == 3
    assert not calls
    for options in (
        {"scale": 0.5},
        {"cu_seqlens": torch.tensor([0, 1])},
        {"use_gate_in_kernel": True},
        {"state_v_first": True},
        {"return_intermediate_states": True},
        {"cp_context": object()},
        {"unknown_option": True},
    ):
        assert wrapped(*args, **options) is marker
        assert calls[-1][1] is not options
        assert calls[-1][1].keys() == options.keys()
    assert wrapped(*args, 0.5) is marker
    meta_args = (torch.empty(1, device="meta"), *args[1:])
    assert wrapped(*meta_args) is marker


@pytest.fixture()
def musa_runtime():
    pytest.importorskip("torch_musa")
    if not torch.musa.is_available():
        pytest.skip("no visible MUSA device")
    return torch


@pytest.mark.musa
def test_musa_dense_recurrent_routes_to_torch_reference(musa_runtime):
    """fla 0.5.x 位移与未实现 recurrent backward 的真实设备验收。

    稠密 MUSA recurrent 位置/关键字调用（≤5 位置参数、共享关键字契约）走
    捕获 Torch 体并保持梯度回流；第 6 位置参数、scale、head_first、未知
    关键字、cu_seqlens、chunk/KDA 名与 meta 设备保持 FLA 派发。
    """
    calls = []
    marker = object()

    def factory(func_name, package, internal_path=None):
        assert package == "fla"

        def decorate(torch_function):
            def hub_implementation(*args, **kwargs):
                calls.append((args, kwargs))
                return marker

            return hub_implementation

        return decorate

    def reference(query, key, value, g, beta, **kwargs):
        return query.square()

    build = patch.replace_fla_cpu_fallback(factory)
    assert build is not None
    recurrent = build("fused_recurrent_gated_delta_rule", "fla")(reference)
    chunk = build("chunk_gated_delta_rule", "fla")(reference)
    kda = build("fused_recurrent_kda", "fla")(reference)

    q = torch.randn(4, device="musa", requires_grad=True)
    k = torch.randn(4, device="musa")
    v = torch.randn(4, device="musa")

    # 位置形式 (q, k, v, g, beta)：位移面所在，路由 Torch 体。
    out = recurrent(q, k, v, None, None)
    torch.testing.assert_close(out, q.detach().square(), rtol=0, atol=0)
    out.sum().backward()
    assert torch.isfinite(q.grad).all()
    assert not calls

    # 模型前向关键字形式（g=/beta= + 共享关键字契约）同样路由并回流梯度。
    q2 = torch.randn(4, device="musa", requires_grad=True)
    out2 = recurrent(
        q2,
        k,
        v,
        g=None,
        beta=torch.ones(4, device="musa"),
        initial_state=None,
        output_final_state=False,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=None,
    )
    torch.testing.assert_close(out2, q2.detach().square(), rtol=0, atol=0)
    out2.sum().backward()
    assert torch.isfinite(q2.grad).all()
    assert not calls

    # 契约外保持 FLA 派发：第 6 位置参数、scale、head_first、未知关键字、
    # cu_seqlens、chunk 名、KDA 名、meta 设备。
    dense = (q.detach(), k, v, None, None)
    assert recurrent(*dense, None) is marker
    assert recurrent(*dense, scale=0.25) is marker
    assert recurrent(*dense, head_first=True) is marker
    assert recurrent(*dense, unknown_option=True) is marker
    assert recurrent(*dense, cu_seqlens=torch.tensor([0, 4])) is marker
    assert chunk(q.detach(), k, v, None, None) is marker
    assert kda(q.detach(), k, v, None, None) is marker
    assert recurrent(torch.empty(4, device="meta"), k, v, None, None) is marker
    assert len(calls) == 8


def test_v517_resolution_and_warning_are_inherited(monkeypatch):
    """5.17.0 added the nested-module import and a fallback warning.

    The wrapper only adds the CPU dispatch layer around whatever the captured
    decorator built, so both the nested resolution (``full_module_path``) and
    the warning stay upstream's; the CPU query must still reach the captured
    Torch function even when the resolved implementation is a Hub kernel.
    """
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    resolved, warned, dispatched = [], [], []
    marker = object()

    def original_factory(func_name, package, internal_path=None):
        # Mirrors the 5.17+ body: the package root does not expose the nested
        # module, so the implementation is resolved through the module path.
        assert (func_name, package, internal_path) == (
            "chunk_kda",
            "fla",
            "ops.kda",
        )
        resolved.append(f"{package}.{internal_path}")

        def decorator(torch_function):
            def hub_implementation(*args, **kwargs):
                dispatched.append(kwargs)
                return marker

            def wrapped(*args, **kwargs):
                if not dispatched:
                    warned.append(func_name)
                return hub_implementation(*args, **kwargs)

            return wrapped

        return decorator

    def reference(query, *, multiplier=2.0, **kwargs):
        return query.square() * multiplier

    decorate = patch.replace_fla_cpu_fallback(original_factory)(
        "chunk_kda", "fla", internal_path="ops.kda"
    )
    wrapped = decorate(reference)
    query = torch.tensor([2.0], requires_grad=True)
    actual = wrapped(query=query)
    torch.testing.assert_close(actual, query.detach().square() * 2)
    assert resolved == ["fla.ops.kda"]
    assert warned == [] and dispatched == []
    # Non-CPU queries and non-shared KDA keywords keep the Hub implementation.
    assert wrapped(torch.empty(1, device="meta")) is marker
    assert dispatched and warned == ["chunk_kda"]
    assert wrapped(query, multiplier=3) is marker
