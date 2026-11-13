"""The vendor step allocation is explicit without changing ambient device state."""

import ast
import inspect
import textwrap
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor.patches.torch import optimizer as patch


def _init_group(
    self,
    group,
    params_with_grad,
    grads,
    exp_avgs,
    exp_avg_sqs,
    max_exp_avg_sqs,
    state_steps,
):
    self.step = torch.zeros((), dtype=torch.float32)
    self.moment = torch.zeros_like(group["params"][0])
    return state_steps


@pytest.fixture
def supported_source(monkeypatch):
    node = ast.parse(textwrap.dedent(inspect.getsource(_init_group))).body[0]
    monkeypatch.setattr(patch, "_INIT_SHA", patch._ast_digest(node))
    return _init_group


def test_allocation_and_signature(supported_source):
    fixed = patch.replace_adamw_init_group(supported_source)
    assert inspect.signature(fixed, follow_wrapped=False) == inspect.signature(
        supported_source
    )
    assert fixed.__globals__ is supported_source.__globals__
    for device in ("cpu", "meta"):
        owner = SimpleNamespace()
        with torch.device(device):
            parameter = torch.ones(3)
            marker = []
            assert (
                fixed(owner, {"params": [parameter]}, [], [], [], [], [], marker)
                is marker
            )
            assert torch.zeros(()).device.type == device
        assert owner.step.device.type == "cpu"
        assert owner.step.dtype == torch.float32 and owner.step.shape == ()
        assert owner.moment.device.type == device
    with pytest.raises(KeyError):
        fixed(SimpleNamespace(), {}, [], [], [], [], [], [])
    with pytest.raises(TypeError):
        fixed(SimpleNamespace())


def test_unknown_source_and_callable_decline():
    assert patch.replace_adamw_init_group(_init_group) is None
    assert patch.replace_adamw_init_group(torch.zeros) is None
    assert patch.replace_adamw_init_group(object()) is None


def test_foreign_bytecode_decline(supported_source):
    from types import FunctionType

    code = supported_source.__code__.replace(
        co_consts=(*supported_source.__code__.co_consts, "foreign")
    )
    foreign = FunctionType(code, supported_source.__globals__)
    assert patch.replace_adamw_init_group(foreign) is None


def test_changed_defaults_decline(supported_source):
    from types import FunctionType

    foreign = FunctionType(
        supported_source.__code__, supported_source.__globals__, argdefs=(None,)
    )
    assert patch.replace_adamw_init_group(foreign) is None


def test_changed_argument_kinds_decline(supported_source):
    from types import FunctionType

    foreign = FunctionType(
        supported_source.__code__.replace(co_posonlyargcount=1),
        supported_source.__globals__,
    )
    assert patch.replace_adamw_init_group(foreign) is None


@pytest.mark.parametrize(
    "package,version,allowed",
    [
        ("torch-musa", "2.7.1", False),
        ("torch-musa", "2.8.0", False),
        ("torch-musa", "2.9.0rc1", False),
        ("torch-musa", "2.9.0", True),
        ("torch-musa", "2.9.0.post1", True),
        ("torch-musa", "2.9.1", True),
    ],
)
@pytest.mark.parametrize("patch_index", (0, 1, 2))
def test_version_gate(
    engine, stub_module, monkeypatch, package, version, allowed, patch_index
):
    from training_musa_adaptor._engine import compat

    versions = {"torch": "2.9.0.post1", "torch-musa": "2.9.0.post1"}
    versions[package] = version
    monkeypatch.setattr(compat, "distribution_version", versions.get)
    original, replacement = object(), object()
    target = stub_module("adamw_step_gate", init=original)
    factory = Mock(return_value=replacement)
    engine.register(
        [
            replace(
                patch.PATCHES[patch_index],
                target="adamw_step_gate:init",
                replace=factory,
            )
        ]
    )
    engine.install()
    record = engine.report()["patches"][0]
    if allowed:
        assert record["status"] == "applied" and target.init is replacement
        factory.assert_called_once_with(original)
        engine.uninstall()
        assert target.init is original
    else:
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        assert target.init is original
        factory.assert_not_called()


@pytest.mark.parametrize("kind", ("meta", "double", "empty", "multiple", "sparse"))
def test_invalid_counter_metadata_rejected_before_group_returns(supported_source, kind):
    counters = {
        "meta": lambda: torch.zeros((), device="meta"),
        "double": lambda: torch.zeros((), dtype=torch.float64),
        "empty": lambda: torch.empty(0),
        "multiple": lambda: torch.zeros(2),
        "sparse": lambda: torch.zeros(1).to_sparse(),
    }
    step = counters[kind]()
    marker = [step]
    fixed = patch.replace_adamw_init_group(supported_source)
    with pytest.raises(RuntimeError, match="single CPU float32 strided tensor"):
        fixed(
            SimpleNamespace(), {"params": [torch.ones(3)]}, [], [], [], [], [], marker
        )
    assert marker[0] is step


def test_valid_scalar_and_vector_counters_are_not_replaced(supported_source):
    fixed = patch.replace_adamw_init_group(supported_source)
    for step in (torch.zeros(()), torch.zeros(1)):
        marker = [step]
        version = step._version
        assert (
            fixed(
                SimpleNamespace(),
                {"params": [torch.ones(3)]},
                [],
                [],
                [],
                [],
                [],
                marker,
            )
            is marker
        )
        assert marker[0] is step and step._version == version


class _StateBase:
    def __setstate__(self, state):
        self.__dict__.update(state)
        self.base_calls = getattr(self, "base_calls", 0) + 1


class _StateOwner(_StateBase):
    # Native vendor method contract, including its zero-argument super cell.
    def __setstate__(self, state):
        super().__setstate__(state)
        for group in self.param_groups:
            group.setdefault("amsgrad", False)
            group.setdefault("maximize", False)
            group.setdefault("capturable", False)
            group.setdefault("differentiable", False)
            group.setdefault("fused", True)
        state_values = list(self.state.values())
        step_is_tensor = (len(state_values) != 0) and torch.is_tensor(
            state_values[0]["step"]
        )
        if not step_is_tensor:
            for s in state_values:
                s["step"] = torch.tensor(float(s["step"]), dtype=torch.float32)


def test_legacy_restore_cpu_default_and_original_super_owner():
    class Child(_StateOwner):
        pass

    original = _StateOwner.__setstate__
    fixed = patch.replace_adamw_setstate(original)
    assert fixed is not None
    assert fixed.__globals__ is original.__globals__
    assert fixed.__closure__[0] is original.__closure__[0]
    assert fixed.__closure__[0].cell_contents is _StateOwner
    assert inspect.signature(fixed, follow_wrapped=False) == inspect.signature(original)
    for counter in (3, 4.0, torch.tensor(5.0)):
        owner = Child()
        group = {"maximize": True}
        with torch.device("meta"):
            assert (
                fixed(owner, {"state": {0: {"step": counter}}, "param_groups": [group]})
                is None
            )
            assert torch.zeros(()).device.type == "meta"
        step = owner.state[0]["step"]
        assert step.device.type == "cpu" and step.dtype == torch.float32
        assert step.item() == float(counter)
        if isinstance(counter, torch.Tensor):
            assert step is counter
        assert owner.base_calls == 1 and group["maximize"] is True
        assert group["fused"] is True


def test_restore_rejects_foreign_bytecode_and_invalid_class_cell():
    from types import FunctionType

    original = _StateOwner.__setstate__
    foreign = FunctionType(
        original.__code__.replace(co_consts=(*original.__code__.co_consts, "foreign")),
        original.__globals__,
        closure=original.__closure__,
    )
    assert patch.replace_adamw_setstate(foreign) is None

    def make_cell(value):
        return (lambda: value).__closure__[0]

    foreign = FunctionType(
        original.__code__, original.__globals__, closure=(make_cell(42),)
    )
    assert patch.replace_adamw_setstate(foreign) is None


@pytest.mark.parametrize("descriptor", (False, True))
def test_load_policy_cpu_passthrough_and_call_contract(descriptor, monkeypatch):
    monkeypatch.setattr(patch.compat, "distribution_version", lambda _: "2.9.0.post1")
    calls = []

    def original(param, value, param_id, param_groups, key=None):
        calls.append((param, value, param_id, param_groups, key))
        return value

    target = staticmethod(original) if descriptor else original
    fixed = patch.replace_adamw_load_policy(target)
    assert isinstance(fixed, staticmethod) is descriptor
    function = fixed.__func__ if descriptor else fixed
    assert inspect.signature(function, follow_wrapped=False) == inspect.signature(
        original
    )
    param, value = torch.nn.Parameter(torch.ones(2)), torch.tensor(3.0)
    groups = [{"params": [0], "fused": True}]
    assert function(param, value, 0, groups, "step") is value
    assert calls == [(param, value, 0, groups, "step")]
    with pytest.raises(TypeError):
        function(param, value, 0, groups, "step", True)


@pytest.mark.parametrize(
    "key,device,shape,fused,capturable,convert",
    [
        ("step", "musa", 1, True, False, True),
        ("exp_avg", "musa", 1, True, False, False),
        ("step", "cpu", 1, True, False, False),
        ("step", "musa", 2, True, False, False),
        ("step", "musa", 1, False, False, False),
        ("step", "musa", 1, True, True, False),
    ],
)
def test_load_policy_restores_only_vendor_host_counter(
    stub_module, monkeypatch, key, device, shape, fused, capturable, convert
):
    monkeypatch.setattr(patch.compat, "distribution_version", lambda _: "2.9.0.post1")

    class Tensor:
        dtype = "float32"
        layout = "strided"

        def __init__(self, device, size=1):
            self.device = SimpleNamespace(type=device)
            self.size = size
            self.to = Mock(return_value=object())

        def numel(self):
            return self.size

    stub_module(
        "torch",
        Tensor=Tensor,
        nn=SimpleNamespace(Parameter=Tensor),
        float32="float32",
        strided="strided",
    )
    param, value = Tensor("musa"), Tensor(device, shape)
    original = Mock(return_value=value)
    function = patch.replace_adamw_load_policy(original)
    groups = [{"params": [5], "fused": fused, "capturable": capturable}]
    result = function(param, value, 5, groups, key)
    original.assert_called_once_with(param, value, 5, groups, key)
    if convert:
        value.to.assert_called_once_with(device="cpu")
        assert result is value.to.return_value
    else:
        value.to.assert_not_called()
        assert result is value


def test_load_policy_unknown_vendor_metadata_declines(monkeypatch):
    monkeypatch.setattr(patch.compat, "distribution_version", lambda _: None)
    assert patch.replace_adamw_load_policy(object()) is None


def test_installed_vendor_sources_pass_verification():
    # The fixtures above pin their own digest; this checks the audited digests
    # and the bytecode comparison against the installed vendor optimizer.
    fused = pytest.importorskip("torch_musa.optim.fused_adamw")
    if any(
        patch.compat.check_version_gate(gate)[0]
        for gate in patch.PATCHES[0].version_gates
    ):
        pytest.skip("installed torch / torch_musa outside the audited stack")
    assert patch.replace_adamw_init_group(fused.FusedAdamW._init_group) is not None
    assert patch.replace_adamw_setstate(fused.FusedAdamW.__setstate__) is not None
