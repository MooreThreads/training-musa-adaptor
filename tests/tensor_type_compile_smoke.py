"""Native type overloads remain traceable after TE imports and cache rebuilds."""

import functools
import sys


def main():
    order = sys.argv[1]
    # Preserve each framework-first bootstrap path under test.
    # isort: off
    if order == "te":
        import transformer_engine.pytorch  # noqa: F401
        import torch
    elif order == "transformers":
        from transformers import Trainer  # noqa: F401
        import torch
        import transformer_engine.pytorch  # noqa: F401
    else:
        import torch
        from training_musa_adaptor.backends.torch_cuda import ensure_cuda_compat

        ensure_cuda_compat()
        import transformer_engine.pytorch  # noqa: F401
    from torch._dynamo import trace_rules
    import training_musa_adaptor as adaptor

    # isort: on

    assert adaptor.is_applied("torch.dynamo.native-type-binding")
    assert adaptor.is_applied("torch.dynamo.type-mode-public-binding")
    public = torch.Tensor.type
    native = torch._C.TensorBase.type
    torch.manual_seed(81)
    for device in ("cpu", "musa"):
        x = torch.randn(3, 8, device=device, requires_grad=True)
        expected_name = (
            "torch.cuda.FloatTensor" if device == "musa" else "torch.FloatTensor"
        )
        assert x.type() == x.type(None) == expected_name
        assert x.type(torch.float32) is x
        for target in (torch.float16, torch.bfloat16, torch.float32):
            trace_rules.clear_lru_cache()
            assert native in trace_rules.get_tensor_method()
            assert torch.Tensor.type is public

            def fn(value, target=target):
                return (
                    value.type(dtype=target, non_blocking=True),
                    value.type(),
                )

            compiled = torch.compile(fn, fullgraph=True)
            for _ in range(2):
                x.grad = None
                reference = x.detach().cpu().requires_grad_()
                ref_out = reference.to(target)
                actual, type_name = compiled(x)
                assert type_name == expected_name
                actual.float().square().sum().backward()
                ref_out.float().square().sum().backward()
                torch.testing.assert_close(actual.cpu(), ref_out, atol=0, rtol=0)
                torch.testing.assert_close(x.grad.cpu(), reference.grad, atol=0, rtol=0)
            converted = x.type(target)
            if target != x.dtype:
                assert converted is not x and converted.data_ptr() != x.data_ptr()
        identity = torch.compile(
            lambda value: value.type(torch.float32), fullgraph=True
        )
        assert identity(x) is x
        for target in ("torch.FloatTensor", torch.FloatTensor):
            actual, reference = x.type(target), native(x, target)
            assert actual.device == reference.device and actual.dtype == reference.dtype
            torch.testing.assert_close(actual, reference)

        class Subclass(torch.Tensor):
            pass

        sub = x.detach().as_subclass(Subclass)
        assert type(sub.type(torch.float16)) is type(native(sub, torch.float16))
        for positional, keywords in (
            ((), {"invalid": True}),
            ((torch.float32,), {"dtype": torch.float16}),
            ((torch.float32,), {"non_blocking": "yes"}),
        ):
            for call in (
                functools.partial(native, x, *positional, **keywords),
                functools.partial(public, x, *positional, **keywords),
            ):
                try:
                    call()
                except TypeError:
                    pass
                else:
                    raise AssertionError("invalid native overload accepted")
        from torch.overrides import TorchFunctionMode

        class TypeMode(TorchFunctionMode):
            def __init__(self, target):
                self.target = target

            def __torch_function__(self, func, types, args=(), kwargs=None):
                result = func(*args, **(kwargs or {}))
                if func is self.target:
                    return (
                        result + 11
                        if isinstance(result, torch.Tensor)
                        else "custom-query"
                    )
                return result

        from torch._dynamo.variables import torch as torch_variables

        overrides = torch_variables.get_overridable_functions()
        originally_cached = native in overrides
        try:
            for cached_native in (False, True):
                torch.compiler.reset()
                if cached_native:
                    overrides.add(native)
                else:
                    overrides.discard(native)
                assert overrides is torch_variables.get_overridable_functions()
                assert (native in overrides) is cached_native
                for selected in (public, native):

                    def mode_call(value, selected=selected):
                        with TypeMode(selected):
                            return value.type(torch.float32), value.type()

                    expected, expected_name_mode = mode_call(x)
                    actual, actual_name_mode = torch.compile(mode_call, fullgraph=True)(
                        x
                    )
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                    assert actual_name_mode == expected_name_mode
                    x.grad = None
                    actual.sum().backward()
                    torch.testing.assert_close(
                        x.grad, torch.ones_like(x), atol=0, rtol=0
                    )
        finally:
            if originally_cached:
                overrides.add(native)
            else:
                overrides.discard(native)

        def fixed_mode(value):
            with TypeMode(public):
                return value.type(torch.float32)

        guarded = torch.compile(fixed_mode, fullgraph=True)
        torch.testing.assert_close(guarded(x), fixed_mode(x), atol=0, rtol=0)

        def later_type(value, *args, **kwargs):
            return public(value, *args, **kwargs)

        try:
            torch.Tensor.type = later_type
            torch.testing.assert_close(guarded(x), fixed_mode(x), atol=0, rtol=0)
        finally:
            torch.Tensor.type = public
        print(
            f"PASS order={order} device={device} dtype/query/identity/gradients/cache-rebuild/overloads/mode",
            flush=True,
        )


if __name__ == "__main__":
    main()
