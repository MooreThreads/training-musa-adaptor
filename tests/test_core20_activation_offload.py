"""Core's eager offload event must never introduce an internal graph dependency."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from training_musa_adaptor.patches.megatron import offloading


@pytest.mark.parametrize("method", ["record", "wait"])
def test_external_event_checks_the_target_stream_before_enqueuing(method):
    native = Mock()
    previous = Mock()
    target = Mock()
    active = [previous]
    capturing = set()

    @contextmanager
    def stream_context(stream):
        active.append(stream)
        try:
            yield
        finally:
            active.pop()

    musa = SimpleNamespace(
        Event=lambda: native,
        current_stream=lambda: active[-1],
        stream=stream_context,
        is_current_stream_capturing=lambda: active[-1] in capturing,
    )
    event = offloading._OffloadCuda(SimpleNamespace(musa=musa, cuda=musa)).Event(
        external=True
    )
    getattr(event, method)()
    getattr(native, method).assert_called_once_with(previous)
    getattr(native, method).reset_mock()
    capturing.add(target)
    with pytest.raises(NotImplementedError, match="external event record/wait"):
        getattr(event, method)(target)
    getattr(native, method).assert_not_called()
    assert active == [previous]


def test_offload_regular_events_keep_the_native_arguments():
    ctor = Mock()
    torch = SimpleNamespace(cuda=SimpleNamespace(Event=ctor))
    cuda = offloading._OffloadCuda(torch)
    assert cuda.Event(enable_timing=True) is ctor.return_value
    ctor.assert_called_once_with(enable_timing=True)
