"""Empty optional User-Agent is absent, without touching auth or trust policy."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor.patches.transformers import hub_kernels as patch


@pytest.mark.parametrize(
    "agent,expected",
    [
        ("", None),
        (None, None),
        ("client/1", "client/1"),
        ({"client": "1"}, {"client": "1"}),
    ],
)
def test_empty_agent_normalized_only(agent, expected, monkeypatch):
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    api = SimpleNamespace(
        user_agent=agent, token=object(), endpoint="https://example.test"
    )
    original = Mock(return_value=api)
    wrapped = patch.replace_api_factory(original)
    assert wrapped(user_agent="caller") is api
    original.assert_called_once_with(user_agent="caller")
    assert api.user_agent == expected
    assert api.endpoint == "https://example.test"


def test_real_http_header_accepts_absent_agent():
    import importlib.util

    if any(
        importlib.util.find_spec(name) is None for name in ("huggingface_hub", "h11")
    ):
        pytest.skip("optional Hub/header validation dependencies are absent")
    import h11
    from huggingface_hub.utils import build_hf_headers

    headers = build_hf_headers(
        token=False, library_name="kernels", library_version="0.16.2", user_agent=None
    )
    # h11 performs the validation that rejected the original trailing space.
    h11.Request(
        method="GET", target="/", headers=[("host", "example.test"), *headers.items()]
    )
    assert not headers["user-agent"].endswith(" ")
