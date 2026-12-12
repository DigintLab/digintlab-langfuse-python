"""LiteLLM request metadata precedence and trace isolation."""

from copy import deepcopy
from typing import TYPE_CHECKING
from uuid import uuid4

import pytest
from langchain_core.callbacks.manager import CallbackManagerForLLMRun

from digintlab_langfuse import TraceRuntimeContext
from digintlab_langfuse.litellm import with_litellm_proxy_trace_metadata

if TYPE_CHECKING:
    from digintlab_langfuse.json_values import JsonValue


def test_proxy_keeps_explicit_metadata_and_json_types_without_mutating_request() -> None:
    kwargs: dict[str, JsonValue] = {
        "metadata": {"tags": ["first", "second"], "tenant": "caller"},
        "extra_body": {"metadata": {"session_id": "session", "flags": {"enabled": False}}, "stream": True},
    }
    original = deepcopy(kwargs)
    result = with_litellm_proxy_trace_metadata(
        kwargs,
        CallbackManagerForLLMRun(run_id=uuid4(), handlers=[], inheritable_handlers=[], metadata={"run_id": "run", "tenant": "manager", "steps": [3]}),
        trace_context=TraceRuntimeContext(trace_id="trace", metadata={"tenant": "context", "weights": [1, 2]}),
    )
    assert kwargs == original
    assert result == {
        "extra_body": {
            "stream": True,
            "metadata": {
                "tags": ["first", "second"],
                "tenant": "caller",
                "weights": [1, 2],
                "steps": [3],
                "flags": {"enabled": False},
                "session_id": "session",
                "run_id": "run",
                "trace_id": "trace",
                "existing_trace_id": "trace",
            },
        }
    }


@pytest.mark.parametrize("trace_key", ["trace_id", "existing_trace_id"])
def test_proxy_never_attaches_active_parent_to_another_trace(trace_key: str) -> None:
    result = with_litellm_proxy_trace_metadata(
        {"extra_body": {"metadata": {trace_key: "explicit"}}},
        trace_context=TraceRuntimeContext(trace_id="active", parent_observation_id="active-parent"),
    )
    assert result == {"extra_body": {"metadata": {trace_key: "explicit"}}}


def test_proxy_rejects_malformed_metadata_instead_of_silently_discarding_it() -> None:
    with pytest.raises(TypeError):
        with_litellm_proxy_trace_metadata(
            {"extra_body": {"metadata": ["invalid"]}},
            trace_context=TraceRuntimeContext(trace_id="trace"),
        )
