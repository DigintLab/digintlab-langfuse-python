"""Process ownership and trace isolation with the installed SDK."""

from unittest.mock import patch

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from opentelemetry.instrumentation.dependencies import DependencyConflict, DependencyConflictError
from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from digintlab_langfuse import LangfuseClientConfig, init_langfuse_telemetry


@pytest.mark.asyncio
async def test_failed_installation_cannot_export_spans_from_retry() -> None:
    provider = TracerProvider()
    failed = InMemorySpanExporter()
    active = InMemorySpanExporter()
    config = LangfuseClientConfig(public_key="pk-retry", secret_key="secret", tracer_provider=provider, span_exporter=failed)
    with (
        patch.object(HTTPXClientInstrumentor, "instrument", side_effect=RuntimeError),
        pytest.raises(RuntimeError),
    ):
        init_langfuse_telemetry(config, instrument_httpx=True)

    async with init_langfuse_telemetry(
        LangfuseClientConfig(public_key="pk-retry", secret_key="secret", tracer_provider=provider, span_exporter=active),
    ) as telemetry:
        with telemetry.trace_call(name="retry", session_id="run", user_id="user", root_observation=True):
            pass

    assert [s.name for s in active.get_finished_spans()] == ["retry"]
    assert not failed.get_finished_spans()


@pytest.mark.asyncio
async def test_direct_callbacks_keep_each_runs_trace_id() -> None:
    exporter = InMemorySpanExporter()
    async with init_langfuse_telemetry(
        LangfuseClientConfig(public_key="pk-direct", secret_key="secret", tracer_provider=TracerProvider(), span_exporter=exporter)
    ) as telemetry:
        runnable = FakeListChatModel(responses=["one", "two"])
        with telemetry.generation_callback() as first:
            runnable.invoke("hello", config={"callbacks": [first]})
            first_id = first.last_trace_id
        with telemetry.generation_callback() as second:
            runnable.invoke("world", config={"callbacks": [second]})
        assert first_id is not None
        assert first.last_trace_id == first_id
        assert second.last_trace_id != first_id


def test_httpx_cannot_silently_skip_required_redaction() -> None:
    config = LangfuseClientConfig(
        public_key="pk-httpx",
        secret_key="secret",
        tracer_provider=TracerProvider(),
        span_exporter=InMemorySpanExporter(),
        redact_http_auth_headers=True,
    )
    with (
        patch.object(HTTPXClientInstrumentor, "_check_dependency_conflicts", return_value=DependencyConflict("httpx")),
        pytest.raises(DependencyConflictError),
    ):
        init_langfuse_telemetry(config, instrument_httpx=True)
