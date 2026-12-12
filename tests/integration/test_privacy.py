"""Export and logging boundaries for application data."""

import json
from uuid import uuid4

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from digintlab_langfuse import LangfuseClientConfig, SensitiveDataRedactionConfig, init_langfuse_telemetry


@pytest.mark.asyncio
async def test_error_payloads_stay_out_of_telemetry_and_metadata_remains_json() -> None:
    exporter = InMemorySpanExporter()
    telemetry = init_langfuse_telemetry(
        LangfuseClientConfig(
            public_key=f"pk-privacy-{uuid4()}",
            secret_key="test",
            tracer_provider=TracerProvider(),
            span_exporter=exporter,
            sensitive_data_redaction=SensitiveDataRedactionConfig(pii_entities=frozenset()),
        )
    )
    failure = RuntimeError("private-payload")
    async with telemetry:
        with (
            pytest.raises(RuntimeError) as caught,
            telemetry.trace_call(
                name="run",
                session_id="session",
                user_id="user",
                root_observation=True,
                root_metadata={"password": "private-payload"},
                metadata={"payload": json.dumps({"password": "private-payload"})},
            ),
        ):
            raise failure
    assert caught.value is failure
    (span,) = exporter.get_finished_spans()
    assert span.attributes is not None
    assert span.attributes["langfuse.observation.level"] == "ERROR"
    assert json.loads(str(span.attributes["langfuse.observation.metadata.password"])) == "[REDACTED]"
    assert "private-payload" not in span.to_json()


@pytest.mark.asyncio
async def test_nested_trace_does_not_relabel_its_caller() -> None:
    exporter = InMemorySpanExporter()
    telemetry = init_langfuse_telemetry(
        LangfuseClientConfig(public_key=f"pk-privacy-{uuid4()}", secret_key="test", tracer_provider=TracerProvider(), span_exporter=exporter)
    )
    async with telemetry:
        with (
            telemetry.trace_call(name="outer", session_id="outer", user_id="alice", root_observation=True, metadata={"tenant": "private"}),
            telemetry.trace_call(name="inner", session_id="inner", user_id="bob", trace_id="a" * 32, root_observation=True),
        ):
            pass
    spans = {span.name: span for span in exporter.get_finished_spans()}
    outer = spans["outer"].attributes
    inner = spans["inner"].attributes
    assert outer is not None
    assert inner is not None
    assert inner["user.id"] == "bob"
    assert "langfuse.trace.metadata.tenant" not in inner
    assert outer["user.id"] == "alice"
