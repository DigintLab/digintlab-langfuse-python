"""Network-free integration tests against the real Langfuse SDK exporter."""

import asyncio
import json
from uuid import uuid4

import httpx
import pytest
from langchain_core.callbacks import AsyncCallbackManager
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool as langchain_tool
from langfuse import Langfuse, get_client
from langfuse.api.commons.types import ObservationLevel
from opentelemetry.instrumentation.httpx import AsyncOpenTelemetryTransport, SyncOpenTelemetryTransport
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from digintlab_langfuse import (
    LangfuseClientConfig,
    LangfuseTelemetry,
    SensitiveDataRedactionConfig,
    init_langfuse_telemetry,
)
from digintlab_langfuse.callbacks import ToolSpanCallback
from digintlab_langfuse.spans import (
    active_parent_observation_id,
    emit_guardrail_observation,
    observe_generation,
    scrub_auth_header,
    scrub_auth_header_async,
)


@pytest.mark.asyncio
async def test_real_sdk_exports_closed_parented_and_optionally_redacted_observations() -> None:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    public_key = f"pk-integration-{uuid4()}"
    telemetry = init_langfuse_telemetry(
        LangfuseClientConfig(
            public_key=public_key,
            secret_key="integration-secret",
            span_exporter=exporter,
            tracer_provider=provider,
            sensitive_data_redaction=SensitiveDataRedactionConfig(),
        ),
        instrument_httpx=False,
    )
    alias = get_client(public_key=public_key)

    async with telemetry:
        with telemetry.trace_call(
            name="integration-root",
            session_id="session-1",
            user_id="user-1",
            root_observation=True,
            root_input={"email": "person@example.com", "password": "secret"},
            root_metadata={"failure": "Bearer root-secret"},
        ):
            with telemetry.observe_node_span("integration-node", enabled=True):
                emit_guardrail_observation(
                    "integration-guardrail",
                    output={"blocked": False},
                    client_getter=lambda: alias,
                )
            with provider.get_tracer("litellm").start_as_current_span(
                "raw-generation",
                attributes={
                    "user.email": "person@example.com",
                    "authorization": "raw-secret",
                    "gen_ai.prompt": '{"password":"plain-secret"}',
                },
            ):
                pass

    spans = {span.name: span for span in exporter.get_finished_spans()}
    root = spans["integration-root"]
    node = spans["integration-node"]
    guardrail = spans["integration-guardrail"]
    raw_generation = spans["raw-generation"]

    assert root.end_time is not None
    assert node.end_time is not None
    assert node.parent is not None
    assert node.parent.span_id == root.context.span_id
    assert guardrail.parent is not None
    assert guardrail.parent.span_id == node.context.span_id
    assert root.attributes is not None
    assert json.loads(str(root.attributes["langfuse.observation.input"])) == {
        "email": "[REDACTED]",
        "password": "[REDACTED]",
    }
    assert json.loads(str(root.attributes["langfuse.observation.metadata.failure"])) == "[REDACTED]"
    assert raw_generation.attributes is not None
    assert raw_generation.attributes["user.email"] == "[REDACTED]"
    assert raw_generation.attributes["authorization"] == "[REDACTED]"
    assert json.loads(str(raw_generation.attributes["gen_ai.prompt"])) == {"password": "[REDACTED]"}


def test_initializer_rejects_a_preexisting_same_key_sdk_owner() -> None:
    exporter = InMemorySpanExporter()
    public_key = f"pk-external-{uuid4()}"
    external = Langfuse(
        public_key=public_key,
        secret_key="external-secret",
        base_url="https://external.example",
        span_exporter=exporter,
    )
    try:
        with pytest.raises(RuntimeError):
            init_langfuse_telemetry(
                LangfuseClientConfig(
                    public_key=public_key,
                    secret_key="library-secret",
                    sensitive_data_redaction=SensitiveDataRedactionConfig(),
                )
            )
    finally:
        external.shutdown()


@pytest.mark.asyncio
async def test_tool_callback_redacts_credentials_inside_json_string_payloads() -> None:
    exporter = InMemorySpanExporter()
    public_key = f"pk-tool-{uuid4()}"
    telemetry = init_langfuse_telemetry(
        LangfuseClientConfig(
            public_key=public_key,
            secret_key="integration-secret",
            span_exporter=exporter,
            tracer_provider=TracerProvider(),
            sensitive_data_redaction=SensitiveDataRedactionConfig(),
        ),
        instrument_httpx=False,
    )
    callback = ToolSpanCallback(client_getter=lambda: get_client(public_key=public_key))
    run_id = uuid4()

    async with telemetry:
        with (
            telemetry.trace_call(name="tool-root", session_id="session-1", user_id="user-1", root_observation=True),
            telemetry.observe_node_span("tool-node", enabled=True),
        ):
            callback.on_tool_start(
                {"name": "login"},
                '{"username": "alice", "password": "synthetic-password"}',
                run_id=run_id,
            )
            callback.on_tool_end('{"session": "ok", "password": "synthetic-password"}', run_id=run_id)

    tool = next(span for span in exporter.get_finished_spans() if span.name == "login")
    assert tool.attributes is not None
    exported = json.dumps(dict(tool.attributes))
    assert "synthetic-password" not in exported
    assert json.loads(json.loads(str(tool.attributes["langfuse.observation.input"]))["input"]) == {
        "username": "alice",
        "password": "[REDACTED]",
    }


def _telemetry(exporter: InMemorySpanExporter) -> LangfuseTelemetry:
    return init_langfuse_telemetry(
        LangfuseClientConfig(public_key=f"pk-test-{uuid4()}", secret_key="test", span_exporter=exporter, tracer_provider=TracerProvider()),
    )


@pytest.mark.asyncio
async def test_langchain_tools_stay_local_to_their_node_and_close_at_trace_exit() -> None:
    exporter = InMemorySpanExporter()
    async with _telemetry(exporter) as telemetry:
        callback = telemetry.tool_span_callback()
        manager = AsyncCallbackManager([callback])
        with (
            telemetry.trace_call(name="root", session_id="s", user_id="u", root_observation=True),
            telemetry.observe_node_span("node", enabled=True),
            observe_generation("generation", client_getter=lambda: telemetry.client),
        ):
            finished, interrupted = await asyncio.gather(
                manager.on_tool_start(None, "{}", name="lookup"),
                manager.on_tool_start({"name": "interrupted"}, "{}"),
            )
            await manager.on_tool_start({"name": "duplicate"}, "{}", run_id=interrupted.run_id)
            await finished.on_tool_end("result")
            callback.close_pending()
            await interrupted.on_tool_end("late")
            await manager.on_tool_start({"name": "retired"}, "{}")

    spans = {span.name: span for span in exporter.get_finished_spans()}
    assert set(spans) == {"root", "node", "generation", "lookup", "interrupted"}
    for name in ("lookup", "interrupted"):
        tool = spans[name]
        assert tool.parent is not None
        assert tool.parent.span_id == spans["node"].context.span_id
        assert tool.context.trace_id == spans["root"].context.trace_id
        assert "langfuse.internal.as_root" not in (tool.attributes or {})
    assert (spans["interrupted"].attributes or {})["langfuse.observation.level"] == "ERROR"
    assert json.loads(str((spans["lookup"].attributes or {})["langfuse.observation.output"])) == {"status": "ok", "output": "result"}


@pytest.mark.asyncio
@pytest.mark.parametrize("inner_trace", ["a" * 32, "b" * 32])
async def test_explicit_trace_does_not_inherit_the_outer_node(inner_trace: str) -> None:
    exporter = InMemorySpanExporter()
    async with _telemetry(exporter) as telemetry:
        with (
            telemetry.trace_call(name="outer", session_id="outer", user_id="u", root_observation=True, trace_id="a" * 32),
            telemetry.observe_node_span("node", enabled=True),
            telemetry.trace_call(name="inner", session_id="inner", user_id="u", root_observation=True, trace_id=inner_trace, parent_span_id="c" * 16),
        ):
            assert active_parent_observation_id() is None
            context = telemetry.trace_runtime_context()
            assert context is not None
            assert context.parent_observation_id == telemetry.client.get_current_observation_id()
            telemetry.emit_guardrail_observation("foreign-guardrail", output={})
            callback = telemetry.tool_span_callback(
                summarize_output=lambda _: {"level": ObservationLevel.WARNING, "status_message": "partial", "output": {"partial": True}}
            )
            run_id = uuid4()
            callback.on_tool_start({"name": "lookup"}, "{}", run_id=run_id)
            callback.on_tool_end("ok", run_id=run_id)

    spans = {span.name: span for span in exporter.get_finished_spans()}
    assert "foreign-guardrail" not in spans
    tool = spans["lookup"]
    assert tool.parent == spans["inner"].context
    assert tool.attributes is not None
    assert tool.attributes["langfuse.observation.level"] == "WARNING"
    assert tool.attributes["langfuse.observation.status_message"] == "partial"
    assert json.loads(str(tool.attributes["langfuse.observation.output"])) == {"partial": True}


@pytest.mark.asyncio
async def test_cancellation_closes_observations_without_exporting_exception_payload() -> None:
    exporter = InMemorySpanExporter()
    error = asyncio.CancelledError("Bearer synthetic-secret")

    def cancel_tool(telemetry: LangfuseTelemetry) -> None:
        callback = telemetry.tool_span_callback()
        run_id = uuid4()
        callback.on_tool_start({"name": "lookup"}, "{}", run_id=run_id)
        callback.on_tool_error(error, run_id=run_id)
        raise error

    async with _telemetry(exporter) as telemetry:
        with (
            pytest.raises(asyncio.CancelledError) as caught,
            telemetry.trace_call(name="root", session_id="s", user_id="u", root_observation=True),
            telemetry.observe_node_span("node", enabled=True),
            observe_generation("generation", client_getter=lambda: telemetry.client),
        ):
            cancel_tool(telemetry)
        assert caught.value is error

    spans = exporter.get_finished_spans()
    assert {span.name for span in spans} == {"root", "node", "generation", "lookup"}
    for span in spans:
        assert "synthetic-secret" not in span.to_json()
        assert (span.attributes or {})["langfuse.observation.level"] == "ERROR"


@pytest.mark.asyncio
async def test_copied_context_does_not_reactivate_ended_spans() -> None:
    exporter = InMemorySpanExporter()
    async with _telemetry(exporter) as telemetry:
        callback = telemetry.tool_span_callback()

        async def late_tool() -> None:
            run_id = uuid4()
            callback.on_tool_start({"name": "late"}, "{}", run_id=run_id)
            callback.on_tool_end("response", run_id=run_id)
            assert telemetry.trace_runtime_context() is None

        with telemetry.trace_call(name="root", session_id="s", user_id="u", root_observation=True):
            with telemetry.observe_node_span("node", enabled=True):
                task = asyncio.create_task(late_tool())
            await task
            assert telemetry.trace_runtime_context() is not None
            root_task = asyncio.create_task(late_tool())
        await root_task

    assert {span.name for span in exporter.get_finished_spans()} == {"root", "node"}


@pytest.mark.asyncio
async def test_httpx_hooks_scrub_captured_headers_without_changing_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTEL_INSTRUMENTATION_HTTP_CAPTURE_HEADERS_CLIENT_REQUEST", "authorization")
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    headers = {"Authorization": "Bearer synthetic-secret"}

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == headers["Authorization"]
        return httpx.Response(200)

    sync_transport = SyncOpenTelemetryTransport(httpx.MockTransport(respond), tracer_provider=provider, request_hook=scrub_auth_header)
    async_transport = AsyncOpenTelemetryTransport(httpx.MockTransport(respond), tracer_provider=provider, request_hook=scrub_auth_header_async)
    with httpx.Client(transport=sync_transport) as client:
        await asyncio.to_thread(client.get, "https://example.test", headers=headers)
    async with httpx.AsyncClient(transport=async_transport) as async_client:
        await async_client.get("https://example.test", headers=headers)
    provider.shutdown()

    spans = exporter.get_finished_spans()
    assert len(spans) == 2
    for span in spans:
        assert (span.attributes or {})["http.request.header.authorization"] == "[REDACTED]"
        assert "synthetic-secret" not in span.to_json()


@pytest.mark.asyncio
async def test_tool_converter_applies_to_default_output() -> None:
    exporter = InMemorySpanExporter()
    async with _telemetry(exporter) as telemetry:
        callback = telemetry.tool_span_callback(json_value_converter=lambda _: "[omitted]")
        with telemetry.trace_call(name="root", session_id="s", user_id="u", root_observation=True):
            run_id = uuid4()
            callback.on_tool_start({"name": "lookup"}, "{}", run_id=run_id)
            callback.on_tool_end({"private": "synthetic-secret"}, run_id=run_id)

    tool = next(span for span in exporter.get_finished_spans() if span.name == "lookup")
    assert tool.attributes is not None
    assert json.loads(str(tool.attributes["langfuse.observation.output"])) == {"status": "ok", "output": "[omitted]"}


@pytest.mark.asyncio
async def test_langchain_structured_tool_does_not_repeat_password_as_plain_text() -> None:
    @langchain_tool
    def login(password: str) -> str:
        """Check a password."""
        return "ok" if password else "missing"

    exporter = InMemorySpanExporter()
    async with init_langfuse_telemetry(
        LangfuseClientConfig(
            public_key="pk-tool",
            secret_key="test",
            span_exporter=exporter,
            tracer_provider=TracerProvider(),
            sensitive_data_redaction=SensitiveDataRedactionConfig(pii_entities=frozenset()),
        ),
    ) as telemetry:
        with telemetry.trace_call(name="root", session_id="s", user_id="u", root_observation=True):
            await login.ainvoke({"password": "synthetic-password"}, config={"callbacks": [telemetry.tool_span_callback()]})
    observed, _root = exporter.get_finished_spans()
    assert "synthetic-password" not in observed.to_json()
    assert "[REDACTED]" in observed.to_json()


@pytest.mark.asyncio
async def test_default_tool_message_preserves_error_without_exporting_artifact() -> None:
    exporter = InMemorySpanExporter()
    async with _telemetry(exporter) as telemetry:
        with telemetry.trace_call(name="root", session_id="s", user_id="u", root_observation=True):
            manager = AsyncCallbackManager([telemetry.tool_span_callback()])
            run = await manager.on_tool_start({"name": "lookup"}, "{}")
            await run.on_tool_end(ToolMessage(content="failed", tool_call_id="call", status="error", artifact={"token": "private-artifact"}))
    observed, _root = exporter.get_finished_spans()
    assert "private-artifact" not in observed.to_json()
    assert observed.attributes is not None
    assert observed.attributes["langfuse.observation.level"] == "ERROR"
    assert json.loads(str(observed.attributes["langfuse.observation.output"])) == {"status": "error", "output": "failed"}
