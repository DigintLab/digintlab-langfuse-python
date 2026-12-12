"""Standalone package contract tests for digintlab_langfuse."""

import asyncio
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
from langchain_core.callbacks.manager import CallbackManagerForLLMRun
from langfuse import Langfuse
from langfuse.api.commons.types import ObservationLevel
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from digintlab_langfuse.callbacks import ToolSpanCallback
from digintlab_langfuse.client import LangfuseClientConfig, init_langfuse_telemetry
from digintlab_langfuse.json_values import JsonValue
from digintlab_langfuse.litellm import with_litellm_proxy_trace_metadata
from digintlab_langfuse.scores import NumericScore, ScoreTarget
from digintlab_langfuse.spans import (
    active_parent_observation_id,
    emit_guardrail_observation,
    observe_generation,
    observe_node_span,
    trace_runtime_context,
)
from digintlab_langfuse.timing import SpanTimingProcessor, elapsed_timer


def test_elapsed_timer_measures_local_block() -> None:
    with elapsed_timer() as timer:
        assert timer.elapsed_seconds >= 0
    elapsed = timer.elapsed_seconds
    assert timer.stop() == elapsed
    assert timer.rounded() == round(elapsed, 3)


def test_span_timing_processor_aggregates_ended_spans() -> None:
    processor = SpanTimingProcessor()
    provider = TracerProvider()
    provider.add_span_processor(processor)
    tracer = provider.get_tracer("package-test")

    with tracer.start_as_current_span("http.request"):
        pass
    with tracer.start_as_current_span("http.request"):
        pass

    buckets = processor.snapshot(reset=True)

    assert len(buckets) == 1
    assert buckets[0].key == "package-test:http.request"
    assert buckets[0].count == 2
    assert buckets[0].total_elapsed_seconds > 0
    assert buckets[0].max_elapsed_seconds > 0
    assert processor.snapshot() == ()


def test_span_timing_processor_accepts_custom_bucket_key() -> None:
    def server_address(span: ReadableSpan) -> str:
        return str((span.attributes or {}).get("server.address", ""))

    processor = SpanTimingProcessor(key=server_address)
    provider = TracerProvider()
    provider.add_span_processor(processor)
    tracer = provider.get_tracer("package-test")

    with tracer.start_as_current_span("GET", attributes={"server.address": "api.example"}):
        pass

    assert processor.snapshot()[0].key == "api.example"


def test_trace_call_logs_root_start_failure_and_runs_body(caplog: pytest.LogCaptureFixture) -> None:
    client = MagicMock()
    observation_context = MagicMock()
    observation_context.__enter__.side_effect = RuntimeError("private-payload")
    client.start_as_current_observation.return_value = observation_context
    with patch("digintlab_langfuse.client.Langfuse", return_value=client):
        telemetry = init_langfuse_telemetry(LangfuseClientConfig(public_key="pk", secret_key="test"))
    body_ran = False

    with (
        patch("digintlab_langfuse.client.propagate_attributes"),
        telemetry.trace_call(name="run", session_id="run-1", user_id="analyst", root_observation=True),
    ):
        body_ran = True

    assert body_ran
    assert "RuntimeError" in caplog.text
    assert "private-payload" not in caplog.text


def test_trace_call_logs_root_end_failure_without_failing_body(caplog: pytest.LogCaptureFixture) -> None:
    client = MagicMock()
    observation_context = MagicMock()
    observation_context.__exit__.side_effect = RuntimeError("private-payload")
    client.start_as_current_observation.return_value = observation_context
    with patch("digintlab_langfuse.client.Langfuse", return_value=client):
        telemetry = init_langfuse_telemetry(LangfuseClientConfig(public_key="pk", secret_key="test"))

    with (
        patch("digintlab_langfuse.client.propagate_attributes"),
        telemetry.trace_call(name="run", session_id="run-1", user_id="analyst", root_observation=True),
    ):
        pass

    assert "RuntimeError" in caplog.text
    assert "private-payload" not in caplog.text


@pytest.mark.parametrize("failure_stage", ["creation", "entry", "exit"])
def test_trace_call_propagation_failures_do_not_replace_application_behavior(failure_stage: str, caplog: pytest.LogCaptureFixture) -> None:
    client = MagicMock()
    with patch("digintlab_langfuse.client.Langfuse", return_value=client):
        telemetry = init_langfuse_telemetry(LangfuseClientConfig(public_key="pk", secret_key="test"))
    propagation_context = MagicMock()
    propagate = MagicMock(return_value=propagation_context)
    if failure_stage == "creation":
        propagate.side_effect = RuntimeError("private-payload")
    elif failure_stage == "entry":
        propagation_context.__enter__.side_effect = RuntimeError("private-payload")
    else:
        propagation_context.__exit__.side_effect = RuntimeError("private-payload")
    body_ran = False

    with (
        patch("digintlab_langfuse.client.propagate_attributes", propagate),
        telemetry.trace_call(name="run", session_id="run-1", user_id="analyst", root_observation=False),
    ):
        body_ran = True

    assert body_ran
    assert "RuntimeError" in caplog.text
    assert "private-payload" not in caplog.text


def _current_observation_context(mock_lf: MagicMock, span: MagicMock) -> MagicMock:
    span.trace_id = mock_lf.get_current_trace_id.return_value
    context = MagicMock()
    context.__enter__.return_value = span
    mock_lf.start_as_current_observation.return_value = context
    return context


def test_guardrail_observation_remains_child_of_node_inside_generation() -> None:
    exporter = InMemorySpanExporter()
    lf = Langfuse(public_key="pk-nested-guardrail-test", secret_key="sk-test", span_exporter=exporter)

    try:
        with (
            lf.start_as_current_observation(name="root", as_type="agent"),
            observe_node_span("node", enabled=True, client_getter=lambda: lf),
        ):
            node_id = lf.get_current_observation_id()
            with observe_generation("generation", client_getter=lambda: lf):
                emit_guardrail_observation("guardrail", output={"blocked": True}, client_getter=lambda: lf)

        lf.flush()
        guardrail = next(span for span in exporter.get_finished_spans() if span.name == "guardrail")

        assert guardrail.parent is not None
        assert f"{guardrail.parent.span_id:016x}" == node_id
        assert guardrail.end_time is not None
        assert "langfuse.internal.as_root" not in (guardrail.attributes or {})
    finally:
        lf.shutdown()


@pytest.mark.asyncio
async def test_guardrail_observation_is_noop_after_node_closes_in_copied_context() -> None:
    exporter = InMemorySpanExporter()
    lf = Langfuse(public_key="pk-closed-node-guardrail-test", secret_key="sk-test", span_exporter=exporter)
    release = asyncio.Event()

    async def emit_after_release() -> None:
        await release.wait()
        emit_guardrail_observation("late-guardrail", output={"blocked": True}, client_getter=lambda: lf)

    try:
        with lf.start_as_current_observation(name="root", as_type="agent"):
            with observe_node_span("node", enabled=True, client_getter=lambda: lf):
                task = asyncio.create_task(emit_after_release())
                await asyncio.sleep(0)

            release.set()
            await task

        lf.flush()
        assert all(span.name != "late-guardrail" for span in exporter.get_finished_spans())
    finally:
        lf.shutdown()


def test_observe_node_span_disabled_is_noop() -> None:
    mock_lf = MagicMock()

    with patch("digintlab_langfuse.spans.get_client", return_value=mock_lf), observe_node_span("triage", enabled=False):
        pass

    mock_lf.start_as_current_observation.assert_not_called()


def test_observe_node_span_without_active_trace_is_noop() -> None:
    mock_lf = MagicMock()
    mock_lf.get_current_trace_id.return_value = None

    with patch("digintlab_langfuse.spans.get_client", return_value=mock_lf), observe_node_span("triage", enabled=True):
        pass

    mock_lf.start_as_current_observation.assert_not_called()


def test_observe_node_span_logs_start_failure_and_runs_body(caplog: pytest.LogCaptureFixture) -> None:
    mock_lf = MagicMock()
    mock_lf.get_current_trace_id.return_value = "trace-123"
    context = MagicMock()
    context.__enter__.side_effect = RuntimeError("private-payload")
    mock_lf.start_as_current_observation.return_value = context
    body_ran = False

    with observe_node_span("plan", enabled=True, client_getter=lambda: mock_lf):
        body_ran = True

    assert body_ran
    assert "RuntimeError" in caplog.text
    assert "private-payload" not in caplog.text


def test_observe_node_span_preserves_application_error_when_telemetry_fails(caplog: pytest.LogCaptureFixture) -> None:
    failure = LookupError("application failed")
    mock_span = MagicMock()
    mock_span.id = "span-123"
    mock_span.update.side_effect = RuntimeError("private-payload")
    mock_lf = MagicMock()
    mock_lf.get_current_trace_id.return_value = "trace-123"
    context = _current_observation_context(mock_lf, mock_span)
    context.__exit__.side_effect = RuntimeError("private-payload")

    with (
        pytest.raises(LookupError) as caught,
        observe_node_span("plan", enabled=True, client_getter=lambda: mock_lf),
    ):
        raise failure

    assert caught.value is failure

    assert caplog.text.count("RuntimeError") == 2
    assert "private-payload" not in caplog.text


def test_guardrail_observation_logs_start_and_end_failures(caplog: pytest.LogCaptureFixture) -> None:
    node_span = MagicMock()
    node_span.id = "node-span-123"
    guardrail_span = MagicMock()
    guardrail_span.end.side_effect = RuntimeError("private-payload")
    node_span.start_observation.side_effect = [RuntimeError("private-payload"), guardrail_span]
    mock_lf = MagicMock()
    mock_lf.get_current_trace_id.return_value = "trace-123"
    _current_observation_context(mock_lf, node_span)

    with observe_node_span("node", enabled=True, client_getter=lambda: mock_lf):
        emit_guardrail_observation("start-failure", output={}, client_getter=lambda: mock_lf)
        emit_guardrail_observation("end-failure", output={}, client_getter=lambda: mock_lf)

    assert caplog.text.count("RuntimeError") == 2
    assert "private-payload" not in caplog.text


def test_observe_node_span_sets_active_parent_observation_id_while_open() -> None:
    mock_span = MagicMock()
    mock_span.id = "node-span-123"
    mock_lf = MagicMock()
    mock_lf.get_current_trace_id.return_value = "trace-123"
    _current_observation_context(mock_lf, mock_span)

    with patch("digintlab_langfuse.spans.get_client", return_value=mock_lf), observe_node_span("node", enabled=True):
        assert active_parent_observation_id() == "node-span-123"

    assert active_parent_observation_id() is None


def test_active_parent_observation_is_scoped_to_owning_client() -> None:
    owner_span = MagicMock()
    owner_span.id = "owner-node"
    owner = MagicMock()
    owner.get_current_trace_id.return_value = "owner-trace"
    _current_observation_context(owner, owner_span)

    other = MagicMock()
    other.get_current_trace_id.return_value = "other-trace"
    other.get_current_observation_id.return_value = "other-parent"

    with observe_node_span("node", enabled=True, client_getter=lambda: owner):
        assert active_parent_observation_id(owner) == "owner-node"
        assert active_parent_observation_id(other) is None
        runtime_context = trace_runtime_context(other)
        assert runtime_context is not None
        assert runtime_context.parent_observation_id == "other-parent"

        proxy_kwargs = with_litellm_proxy_trace_metadata({}, client_getter=lambda: other)
        extra_body = proxy_kwargs["extra_body"]
        assert isinstance(extra_body, dict)
        metadata = extra_body["metadata"]
        assert isinstance(metadata, dict)
        assert metadata["parent_observation_id"] == "other-parent"


@pytest.mark.asyncio
async def test_concurrent_runs_isolate_nodes_across_tasks_and_worker_threads() -> None:
    exporter = InMemorySpanExporter()
    telemetry = init_langfuse_telemetry(
        LangfuseClientConfig(public_key="pk-concurrent", secret_key="test", tracer_provider=TracerProvider(), span_exporter=exporter)
    )

    async def work(user: str) -> str:
        with (
            telemetry.trace_call(name=user, user_id=user, session_id=user, root_observation=True),
            telemetry.observe_node_span("node", enabled=True),
        ):
            context = telemetry.trace_runtime_context()
            assert context is not None
            assert context.parent_observation_id is not None
            forwarded = await asyncio.to_thread(telemetry.with_litellm_proxy_trace_metadata, {})
            metadata = _extra_body_metadata(forwarded)
            assert metadata["trace_id"] == context.trace_id
            assert metadata["parent_observation_id"] == context.parent_observation_id
            await asyncio.to_thread(telemetry.emit_guardrail_observation, "guardrail", output={"ok": True})
            return context.trace_id

    async with telemetry:
        first, second = await asyncio.gather(work("a"), work("b"))
        assert first != second
        assert active_parent_observation_id() is None

    spans = exporter.get_finished_spans()
    assert len(spans) == 6
    for user, trace_id in (("a", first), ("b", second)):
        group = {span.name: span for span in spans if span.context.trace_id == int(trace_id, 16)}
        assert group["node"].parent == group[user].context
        assert group["guardrail"].parent == group["node"].context
        assert all((span.attributes or {})["user.id"] == user for span in group.values())


def _json_object(value: JsonValue) -> dict[str, JsonValue]:
    assert isinstance(value, dict)
    return value


def _extra_body_metadata(result: dict[str, JsonValue]) -> dict[str, JsonValue]:
    return _json_object(_json_object(result["extra_body"])["metadata"])


def test_litellm_proxy_trace_metadata_uses_only_extra_body() -> None:
    fake_lf = MagicMock()
    fake_lf.get_current_trace_id.return_value = "trace-123"
    fake_lf.get_current_observation_id.return_value = "obs-456"

    result = with_litellm_proxy_trace_metadata({"metadata": {"tenant": "acme"}}, client_getter=lambda: fake_lf)

    assert "metadata" not in result
    assert _extra_body_metadata(result) == {
        "tenant": "acme",
        "existing_trace_id": "trace-123",
        "trace_id": "trace-123",
        "parent_observation_id": "obs-456",
    }


def test_litellm_proxy_trace_metadata_uses_run_id_as_session_id() -> None:
    fake_lf = MagicMock()
    fake_lf.get_current_trace_id.return_value = "trace-123"
    fake_lf.get_current_observation_id.return_value = None

    result = with_litellm_proxy_trace_metadata({"metadata": {"run_id": "run-123"}}, client_getter=lambda: fake_lf)

    assert _extra_body_metadata(result)["trace_id"] == "trace-123"
    assert _extra_body_metadata(result)["session_id"] == "run-123"


def test_litellm_proxy_trace_metadata_reads_run_manager_metadata() -> None:
    fake_lf = MagicMock()
    fake_lf.get_current_trace_id.return_value = "trace-123"
    fake_lf.get_current_observation_id.return_value = None
    run_manager = CallbackManagerForLLMRun(
        run_id=uuid4(), handlers=[], inheritable_handlers=[], metadata={"run_id": "run-123", "trace_user_id": "analyst"}
    )

    result = with_litellm_proxy_trace_metadata({}, run_manager, client_getter=lambda: fake_lf)

    assert _extra_body_metadata(result) == {
        "run_id": "run-123",
        "trace_user_id": "analyst",
        "existing_trace_id": "trace-123",
        "trace_id": "trace-123",
        "session_id": "run-123",
    }


def test_litellm_proxy_trace_metadata_preserves_extra_body_metadata() -> None:
    fake_lf = MagicMock()
    fake_lf.get_current_trace_id.return_value = "trace-123"
    fake_lf.get_current_observation_id.return_value = None

    result = with_litellm_proxy_trace_metadata(
        {"metadata": {"run_id": "run-123"}, "extra_body": {"metadata": {"request_id": "req-1"}}},
        client_getter=lambda: fake_lf,
    )

    assert _extra_body_metadata(result) == {
        "request_id": "req-1",
        "run_id": "run-123",
        "existing_trace_id": "trace-123",
        "trace_id": "trace-123",
        "session_id": "run-123",
    }


def test_litellm_proxy_trace_metadata_leaves_kwargs_unchanged_without_active_trace() -> None:
    fake_lf = MagicMock()
    fake_lf.get_current_trace_id.return_value = None

    kwargs: dict[str, JsonValue] = {"metadata": {"tenant": "acme"}}
    result = with_litellm_proxy_trace_metadata(kwargs, client_getter=lambda: fake_lf)

    assert result is kwargs


def test_litellm_proxy_trace_metadata_rejects_non_object_extra_body() -> None:
    fake_lf = MagicMock()
    fake_lf.get_current_trace_id.return_value = "trace-123"
    fake_lf.get_current_observation_id.return_value = None

    with pytest.raises(TypeError):
        with_litellm_proxy_trace_metadata({"extra_body": "invalid"}, client_getter=lambda: fake_lf)


def test_tool_span_callback_does_not_create_a_logical_root_without_a_parent() -> None:
    mock_lf = MagicMock()
    mock_lf.get_current_trace_id.return_value = "trace-123"
    mock_lf.get_current_observation_id.return_value = None
    callback = ToolSpanCallback(client_getter=lambda: mock_lf)

    callback.on_tool_start({"name": "lookup"}, "{}", run_id=uuid4())

    mock_lf.start_observation.assert_not_called()


def test_tool_span_callback_logs_start_failure(caplog: pytest.LogCaptureFixture) -> None:
    mock_lf = MagicMock()
    mock_lf.get_current_trace_id.return_value = "trace-123"
    mock_lf.get_current_observation_id.return_value = "parent-span"
    mock_lf.start_observation.side_effect = RuntimeError("private-payload")
    callback = ToolSpanCallback(client_getter=lambda: mock_lf)

    callback.on_tool_start({"name": "query"}, "{}", run_id=uuid4())

    assert "RuntimeError" in caplog.text
    assert "private-payload" not in caplog.text


def test_tool_span_callback_logs_current_observation_lookup_failure(caplog: pytest.LogCaptureFixture) -> None:
    mock_lf = MagicMock()
    mock_lf.get_current_trace_id.return_value = "trace-123"
    mock_lf.get_current_observation_id.side_effect = RuntimeError("private-payload")
    callback = ToolSpanCallback(client_getter=lambda: mock_lf)

    callback.on_tool_start({"name": "query"}, "{}", run_id=uuid4())

    assert "RuntimeError" in caplog.text
    assert "private-payload" not in caplog.text
    mock_lf.start_observation.assert_not_called()


def test_tool_span_callback_logs_update_and_end_failures(caplog: pytest.LogCaptureFixture) -> None:
    tool_span = MagicMock()
    tool_span.update.side_effect = RuntimeError("private-payload")
    tool_span.end.side_effect = RuntimeError("private-payload")
    mock_lf = MagicMock()
    mock_lf.get_current_trace_id.return_value = "trace-123"
    mock_lf.get_current_observation_id.return_value = "parent-span"
    mock_lf.start_observation.return_value = tool_span
    callback = ToolSpanCallback(client_getter=lambda: mock_lf)
    run_id = uuid4()
    callback.on_tool_start({"name": "query"}, "{}", run_id=run_id)

    callback.on_tool_end({"result": "ok"}, run_id=run_id)

    assert caplog.text.count("RuntimeError") == 2
    assert "private-payload" not in caplog.text
    tool_span.end.assert_called_once()


def test_score_requires_a_subject() -> None:
    with pytest.raises(ValueError, match="target"):
        ScoreTarget()


def test_score_observation_requires_its_trace() -> None:
    with pytest.raises(ValueError, match="trace_id"):
        ScoreTarget(observation_id="observation")


def test_score_metadata_respects_explicit_session() -> None:
    target = ScoreTarget(run_id="run", session_id="session")
    assert target.score_metadata == {"run_id": "run", "session_id": "session"}


def test_tool_callback_closes_only_unfinished_observations() -> None:
    client = MagicMock()
    client.get_current_trace_id.return_value = "trace"
    client.get_current_observation_id.return_value = "parent"
    complete, pending = MagicMock(), MagicMock()
    client.start_observation.side_effect = [complete, pending]
    callback = ToolSpanCallback(client_getter=lambda: client)
    first, second = uuid4(), uuid4()
    callback.on_tool_start({"name": "lookup"}, "{}", run_id=first)
    callback.on_tool_start({"name": "lookup"}, "{}", run_id=second)
    callback.on_tool_end("result", run_id=first)
    callback.close_pending()
    callback.on_tool_end("late result", run_id=second)
    callback.close_pending()

    complete.end.assert_called_once()
    pending.end.assert_called_once()
    assert pending.update.call_args.kwargs["level"] == ObservationLevel.ERROR.value


def test_tool_start_racing_with_trace_close_ends_once() -> None:
    client = MagicMock()
    client.get_current_trace_id.return_value = "trace"
    client.get_current_observation_id.return_value = "parent"
    callback = ToolSpanCallback(client_getter=lambda: client)
    span = MagicMock()

    def start(**_kwargs: object) -> MagicMock:
        callback.close_pending()
        return span

    client.start_observation.side_effect = start
    callback.on_tool_start({"name": "lookup"}, "{}", run_id=uuid4())
    span.end.assert_called_once()


def test_timing_processor_respects_otel_flush_contract() -> None:
    assert SpanTimingProcessor().force_flush(timeout_millis=1)


def test_failed_timing_key_does_not_break_application_span(caplog: pytest.LogCaptureFixture) -> None:
    def key(_span: ReadableSpan) -> str:
        message = "private-payload"
        raise KeyError(message)

    recorder = SpanTimingProcessor(key=key)
    provider = TracerProvider()
    provider.add_span_processor(recorder)
    with provider.get_tracer("test").start_as_current_span("request"):
        pass
    assert recorder.snapshot() == ()
    assert "KeyError" in caplog.text
    assert "private-payload" not in caplog.text


def test_non_finite_scores_cannot_be_queued() -> None:
    with pytest.raises(ValueError, match="finite"):
        NumericScore("quality", float("nan"))
