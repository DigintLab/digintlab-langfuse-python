"""Production lifecycle, privacy, and bounded-resource contracts."""

import asyncio
import math
from enum import Enum
from threading import Event
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
from langfuse import Langfuse
from langfuse.types import MaskOtelSpansParams, OtelSpanData, OtelSpanIdentifier
from opentelemetry.instrumentation.botocore import BotocoreInstrumentor
from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from digintlab_langfuse.callbacks import ToolObservationResult, ToolSpanCallback
from digintlab_langfuse.client import (
    LangfuseClientConfig,
    init_langfuse_telemetry,
)
from digintlab_langfuse.json_values import JsonValue, to_json_value
from digintlab_langfuse.litellm import with_litellm_proxy_trace_metadata
from digintlab_langfuse.redaction import SensitiveDataRedactionConfig, create_sensitive_data_otel_mask, redact_sensitive_data
from digintlab_langfuse.timing import SpanTimingProcessor


@pytest.fixture
def botocore() -> BotocoreInstrumentor:
    return BotocoreInstrumentor()  # type: ignore[no-untyped-call]


def _config() -> LangfuseClientConfig:
    return LangfuseClientConfig(
        public_key=f"pk-{uuid4()}", secret_key="secret", tracer_provider=TracerProvider(), span_exporter=InMemorySpanExporter()
    )


@pytest.mark.asyncio
async def test_external_httpx_is_preserved_and_refused_for_required_redaction(botocore: BotocoreInstrumentor) -> None:
    httpx = HTTPXClientInstrumentor()
    httpx.instrument()
    try:
        with pytest.raises(RuntimeError):
            init_langfuse_telemetry(
                LangfuseClientConfig(public_key="pk", secret_key="secret", redact_http_auth_headers=True),
                instrument_httpx=True,
                instrument_botocore=True,
            )
        assert not botocore.is_instrumented_by_opentelemetry
        async with init_langfuse_telemetry(_config(), instrument_httpx=True):
            pass
        assert httpx.is_instrumented_by_opentelemetry
    finally:
        httpx.uninstrument()


def test_sdk_setup_failure_rolls_back_both_instrumentors(botocore: BotocoreInstrumentor) -> None:
    with patch("digintlab_langfuse.client.Langfuse", side_effect=RuntimeError), pytest.raises(RuntimeError):
        init_langfuse_telemetry(_config(), instrument_httpx=True, instrument_botocore=True)
    assert not botocore.is_instrumented_by_opentelemetry
    assert not HTTPXClientInstrumentor().is_instrumented_by_opentelemetry


@pytest.mark.asyncio
async def test_shutdown_retries_only_the_failed_release(botocore: BotocoreInstrumentor, caplog: pytest.LogCaptureFixture) -> None:
    telemetry = init_langfuse_telemetry(_config(), instrument_httpx=True, instrument_botocore=True)
    with (
        patch.object(HTTPXClientInstrumentor, "uninstrument", side_effect=RuntimeError("secret")),
        pytest.raises(RuntimeError),
    ):
        await telemetry.shutdown()

    assert not botocore.is_instrumented_by_opentelemetry
    assert HTTPXClientInstrumentor().is_instrumented_by_opentelemetry
    assert "HTTPXClientInstrumentor" in caplog.text
    assert "secret" not in caplog.text
    await telemetry.shutdown()
    assert not HTTPXClientInstrumentor().is_instrumented_by_opentelemetry


@pytest.mark.asyncio
async def test_process_owner_is_exclusive_even_after_shutdown() -> None:
    config = _config()
    async with init_langfuse_telemetry(config) as telemetry:
        with pytest.raises(RuntimeError):
            init_langfuse_telemetry(config)
        await telemetry.flush()
    with pytest.raises(RuntimeError):
        init_langfuse_telemetry(_config())
    with pytest.raises(RuntimeError):
        await telemetry.flush()
    with pytest.raises(RuntimeError):
        async with telemetry:
            pass


@pytest.mark.asyncio
async def test_timed_out_shutdown_does_not_start_a_concurrent_retry() -> None:
    release = Event()
    client = MagicMock()
    client.shutdown.side_effect = lambda: release.wait(timeout=5)
    with patch("digintlab_langfuse.client.Langfuse", return_value=client):
        telemetry = init_langfuse_telemetry(LangfuseClientConfig(public_key="pk", secret_key="secret", shutdown_timeout_seconds=0.1))
    try:
        with pytest.raises(TimeoutError):
            await telemetry.shutdown()
        with pytest.raises(RuntimeError):
            await telemetry.flush()
    finally:
        release.set()
    await telemetry.shutdown()
    client.shutdown.assert_called_once()


def test_client_configuration_rejects_unsafe_or_invalid_values() -> None:
    with pytest.raises(ValueError, match="public_key"):
        LangfuseClientConfig(public_key="", secret_key="secret")
    with pytest.raises(ValueError, match="allow_insecure_http"):
        LangfuseClientConfig(public_key="public", secret_key="secret", base_url="http://langfuse.example")
    with pytest.raises(ValueError, match="flush_at"):
        LangfuseClientConfig(public_key="public", secret_key="secret", flush_at=0)
    with pytest.raises(ValueError, match="timeouts"):
        LangfuseClientConfig(public_key="public", secret_key="secret", shutdown_timeout_seconds=0.0)
    for value in (math.nan, math.inf):
        with pytest.raises(ValueError, match="finite"):
            LangfuseClientConfig(public_key="public", secret_key="secret", flush_interval=value)
        with pytest.raises(ValueError, match="finite"):
            LangfuseClientConfig(public_key="public", secret_key="secret", flush_timeout_seconds=value)


def test_langfuse_endpoint_delegates_upstream_defaults_with_https_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    config = LangfuseClientConfig(public_key="public", secret_key="secret")
    monkeypatch.delenv("LANGFUSE_BASE_URL", raising=False)
    monkeypatch.setenv("LANGFUSE_HOST", "http://localhost:3000")
    with pytest.raises(ValueError, match="allow_insecure_http"):
        init_langfuse_telemetry(config)

    monkeypatch.setenv("LANGFUSE_BASE_URL", "https://secure.example")
    with patch("digintlab_langfuse.client.Langfuse") as sdk:
        init_langfuse_telemetry(config)
        assert sdk.call_args.kwargs["base_url"] == "https://secure.example"


def test_client_configuration_repr_does_not_expose_secret_key() -> None:
    config = LangfuseClientConfig(public_key="public", secret_key="super-secret")

    assert "super-secret" not in repr(config)


def test_sensitive_data_redaction_is_disabled_by_default_and_explicit_when_enabled() -> None:
    default_config = LangfuseClientConfig(public_key=f"pk-{uuid4()}", secret_key="secret")
    redacted_config = LangfuseClientConfig(
        public_key=f"pk-{uuid4()}",
        secret_key="secret",
        sensitive_data_redaction=SensitiveDataRedactionConfig(),
    )

    with patch("digintlab_langfuse.client.Langfuse") as langfuse_cls:
        init_langfuse_telemetry(default_config)
        default_mask = langfuse_cls.call_args.kwargs["mask"]
        default_otel_mask = langfuse_cls.call_args.kwargs["mask_otel_spans"]
    with patch("digintlab_langfuse.client.Langfuse") as langfuse_cls:
        init_langfuse_telemetry(redacted_config)
        redaction_mask = langfuse_cls.call_args.kwargs["mask"]
        redaction_otel_mask = langfuse_cls.call_args.kwargs["mask_otel_spans"]

    assert default_mask is None
    assert default_otel_mask is None
    assert callable(redaction_mask)
    assert callable(redaction_otel_mask)
    assert redaction_mask(
        data={
            "password": "correct horse battery staple",
            "contact": "person@example.com",
            "nested": {"api-key": "key-value"},
        }
    ) == {
        "password": "[REDACTED]",
        "contact": "[REDACTED]",
        "nested": {"api-key": "[REDACTED]"},
    }


def test_sensitive_data_replacement_is_treated_as_literal_text() -> None:

    config = SensitiveDataRedactionConfig(replacement=r"\g<0>")

    assert redact_sensitive_data("person@example.com", config) == r"\g<0>"


def test_otel_redaction_covers_structured_strings_and_common_credential_keys() -> None:
    identifier = OtelSpanIdentifier(trace_id="trace", span_id="span")
    mask = create_sensitive_data_otel_mask(SensitiveDataRedactionConfig())
    result = mask(
        params=MaskOtelSpansParams(
            spans={
                identifier: OtelSpanData(
                    trace_id="trace",
                    span_id="span",
                    parent_span_id=None,
                    name="provider-call",
                    instrumentation_scope_name="test",
                    instrumentation_scope_version=None,
                    attributes={
                        "payload": '{"password":"secret","email":"person@example.com"}',
                        "non_finite": '{"password":"secret","metric":NaN}',
                        "camel_case": '{"clientSecret":"secret","accessToken":"token"}',
                        "batch": ('{"password":"secret"}',),
                        "unmodified": "public",
                        "numerical": 42,
                    },
                    resource_attributes={},
                )
            }
        )
    )

    assert result is not None
    patch_result = result.span_patches[identifier]
    assert patch_result is not None
    assert patch_result.set_attributes == {
        "payload": '{"password":"[REDACTED]","email":"[REDACTED]"}',
        "non_finite": '{"password":"[REDACTED]","metric":"[REDACTED]"}',
        "camel_case": '{"clientSecret":"[REDACTED]","accessToken":"[REDACTED]"}',
        "batch": ('{"password":"[REDACTED]"}',),
    }


def test_sensitive_data_redaction_rejects_custom_mask_hooks() -> None:
    custom_mask = MagicMock()

    with pytest.raises(ValueError, match="sensitive_data_redaction"):
        LangfuseClientConfig(
            public_key="public",
            secret_key="secret",
            sensitive_data_redaction=SensitiveDataRedactionConfig(),
            mask_otel_spans=custom_mask,
        )


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_json_conversion_rejects_non_finite_floats(value: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        to_json_value(value)


def test_json_values_module_normalizes_plain_enum_values() -> None:

    class Result(Enum):
        SUCCESS = "success"

    assert to_json_value({"result": Result.SUCCESS}) == {"result": "success"}


def test_span_timing_processor_bounds_dynamic_bucket_cardinality() -> None:
    processor = SpanTimingProcessor(max_buckets=2)
    spans = []
    for name in ("one", "two", "three", "four"):
        span = MagicMock()
        span.name = name
        span.instrumentation_scope = None
        span.start_time = 1
        span.end_time = 1_000_000_001
        spans.append(span)

    for span in spans:
        processor.on_end(span)

    buckets = processor.snapshot()
    assert [bucket.key for bucket in buckets] == ["__overflow__", "one", "two"]
    assert buckets[0].count == 2


def test_tool_callback_conversion_failure_is_fail_open(caplog: pytest.LogCaptureFixture) -> None:
    client = MagicMock()
    client.get_current_trace_id.return_value = "trace-1"
    client.get_current_observation_id.return_value = "parent-1"

    def fail_conversion(_value: object) -> JsonValue:
        message = "Bearer synthetic-secret"
        raise RuntimeError(message)

    callback = ToolSpanCallback(client_getter=lambda: client, json_value_converter=fail_conversion)
    callback.on_tool_start({"name": "tool"}, "input", run_id=uuid4(), inputs={"secret": "value"})

    assert "RuntimeError" in caplog.text
    assert "synthetic-secret" not in caplog.text
    client.start_observation.assert_not_called()


def test_tool_callback_closes_span_before_propagating_base_exception() -> None:
    client = MagicMock()
    client.get_current_trace_id.return_value = "trace-1"
    client.get_current_observation_id.return_value = "parent-1"
    span = MagicMock()
    client.start_observation.return_value = span

    def interrupt_summary(_value: object) -> ToolObservationResult:
        raise KeyboardInterrupt

    callback = ToolSpanCallback(client_getter=lambda: client, summarize_output=interrupt_summary)
    run_id = uuid4()
    callback.on_tool_start({"name": "tool"}, "input", run_id=run_id)

    with pytest.raises(KeyboardInterrupt):
        callback.on_tool_end("output", run_id=run_id)

    span.end.assert_called_once_with()


def test_litellm_context_lookup_failure_is_fail_open(caplog: pytest.LogCaptureFixture) -> None:
    kwargs: dict[str, JsonValue] = {"model": "provider/model"}

    def fail_client_lookup() -> Langfuse:
        message = "synthetic-secret"
        raise RuntimeError(message)

    result = with_litellm_proxy_trace_metadata(kwargs, client_getter=fail_client_lookup)

    assert result is kwargs
    assert "RuntimeError" in caplog.text
    assert "synthetic-secret" not in caplog.text


def test_endpoint_requires_a_host() -> None:
    with pytest.raises(ValueError, match="base_url"):
        LangfuseClientConfig(public_key="public", secret_key="secret", base_url="https:/path")


def test_endpoint_environment_is_validated_when_connecting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGFUSE_BASE_URL", "https://secure.example")
    config = LangfuseClientConfig(public_key="public", secret_key="secret")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "http://insecure.example")
    with pytest.raises(ValueError, match="allow_insecure_http"):
        init_langfuse_telemetry(config)


@pytest.mark.asyncio
async def test_cleanup_error_preserves_body_exception_and_logs_only_type(caplog: pytest.LogCaptureFixture) -> None:
    telemetry = init_langfuse_telemetry(_config())
    error = LookupError("application error")
    with patch.object(telemetry.client, "shutdown", side_effect=RuntimeError("secret")), pytest.raises(LookupError) as caught:
        async with telemetry:
            raise error
    assert caught.value is error
    assert "RuntimeError" in caplog.text
    assert "secret" not in caplog.text
    await telemetry.shutdown()


@pytest.mark.asyncio
async def test_shutdown_deadline_includes_queueing_behind_flush() -> None:
    release = Event()
    started = Event()

    def flush() -> None:
        started.set()
        release.wait(timeout=5)

    client = MagicMock()
    client.flush.side_effect = flush
    with patch("digintlab_langfuse.client.Langfuse", return_value=client):
        telemetry = init_langfuse_telemetry(LangfuseClientConfig(public_key="pk", secret_key="secret", shutdown_timeout_seconds=0.01))
    pending = asyncio.create_task(telemetry.flush())
    try:
        assert await asyncio.to_thread(started.wait, 1)
        shutdown = asyncio.create_task(telemetry.shutdown())
        done, _ = await asyncio.wait([shutdown], timeout=0.5)
        assert done
        with pytest.raises(TimeoutError):
            await shutdown
    finally:
        release.set()
        await pending
        await telemetry.shutdown()


@pytest.mark.asyncio
async def test_stalled_worker_batches_later_flushes_without_losing_new_data() -> None:
    started = Event()
    release = Event()
    pending = ["first"]
    batches: list[list[str]] = []

    def flush() -> None:
        batches.append(pending.copy())
        pending.clear()
        started.set()
        release.wait(timeout=5)

    client = MagicMock()
    client.flush.side_effect = flush
    with patch("digintlab_langfuse.client.Langfuse", return_value=client):
        telemetry = init_langfuse_telemetry(LangfuseClientConfig(public_key="pk", secret_key="secret", flush_timeout_seconds=0.01))
    try:
        initial = asyncio.create_task(telemetry.flush())
        await asyncio.sleep(0)
        initial.cancel()
        with pytest.raises(asyncio.CancelledError):
            await initial
        assert await asyncio.to_thread(started.wait, 1)
        for item in ("second", "third"):
            pending.append(item)
            with pytest.raises(TimeoutError):
                await telemetry.flush()
    finally:
        release.set()
        await telemetry.shutdown()

    assert batches == [["first"], ["second", "third"]]
