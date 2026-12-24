"""Langfuse SDK client construction, lifecycle, and instrumentation helpers."""

import logging
import math
import os
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager, suppress
from dataclasses import dataclass, field
from types import TracebackType
from typing import Self

import httpx
from langchain_core.callbacks import BaseCallbackHandler
from langfuse import Langfuse, propagate_attributes
from langfuse._client.resource_manager import LangfuseResourceManager
from langfuse.langchain import CallbackHandler as LangfuseCallbackHandler
from langfuse.types import MaskFunction, MaskOtelSpansFunction
from opentelemetry import context as otel_context
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SpanExporter

from digintlab_langfuse._instrumentation import ProcessInstrumentation
from digintlab_langfuse._lifecycle import ClientLifecycle
from digintlab_langfuse._reliability import Observation, fail_open_context
from digintlab_langfuse.callbacks import (
    GenerationInfo,
    ToolObservationResult,
    ToolSpanCallback,
    _GenerationCallback,
    _StructuredGenerationCallback,
    _StructuredToolCallback,
)
from digintlab_langfuse.exchanges import _Exchanges
from digintlab_langfuse.json_values import JsonValue, to_json_value
from digintlab_langfuse.litellm import with_litellm_proxy_trace_metadata
from digintlab_langfuse.redaction import SensitiveDataRedactionConfig, create_sensitive_data_mask, create_sensitive_data_otel_mask
from digintlab_langfuse.scores import Score, ScoreTarget
from digintlab_langfuse.spans import (
    ObservationKind,
    TraceRuntimeContext,
    _active_parent_observation_context,
    observe_node_span,
)
from digintlab_langfuse.spans import (
    emit_guardrail_observation as emit_langfuse_guardrail_observation,
)
from digintlab_langfuse.spans import (
    trace_runtime_context as capture_trace_runtime_context,
)

logger = logging.getLogger(__name__)

__all__ = ["LangfuseClientConfig", "LangfuseTelemetry", "init_langfuse_telemetry"]


def _validate_endpoint_url(base_url: str | None, *, allow_insecure_http: bool) -> None:
    """Enforce endpoint security even when using Langfuse's environment defaults."""
    if base_url is None:
        return
    url = httpx.URL(base_url)
    if not url.host or url.scheme not in {"http", "https"}:
        message = "Langfuse base_url must be an absolute HTTP(S) URL."
        raise ValueError(message)
    if url.scheme != "https" and not allow_insecure_http:
        message = "Plain HTTP Langfuse endpoints require allow_insecure_http=True."
        raise ValueError(message)


@dataclass(frozen=True, slots=True)
class LangfuseClientConfig:
    """SDK options and process policies.

    The endpoint defaults to LANGFUSE_BASE_URL, then LANGFUSE_HOST, then the SDK default. HTTP requires explicit opt-in.

    Flush and shutdown timeouts limit the caller's wait in seconds. The SDK request timeout is independent. Masking is opt-in.
    """

    public_key: str
    secret_key: str = field(repr=False)
    base_url: str | None = None
    timeout: int | None = None
    environment: str | None = None
    release: str | None = None
    sample_rate: float | None = None
    flush_at: int | None = None
    flush_interval: float | None = None
    mask: MaskFunction | None = None
    mask_otel_spans: MaskOtelSpansFunction | None = None
    httpx_client: httpx.Client | None = None
    should_export_span: Callable[[ReadableSpan], bool] | None = None
    tracer_provider: TracerProvider | None = None
    span_exporter: SpanExporter | None = None
    redact_http_auth_headers: bool = False
    sensitive_data_redaction: SensitiveDataRedactionConfig | None = None
    allow_insecure_http: bool = False
    flush_timeout_seconds: float = 30.0
    shutdown_timeout_seconds: float = 30.0

    def __post_init__(self) -> None:
        """Validate process-level client configuration before allocating SDK resources."""
        if not self.public_key.strip() or not self.secret_key.strip():
            message = "Langfuse public_key and secret_key must not be empty."
            raise ValueError(message)
        _validate_endpoint_url(self.base_url, allow_insecure_http=self.allow_insecure_http)
        if self.timeout is not None and self.timeout <= 0:
            message = "Langfuse timeout must be greater than zero."
            raise ValueError(message)
        if self.flush_at is not None and self.flush_at < 1:
            message = "Langfuse flush_at must be at least one."
            raise ValueError(message)
        if self.flush_interval is not None and (not math.isfinite(self.flush_interval) or self.flush_interval <= 0):
            message = "Langfuse flush_interval must be finite and greater than zero."
            raise ValueError(message)
        for timeout in (self.flush_timeout_seconds, self.shutdown_timeout_seconds):
            if not math.isfinite(timeout) or timeout <= 0:
                message = "Telemetry operation timeouts must be finite and greater than zero."
                raise ValueError(message)
        if self.sensitive_data_redaction is not None and (self.mask is not None or self.mask_otel_spans is not None):
            message = "Pass sensitive_data_redaction or custom mask hooks, not both."
            raise ValueError(message)


def _init_langfuse_client(config: LangfuseClientConfig) -> Langfuse:
    base_url = config.base_url
    if base_url is None:
        # Environment settings can change after the config was validated.
        base_url = os.environ.get("LANGFUSE_BASE_URL") or os.environ.get("LANGFUSE_HOST")
        _validate_endpoint_url(base_url, allow_insecure_http=config.allow_insecure_http)
    mask = config.mask
    mask_otel_spans = config.mask_otel_spans
    if config.sensitive_data_redaction is not None:
        mask = create_sensitive_data_mask(config.sensitive_data_redaction)
        mask_otel_spans = create_sensitive_data_otel_mask(config.sensitive_data_redaction)
    return Langfuse(
        public_key=config.public_key,
        secret_key=config.secret_key,
        base_url=base_url,
        timeout=config.timeout,
        environment=config.environment,
        release=config.release,
        flush_at=config.flush_at,
        flush_interval=config.flush_interval,
        sample_rate=config.sample_rate,
        mask=mask,
        mask_otel_spans=mask_otel_spans,
        httpx_client=config.httpx_client,
        should_export_span=config.should_export_span,
        tracer_provider=config.tracer_provider,
        span_exporter=config.span_exporter,
    )


class LangfuseTelemetry:
    """Process owner created by init_langfuse_telemetry. Reuse across requests."""

    def __init__(self, client: Langfuse, *, config: LangfuseClientConfig, instrumentation: ProcessInstrumentation) -> None:
        self.client = client
        self._public_key = config.public_key
        self._instrumentation = instrumentation
        self._flush_timeout_seconds = config.flush_timeout_seconds
        self._shutdown_timeout_seconds = config.shutdown_timeout_seconds
        self._lifecycle = ClientLifecycle(client)

    @contextmanager
    def generation_callback(self) -> Iterator[LangfuseCallbackHandler]:
        """Scope a direct-model handler to one run and end interrupted generations at exit."""
        callback = _GenerationCallback(public_key=self._public_key)
        try:
            yield callback
        finally:
            callback.close_pending()

    @contextmanager
    def operation_callbacks(
        self,
        *,
        generation: Callable[[], GenerationInfo],
        tool_name: Callable[[str], str],
        summarize_output: Callable[[object], ToolObservationResult],
        redaction: SensitiveDataRedactionConfig,
        capture_model_exchanges: bool = False,
    ) -> Iterator[tuple[BaseCallbackHandler, BaseCallbackHandler]]:
        """Own generation and tool observations locally for one active trace.

        Use instead of other generation and tool exporters. Callback metadata, rendered tool inputs
        and hidden reasoning are excluded. The caller supplies trusted labels and tool summaries.
        """
        exchanges = _Exchanges(redaction)
        models = _StructuredGenerationCallback(self.client, generation, exchanges, capture=capture_model_exchanges)
        tools = _StructuredToolCallback(self.client, tool_name, summarize_output, exchanges if capture_model_exchanges else None)
        with ExitStack() as stack:
            stack.callback(tools.close_pending)
            stack.callback(models.close_pending)
            yield models, tools

    def tool_span_callback(
        self,
        *,
        summarize_output: Callable[[object], ToolObservationResult] | None = None,
        json_value_converter: Callable[[object], JsonValue] = to_json_value,
    ) -> ToolSpanCallback:
        """Return a LangChain callback that writes tool observations with this client's trace context."""
        return ToolSpanCallback(
            summarize_output=summarize_output,
            client_getter=lambda: self.client,
            json_value_converter=json_value_converter,
        )

    def observe_node_span(
        self,
        name: str,
        *,
        enabled: bool,
        kind: ObservationKind = ObservationKind.SPAN,
    ) -> AbstractContextManager[None]:
        """Open a node observation with this telemetry client's active trace context."""
        return observe_node_span(name, enabled=enabled, kind=kind, client_getter=lambda: self.client)

    def emit_guardrail_observation(
        self,
        name: str,
        *,
        output: JsonValue,
        observation_input: JsonValue = None,
        status_message: str = "",
    ) -> None:
        """Emit a guardrail observation with this telemetry client's active trace context."""
        emit_langfuse_guardrail_observation(
            name,
            observation_input=observation_input,
            output=output,
            status_message=status_message,
            client_getter=lambda: self.client,
        )

    def with_litellm_proxy_trace_metadata(
        self,
        kwargs: dict[str, JsonValue],
        run_manager: object | None = None,
        *,
        trace_context: TraceRuntimeContext | None = None,
    ) -> dict[str, JsonValue]:
        """Attach this telemetry client's active trace metadata to LiteLLM proxy kwargs."""
        return with_litellm_proxy_trace_metadata(
            kwargs,
            run_manager,
            client_getter=lambda: self.client,
            trace_context=trace_context,
        )

    def trace_runtime_context(
        self,
        *,
        session_id: str | None = None,
        user_id: str | None = None,
        run_id: str | None = None,
        metadata: dict[str, JsonValue] | None = None,
    ) -> TraceRuntimeContext | None:
        """Capture portable trace linkage for detached or queued work."""
        return capture_trace_runtime_context(
            self.client,
            session_id=session_id,
            user_id=user_id,
            run_id=run_id,
            metadata=metadata,
        )

    @contextmanager
    def trace_call(
        self,
        *,
        name: str,
        session_id: str,
        user_id: str,
        root_observation: bool,
        root_kind: ObservationKind = ObservationKind.AGENT,
        tags: Sequence[str] = (),
        metadata: dict[str, JsonValue] | None = None,
        version: str | None = None,
        trace_name: str | None = None,
        trace_id: str | None = None,
        parent_span_id: str | None = None,
        root_input: object = None,
        root_metadata: dict[str, JsonValue] | None = None,
    ) -> Iterator[None]:
        """Propagate trace attributes and optionally open a root observation.

        A root uses the ambient parent unless trace_id is set. Pass parent_span_id with that trace ID to continue a remote branch.

        Without a root, attributes apply to the active span and its descendants. IDs and root payloads have no effect.

        Telemetry failures are logged without replacing application errors or suppressing cancellation.
        """
        trace_context = TraceRuntimeContext(trace_id, parent_span_id).as_trace_context() if trace_id else None

        def start_propagation() -> AbstractContextManager[None]:
            return propagate_attributes(
                session_id=session_id,
                user_id=user_id,
                trace_name=trace_name or name,
                tags=list(tags) or None,
                metadata=metadata,
                version=version,
            )

        def start_root_observation() -> AbstractContextManager[Observation]:
            return self.client.start_as_current_observation(
                trace_context=trace_context,
                name=name,
                as_type=root_kind.value,
                input=to_json_value(root_input),
                metadata=root_metadata,
                version=version,
            )

        with ExitStack() as stack:
            if root_observation:
                if trace_context is not None:
                    # Remote parents replace the span but Langfuse still inherits local user and metadata attributes.
                    token = otel_context.attach(otel_context.Context())
                    stack.callback(otel_context.detach, token)
                    parent = _active_parent_observation_context.set(None)
                    stack.callback(_active_parent_observation_context.reset, parent)
                stack.enter_context(fail_open_context(start_root_observation, logger=logger, operation="Langfuse root observation"))
            # propagate_attributes writes to the current span immediately.
            stack.enter_context(fail_open_context(start_propagation, logger=logger, operation="Langfuse trace attribute propagation"))
            yield

    def emit_score(self, *, score: Score, target: ScoreTarget) -> None:
        """Queue a score for an explicit subject. Flush before suspending a worker."""
        target.emit(self.client, score)

    async def shutdown(self) -> None:
        """Release owned instrumentation and await the final SDK shutdown.

        A timeout leaves the worker running. Retrying waits for the same operation.
        """
        try:
            self._instrumentation.release()
        finally:
            await self._lifecycle.shutdown(self._shutdown_timeout_seconds)

    async def flush(self) -> None:
        """Drain pending telemetry while retaining the process owner for warm reuse.

        Raises TimeoutError if the worker has not finished by the deadline, or RuntimeError after shutdown begins.
        """
        await self._lifecycle.flush(self._flush_timeout_seconds)

    async def __aenter__(self) -> Self:
        if self._lifecycle.shutdown_started:
            message = "Cannot enter a Langfuse telemetry owner after shutdown."
            raise RuntimeError(message)
        return self

    async def __aexit__(self, _exc_type: type[BaseException] | None, exc: BaseException | None, _traceback: TracebackType | None) -> None:
        try:
            await self.shutdown()
        except Exception:
            # Shutdown failures are logged at their source. Keep a body failure primary.
            if exc is None:
                raise


def init_langfuse_telemetry(
    config: LangfuseClientConfig,
    *,
    instrument_httpx: bool = False,
    instrument_botocore: bool = False,
) -> LangfuseTelemetry:
    """Create one process owner, rejecting any existing SDK project.

    Both instrumentors default to off. External HTTPX instrumentation prevents installing the authorization hook.

    Raises RuntimeError if a project already owns the SDK, including after shutdown.
    """
    instrumentation = ProcessInstrumentation()
    # The SDK exposes no public atomic check for pre-existing project owners.
    with LangfuseResourceManager._lock:  # noqa: SLF001
        if LangfuseResourceManager._instances:  # noqa: SLF001
            message = "A Langfuse client already owns this process. Reuse the existing telemetry owner."
            raise RuntimeError(message)
        try:
            # SDK shutdown cannot detach an exporter. Install hooks first so a failed hook can be retried safely.
            instrumentation.install(
                instrument_httpx=instrument_httpx,
                instrument_botocore=instrument_botocore,
                tracer_provider=config.tracer_provider,
                redact_http_auth_headers=config.redact_http_auth_headers,
            )
            client = _init_langfuse_client(config)
        except BaseException:
            # release() logs failed hooks. Preserve the setup error.
            with suppress(RuntimeError):
                instrumentation.release()
            raise
    logger.debug("Initialized Langfuse telemetry (httpx=%s, botocore=%s)", instrument_httpx, instrument_botocore)
    return LangfuseTelemetry(client, config=config, instrumentation=instrumentation)
