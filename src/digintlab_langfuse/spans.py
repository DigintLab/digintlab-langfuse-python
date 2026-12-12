"""Context-local Langfuse observations and HTTPX request hooks."""

import logging
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from langfuse import Langfuse, LangfuseGeneration, get_client
from langfuse.api.commons.types import ObservationLevel
from langfuse.model import ChatPromptClient, TextPromptClient
from langfuse.types import TraceContext
from opentelemetry.instrumentation.httpx import RequestInfo
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.trace import Span, get_current_span

from digintlab_langfuse._reliability import Observation, fail_open_context, suppress_telemetry_errors
from digintlab_langfuse.json_values import JsonValue, to_json_value

__all__ = [
    "ObservationKind",
    "ObservationLevel",
    "TraceRuntimeContext",
    "active_parent_observation_id",
    "current_trace_id",
    "emit_guardrail_observation",
    "observe_generation",
    "observe_node_span",
    "scrub_auth_header",
    "scrub_auth_header_async",
    "trace_runtime_context",
]

OBSERVATION_STATUS_MESSAGE_MAX_CHARS = 200
logger = logging.getLogger(__name__)


class ObservationKind(StrEnum):
    """Observation `as_type` values used by this adapter when opening Langfuse observations."""

    GENERATION = "generation"
    EMBEDDING = "embedding"
    SPAN = "span"
    AGENT = "agent"
    TOOL = "tool"
    CHAIN = "chain"
    RETRIEVER = "retriever"
    EVALUATOR = "evaluator"
    GUARDRAIL = "guardrail"


@dataclass(slots=True)
class _ActiveParentObservation:
    client: Langfuse
    observation: Observation
    active: bool = True


_active_parent_observation_context: ContextVar[_ActiveParentObservation | None] = ContextVar(
    "active_langfuse_parent_observation",
    default=None,
)


@dataclass(frozen=True, slots=True)
class TraceRuntimeContext:
    """Portable Langfuse trace context for work that cannot rely on the active SDK context."""

    trace_id: str
    parent_observation_id: str | None = None
    session_id: str | None = None
    user_id: str | None = None
    run_id: str | None = None
    metadata: Mapping[str, JsonValue] | None = None

    def as_trace_context(self) -> TraceContext:
        """Return the SDK trace context representation."""
        if self.parent_observation_id:
            return TraceContext(trace_id=self.trace_id, parent_span_id=self.parent_observation_id)
        return TraceContext(trace_id=self.trace_id)

    def as_litellm_metadata(self) -> dict[str, JsonValue]:
        """Return proxy trace metadata while preserving structured JSON values."""
        metadata = dict(self.metadata or {})
        metadata["existing_trace_id"] = self.trace_id
        metadata["trace_id"] = self.trace_id
        if self.run_id:
            metadata["run_id"] = self.run_id
            metadata.setdefault("session_id", self.run_id)
        if self.session_id:
            metadata["session_id"] = self.session_id
        if self.user_id:
            metadata["trace_user_id"] = self.user_id
        if self.parent_observation_id:
            metadata["parent_observation_id"] = self.parent_observation_id
        return metadata


def _shares_langfuse_owner(client: Langfuse, candidate: Langfuse) -> bool:
    if client is candidate:
        return True
    resources = client._resources  # noqa: SLF001 - SDK facades for the same project share this owner.
    return resources is not None and resources is candidate._resources  # noqa: SLF001


def active_parent_observation_id(client: Langfuse | None = None) -> str | None:
    """Return the active node observation id when it belongs to the requested client."""
    parent = _active_parent_observation(client)
    return parent.id if parent is not None else None


def current_trace_id(client: Langfuse) -> str | None:
    """Return the active Langfuse trace id, or None when no trace is active."""
    # Async tasks can inherit an SDK span that ends before the task runs.
    span = get_current_span()
    if isinstance(span, ReadableSpan) and span.end_time is not None:
        return None
    return client.get_current_trace_id()


def trace_runtime_context(
    client: Langfuse,
    *,
    session_id: str | None = None,
    user_id: str | None = None,
    run_id: str | None = None,
    metadata: Mapping[str, JsonValue] | None = None,
) -> TraceRuntimeContext | None:
    """Capture the active Langfuse trace and parent observation as a portable runtime context."""
    trace_id = current_trace_id(client)
    if trace_id is None:
        return None

    return TraceRuntimeContext(
        trace_id=trace_id,
        parent_observation_id=active_parent_observation_id(client) or client.get_current_observation_id(),
        session_id=session_id,
        user_id=user_id,
        run_id=run_id,
        metadata=metadata,
    )


def _active_parent_observation(client: Langfuse | None = None) -> Observation | None:
    parent = _active_parent_observation_context.get()
    if parent is None or not parent.active:
        return None
    if client is not None and not _shares_langfuse_owner(parent.client, client):
        return None
    # An explicitly continued trace can replace the SDK context inside an open node.
    if current_trace_id(parent.client) != parent.observation.trace_id:
        return None
    return parent.observation


def _traced_client(*, enabled: bool, client_getter: Callable[[], Langfuse] | None) -> Langfuse | None:
    if enabled:
        with suppress_telemetry_errors(logger, "Langfuse trace lookup"):
            client = (client_getter or get_client)()
            if current_trace_id(client):
                return client
    return None


@contextmanager
def observe_node_span(
    name: str,
    *,
    enabled: bool,
    kind: ObservationKind = ObservationKind.SPAN,
    client_getter: Callable[[], Langfuse] | None = None,
) -> Iterator[None]:
    """Open a Langfuse observation for an application graph node.

    Disabled nodes and nodes without an active trace run unobserved. Application exceptions propagate after marking the node as failed.
    """
    lf = _traced_client(enabled=enabled, client_getter=client_getter)
    if lf is None:
        yield
        return

    with fail_open_context(
        lambda: lf.start_as_current_observation(name=name, as_type=kind.value),
        logger=logger,
        operation="Langfuse node observation lifecycle",
    ) as span:
        if span is None:
            yield
            return
        parent = _ActiveParentObservation(client=lf, observation=span)
        token = _active_parent_observation_context.set(parent)
        try:
            yield
        finally:
            parent.active = False
            _active_parent_observation_context.reset(token)


@contextmanager
def observe_generation(
    name: str,
    *,
    enabled: bool = True,
    model: str | None = None,
    observation_input: object = None,
    metadata: Mapping[str, JsonValue] | None = None,
    version: str | None = None,
    level: ObservationLevel = ObservationLevel.DEFAULT,
    status_message: str = "",
    completion_start_time: datetime | None = None,
    usage_details: Mapping[str, int] | None = None,
    cost_details: Mapping[str, float] | None = None,
    prompt: TextPromptClient | ChatPromptClient | None = None,
    client_getter: Callable[[], Langfuse] | None = None,
) -> Iterator[LangfuseGeneration | None]:
    """Open a generation observation and yield the SDK handle for optional updates."""
    lf = _traced_client(enabled=enabled, client_getter=client_getter)
    if lf is None:
        yield None
        return

    status = status_message[:OBSERVATION_STATUS_MESSAGE_MAX_CHARS] if status_message else None
    with fail_open_context(
        lambda: lf.start_as_current_observation(
            name=name,
            as_type=ObservationKind.GENERATION.value,
            input=to_json_value(observation_input),
            metadata=dict(metadata) if metadata is not None else None,
            version=version,
            level=level.value,
            status_message=status,
            completion_start_time=completion_start_time,
            model=model,
            usage_details=dict(usage_details) if usage_details is not None else None,
            cost_details=dict(cost_details) if cost_details is not None else None,
            prompt=prompt,
        ),
        logger=logger,
        operation="Langfuse generation observation lifecycle",
    ) as generation:
        yield generation


def emit_guardrail_observation(
    name: str,
    *,
    output: JsonValue,
    observation_input: JsonValue = None,
    level: ObservationLevel = ObservationLevel.WARNING,
    status_message: str = "",
    client_getter: Callable[[], Langfuse] | None = None,
) -> None:
    """Emit a short-lived guardrail observation under the active node.

    Skip emission when the current trace has no active node owned by the requested client.
    """
    with suppress_telemetry_errors(logger, "Langfuse guardrail emission"):
        if _active_parent_observation_context.get() is None:
            return
        parent = _active_parent_observation((client_getter or get_client)())
        if parent is None:
            return
        status = status_message[:OBSERVATION_STATUS_MESSAGE_MAX_CHARS] if status_message else None
        span = parent.start_observation(
            name=name,
            as_type=ObservationKind.GUARDRAIL.value,
            input=observation_input,
            output=output,
            level=level.value,
            status_message=status,
        )
        span.end()


def scrub_auth_header(span: Span, request: RequestInfo) -> None:
    """Redact credential material from OpenTelemetry HTTP spans before export."""
    if not span.is_recording():
        return
    if request.headers is not None and "authorization" in request.headers:
        span.set_attribute("http.request.header.authorization", "[REDACTED]")


async def scrub_auth_header_async(span: Span, request: RequestInfo) -> None:
    """Adapt authorization redaction to the HTTPX async request-hook signature."""
    scrub_auth_header(span, request)
