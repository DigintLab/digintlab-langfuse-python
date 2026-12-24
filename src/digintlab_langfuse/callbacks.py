"""Record direct model and tool observations from LangChain callbacks."""

import logging
import math
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from threading import Lock
from typing import Literal, TypedDict
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, LLMResult
from langfuse import Langfuse, LangfuseGeneration, LangfuseTool, get_client
from langfuse.api.commons.types import ObservationLevel
from langfuse.langchain import CallbackHandler as LangfuseCallbackHandler

from digintlab_langfuse._reliability import Observation, suppress_telemetry_errors
from digintlab_langfuse.exchanges import _Exchanges, generation_messages, refusal_text, response_warning
from digintlab_langfuse.json_values import JsonValue, to_json_value
from digintlab_langfuse.spans import _active_parent_observation, current_trace_id
from digintlab_langfuse.usage import _rejected_generation, generation_usage, model_usage

__all__ = [
    "GenerationInfo",
    "ToolObservationResult",
    "ToolSpanCallback",
]

logger = logging.getLogger(__name__)


class _GenerationCallback(LangfuseCallbackHandler):
    """Leave chain, tool and retriever observations to the application."""

    ignore_chain = True
    ignore_agent = True
    ignore_retriever = True

    def _attach_observation(self, run_id: UUID, observation: Observation) -> None:
        # LangChain finishes batches in start order. Making each prompt current would nest siblings and restore an ended generation.
        if isinstance(observation, LangfuseGeneration):
            self._runs[run_id] = observation

    def close_pending(self) -> None:
        # A synchronous batch stops on the first failure without notifying the other prompts.
        for run_id in tuple(self._runs):
            logger.warning("Closing unfinished generation run_id=%s", run_id)
            self.on_llm_error(RuntimeError(), run_id=run_id)

    def _get_error_level_and_status_message(self, error: BaseException) -> tuple[Literal["DEFAULT", "ERROR"], str]:
        # Langfuse 5.2 writes the status to OTel before masking. Keep its LangGraph control-flow classification.
        level, _ = super()._get_error_level_and_status_message(error)
        return level, type(error).__name__

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, parent_run_id: UUID | None = None, **kwargs: object) -> None:
        if not response.generations or not response.generations[-1]:
            # The SDK indexes the last result before detaching the generation.
            logger.warning("Empty generation result run_id=%s", run_id)
            self.on_llm_error(ValueError(), run_id=run_id, parent_run_id=parent_run_id)
            return
        # Langfuse 5.2 handles usage but reads only model_name and ignores LiteLLM response_cost.
        # Async callbacks can run in separate contexts, so the current span is not necessarily this generation.
        with suppress_telemetry_errors(logger, f"Langfuse generation pricing run_id={run_id}"):
            generation = self._runs.get(run_id)
            if isinstance(generation, LangfuseGeneration):
                result = response.generations[-1][-1]
                metadata = result.message.response_metadata if isinstance(result, ChatGeneration) else {}
                output = response.llm_output or {}
                model = output.get("model", metadata.get("model_name"))
                cost = output.get("response_cost", metadata.get("response_cost"))
                # BaseLLM flattens a batch by clearing usage on later prompts but copying the cost.
                if not isinstance(result, ChatGeneration) and output.get("token_usage") == {}:
                    cost = None
                if not isinstance(model, str) or output.get("model_name"):
                    model = None
                cost_details = None
                if isinstance(cost, int | float) and not isinstance(cost, bool) and math.isfinite(cost) and cost >= 0:
                    cost_details = {"total": float(cost)}
                if model or cost_details:
                    generation.update(model=model, cost_details=cost_details)
        super().on_llm_end(response, run_id=run_id, parent_run_id=parent_run_id, **kwargs)


class ToolObservationResult(TypedDict, total=False):
    """Optional fields used to finish a Langfuse tool observation."""

    output: JsonValue
    level: ObservationLevel
    status_message: str


class ToolSpanCallback(BaseCallbackHandler):
    """Emit Langfuse tool observations under the active graph-node span.

    Use one callback per trace. Call close_pending() in a finally block before leaving the trace. Starts without an active parent are ignored.

    Prefer structured input to LangChain's text rendering. Default output includes only a tool message's visible content and status.

    A custom summarize_output receives the original result. Tool exceptions record only the exception type.
    """

    def __init__(
        self,
        *,
        summarize_output: Callable[[object], ToolObservationResult] | None = None,
        client_getter: Callable[[], Langfuse] | None = None,
        json_value_converter: Callable[[object], JsonValue] = to_json_value,
    ) -> None:
        super().__init__()
        self._spans: dict[UUID, LangfuseTool] | None = {}
        self._span_lock = Lock()
        self._summarize_output = summarize_output
        self._client_getter = client_getter or get_client
        self._json_value_converter = json_value_converter

    def on_tool_start(
        self,
        serialized: dict[str, object] | None,
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, object] | None = None,
        inputs: dict[str, object] | None = None,
        **kwargs: object,
    ) -> None:
        with self._span_lock:
            if self._spans is None or run_id in self._spans:
                return
        with suppress_telemetry_errors(logger, f"Langfuse tool start run_id={run_id}"):
            lf = self._client_getter()
            if not current_trace_id(lf) or not lf.get_current_observation_id():
                return
            # Explicit trace_context marks even a local tool as a remote root in Langfuse.
            parent = _active_parent_observation(lf) or lf
            name = (serialized or {}).get("name") or kwargs.get("name")
            name, payload, details = self._tool_fields(
                name if isinstance(name, str) else "", inputs, input_str, run_id=run_id, parent_run_id=parent_run_id, tags=tags, metadata=metadata
            )
            span = parent.start_observation(name=name, as_type="tool", input=payload, metadata=details)
            with self._span_lock:
                if self._spans is not None and run_id not in self._spans:
                    self._spans[run_id] = span
                    return
            # A concurrent close or another start claimed this run while the SDK was working.
            self._finish_incomplete(span)

    def _tool_fields(
        self,
        name: str,
        inputs: dict[str, object] | None,
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None,
        tags: list[str] | None,
        metadata: dict[str, object] | None,
    ) -> tuple[str, JsonValue, dict[str, JsonValue] | None]:
        # For structured calls LangChain also supplies a Python repr, which bypasses JSON field masking.
        tool_input = self._json_value_converter(inputs if inputs is not None else input_str)
        details: dict[str, JsonValue] = {
            "run_id": str(run_id),
            "parent_run_id": str(parent_run_id) if parent_run_id else "",
            "tags": self._json_value_converter(tags or []),
        }
        if metadata:
            details["metadata"] = self._json_value_converter(metadata)
        return name.strip() or "tool", {"input": tool_input}, details

    @staticmethod
    def _error_output(reason: str) -> dict[str, JsonValue]:
        return {"status": "error", "error": reason}

    def close_pending(self) -> None:
        """End unfinished tools once and retire this callback at trace exit."""
        with self._span_lock:
            pending, self._spans = self._spans, None
        # SDK calls can block or re-enter the callback. Keep them outside the lock.
        if pending:
            logger.debug("Closing %d incomplete Langfuse tool observations", len(pending))
            for span in pending.values():
                self._finish_incomplete(span)

    @staticmethod
    @contextmanager
    def _finish(span: LangfuseTool) -> Iterator[None]:
        try:
            with suppress_telemetry_errors(logger, "Langfuse tool update"):
                yield
        finally:
            with suppress_telemetry_errors(logger, "Langfuse tool end"):
                span.end()

    _incomplete_status = "Trace ended before the tool returned."

    def _finish_incomplete(self, span: LangfuseTool) -> None:
        with self._finish(span):
            span.update(
                output=self._error_output("incomplete"),
                level="ERROR",
                status_message=self._incomplete_status,
            )

    def _take_span(self, run_id: UUID) -> LangfuseTool | None:
        with self._span_lock:
            return self._spans.pop(run_id, None) if self._spans is not None else None

    def on_tool_end(
        self,
        output: object,
        *,
        run_id: UUID,
        **_kwargs: object,
    ) -> None:
        span = self._take_span(run_id)
        if span is None:
            return
        with self._finish(span):
            if self._summarize_output is None:
                # ToolMessage.artifact is private to the application, even when the visible content is safe.
                failed = isinstance(output, ToolMessage) and output.status == "error"
                content = output.content if isinstance(output, ToolMessage) else output
                span.update(
                    output={"status": "error" if failed else "ok", "output": self._json_value_converter(content)},
                    level="ERROR" if failed else None,
                )
                return
            summary = self._summarize_output(output)
            level = summary.get("level")
            span.update(
                output=summary.get("output"),
                level=level.value if level is not None else None,
                status_message=summary.get("status_message"),
            )

    def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        **_kwargs: object,
    ) -> None:
        span = self._take_span(run_id)
        if span is None:
            return
        with self._finish(span):
            error_type = type(error).__name__
            span.update(output=self._error_output(error_type), level="ERROR", status_message=error_type)


class _StructuredToolCallback(ToolSpanCallback):
    """Project only structured arguments and consumer-selected names and summaries."""

    _incomplete_status = "incomplete"

    def __init__(
        self, client: Langfuse, name: Callable[[str], str], summarize: Callable[[object], ToolObservationResult], exchanges: _Exchanges | None
    ) -> None:
        super().__init__(client_getter=lambda: client, summarize_output=summarize)
        self._name = name
        self._exchanges = exchanges

    def _tool_fields(
        self,
        name: str,
        inputs: dict[str, object] | None,
        input_str: str,
        **_context: object,
    ) -> tuple[str, JsonValue, dict[str, JsonValue] | None]:
        # Rendered inputs can contain secrets, and metadata can carry the entire request.
        del input_str
        return self._name(name), self._exchanges.private_value(inputs) if self._exchanges else None, None

    @staticmethod
    def _error_output(reason: str) -> dict[str, JsonValue]:
        return {"status": "error", "error": reason, "output_chars": 0}


@dataclass(frozen=True, slots=True)
class GenerationInfo:
    """Trusted application labels for the current model invocation, resolved at start."""

    name: str
    model: str
    metadata: Mapping[str, JsonValue]


@dataclass(slots=True)
class _PendingGeneration:
    span: LangfuseGeneration
    first_token: datetime | None = None
    visible_chunks: list[str] = field(default_factory=list)
    refusal_chunks: list[str] = field(default_factory=list)


class _StructuredGenerationCallback(BaseCallbackHandler):
    """Record local exchanges on either route without exporting callback metadata or raw tokens."""

    def __init__(self, client: Langfuse, generation: Callable[[], GenerationInfo], exchanges: _Exchanges, *, capture: bool) -> None:
        super().__init__()
        self._client = client
        self._generation = generation
        self._exchanges = exchanges
        self._capture = capture
        self._lock = Lock()
        self._pending: dict[UUID, _PendingGeneration] | None = {}

    def _start(self, run_id: UUID, messages: int, payload: JsonValue, params: object = None) -> None:
        with self._lock:
            if self._pending is None or run_id in self._pending:
                return
        if not current_trace_id(self._client):
            return
        parent = _active_parent_observation(self._client) or self._client
        info = self._generation()
        span = parent.start_observation(
            name=info.name,
            as_type="generation",
            model=info.model,
            model_parameters=self._exchanges.model_parameters(params, capture=self._capture),
            input=payload,
            metadata={**info.metadata, "message_count": messages},
        )
        with self._lock:
            if self._pending is not None and run_id not in self._pending:
                self._pending[run_id] = _PendingGeneration(span)
                return
        # Trace shutdown raced with SDK startup. Finish this span outside the lock.
        self._fail(_PendingGeneration(span), "incomplete")

    def on_chat_model_start(self, serialized: dict[str, object], messages: list[list[BaseMessage]], *, run_id: UUID, **kwargs: object) -> None:
        del serialized
        with suppress_telemetry_errors(logger, "Langfuse chat start"):
            params = kwargs.get("invocation_params")
            payload = self._exchanges.model_input(messages, params) if self._capture else None
            self._start(run_id, sum(map(len, messages)), payload, params)

    def on_llm_start(self, serialized: dict[str, object], prompts: list[str], *, run_id: UUID, **_kwargs: object) -> None:
        del serialized
        with suppress_telemetry_errors(logger, "Langfuse generation start"):
            self._start(run_id, len(prompts), self._exchanges.private_value(prompts) if self._capture else None)

    def on_llm_new_token(self, token: object, *, run_id: UUID, **kwargs: object) -> None:
        del token
        with suppress_telemetry_errors(logger, "Langfuse generation chunk"), self._lock:
            operation = self._pending.get(run_id) if self._pending else None
            if operation is None:
                return
            if operation.first_token is None:
                operation.first_token = datetime.now(UTC)
            if self._capture and isinstance(chunk := kwargs.get("chunk"), ChatGenerationChunk):
                if text := str(chunk.message.text):
                    operation.visible_chunks.append(text)
                if isinstance(chunk.message, AIMessage) and (refusal := refusal_text(chunk.message)):
                    operation.refusal_chunks.append(refusal)

    def _take(self, run_id: UUID) -> _PendingGeneration | None:
        with self._lock:
            return self._pending.pop(run_id, None) if self._pending else None

    @staticmethod
    @contextmanager
    def _finish(operation: _PendingGeneration) -> Iterator[LangfuseGeneration]:
        try:
            with suppress_telemetry_errors(logger, "Langfuse generation update"):
                yield operation.span
                if operation.first_token:
                    operation.span.update(completion_start_time=operation.first_token)
        finally:
            with suppress_telemetry_errors(logger, "Langfuse generation end"):
                operation.span.end()

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **_kwargs: object) -> None:
        if (operation := self._take(run_id)) is None:
            return
        with self._finish(operation) as span:
            counts, cost = model_usage(response)
            span.update(
                output=self._exchanges.model_output(response) if self._capture else None,
                usage_details=generation_usage(counts),
                cost_details={"total": cost} if cost is not None else None,
            )
            if not response.generations or not response.generations[-1]:
                span.update(level="ERROR", status_message="empty_generation")
                return
            for message in generation_messages(response):
                if warning := response_warning(message):
                    span.update(level="WARNING", status_message=warning)
                    break

    def _fail(self, operation: _PendingGeneration, reason: str, response: object = None) -> None:
        with self._finish(operation) as span:
            counts, cost, items = _rejected_generation(response)
            span.update(
                level="ERROR",
                status_message=reason,
                output=self._exchanges.interrupted_output(items, operation.visible_chunks, operation.refusal_chunks) if self._capture else None,
                usage_details=generation_usage(counts) if counts else None,
                cost_details={"total": cost} if cost is not None else None,
            )

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: object) -> None:
        if operation := self._take(run_id):
            self._fail(operation, type(error).__name__, kwargs.get("response"))

    def close_pending(self) -> None:
        with self._lock:
            pending, self._pending = self._pending, None
        if pending:
            for operation in pending.values():
                self._fail(operation, "incomplete")
