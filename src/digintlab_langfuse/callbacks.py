"""Record direct model and tool observations from LangChain callbacks."""

import logging
import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from threading import Lock
from typing import Literal, TypedDict
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import ToolMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langfuse import Langfuse, LangfuseGeneration, LangfuseTool, get_client
from langfuse.api.commons.types import ObservationLevel
from langfuse.langchain import CallbackHandler as LangfuseCallbackHandler

from digintlab_langfuse._reliability import Observation, suppress_telemetry_errors
from digintlab_langfuse.json_values import JsonValue, to_json_value
from digintlab_langfuse.spans import _active_parent_observation, current_trace_id

__all__ = [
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


def _tool_name(serialized: dict[str, object], kwargs: dict[str, object]) -> str:
    raw_name = serialized.get("name") or kwargs.get("name")
    if isinstance(raw_name, str) and raw_name.strip():
        return raw_name.strip()
    return "tool"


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
            # For structured calls LangChain also supplies a Python repr, which bypasses JSON field masking.
            tool_input = self._json_value_converter(inputs if inputs is not None else input_str)
            tool_metadata: dict[str, JsonValue] = {
                "run_id": str(run_id),
                "parent_run_id": str(parent_run_id) if parent_run_id else "",
                "tags": self._json_value_converter(tags or []),
            }
            if metadata:
                tool_metadata["metadata"] = self._json_value_converter(metadata)
            span = parent.start_observation(
                name=_tool_name(serialized or {}, kwargs),
                as_type="tool",
                input={"input": tool_input},
                metadata=tool_metadata,
            )
            with self._span_lock:
                if self._spans is not None and run_id not in self._spans:
                    self._spans[run_id] = span
                    return
            # A concurrent close or another start claimed this run while the SDK was working.
            self._finish_incomplete(span)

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

    def _finish_incomplete(self, span: LangfuseTool) -> None:
        with self._finish(span):
            span.update(
                output={"status": "error", "error": "incomplete"},
                level="ERROR",
                status_message="Trace ended before the tool returned.",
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
            span.update(output={"status": "error", "error": error_type}, level="ERROR", status_message=error_type)
