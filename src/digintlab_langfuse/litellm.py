"""Forward Langfuse trace context to LiteLLM proxy requests."""

import logging
from collections.abc import Callable

from langchain_core.callbacks.manager import BaseRunManager
from langfuse import Langfuse, get_client

from digintlab_langfuse.json_values import JsonValue, to_json_value
from digintlab_langfuse.spans import TraceRuntimeContext, trace_runtime_context

__all__ = ["with_litellm_proxy_trace_metadata"]

logger = logging.getLogger(__name__)


def _json_object(value: JsonValue, field: str) -> dict[str, JsonValue]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        message = f"LiteLLM proxy {field} must be a JSON object"
        raise TypeError(message)
    return value


def with_litellm_proxy_trace_metadata(
    kwargs: dict[str, JsonValue],
    run_manager: object | None = None,
    *,
    client_getter: Callable[[], Langfuse] | None = None,
    trace_context: TraceRuntimeContext | None = None,
) -> dict[str, JsonValue]:
    """Add active Langfuse trace metadata to LiteLLM proxy kwargs.

    Return the original kwargs without a trace. Otherwise, copy the request and merge fields into `extra_body.metadata`.

    Extra-body fields take precedence over request metadata, LangChain run metadata and trace defaults.

    Raises:
        TypeError: The caller supplied a non-object `extra_body` or `metadata` for a traced request.
    """
    metadata: dict[str, JsonValue] = {}
    try:
        trace_context = trace_context or trace_runtime_context((client_getter or get_client)())
        if trace_context is None:
            return kwargs
        if isinstance(run_manager, BaseRunManager):
            metadata = {key: to_json_value(value) for key, value in run_manager.metadata.items() if value is not None}
    except Exception as exc:  # noqa: BLE001 - SDK or callback failures must not abort inference.
        logger.warning("Skipping LiteLLM trace metadata after context lookup failed (%s)", type(exc).__name__)
        return kwargs

    forwarded = kwargs.copy()
    extra_body = _json_object(forwarded.get("extra_body"), "extra_body")
    metadata.update(_json_object(forwarded.pop("metadata", None), "metadata"))
    metadata.update(_json_object(extra_body.get("metadata"), "extra_body.metadata"))

    # LiteLLM resolves existing_trace_id first. Never graft the active parent onto another trace.
    requested_trace = metadata.get("existing_trace_id", metadata.get("trace_id", trace_context.trace_id))
    if requested_trace == trace_context.trace_id:
        metadata = {**trace_context.as_litellm_metadata(), **metadata}
    if run_id := metadata.get("run_id"):
        metadata.setdefault("session_id", run_id)

    forwarded["extra_body"] = {**extra_body, "metadata": metadata}
    return forwarded
