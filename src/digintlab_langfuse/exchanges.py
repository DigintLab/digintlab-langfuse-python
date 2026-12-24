"""Project LangChain messages to visible structured exchanges before SDK processing."""

from __future__ import annotations

import json
from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel, TypeAdapter

from digintlab_langfuse.json_values import JsonValue
from digintlab_langfuse.redaction import SensitiveDataRedactionConfig, redact_sensitive_data

if TYPE_CHECKING:
    from collections.abc import Iterator

    from langchain_core.messages import BaseMessage
    from langchain_core.outputs import LLMResult
    from langfuse.api import MapValue

__all__ = ["generation_messages", "refusal_text", "response_warning"]

JSON: TypeAdapter[JsonValue] = TypeAdapter(JsonValue)


def generation_messages(response: LLMResult) -> Iterator[AIMessage]:
    """Yield the first chat message for each provider generation group."""
    for candidates in response.generations:
        for generation in candidates:
            if isinstance(generation, ChatGeneration) and isinstance(generation.message, AIMessage):
                yield generation.message
                break


def refusal_text(message: AIMessage) -> str | None:
    """Return visible text, an empty string for a refusal block without text, or None for no refusal."""
    field = message.additional_kwargs.get("refusal")
    if isinstance(field, str) and field.strip():
        return field
    if isinstance(message.content, list):
        blocks = [block for block in message.content if isinstance(block, dict) and block.get("type") == "refusal"]
        if blocks:
            return "\n".join(text for block in blocks if isinstance(text := block.get("refusal"), str))
    return None


def response_warning(message: AIMessage) -> str | None:
    """A completed callback can carry a refusal or a truncated reply. Expose only known status values."""
    metadata = message.response_metadata
    normalized = metadata.get("normalized_finish_reason")
    finish = metadata.get("finish_reason")
    if "content_filter" in (normalized, finish):
        return "content_filter"
    if "refusal" in (normalized, metadata.get("stop_reason")) or refusal_text(message) is not None:
        return "refusal"
    if normalized in ("length", "context_exceeded") or finish == "length":
        return "context_exceeded" if normalized == "context_exceeded" else "length"
    if metadata.get("status") == "incomplete":
        return "incomplete"
    return None


@dataclass(frozen=True, slots=True)
class _Exchanges:
    redaction: SensitiveDataRedactionConfig

    def private_value(self, value: object) -> JsonValue:
        """Mask structured credentials and bearer tokens before the SDK processes media.

        Unknown SDK objects must never fall back to their repr. Visible text may itself be sensitive.
        """
        try:
            return redact_sensitive_data(JSON.validate_python(value, strict=True), self.redaction)
        except (ValueError, RecursionError):
            return None

    def model_parameters(self, params: object, *, capture: bool) -> dict[str, MapValue]:
        """Keep numeric controls and the private structured response contract, separate from chat roles."""
        if not isinstance(params, dict):
            return {}
        controls: dict[str, MapValue] = {
            key: value
            for key in ("temperature", "top_p", "seed", "max_tokens", "max_completion_tokens", "max_output_tokens")
            if type(value := params.get(key)) is int or (type(value) is float and isfinite(value))
        }
        if capture:
            schema = params.get("response_format")
            if isinstance(schema, type) and issubclass(schema, BaseModel):
                schema = {"type": "json_schema", "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema()}}
            if isinstance(schema, dict) and isinstance(definition := schema.get("json_schema"), dict):
                fields = self.private_value({key: definition[key] for key in ("name", "schema", "description", "strict") if key in definition})
                if fields:
                    # Langfuse model parameters support scalar values, not nested schemas.
                    controls["response_format"] = json.dumps({"type": "json_schema", "json_schema": fields}, ensure_ascii=False)
        return controls

    @staticmethod
    def _message(message: BaseMessage) -> dict[str, JsonValue]:
        # Message.text omits thinking blocks. The generic Langfuse callback also copies additional_kwargs.
        result: dict[str, JsonValue] = {"content": str(message.text)}
        if isinstance(message, AIMessage):
            result["role"] = "assistant"
            if refusal := refusal_text(message):
                result["refusal"] = refusal
            if message.tool_calls:
                result["tool_calls"] = [
                    {"name": call["name"], "id": call["id"], "args": call["args"], "type": "tool_call"} for call in message.tool_calls
                ]
            if message.invalid_tool_calls:
                result["invalid_tool_calls"] = [
                    {"name": call.get("name"), "id": call.get("id"), "args": call.get("args")} for call in message.invalid_tool_calls
                ]
        elif isinstance(message, ToolMessage):
            result.update(role="tool", tool_call_id=message.tool_call_id)
        elif isinstance(message, SystemMessage):
            result["role"] = "system"
        elif isinstance(message, HumanMessage):
            result["role"] = "user"
        else:
            result["role"] = message.type
        if message.name:
            result["name"] = message.name
        return result

    def _tool_schemas(self, params: object) -> list[dict[str, JsonValue]]:
        """Match Langfuse's tool-definition messages without serializing runtime tool objects."""
        if not isinstance(params, dict) or not isinstance(tools := params.get("tools"), list):
            return []
        schemas: list[dict[str, JsonValue]] = []
        for tool in tools:
            try:
                schema = convert_to_openai_tool(tool)
            except (AttributeError, TypeError, ValueError, KeyError):
                continue
            # Responses flattens the function while Chat Completions nests it.
            function = schema.get("function", schema)
            if schema.get("type") != "function" or not isinstance(function, dict) or not isinstance(function.get("name"), str):
                continue
            definition = self.private_value({key: function[key] for key in ("name", "description", "parameters", "strict") if key in function})
            if isinstance(definition, dict):
                schemas.append({"role": "tool", "content": {"type": "function", "function": definition}})
        return schemas

    def model_input(self, messages: list[list[BaseMessage]], params: object) -> JsonValue:
        transcript = [self.private_value(self._message(message)) for batch in messages for message in batch]
        return [*transcript, *self._tool_schemas(params)]

    def model_output(self, response: LLMResult) -> JsonValue:
        replies = [
            self._message(item.message) if isinstance(item, ChatGeneration) else {"role": "assistant", "content": item.text}
            for batch in response.generations
            for item in batch
        ]
        return self.private_value(replies[0] if len(replies) == 1 else replies)

    def interrupted_output(self, items: list[object], chunks: list[str], refusals: list[str]) -> JsonValue:
        """Keep observable assistant text on parse failure or interruption. Exclude reasoning and transport metadata."""
        replies: list[dict[str, JsonValue]] = []
        for item in items:
            if not isinstance(item, dict) or item.get("type") != "message" or item.get("role") != "assistant":
                continue
            content = item.get("content")
            if not isinstance(content, list):
                continue
            visible = [part for part in content if isinstance(part, dict)]
            text = "".join(part["text"] for part in visible if part.get("type") == "output_text" and isinstance(part.get("text"), str))
            refusal = "\n".join(part["refusal"] for part in visible if part.get("type") == "refusal" and isinstance(part.get("refusal"), str))
            if text or refusal:
                replies.append({"role": "assistant", "content": text, **({"refusal": refusal} if refusal else {})})
        if replies:
            return self.private_value(replies[0] if len(replies) == 1 else replies)
        if chunks or refusals:
            partial: dict[str, JsonValue] = {"role": "assistant", "content": "".join(chunks), "partial": True}
            if refusals:
                partial["refusal"] = "".join(refusals)
            return self.private_value(partial)
        return None
