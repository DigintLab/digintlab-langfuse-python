"""Public operation callbacks with local, in-memory SDK export."""

import asyncio
import json
from uuid import uuid4

import pytest
from langchain_core.callbacks import CallbackManager
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, LLMResult
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import BaseModel

from digintlab_langfuse import LangfuseClientConfig, LangfuseTelemetry, SensitiveDataRedactionConfig, init_langfuse_telemetry
from digintlab_langfuse.callbacks import GenerationInfo
from digintlab_langfuse.exchanges import _Exchanges
from digintlab_langfuse.usage import generation_usage, litellm_response_cost, model_usage, rejected_generation

MASK = SensitiveDataRedactionConfig(pii_entities=frozenset())
exchanges = _Exchanges(MASK)


def _telemetry(exporter: InMemorySpanExporter) -> LangfuseTelemetry:
    return init_langfuse_telemetry(
        LangfuseClientConfig(public_key=f"pk-model-{uuid4()}", secret_key="test", span_exporter=exporter, tracer_provider=TracerProvider())
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("capture", [False, True])
async def test_visible_generations_and_structured_tools(*, capture: bool) -> None:
    exporter = InMemorySpanExporter()
    async with _telemetry(exporter) as telemetry:
        with (
            telemetry.trace_call(name="root", session_id="s", user_id="u", root_observation=True),
            telemetry.observe_node_span("node", enabled=True),
            telemetry.operation_callbacks(
                generation=lambda: GenerationInfo("chat", "model", {"kind": "test"}),
                tool_name=lambda _: "lookup",
                summarize_output=lambda _: {"output": {"ok": True}},
                capture_model_exchanges=capture,
                redaction=MASK,
            ) as callbacks,
        ):
            manager = CallbackManager(list(callbacks), tags=["private-tag"], metadata={"request": "private-metadata"})
            tool = manager.on_tool_start({"name": "private-name"}, "private-text", inputs={"query": "visible-query", "api_key": "private-key"})
            tool.on_tool_end("private-result")
            (chat,) = manager.on_chat_model_start({}, [[HumanMessage("visible-user")]])
            reply = AIMessage(content="visible-reply", additional_kwargs={"diagnostic": "private-field"})
            chat.on_llm_end(LLMResult(generations=[[ChatGeneration(message=reply)]]))
            (stream,) = manager.on_chat_model_start({}, [[HumanMessage("visible-user")]])
            stream.on_llm_new_token("private-token", chunk=ChatGenerationChunk(message=AIMessageChunk(content="visible-partial")))
        stream.on_llm_error(ValueError("private-error"))
    tool_span, generation, partial, node, root = exporter.get_finished_spans()
    assert node.parent == root.context
    for span in (tool_span, generation, partial):
        assert span.parent == node.context
        assert span.end_time is not None
        assert "private-" not in span.to_json()
        assert ("visible-" in span.to_json()) == capture
    assert tool_span.name == "lookup"
    assert generation.name == "chat"
    assert partial.attributes
    assert partial.attributes["langfuse.observation.status_message"] == "incomplete"
    if capture:
        assert json.loads(str(partial.attributes["langfuse.observation.output"])) == {
            "content": "visible-partial",
            "partial": True,
            "role": "assistant",
        }


@pytest.mark.asyncio
async def test_cancellation_and_callback_failures_do_not_log_payloads(caplog: pytest.LogCaptureFixture) -> None:
    exporter = InMemorySpanExporter()

    def broken() -> GenerationInfo:
        message = "private-error"
        raise ValueError(message)

    def cancel(telemetry: LangfuseTelemetry) -> None:
        with (
            telemetry.trace_call(name="root", session_id="s", user_id="u", root_observation=True),
            telemetry.operation_callbacks(generation=broken, tool_name=lambda _: "tool", summarize_output=lambda _: {}, redaction=MASK) as callbacks,
        ):
            manager = CallbackManager(list(callbacks))
            manager.on_chat_model_start({}, [[HumanMessage("private-text")]])
            manager.on_tool_start({"name": "private-tool"}, "private-rendered")
            raise asyncio.CancelledError

    async with _telemetry(exporter) as telemetry:
        with pytest.raises(asyncio.CancelledError):
            cancel(telemetry)
    assert "private-" not in caplog.text
    tool_span, _root = exporter.get_finished_spans()
    assert "private-" not in tool_span.to_json()
    assert tool_span.end_time is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [200, 400])
async def test_successful_response_rejected_by_parser_preserves_billed_usage_only_on_success(status: int) -> None:
    exporter = InMemorySpanExporter()
    item = {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "visible-answer"}]}
    body = {
        "object": "response",
        "output": [item, {"type": "reasoning", "text": "private-thinking"}],
        "usage": {"input_tokens": 8, "output_tokens": 2},
    }
    reply = AIMessage(content="", response_metadata={"status_code": status, "body": body, "headers": {"x-litellm-response-cost": "0.02"}})
    response = LLMResult(generations=[[ChatGeneration(message=reply)]])
    assert rejected_generation(response) == (({"input_tokens": 8, "output_tokens": 2}, 0.02) if status == 200 else ({}, None))
    async with _telemetry(exporter) as telemetry:
        with (
            telemetry.trace_call(name="root", session_id="s", user_id="u", root_observation=True),
            telemetry.operation_callbacks(
                generation=lambda: GenerationInfo("chat", "model", {}),
                tool_name=str,
                summarize_output=lambda _: {},
                capture_model_exchanges=True,
                redaction=MASK,
            ) as callbacks,
        ):
            manager = CallbackManager(list(callbacks))
            (chat,) = manager.on_chat_model_start({}, [[HumanMessage("hello")]])
            chat.on_llm_error(ValueError("private-error"), response=response)
    generation, _root = exporter.get_finished_spans()
    assert ("visible-answer" in generation.to_json()) == (status == 200)
    assert "private-" not in generation.to_json()


def test_price_preserves_zero_and_rejects_malformed_values() -> None:
    assert litellm_response_cost({"response_cost": 0, "_hidden_params": {"response_cost": 1}}) == 0
    assert litellm_response_cost({"_hidden_params": {"response_cost": 0.03}}) == 0.03
    assert litellm_response_cost({"response_cost": float("inf")}) is None


def test_private_values_do_not_serialize_sdk_objects() -> None:
    class Client:
        def __str__(self) -> str:
            raise AssertionError

    assert exchanges.private_value({"unexpected": Client()}) is None


def test_native_structured_output_retains_its_contract_without_sdk_state() -> None:
    class ExampleOutput(BaseModel):
        ok: bool

    params = {"response_format": ExampleOutput, "api_key": "private-key"}
    assert exchanges.model_parameters(params, capture=False) == {}
    schema = exchanges.model_parameters(params, capture=True)["response_format"]
    assert isinstance(schema, str)
    assert json.loads(schema)["json_schema"] == {"name": "ExampleOutput", "schema": ExampleOutput.model_json_schema()}


def test_private_input_retains_responses_and_anthropic_tools_beside_invalid_metadata() -> None:
    params = {
        "tools": [
            {"type": "function", "name": "lookup", "description": "help", "parameters": {"type": "object"}, "headers": "private"},
            {"name": "inspect", "description": "inspect", "input_schema": {"type": "object"}},
            {"type": "function", "function": {"name": "broken", "parameters": object()}},
        ],
    }
    transcript = exchanges.model_input([[HumanMessage("hello")]], params)
    assert transcript == [
        {"role": "user", "content": "hello"},
        {"role": "tool", "content": {"type": "function", "function": {"name": "lookup", "description": "help", "parameters": {"type": "object"}}}},
        {
            "role": "tool",
            "content": {"type": "function", "function": {"name": "inspect", "description": "inspect", "parameters": {"type": "object"}}},
        },
    ]


def test_native_cache_tiers_and_reasoning_counts_are_disjoint_without_revealing_hidden_text() -> None:
    message = AIMessage(
        content=[
            {"type": "reasoning", "summary": "private-analysis"},
            {"type": "refusal", "refusal": "I cannot verify that outcome."},
        ],
        usage_metadata={
            "input_tokens": 80,
            "output_tokens": 12,
            "total_tokens": 92,
            "input_token_details": {"cache_read": 20, "cache_creation": 0, "ephemeral_5m_input_tokens": 10, "ephemeral_1h_input_tokens": 5},
            "output_token_details": {"reasoning": 3},
        },
        response_metadata={"headers": {"x-litellm-response-cost": "0.025", "Authorization": "private-header"}},
    )
    result = LLMResult(generations=[[ChatGeneration(message=message)]])
    counts, cost = model_usage(result)
    assert cost == 0.025
    assert counts["input_tokens"] == 80
    assert generation_usage(counts) == {
        "input": 45,
        "cache_read_input_tokens": 20,
        "cache_creation_input_tokens": 15,
        "output": 9,
        "output_reasoning": 3,
        "total": 92,
    }
    assert exchanges.model_output(result) == {"role": "assistant", "content": "", "refusal": "I cannot verify that outcome."}
    assert generation_usage({"input_tokens": 50, "output_tokens": 12, "cache_read": 30, "total_tokens": 92})["input"] == 50
