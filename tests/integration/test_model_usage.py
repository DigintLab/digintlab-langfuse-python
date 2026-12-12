"""Model callback integration with LangChain and the SDK's real span exporter."""

import json
from unittest.mock import patch
from uuid import uuid4

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import Generation, LLMResult
from langchain_core.prompts import ChatPromptTemplate
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from digintlab_langfuse import LangfuseClientConfig, LangfuseTelemetry, init_langfuse_telemetry


def _telemetry(exporter: InMemorySpanExporter) -> LangfuseTelemetry:
    return init_langfuse_telemetry(
        LangfuseClientConfig(public_key=f"pk-model-{uuid4()}", secret_key="test", span_exporter=exporter, tracer_provider=TracerProvider())
    )


@pytest.mark.asyncio
async def test_direct_chain_exports_one_parented_generation_with_cache_usage() -> None:
    exporter = InMemorySpanExporter()
    reply = AIMessage(
        content="ok",
        response_metadata={"response_cost": 0.012, "model_name": "priced-model"},
        usage_metadata={"input_tokens": 35, "input_token_details": {"cache_read": 12}, "output_tokens": 9, "total_tokens": 44},
    )
    chain = ChatPromptTemplate.from_template("{question}") | FakeMessagesListChatModel(responses=[reply])
    async with _telemetry(exporter) as telemetry:
        with (
            telemetry.trace_call(name="root", session_id="session", user_id="user", root_observation=True),
            telemetry.observe_node_span("node", enabled=True),
            telemetry.generation_callback() as callback,
        ):
            await chain.ainvoke({"question": "hello"}, config={"callbacks": [callback]})

    generation, node, root = exporter.get_finished_spans()
    assert generation.parent == node.context
    assert node.parent == root.context
    assert generation.end_time is not None
    assert generation.attributes is not None
    assert generation.attributes["langfuse.observation.type"] == "generation"
    assert json.loads(str(generation.attributes["langfuse.observation.cost_details"])) == {"total": 0.012}
    assert generation.attributes["langfuse.observation.model.name"] == "priced-model"
    assert json.loads(str(generation.attributes["langfuse.observation.usage_details"])) == {
        "input": 23,
        "input_cache_read": 12,
        "output": 9,
        "total": 44,
    }


@pytest.mark.asyncio
async def test_failed_direct_generation_keeps_only_error_type() -> None:
    exporter = InMemorySpanExporter()
    async with _telemetry(exporter) as telemetry:
        with telemetry.generation_callback() as callback:
            run_id = uuid4()
            callback.on_llm_start({"name": "model"}, ["hello"], run_id=run_id, invocation_params={"model": "demo"})
            callback.on_llm_error(ValueError("private-payload"), run_id=run_id)
    (generation,) = exporter.get_finished_spans()
    assert "private-payload" not in generation.to_json()
    assert generation.attributes is not None
    assert generation.attributes["langfuse.observation.status_message"] == "ValueError"


@pytest.mark.asyncio
async def test_direct_cost_is_taken_from_the_matching_run_even_when_zero() -> None:
    exporter = InMemorySpanExporter()
    async with _telemetry(exporter) as telemetry:
        with telemetry.generation_callback() as callback:
            run_id = uuid4()
            callback.on_llm_start({"name": "model"}, ["hello"], run_id=run_id, invocation_params={"model": "demo"})
            callback.on_llm_end(
                LLMResult(generations=[[Generation(text="ok")]], llm_output={"response_cost": 0.0, "model": "priced-model"}), run_id=run_id
            )
    (generation,) = exporter.get_finished_spans()
    assert generation.attributes is not None
    assert generation.attributes["langfuse.observation.model.name"] == "priced-model"
    assert json.loads(str(generation.attributes["langfuse.observation.cost_details"])) == {"total": 0}


@pytest.mark.asyncio
async def test_flattened_batch_charges_the_shared_total_once() -> None:
    exporter = InMemorySpanExporter()
    batch = LLMResult(
        generations=[[Generation(text="one")], [Generation(text="two")]],
        llm_output={"response_cost": 0.04, "token_usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}},
    )
    async with _telemetry(exporter) as telemetry:
        with telemetry.generation_callback() as callback:
            for result in batch.flatten():
                run_id = uuid4()
                callback.on_llm_start({"name": "model"}, ["hello"], run_id=run_id, invocation_params={"model": "demo"})
                callback.on_llm_end(result, run_id=run_id)
    first, second = exporter.get_finished_spans()
    assert first.attributes is not None
    assert json.loads(str(first.attributes["langfuse.observation.cost_details"])) == {"total": 0.04}
    assert "langfuse.observation.cost_details" not in (second.attributes or {})


@pytest.mark.asyncio
async def test_empty_model_result_detaches_and_finishes_generation() -> None:
    exporter = InMemorySpanExporter()
    async with _telemetry(exporter) as telemetry:
        with telemetry.trace_call(name="root", session_id="s", user_id="u", root_observation=True), telemetry.generation_callback() as callback:
            original = telemetry.client.get_current_observation_id()
            run_id = uuid4()
            callback.on_llm_start({"name": "model"}, ["hello"], run_id=run_id, invocation_params={"model": "demo"})
            callback.on_llm_end(LLMResult(generations=[[]]), run_id=run_id)
            assert telemetry.client.get_current_observation_id() == original
    generation, root = exporter.get_finished_spans()
    assert generation.parent == root.context
    assert (generation.attributes or {})["langfuse.observation.level"] == "ERROR"


@pytest.mark.asyncio
async def test_sync_model_batch_creates_siblings_and_restores_parent() -> None:
    exporter = InMemorySpanExporter()
    async with _telemetry(exporter) as telemetry:
        with telemetry.trace_call(name="root", session_id="s", user_id="u", root_observation=True), telemetry.generation_callback() as callback:
            original = telemetry.client.get_current_observation_id()
            model = FakeMessagesListChatModel(responses=[AIMessage(content="one"), AIMessage(content="two")])
            model.generate([[HumanMessage(content="a")], [HumanMessage(content="b")]], callbacks=[callback])
            assert telemetry.client.get_current_observation_id() == original
    first, second, root = exporter.get_finished_spans()
    assert first.parent == second.parent == root.context


@pytest.mark.asyncio
async def test_failed_sync_batch_closes_prompts_without_terminal_callbacks() -> None:
    exporter = InMemorySpanExporter()
    async with _telemetry(exporter) as telemetry:
        with telemetry.trace_call(name="root", session_id="s", user_id="u", root_observation=True), telemetry.generation_callback() as callback:
            model = FakeMessagesListChatModel(responses=[AIMessage(content="one")])
            with patch.object(FakeMessagesListChatModel, "_generate", side_effect=TimeoutError), pytest.raises(TimeoutError):
                model.generate([[HumanMessage(content="a")], [HumanMessage(content="b")]], callbacks=[callback])
    first, second, root = exporter.get_finished_spans()
    assert first.parent == second.parent == root.context
    assert all((span.attributes or {})["langfuse.observation.level"] == "ERROR" for span in (first, second))
