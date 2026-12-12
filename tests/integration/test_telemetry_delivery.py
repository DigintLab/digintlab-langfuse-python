"""Offline regression checks for upstream score delivery and Bedrock usage telemetry."""

import json
from typing import TYPE_CHECKING, cast
from uuid import uuid4

import botocore.session
import httpx
import pytest
from botocore.stub import Stubber
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import (
    GEN_AI_USAGE_CACHE_CREATION_INPUT_TOKENS,
    GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS,
)

from digintlab_langfuse import LangfuseClientConfig, init_langfuse_telemetry
from digintlab_langfuse.scores import BooleanScore, CategoricalScore, CorrectionScore, NumericScore, ScoreTarget, TextScore

if TYPE_CHECKING:
    from mypy_boto3_bedrock_runtime.client import BedrockRuntimeClient
    from mypy_boto3_bedrock_runtime.type_defs import ConverseRequestTypeDef


# Langfuse 5.2 uses backoff 2.2.1 in its score worker on Python 3.14 and 3.15.
@pytest.mark.filterwarnings("ignore:'asyncio.iscoroutinefunction' is deprecated:DeprecationWarning:backoff._decorator")
@pytest.mark.asyncio
async def test_flush_delivers_pending_scores_without_waiting_for_batch_interval() -> None:
    """Drain SDK scores while the owner is still open."""
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(202, json={"message": "Accepted"})

    with httpx.Client(transport=httpx.MockTransport(respond)) as http_client:
        telemetry = init_langfuse_telemetry(
            LangfuseClientConfig(
                public_key=f"pk-score-flush-{uuid4()}",
                secret_key="test-secret",
                httpx_client=http_client,
                span_exporter=InMemorySpanExporter(),
                flush_at=100,
                flush_interval=60.0,
            ),
        )
        async with telemetry:
            telemetry.emit_score(
                score=NumericScore(name="quality", value=0.9),
                target=ScoreTarget(trace_id="a" * 32),
            )
            telemetry.emit_score(
                score=BooleanScore(name="valid", value=False),
                target=ScoreTarget(trace_id="a" * 32, observation_id="b" * 16, run_id="run"),
            )
            telemetry.emit_score(
                score=CategoricalScore(name="status", value="completed"),
                target=ScoreTarget(run_id="session", metadata={"variant": "one"}),
            )
            telemetry.emit_score(score=TextScore("feedback", "clear"), target=ScoreTarget(dataset_run_id="dataset"))
            telemetry.emit_score(score=CorrectionScore("fix", "corrected"), target=ScoreTarget(trace_id="a" * 32))
            await telemetry.flush()
            scores = {
                score["name"]: score for request in requests if request.url.path == "/api/public/scores" for score in json.loads(request.content)
            }
            assert scores["quality"]["traceId"] == "a" * 32
            assert scores["quality"]["value"] == 0.9
            assert scores["quality"]["dataType"] == "NUMERIC"
            assert scores["valid"]["observationId"] == "b" * 16
            assert scores["valid"]["traceId"] == "a" * 32
            assert "sessionId" not in scores["valid"]
            assert scores["valid"]["metadata"] == {"run_id": "run", "session_id": "run"}
            assert scores["valid"]["dataType"] == "BOOLEAN"
            assert scores["valid"]["value"] == 0.0
            assert scores["status"]["sessionId"] == "session"
            assert scores["status"]["metadata"]["variant"] == "one"
            assert scores["status"]["dataType"] == "CATEGORICAL"
            assert scores["status"]["value"] == "completed"
            assert scores["feedback"]["datasetRunId"] == "dataset"
            assert scores["feedback"]["dataType"] == "TEXT"
            assert scores["fix"]["dataType"] == "CORRECTION"


@pytest.mark.asyncio
async def test_bedrock_converse_preserves_prompt_cache_usage_in_exported_span() -> None:
    """The package's opt-in botocore instrumentation retains upstream cache counters."""
    exporter = InMemorySpanExporter()
    telemetry = init_langfuse_telemetry(
        LangfuseClientConfig(
            public_key=f"pk-bedrock-cache-{uuid4()}",
            secret_key="test-secret",
            tracer_provider=TracerProvider(),
            span_exporter=exporter,
        ),
        instrument_botocore=True,
    )
    session = botocore.session.get_session()
    client = cast(
        "BedrockRuntimeClient",
        session.create_client(
            "bedrock-runtime",
            region_name="us-east-1",
            aws_access_key_id="test-access-key",
            aws_secret_access_key="test-secret-key",
        ),
    )
    parameters: ConverseRequestTypeDef = {
        "modelId": "amazon.nova-micro-v1:0",
        "messages": [{"role": "user", "content": [{"text": "hello"}]}],
    }
    response = {
        "output": {"message": {"role": "assistant", "content": [{"text": "hello"}]}},
        "stopReason": "end_turn",
        "usage": {
            "inputTokens": 20,
            "outputTokens": 5,
            "totalTokens": 25,
            "cacheReadInputTokens": 7,
            "cacheWriteInputTokens": 13,
        },
        "metrics": {"latencyMs": 1},
    }
    async with telemetry:
        with Stubber(client) as stubber:
            stubber.add_response("converse", response, parameters)
            result = client.converse(**parameters)
        assert result["usage"]["cacheReadInputTokens"] == 7
        await telemetry.flush()

    spans = exporter.get_finished_spans()
    matching = [span for span in spans if span.attributes is not None and GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS in span.attributes]
    assert len(matching) == 1
    assert matching[0].attributes is not None
    assert matching[0].attributes[GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS] == 7
    assert matching[0].attributes[GEN_AI_USAGE_CACHE_CREATION_INPUT_TOKENS] == 13
