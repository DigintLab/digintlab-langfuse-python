"""Authenticated end-to-end validation against a dedicated Langfuse project."""

import asyncio
import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from time import monotonic
from uuid import uuid4

import pytest
from langfuse import Langfuse
from langfuse.api.commons.types import ObservationV2
from langfuse.api.core import ApiError
from langfuse.api.scores.types import ScoreV3
from opentelemetry.sdk.trace import TracerProvider

from digintlab_langfuse import (
    LangfuseClientConfig,
    LangfuseTelemetry,
    SensitiveDataRedactionConfig,
    init_langfuse_telemetry,
)
from digintlab_langfuse.json_values import JsonValue, to_json_value
from digintlab_langfuse.scores import BooleanScore, NumericScore, ScoreTarget
from digintlab_langfuse.spans import current_trace_id, observe_generation

E2E_TIMEOUT_SECONDS = 120.0
TRANSIENT_HTTP_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
pytestmark = [pytest.mark.e2e, pytest.mark.asyncio]


def _required_e2e_environment(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        pytest.fail(f"{name} must be set when RUN_LANGFUSE_E2E=1")
    return value


@asynccontextmanager
async def _open_live_project(
    run_id: str,
    *,
    sensitive_data_redaction: SensitiveDataRedactionConfig | None = None,
) -> AsyncIterator[tuple[LangfuseTelemetry, str]]:
    if os.environ.get("RUN_LANGFUSE_E2E") != "1":
        pytest.skip("set RUN_LANGFUSE_E2E=1 to run authenticated Langfuse tests")
    telemetry = init_langfuse_telemetry(
        LangfuseClientConfig(
            public_key=_required_e2e_environment("LANGFUSE_E2E_PUBLIC_KEY"),
            secret_key=_required_e2e_environment("LANGFUSE_E2E_SECRET_KEY"),
            base_url=_required_e2e_environment("LANGFUSE_E2E_BASE_URL"),
            timeout=10,
            environment="digintlab-e2e",
            sample_rate=1.0,
            tracer_provider=TracerProvider(),
            sensitive_data_redaction=sensitive_data_redaction,
            allow_insecure_http=os.environ.get("LANGFUSE_E2E_ALLOW_INSECURE_HTTP") == "1",
        )
    )
    async with telemetry:
        assert await asyncio.to_thread(telemetry.client.auth_check)
        trace_id = Langfuse.create_trace_id(seed=f"authenticated-e2e:{run_id}")
        try:
            yield telemetry, trace_id
        finally:
            await telemetry.flush()
            await _delete_live_trace(telemetry, trace_id)


async def _delete_live_trace(telemetry: LangfuseTelemetry, trace_id: str) -> None:
    deadline = monotonic() + E2E_TIMEOUT_SECONDS
    delay_seconds = 0.5
    while True:
        try:
            await telemetry.client.async_api.trace.delete(trace_id)
        except ApiError as exc:
            retryable = exc.status_code == 404 or exc.status_code in TRANSIENT_HTTP_STATUS_CODES
            if not retryable:
                raise
            if monotonic() >= deadline:
                if exc.status_code == 404:
                    return
                raise
            await asyncio.sleep(delay_seconds)
            delay_seconds = min(delay_seconds * 2, 5.0)
        else:
            return


def _api_json_value(value: object) -> JsonValue:
    """Normalize the v2 API's raw JSON strings at the third-party boundary."""
    return to_json_value(json.loads(value) if isinstance(value, str) else value)


def _query_window() -> tuple[datetime, datetime]:
    now = datetime.now(UTC)
    return now - timedelta(minutes=15), now + timedelta(minutes=15)


async def _wait_for_observations(
    telemetry: LangfuseTelemetry,
    *,
    trace_id: str,
    expected_names: frozenset[str],
    require_input_and_metadata: str | None = None,
    require_output: str | None = None,
    window_start: datetime,
    window_end: datetime,
) -> dict[str, ObservationV2]:
    deadline = monotonic() + E2E_TIMEOUT_SECONDS
    delay_seconds = 0.5
    latest: dict[str, ObservationV2] = {}
    while monotonic() < deadline:
        try:
            pages = telemetry.client.aiter_observation_pages(
                trace_id=trace_id,
                fields="core,basic,io,metadata,trace_context",
                expand_metadata="authorization,e2e_run_id",
                from_start_time=window_start,
                to_start_time=window_end,
            )
            observations = [observation async for page in pages for observation in page.data]
        except ApiError as exc:
            if exc.status_code not in TRANSIENT_HTTP_STATUS_CODES:
                raise
        else:
            latest = {observation.name: observation for observation in observations if observation.name is not None}
            if (
                expected_names <= latest.keys()
                and (
                    require_input_and_metadata is None
                    or (latest[require_input_and_metadata].input is not None and latest[require_input_and_metadata].metadata is not None)
                )
                and (require_output is None or latest[require_output].output is not None)
            ):
                return latest
        await asyncio.sleep(delay_seconds)
        delay_seconds = min(delay_seconds * 2, 5.0)

    pytest.fail(
        f"Langfuse did not materialize observations {sorted(expected_names)} with their required fields within {E2E_TIMEOUT_SECONDS:.0f} seconds"
    )


async def _wait_for_scores(
    telemetry: LangfuseTelemetry,
    *,
    trace_id: str,
    expected_names: frozenset[str],
    window_start: datetime,
    window_end: datetime,
) -> dict[str, ScoreV3]:
    deadline = monotonic() + E2E_TIMEOUT_SECONDS
    delay_seconds = 0.5
    latest: dict[str, ScoreV3] = {}
    while monotonic() < deadline:
        try:
            response = await telemetry.client.async_api.scores.get_many(
                trace_id=trace_id,
                fields="subject",
                limit=20,
                from_timestamp=window_start,
                to_timestamp=window_end,
            )
        except ApiError as exc:
            if exc.status_code not in TRANSIENT_HTTP_STATUS_CODES:
                raise
        else:
            latest = {score.name: score for score in response.data}
            if expected_names <= latest.keys():
                return latest
        await asyncio.sleep(delay_seconds)
        delay_seconds = min(delay_seconds * 2, 5.0)

    pytest.fail(f"Langfuse did not materialize scores {sorted(expected_names)} within {E2E_TIMEOUT_SECONDS:.0f} seconds")


def _assert_redacted_observations(
    observations: dict[str, ObservationV2],
    *,
    root_name: str,
    child_name: str,
    trace_id: str,
    session_id: str,
    run_id: str,
    fake_secret: str,
) -> None:
    root = observations[root_name]
    child = observations[child_name]
    assert root.trace_id == trace_id
    assert child.trace_id == trace_id
    assert root.end_time is not None
    assert child.end_time is not None
    assert root.type == "AGENT"
    assert child.type == "SPAN"
    assert root.is_root_observation is True
    assert child.parent_observation_id == root.id
    assert root.session_id == session_id
    assert root.user_id == "digintlab-e2e"
    assert root.environment == "digintlab-e2e"
    assert _api_json_value(root.input) == {"probe": run_id, "password": "[REDACTED]", "email": "[REDACTED]"}
    root_metadata = _api_json_value(root.metadata)
    assert isinstance(root_metadata, dict)
    assert root_metadata["authorization"] == "[REDACTED]"
    assert root_metadata["e2e_run_id"] == run_id
    assert fake_secret not in root.model_dump_json()


async def test_authenticated_trace_ingestion_and_opt_in_redaction() -> None:
    run_id = uuid4().hex
    root_name = f"digintlab-e2e-redacted-root-{run_id}"
    child_name = f"digintlab-e2e-redacted-child-{run_id}"
    session_id = f"digintlab-e2e-session-{run_id}"
    fake_secret = f"synthetic-secret-{run_id}"
    window_start, window_end = _query_window()
    async with _open_live_project(run_id, sensitive_data_redaction=SensitiveDataRedactionConfig()) as (telemetry, trace_id):
        with telemetry.trace_call(
            name=root_name,
            trace_name=root_name,
            trace_id=trace_id,
            session_id=session_id,
            user_id="digintlab-e2e",
            tags=("digintlab-e2e",),
            metadata={"e2e_run_id": run_id},
            root_observation=True,
            root_input={"probe": run_id, "password": fake_secret, "email": "synthetic@example.com"},
            root_metadata={"authorization": f"Bearer {fake_secret}"},
        ):
            assert current_trace_id(telemetry.client) == trace_id
            with telemetry.observe_node_span(child_name, enabled=True):
                pass

        await telemetry.flush()
        observations = await _wait_for_observations(
            telemetry,
            trace_id=trace_id,
            expected_names=frozenset({root_name, child_name}),
            require_input_and_metadata=root_name,
            window_start=window_start,
            window_end=window_end,
        )
        _assert_redacted_observations(
            observations,
            root_name=root_name,
            child_name=child_name,
            trace_id=trace_id,
            session_id=session_id,
            run_id=run_id,
            fake_secret=fake_secret,
        )


async def test_sensitive_data_redaction_is_off_by_default_on_the_server() -> None:
    run_id = uuid4().hex
    root_name = f"digintlab-e2e-unredacted-root-{run_id}"
    session_id = f"digintlab-e2e-session-{run_id}"
    synthetic_canary = f"synthetic-canary-{run_id}"
    synthetic_email = f"synthetic-{run_id}@example.com"
    window_start, window_end = _query_window()
    async with _open_live_project(run_id) as (telemetry, trace_id):
        with telemetry.trace_call(
            name=root_name,
            trace_id=trace_id,
            session_id=session_id,
            user_id="digintlab-e2e",
            root_observation=True,
            root_input={"password": synthetic_canary, "email": synthetic_email},
            root_metadata={"authorization": f"Bearer {synthetic_canary}"},
        ):
            pass

        await telemetry.flush()
        observations = await _wait_for_observations(
            telemetry,
            trace_id=trace_id,
            expected_names=frozenset({root_name}),
            require_input_and_metadata=root_name,
            window_start=window_start,
            window_end=window_end,
        )
        root = observations[root_name]
        assert _api_json_value(root.input) == {"password": synthetic_canary, "email": synthetic_email}
        root_metadata = _api_json_value(root.metadata)
        assert isinstance(root_metadata, dict)
        assert root_metadata["authorization"] == f"Bearer {synthetic_canary}"
        assert synthetic_canary in root.model_dump_json()


async def test_generation_guardrail_hierarchy_and_scores_materialize() -> None:
    run_id = uuid4().hex
    names = {kind: f"digintlab-e2e-{kind}-{run_id}" for kind in ("root", "node", "generation", "guardrail")}
    trace_score_name = f"digintlab-e2e-confidence-{run_id}"
    span_score_name = f"digintlab-e2e-valid-{run_id}"
    window_start, window_end = _query_window()
    async with _open_live_project(run_id) as (telemetry, trace_id):
        with (
            telemetry.trace_call(
                name=names["root"],
                trace_id=trace_id,
                session_id=f"digintlab-e2e-session-{run_id}",
                user_id="digintlab-e2e",
                root_observation=True,
            ),
            telemetry.observe_node_span(names["node"], enabled=True),
            observe_generation(
                names["generation"],
                model="digintlab-e2e-model",
                observation_input={"prompt": run_id},
                client_getter=lambda: telemetry.client,
            ) as generation,
        ):
            assert generation is not None
            generation.update(output={"answer": run_id})
            telemetry.emit_score(score=NumericScore(name=trace_score_name, value=0.91), target=ScoreTarget(trace_id=trace_id))
            telemetry.emit_score(
                score=BooleanScore(name=span_score_name, value=True), target=ScoreTarget(trace_id=trace_id, observation_id=generation.id)
            )
            telemetry.emit_guardrail_observation(names["guardrail"], output={"allowed": True})

        await telemetry.flush()
        observations = await _wait_for_observations(
            telemetry,
            trace_id=trace_id,
            expected_names=frozenset(names.values()),
            require_output=names["generation"],
            window_start=window_start,
            window_end=window_end,
        )
        scores = await _wait_for_scores(
            telemetry,
            trace_id=trace_id,
            expected_names=frozenset({trace_score_name, span_score_name}),
            window_start=window_start,
            window_end=window_end,
        )
        root = observations[names["root"]]
        node = observations[names["node"]]
        generation_observation = observations[names["generation"]]
        guardrail = observations[names["guardrail"]]
        assert node.parent_observation_id == root.id
        assert generation_observation.parent_observation_id == node.id
        assert guardrail.parent_observation_id == node.id
        assert generation_observation.type == "GENERATION"
        assert guardrail.type == "GUARDRAIL"
        assert _api_json_value(generation_observation.output) == {"answer": run_id}
        trace_score = scores[trace_score_name]
        span_score = scores[span_score_name]
        assert trace_score.data_type == "NUMERIC"
        assert trace_score.value == pytest.approx(0.91)
        assert trace_score.subject is not None
        assert trace_score.subject.kind == "trace"
        assert trace_score.subject.id == trace_id
        assert span_score.data_type == "BOOLEAN"
        assert span_score.value is True
        assert span_score.subject is not None
        assert span_score.subject.kind == "observation"
        assert span_score.subject.id == generation_observation.id
