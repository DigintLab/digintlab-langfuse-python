# ruff: noqa: INP001
"""Isolate the Langfuse SDK registry between tests."""

from collections.abc import Iterator

import pytest
from langfuse._client.resource_manager import LangfuseResourceManager


@pytest.fixture(autouse=True)
def isolate_process_telemetry_state() -> Iterator[None]:
    yield

    with LangfuseResourceManager._lock:
        resources = tuple(LangfuseResourceManager._instances.values())
        LangfuseResourceManager._instances.clear()
    for resource in resources:
        if not resource._shutdown:
            resource.shutdown()
