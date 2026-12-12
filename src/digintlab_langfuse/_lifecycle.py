"""Serialize blocking SDK calls across event loops, including after caller timeouts."""

import asyncio
import logging
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Lock
from time import monotonic

from langfuse import Langfuse

logger = logging.getLogger(__name__)


class ClientLifecycle:
    def __init__(self, client: Langfuse) -> None:
        self._client = client
        self._guard = Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="langfuse-lifecycle")
        self._flush: Future[None] | None = None
        self._shutdown: Future[None] | None = None

    @property
    def shutdown_started(self) -> bool:
        with self._guard:
            return self._shutdown is not None

    async def flush(self, timeout_seconds: float) -> None:
        with self._guard:
            if self._shutdown is not None:
                message = "Cannot flush Langfuse telemetry after shutdown has started."
                raise RuntimeError(message)
            # A running flush may have drained spans already. Share only queued work to bound the backlog after timeouts.
            if self._flush is None or self._flush.running() or self._flush.done():
                self._flush = self._executor.submit(_run, "flush", self._client.flush)
            future = self._flush
        await _wait(future, "flush", timeout_seconds)

    async def shutdown(self, timeout_seconds: float) -> None:
        with self._guard:
            if self._shutdown is None or (self._shutdown.done() and self._shutdown.exception() is not None):
                self._shutdown = self._executor.submit(self._finish)
            future = self._shutdown
        await _wait(future, "shutdown", timeout_seconds)

    def _finish(self) -> None:
        _run("shutdown", self._client.shutdown)
        self._executor.shutdown(wait=False)


def _run(operation: str, action: Callable[[], None]) -> None:
    start = monotonic()
    try:
        action()
    except Exception as exc:
        logger.warning("Langfuse %s failed after %.3fs (%s)", operation, monotonic() - start, type(exc).__name__)
        raise
    logger.debug("Langfuse %s completed in %.3fs", operation, monotonic() - start)


async def _wait(future: Future[None], operation: str, timeout_seconds: float) -> None:
    wrapped = asyncio.wrap_future(future)
    # Consume already logged failures after timeout or cancellation so asyncio does not print private tracebacks.
    wrapped.add_done_callback(lambda completed: completed.exception())
    done, _ = await asyncio.wait([wrapped], timeout=timeout_seconds)
    if not done:
        logger.warning("Langfuse %s timed out after %.3fs, worker still pending", operation, timeout_seconds)
        message = f"Langfuse {operation} timed out after {timeout_seconds}s."
        raise TimeoutError(message)
    wrapped.result()
