"""Keep telemetry errors and application exceptions separate."""

import logging
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager

from langfuse import (
    LangfuseAgent,
    LangfuseChain,
    LangfuseEmbedding,
    LangfuseEvaluator,
    LangfuseGeneration,
    LangfuseGuardrail,
    LangfuseRetriever,
    LangfuseSpan,
    LangfuseTool,
)

type Observation = (
    LangfuseSpan
    | LangfuseGeneration
    | LangfuseEmbedding
    | LangfuseAgent
    | LangfuseTool
    | LangfuseChain
    | LangfuseRetriever
    | LangfuseEvaluator
    | LangfuseGuardrail
)


@contextmanager
def suppress_telemetry_errors(logger: logging.Logger, operation: str) -> Iterator[None]:
    """Report a dropped operation without logging a potentially sensitive exception payload."""
    try:
        yield
    except Exception as error:  # noqa: BLE001 - any SDK failure is recoverable here, cancellation propagates.
        logger.warning("%s failed (%s)", operation, type(error).__name__)


@contextmanager
def fail_open_context[T: Observation | None](
    start: Callable[[], AbstractContextManager[T]],
    *,
    logger: logging.Logger,
    operation: str,
) -> Iterator[T | None]:
    """Run the body once, even when starting or closing telemetry fails."""
    stack = ExitStack()
    try:
        observation = stack.enter_context(start())
    except Exception as error:  # noqa: BLE001 - the caller must still run.
        logger.warning("%s failed to start (%s)", operation, type(error).__name__)
        yield None
        return

    try:
        yield observation
    except BaseException as error:
        if observation is not None:
            with suppress_telemetry_errors(logger, f"{operation} error update"):
                observation.update(level="ERROR", status_message=type(error).__name__)
        raise
    finally:
        # Passing the application exception to OTel would export its message and traceback as an unmaskable event.
        with suppress_telemetry_errors(logger, f"{operation} close"):
            stack.close()
