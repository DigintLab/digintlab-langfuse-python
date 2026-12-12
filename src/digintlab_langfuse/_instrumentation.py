"""Install process-wide instrumentation and release only the hooks we own."""

import logging
from threading import Lock

from opentelemetry.instrumentation.botocore import BotocoreInstrumentor
from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
from opentelemetry.sdk.trace import TracerProvider

from digintlab_langfuse.spans import scrub_auth_header, scrub_auth_header_async

logger = logging.getLogger(__name__)


class ProcessInstrumentation:
    def __init__(self) -> None:
        self._owned: list[HTTPXClientInstrumentor | BotocoreInstrumentor] = []
        self._lock = Lock()

    def install(
        self,
        *,
        instrument_botocore: bool,
        instrument_httpx: bool,
        tracer_provider: TracerProvider | None,
        redact_http_auth_headers: bool,
    ) -> None:
        """Called under the SDK owner lock before constructing the client."""
        if instrument_botocore:
            botocore = BotocoreInstrumentor()  # type: ignore[no-untyped-call]
            if not botocore.is_instrumented_by_opentelemetry:
                botocore.instrument(tracer_provider=tracer_provider, raise_exception_on_conflict=True)
                self._owned.append(botocore)
        if not instrument_httpx:
            return

        httpx = HTTPXClientInstrumentor()
        if httpx.is_instrumented_by_opentelemetry:
            if redact_http_auth_headers:
                message = "External HTTPX instrumentation prevents installing the authorization-header redaction hook."
                raise RuntimeError(message)
            return
        httpx.instrument(
            tracer_provider=tracer_provider,
            request_hook=scrub_auth_header if redact_http_auth_headers else None,
            async_request_hook=scrub_auth_header_async if redact_http_auth_headers else None,
            raise_exception_on_conflict=True,
        )
        self._owned.append(httpx)

    def release(self) -> None:
        """Try every owned hook, retaining failed ones for a later shutdown retry."""
        with self._lock:
            failed: list[str] = []
            for instrumentor in self._owned[::-1]:
                try:
                    instrumentor.uninstrument()
                except Exception as exc:  # noqa: BLE001 - attempt both releases before raising.
                    failed.append(f"{type(instrumentor).__name__} ({type(exc).__name__})")
                else:
                    self._owned.remove(instrumentor)
            if failed:
                message = f"Could not release instrumentation: {', '.join(failed)}"
                logger.error("%s", message)
                raise RuntimeError(message)
