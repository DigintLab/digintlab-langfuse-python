# digintlab-langfuse-python

Typed tracing for Python 3.13–3.15 agent runtimes using Langfuse 5.2. The package owns one SDK client per process and links graph nodes, tool calls, model generations and scores.

## Install

From a local checkout, run `uv add /path/to/digintlab-langfuse-python` in the consuming project. For a released version, use a tag from [GitHub releases](https://github.com/DigintLab/digintlab-langfuse-python/releases). The examples below use this checkout.

Both examples use `uv add langchain-openai` and read `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` from the environment. Set `LANGFUSE_BASE_URL` for a regional or self-hosted endpoint. Plain HTTP requires `allow_insecure_http=True`.

## Direct model call

Set `OPENAI_API_KEY`. The generation callback records the model call under the active node. It leaves graph and tool observations to the application.

```python
import asyncio
import os

from langchain_openai import ChatOpenAI

from digintlab_langfuse import LangfuseClientConfig, init_langfuse_telemetry


async def main() -> None:
    config = LangfuseClientConfig(
        public_key=os.environ["LANGFUSE_PUBLIC_KEY"],
        secret_key=os.environ["LANGFUSE_SECRET_KEY"],
    )
    async with init_langfuse_telemetry(config) as telemetry:
        with (
            telemetry.trace_call(name="answer", session_id="demo", user_id="example", root_observation=True),
            telemetry.observe_node_span("respond", enabled=True),
            telemetry.generation_callback() as generations,
        ):
            model = ChatOpenAI(model="gpt-4o-mini")
            await model.ainvoke("What is 2 + 2?", config={"callbacks": [generations]})


asyncio.run(main())
```

Keep the generation callback scope open until all model requests finish. It closes unfinished generations at exit. Generations are siblings under the active node and do not become the current span. It uses Langfuse's LangChain usage parsing and forwards a finite, nonnegative `response_cost` from LangChain output or chat response metadata when available. Langfuse pricing depends on the recorded model and usage when the provider supplies no cost. For manual generations use `spans.observe_generation` without a generation callback.

## Local generation and tool observations

Use `operation_callbacks()` when the application owns generation export for both direct and proxied requests. Disable the proxy's independent exporter in this mode. This callback pair replaces `generation_callback()` and `tool_span_callback()` for the trace. It records application-visible exchanges, so a proxy's internal retries and transformations remain outside its view.

```python
from digintlab_langfuse import SensitiveDataRedactionConfig
from digintlab_langfuse.callbacks import GenerationInfo

# Inside the active trace, with a configured telemetry client and chat model.
with telemetry.operation_callbacks(
    generation=lambda: GenerationInfo(name="chat", model="configured-model", metadata={}),
    tool_name=lambda name: name if name in {"lookup", "search"} else "unknown",
    summarize_output=lambda result: {"output": {"returned": result is not None}},
    redaction=SensitiveDataRedactionConfig(pii_entities=frozenset()),
    capture_model_exchanges=True,
) as callbacks:
    reply = await model.ainvoke("What is 2 + 2?", config={"callbacks": list(callbacks)})
```

The example opts into private exchange capture. By default the pair records timing, model labels, numeric controls, available usage and supplied prices, completion status and your tool summaries. Enabling capture adds visible messages, tool definitions and calls, structured output schemas, refusals, assistant replies and structured tool arguments. Interrupted streams retain available visible text marked partial. A successful response rejected by a structured parser can still supply usage and visible assistant text. HTTP rejections, hidden reasoning, rendered tool inputs, arbitrary callback metadata and exception text stay out of these observations. Pending spans close when the scope exits.

Choose trusted names, generation metadata and summaries. They are exported in both modes. The exchange redaction policy masks structured credential fields and bearer tokens in this example. Free text can still contain secrets. Restrict access to private projects. The client-wide masking hooks described below are independent.

`digintlab_langfuse.usage.model_usage` and `rejected_generation` return token counts and an optional supplied cost without requiring a client. Missing cost remains `None`. `generation_usage` separates cached input and reasoning tokens for Langfuse. `litellm_response_cost` reads supplied cost from a response mapping or Pydantic response. `digintlab_langfuse.exchanges` provides `generation_messages`, `refusal_text` and `response_warning` for callers that inspect the same LangChain replies.

## Proxy-owned LiteLLM generation export

Use a proxy configured to export generations to the same Langfuse project and to honor `existing_trace_id` and `parent_observation_id`. Set `LITELLM_BASE_URL` to its OpenAI-compatible endpoint including `/v1`, `LITELLM_API_KEY` to its key and `LITELLM_MODEL` to a configured route. The proxy owns generation export, so omit the local generation callback.

```python
import asyncio
import os

from langchain_openai import ChatOpenAI

from digintlab_langfuse import LangfuseClientConfig, init_langfuse_telemetry


async def main() -> None:
    config = LangfuseClientConfig(
        public_key=os.environ["LANGFUSE_PUBLIC_KEY"],
        secret_key=os.environ["LANGFUSE_SECRET_KEY"],
    )
    model = ChatOpenAI(
        base_url=os.environ["LITELLM_BASE_URL"],
        api_key=os.environ["LITELLM_API_KEY"],
        model=os.environ["LITELLM_MODEL"],
    )
    async with init_langfuse_telemetry(config) as telemetry:
        with telemetry.trace_call(name="answer", session_id="demo", user_id="example", root_observation=True):
            kwargs = telemetry.with_litellm_proxy_trace_metadata({"metadata": {"tags": ["demo"]}})
            await model.ainvoke("What is 2 + 2?", **kwargs)


asyncio.run(main())
```

With a trace, the helper copies the request and merges metadata into `extra_body.metadata`. Explicit extra-body values take priority over request metadata, LangChain run metadata and trace defaults, in that order. Malformed metadata objects raise `TypeError`. Without a trace it returns the request unchanged. The helper sends linkage only. Verify the proxy's exporter and pricing configuration separately.

## Ownership and failure behavior

- Initialize once after forking workers. A second owner is rejected even after shutdown. The examples each run in a separate process.
- Keep the owner across requests. In AWS Lambda, await `telemetry.flush()` before returning from an invocation. At process exit use `await telemetry.shutdown()` or leave the owner's async context. HTTPX and botocore instrumentation are opt-in, process-wide and released only if installed by this owner.
- Flush and shutdown serialize SDK work on one worker. Each wait defaults to 30 seconds, including queue time. Cancellation and timeout stop the wait while the worker continues. Retrying shutdown joins pending work. A successful flush cannot guarantee backend ingestion.
- A root follows the active OpenTelemetry context unless you supply a trace ID. Explicit continuations isolate local context. With `root_observation=False`, attributes apply to the current span and its descendants. Tasks and `asyncio.to_thread` inherit context. Await children before closing their parent. For detached proxy work, capture `telemetry.trace_runtime_context()` and pass it as `trace_context` to the metadata helper.
- Use one `telemetry.tool_span_callback()` per trace. Pass it to LangChain and call `callback.close_pending()` in a `finally` block inside the trace. It ends interrupted tools and retires the callback. Structured input takes precedence over rendered text. The default summary omits `ToolMessage.artifact`. A custom `summarize_output` sees the original result.
- Observation failures log a warning and let application code continue. Application exceptions and cancellation propagate. Invalid configuration, score validation, flush and shutdown can raise. A shutdown failure during exception handling preserves the original error. The SDK may log or drop failed exports independently.

## Scores and timing

Use `telemetry.emit_score(score=NumericScore("quality", 0.9), target=ScoreTarget(trace_id=trace_id))` with classes from `digintlab_langfuse.scores`. Observation scores also need an observation ID. A run ID supplies a session when no other target is set. The SDK queues scores separately from traces. The timing module provides `elapsed_timer()` and `SpanTimingProcessor` for local measurements.

## Privacy

Masking is off by default. Pass `sensitive_data_redaction=SensitiveDataRedactionConfig(pii_entities=frozenset())` to `LangfuseClientConfig` for credential fields and bearer tokens. Install the `[redaction]` extra and use `SensitiveDataRedactionConfig()` to add local Presidio rules for common identifiers. These rules use no NLP model and cannot detect all personal data. Custom `mask` and `mask_otel_spans` hooks are alternatives to the built-in policy.

For HTTPX spans, enable both `redact_http_auth_headers=True` on the config and `instrument_httpx=True` at initialization. This scrubs the captured Authorization attribute while leaving the request intact.

Keep secrets out of names, identifiers, events, links, resource attributes, scores and proxy metadata. The [Langfuse masking hooks](https://langfuse.com/docs/observability/features/masking) do not cover those channels or separate exporters. Avoid raw payloads in custom summaries. The library logs operation names and exception types. Third-party loggers have their own policies. Leave `LANGFUSE_DEBUG` unset because SDK debug mode can configure logging and expose payloads.

## Development

Run `task install`, then `task format check test`. The default tests use local exporters and mocked I/O. For authenticated tests, set `LANGFUSE_E2E_PUBLIC_KEY`, `LANGFUSE_E2E_SECRET_KEY` and `LANGFUSE_E2E_BASE_URL` for a disposable project and run `task test-e2e`. These tests write traces and scores and attempt trace deletion.

Public names are listed in each module's `__all__`. The SDK dependency stays within one minor version because ownership checks and direct generation callbacks depend on SDK internals.

[LGPL-3.0-or-later](COPYING.LESSER)
