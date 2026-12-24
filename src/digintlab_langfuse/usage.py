"""Pure usage and supplied-price readers, independent of telemetry initialization."""

from collections import Counter
from collections.abc import Mapping
from http import HTTPStatus
from math import isfinite

from langchain_core.outputs import LLMResult
from pydantic import BaseModel

from digintlab_langfuse.exchanges import generation_messages

__all__ = ["generation_usage", "litellm_response_cost", "model_usage", "rejected_generation"]

LITELLM_COST_KEYS = ("cost_usd", "total_cost_usd", "total_cost", "response_cost", "completion_cost", "litellm_response_cost")


def _llm_output_token_usage(llm_output: object) -> dict[str, object]:
    """Normalize token usage from dictionaries and LiteLLM's Pydantic Usage objects."""
    if not isinstance(llm_output, dict):
        return {}
    raw = llm_output.get("token_usage")
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, BaseModel):
        return raw.model_dump()
    return {}


def _token_counts(response: LLMResult, aggregate: Mapping[str, object]) -> Counter[str]:
    """Keep missing counters distinct from reported zeroes and prefer aggregate usage over native messages."""
    counts = Counter[str]()
    for message in generation_messages(response):
        if message.usage_metadata is None:
            continue
        usage = message.usage_metadata
        for key in ("input_tokens", "output_tokens", "total_tokens"):
            if (value := _int_usage_value(usage, (key,))) is not None:
                counts[key] += value
        input_details = usage.get("input_token_details")
        if isinstance(input_details, Mapping):
            counts["cache_read"] += _int_usage_value(input_details, ("cache_read",)) or 0
            # LangChain Anthropic zeros the generic total when it exposes the cache creation tiers.
            counts["cache_creation"] += _int_usage_value(input_details, ("cache_creation",)) or sum(
                _int_usage_value(input_details, (key,)) or 0 for key in ("ephemeral_5m_input_tokens", "ephemeral_1h_input_tokens")
            )
        output_details = usage.get("output_token_details")
        if isinstance(output_details, Mapping) and (reasoning := _int_usage_value(output_details, ("reasoning",))) is not None:
            counts["reasoning"] += reasoning
    for key, aliases in (
        ("input_tokens", ("input_tokens", "prompt_tokens")),
        ("output_tokens", ("output_tokens", "completion_tokens")),
        ("total_tokens", ("total_tokens",)),
        ("cache_read", ("cache_read_input_tokens", "input_cache_read")),
        ("cache_creation", ("cache_creation_input_tokens", "input_cache_creation")),
    ):
        if (value := _int_usage_value(aggregate, aliases)) is not None:
            counts[key] = value
    return counts


def _proxy_response_cost(response: LLMResult) -> float | None:
    """Read LiteLLM's provider-computed cost from native response headers."""
    for message in generation_messages(response):
        headers = message.response_metadata.get("headers")
        if not isinstance(headers, Mapping):
            continue
        raw_cost = headers.get("x-litellm-response-cost")
        if isinstance(raw_cost, bool) or not isinstance(raw_cost, str | int | float):
            continue
        try:
            cost = float(raw_cost)
        except (OverflowError, ValueError):
            continue
        if isfinite(cost) and cost >= 0:
            return cost
    return None


def model_usage(response: LLMResult) -> tuple[Counter[str], float | None]:
    """Extract the same provider counters for one generation span and the run budget."""
    usage = _llm_output_token_usage(response.llm_output)
    cost = _float_usage_value(usage, LITELLM_COST_KEYS)
    if cost is None and isinstance(response.llm_output, dict):
        cost = _float_usage_value(response.llm_output, LITELLM_COST_KEYS)
    if cost is None:
        cost = _proxy_response_cost(response)
    return _token_counts(response, usage), cost


def _rejected_generation(response: object) -> tuple[Counter[str], float | None, list[object]]:
    """Recover billed native Responses that failed typed parsing in the SDK.

    LangChain puts the HTTP response on a placeholder message. Never treat a transport
    rejection or an exception body as a reply. Only the private view reads assistant blocks.
    """
    if not isinstance(response, LLMResult):
        return Counter(), None, []
    message = next(generation_messages(response), None)
    if message is None or "status_code" not in message.response_metadata:
        counts, cost = model_usage(response)
        return counts, cost, []
    metadata = message.response_metadata
    body = metadata.get("body")
    if (
        metadata["status_code"] != HTTPStatus.OK
        or not isinstance(body, dict)
        or body.get("object") != "response"
        or body.get("error") is not None
        or not isinstance(output := body.get("output"), list)
    ):
        return Counter(), None, []
    usage = body.get("usage")
    counts = _token_counts(response, usage if isinstance(usage, dict) else {})
    if isinstance(usage, dict):
        for key, details, field in (
            ("cache_read", "input_tokens_details", "cached_tokens"),
            ("reasoning", "output_tokens_details", "reasoning_tokens"),
        ):
            group = usage.get(details)
            if isinstance(group, dict) and (count := _int_usage_value(group, (field,))) is not None:
                counts[key] = count
    return counts, _proxy_response_cost(response), output


def _int_usage_value(usage: Mapping[str, object], keys: tuple[str, ...]) -> int | None:
    """Return the first integer usage value for any known provider key."""
    for key in keys:
        value = usage.get(key)
        # LiteLLM fills missing token counts and the total with zeros when only one side is available.
        if (
            value == 0
            and usage.get("total_tokens") == 0
            and key in {"input_tokens", "prompt_tokens", "output_tokens", "completion_tokens", "total_tokens"}
        ):
            continue
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
    return None


def _float_usage_value(usage: Mapping[str, object], keys: tuple[str, ...]) -> float | None:
    """Return the first numeric cost value for any known provider key."""
    for key in keys:
        value = usage.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, int | float):
            try:
                cost = float(value)
            except OverflowError:
                continue
            if isfinite(cost) and cost >= 0:
                return cost
    return None


def litellm_response_cost(response: Mapping[str, object] | BaseModel) -> float | None:
    """Return provider-computed cost retained on a LiteLLM response boundary."""
    public_response: Mapping[str, object] = response.model_dump() if isinstance(response, BaseModel) else response
    direct = _float_usage_value(public_response, LITELLM_COST_KEYS)
    if direct is not None:
        return direct
    # LiteLLM exposes provider-computed proxy cost only on this typed response boundary.
    hidden = getattr(response, "_hidden_params", None) if isinstance(response, BaseModel) else response.get("_hidden_params")
    return _float_usage_value(hidden, LITELLM_COST_KEYS) if isinstance(hidden, Mapping) else None


def rejected_generation(response: object) -> tuple[Counter[str], float | None]:
    """Return billed usage on a failed generation without exposing provider output."""
    counts, cost, _ = _rejected_generation(response)
    return counts, cost


def generation_usage(counts: Mapping[str, int]) -> dict[str, int]:
    """Keep Langfuse token buckets disjoint while leaving run and budget totals intact."""
    fields = {
        "input_tokens": "input",
        "output_tokens": "output",
        "total_tokens": "total",
        "cache_read": "cache_read_input_tokens",
        "cache_creation": "cache_creation_input_tokens",
        "reasoning": "output_reasoning",
    }
    usage = {fields[key]: count for key, count in counts.items()}
    # Native Anthropic input excludes cache. LangChain's normalized usage includes it.
    if {"input", "output", "total"} <= usage.keys() and usage["input"] + usage["output"] == usage["total"]:
        usage["input"] = max(0, usage["input"] - counts.get("cache_read", 0) - counts.get("cache_creation", 0))
    if "output" in usage:
        usage["output"] = max(0, usage["output"] - counts.get("reasoning", 0))
    return usage
