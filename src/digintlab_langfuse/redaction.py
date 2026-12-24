"""Opt-in generic masking for common sensitive fields and PII strings."""

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

from langfuse.types import (
    AttributeValue,
    MaskFunction,
    MaskOtelSpansFunction,
    MaskOtelSpansParams,
    MaskOtelSpansResult,
    OtelSpanPatch,
)

from digintlab_langfuse.json_values import JsonValue

__all__ = [
    "DEFAULT_SENSITIVE_FIELD_NAMES",
    "SensitiveDataRedactionConfig",
    "create_sensitive_data_mask",
    "create_sensitive_data_otel_mask",
    "redact_sensitive_data",
]

DEFAULT_SENSITIVE_FIELD_NAMES = frozenset(
    {
        "access_token",
        "api_key",
        "apikey",
        "authorization",
        "bearer",
        "client_secret",
        "credential",
        "credentials",
        "password",
        "private_key",
        "proxy_authorization",
        "refresh_token",
        "secret",
        "secret_key",
        "ssws",
        "token",
        "x_api_key",
    }
)
DEFAULT_PII_ENTITIES = frozenset(
    {
        "CREDIT_CARD",
        "CRYPTO",
        "EMAIL_ADDRESS",
        "IBAN_CODE",
        "IP_ADDRESS",
        "MAC_ADDRESS",
        "PHONE_NUMBER",
        "US_SSN",
    }
)
_BEARER_PATTERN = re.compile(r"(?i)\bbearer\s+[a-z0-9._~+/=-]+")
_REDACTION_EXTRA_ERROR = (
    'PII redaction requires the optional "redaction" extra: install "digintlab-langfuse-python[redaction]" as shown in the README.'
)


def _normalized_field_name(name: str) -> str:
    snake_case_name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name)
    return re.sub(r"[^a-z0-9]+", "_", snake_case_name.casefold()).strip("_")


@dataclass(frozen=True, slots=True)
class SensitiveDataRedactionConfig:
    """Explicit policy for the optional generic sensitive-data masker."""

    replacement: str = "[REDACTED]"
    sensitive_field_names: frozenset[str] = DEFAULT_SENSITIVE_FIELD_NAMES
    pii_entities: frozenset[str] = DEFAULT_PII_ENTITIES
    pii_score_threshold: float = 0.4
    redact_bearer_tokens: bool = True

    def __post_init__(self) -> None:
        if not self.replacement:
            message = "Sensitive-data redaction replacement must not be empty."
            raise ValueError(message)
        object.__setattr__(
            self,
            "sensitive_field_names",
            frozenset(_normalized_field_name(name) for name in self.sensitive_field_names),
        )
        if not 0 <= self.pii_score_threshold <= 1:
            message = "Presidio score threshold must be between zero and one."
            raise ValueError(message)
        normalized_entities = frozenset(entity.strip().upper() for entity in self.pii_entities)
        if "" in normalized_entities:
            message = "Presidio entity names must not be empty."
            raise ValueError(message)
        object.__setattr__(self, "pii_entities", normalized_entities)
        if not normalized_entities:
            return
        try:
            from digintlab_langfuse._pii import analyzer
        except ModuleNotFoundError as error:
            raise RuntimeError(_REDACTION_EXTRA_ERROR) from error

        supported_entities = frozenset(analyzer().get_supported_entities("en"))
        if unsupported_entities := normalized_entities - supported_entities:
            names = ", ".join(sorted(unsupported_entities))
            message = f"Unsupported Presidio entities: {names}."
            raise ValueError(message)


def _redact_string(value: str, config: SensitiveDataRedactionConfig) -> str:
    if config.redact_bearer_tokens:
        value = _BEARER_PATTERN.sub(lambda _match: config.replacement, value)
    if not config.pii_entities:
        return value
    from digintlab_langfuse._pii import redact_pii

    return redact_pii(value, config)


def _is_sensitive_field_name(name: str, config: SensitiveDataRedactionConfig) -> bool:
    normalized = _normalized_field_name(name)
    if normalized in config.sensitive_field_names:
        return True
    return any(_normalized_field_name(part) in config.sensitive_field_names for part in re.split(r"[./]", name))


def _redact_text(value: str, config: SensitiveDataRedactionConfig) -> str:
    """Redact a string, parsing embedded JSON documents so their credential fields are masked too."""
    if not value.lstrip().startswith(("{", "[", '"')):
        return _redact_string(value, config)
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return _redact_string(value, config)
    redacted_json = redact_sensitive_data(parsed, config)
    return json.dumps(redacted_json, ensure_ascii=False, separators=(",", ":")) if redacted_json != parsed else value


def redact_sensitive_data(value: object, config: SensitiveDataRedactionConfig) -> JsonValue:
    """Return a JSON value with configured sensitive fields and strings masked."""
    match value:
        case Enum():
            return redact_sensitive_data(value.value, config)
        case float() if not math.isfinite(value):
            return config.replacement
        case None | bool() | int() | float():
            return value
        case str():
            text = value
        case Mapping():
            result: dict[str, JsonValue] = {}
            for raw_key, item in value.items():
                key = str(raw_key)
                if _is_sensitive_field_name(key, config):
                    result[key] = config.replacement
                else:
                    result[key] = redact_sensitive_data(item, config)
            return result
        case Sequence() if not isinstance(value, str | bytes | bytearray):
            return [redact_sensitive_data(item, config) for item in value]
        case _:
            text = str(value)
    return _redact_text(text, config)


def create_sensitive_data_mask(config: SensitiveDataRedactionConfig) -> MaskFunction:
    """Create a Langfuse mask callback from an explicit redaction policy."""

    def mask(*, data: object, **_kwargs: object) -> JsonValue:
        return redact_sensitive_data(data, config)

    return mask


def _redact_otel_attribute(
    *,
    name: str,
    value: AttributeValue,
    config: SensitiveDataRedactionConfig,
) -> str | tuple[str, ...] | None:
    """Return a safe replacement, or None when no attribute patch is needed."""
    if _is_sensitive_field_name(name, config):
        # Langfuse v5 expects one JSON document per metadata attribute, even for strings.
        if name.startswith(("langfuse.trace.metadata.", "langfuse.observation.metadata.")):
            return json.dumps(config.replacement, ensure_ascii=False)
        return config.replacement
    if isinstance(value, str):
        redacted = _redact_text(value, config)
        return redacted if redacted != value else None
    if isinstance(value, tuple | list) and all(isinstance(item, str) for item in value):
        redacted_items = tuple(_redact_text(item, config) for item in value)
        return redacted_items if redacted_items != tuple(value) else None
    return None


def create_sensitive_data_otel_mask(config: SensitiveDataRedactionConfig) -> MaskOtelSpansFunction:
    """Create export-stage masking for Langfuse and third-party OpenTelemetry attributes."""

    def mask_otel_spans(*, params: MaskOtelSpansParams) -> MaskOtelSpansResult:
        patches = {}
        for identifier, span in params.spans.items():
            replacements: dict[str, str | tuple[str, ...]] = {}
            for name, value in span.attributes.items():
                redacted = _redact_otel_attribute(name=name, value=value, config=config)
                if redacted is not None:
                    replacements[name] = redacted
            if replacements:
                patches[identifier] = OtelSpanPatch(set_attributes=replacements)
        return MaskOtelSpansResult(span_patches=patches)

    return mask_otel_spans
