"""Typed Langfuse scores and their trace, observation, session or dataset run target."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar, Literal, TypedDict

from langfuse import Langfuse

from digintlab_langfuse.json_values import JsonValue

__all__ = ["BooleanScore", "CategoricalScore", "CorrectionScore", "NumericScore", "Score", "ScoreTarget", "TextScore"]


@dataclass(frozen=True, slots=True)
class NumericScore:
    name: str
    value: float
    data_type: ClassVar[Literal["NUMERIC"]] = "NUMERIC"

    def __post_init__(self) -> None:
        if not math.isfinite(self.value):
            message = "A numeric score must be finite."
            raise ValueError(message)


@dataclass(frozen=True, slots=True)
class BooleanScore:
    name: str
    value: bool
    data_type: ClassVar[Literal["BOOLEAN"]] = "BOOLEAN"


@dataclass(frozen=True, slots=True)
class CategoricalScore:
    name: str
    value: str
    data_type: ClassVar[Literal["CATEGORICAL"]] = "CATEGORICAL"


@dataclass(frozen=True, slots=True)
class TextScore:
    name: str
    value: str
    data_type: ClassVar[Literal["TEXT"]] = "TEXT"


@dataclass(frozen=True, slots=True)
class CorrectionScore:
    name: str
    value: str
    data_type: ClassVar[Literal["CORRECTION"]] = "CORRECTION"


type Score = NumericScore | BooleanScore | CategoricalScore | TextScore | CorrectionScore


class _ScoreSubject(TypedDict):
    trace_id: str | None
    observation_id: str | None
    session_id: str | None
    dataset_run_id: str | None
    score_id: str | None
    config_id: str | None
    comment: str | None
    metadata: dict[str, JsonValue] | None


@dataclass(frozen=True, slots=True)
class ScoreTarget:
    """Identify a score subject. A run ID supplies a session only when no other subject is specified."""

    run_id: str | None = None
    trace_id: str | None = None
    observation_id: str | None = None
    session_id: str | None = None
    dataset_run_id: str | None = None
    score_id: str | None = None
    comment: str | None = None
    config_id: str | None = None
    metadata: Mapping[str, JsonValue] | None = None

    def __post_init__(self) -> None:
        if self.observation_id and not self.trace_id:
            message = "An observation score requires trace_id."
            raise ValueError(message)
        if not (self.trace_id or self.resolved_session_id or self.dataset_run_id):
            message = "A score target requires a trace, session or dataset run."
            raise ValueError(message)

    def emit(self, client: Langfuse, score: Score) -> None:
        """Queue a score, converting booleans to the numeric wire format."""
        subject: _ScoreSubject = {
            "trace_id": self.trace_id,
            "observation_id": self.observation_id,
            "session_id": self.resolved_session_id,
            "dataset_run_id": self.dataset_run_id,
            "score_id": self.score_id,
            "config_id": self.config_id,
            "comment": self.comment,
            "metadata": self.score_metadata,
        }
        if isinstance(score, NumericScore | BooleanScore):
            client.create_score(name=score.name, value=float(score.value), data_type=score.data_type, **subject)
        else:
            client.create_score(name=score.name, value=score.value, data_type=score.data_type, **subject)

    @property
    def resolved_session_id(self) -> str | None:
        """Return the explicit session id, or run id when scoring a session."""
        return self.session_id or (self.run_id if not (self.trace_id or self.dataset_run_id) else None)

    @property
    def score_metadata(self) -> dict[str, JsonValue] | None:
        """Return merged score metadata with run/session ids when available."""
        merged: dict[str, JsonValue] = {}
        if self.run_id:
            merged["run_id"] = self.run_id
            merged["session_id"] = self.session_id or self.run_id
        if self.metadata:
            merged.update(self.metadata)
        return merged or None
