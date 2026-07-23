"""Pydantic models for the data contracts in PLAN.md §2.

These models are frozen: no phase may add, rename, or remove fields.
`extra="forbid"` everywhere so a hallucinated field fails loudly.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

EventType = Literal["stage_change", "message", "interview", "offer", "withdrawal"]
Direction = Literal["outbound", "inbound"]
MessageKind = Literal["personal", "bulk"]
Band = Literal["green", "amber", "red"]
BallInCourt = Literal["candidate", "company"]
RecommendedAction = Literal["none", "nudge", "escalate", "snooze", "do_not_contact"]
Outcome = Literal["ghosted", "completed", "withdrew", "company_ghosted"]


def _require_utc(value: datetime) -> datetime:
    """PLAN.md §4 edge 12: all math in UTC; a naive `ts` is a rejected file."""
    if value.tzinfo is None:
        raise ValueError("timestamp has no timezone; ts must be ISO-8601 UTC (e.g. 2026-05-01T10:00:00Z)")
    return value.astimezone(timezone.utc)


class Event(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: int
    ts: datetime
    type: EventType
    stage: str | None = None
    direction: Direction | None = None
    channel: str | None = None
    kind: MessageKind | None = None
    outcome: str | None = None
    text: str | None = None

    _utc_ts = field_validator("ts")(_require_utc)

    @model_validator(mode="after")
    def _check_shape_per_type(self) -> "Event":
        if self.type == "message":
            missing = [f for f in ("direction", "channel", "kind", "text") if getattr(self, f) is None]
            if missing:
                raise ValueError(f"message event {self.id} missing {', '.join(missing)}")
        if self.type == "stage_change" and self.stage is None:
            raise ValueError(f"stage_change event {self.id} missing stage")
        if self.type == "interview" and self.outcome is None:
            raise ValueError(f"interview event {self.id} missing outcome")
        if self.type != "message" and any(
            getattr(self, f) is not None for f in ("direction", "channel", "kind")
        ):
            raise ValueError(f"event {self.id} of type {self.type} must not carry message fields")
        return self


class Pipeline(BaseModel):
    """One candidate on one job — `data/pipelines/*.json` (§2.1)."""

    model_config = ConfigDict(extra="forbid")

    candidate_id: str
    job_id: str
    job_title: str
    current_stage: str
    do_not_contact: bool = False
    events: list[Event] = Field(default_factory=list)

    @model_validator(mode="after")
    def _ids_unique_per_file(self) -> "Pipeline":
        # §4 edge 6: exact duplicates are a data-quality wart the loader dedupes,
        # but the same id carrying different content is unrecoverable.
        by_id: dict[int, str] = {}
        for event in self.events:
            payload = event.model_dump_json()
            if event.id in by_id and by_id[event.id] != payload:
                raise ValueError(f"event id {event.id} reused with different content")
            by_id[event.id] = payload
        return self


class Reason(BaseModel):
    """One fired signal inside a score (§2.2)."""

    model_config = ConfigDict(extra="forbid")

    signal: str
    value: float
    detail: str


class Score(BaseModel):
    """One line of `runs/<run_id>/scores.jsonl` (§2.2)."""

    model_config = ConfigDict(extra="forbid")

    candidate_id: str
    job_id: str
    as_of: datetime
    score: int = Field(ge=0, le=100)
    band: Band
    ball_in_court: BallInCourt
    reasons: list[Reason]
    recommended_action: RecommendedAction
    snoozed_until: datetime | None = None
    status: str

    _utc_as_of = field_validator("as_of")(_require_utc)

    @model_validator(mode="after")
    def _reasons_non_empty(self) -> "Score":
        # Rule 0.6: a score without reasons is a bug.
        if not self.reasons:
            raise ValueError("score must carry at least one reason")
        return self


class GoldLabel(BaseModel):
    """One entry of `data/gold_labels.json` (§2.3)."""

    model_config = ConfigDict(extra="forbid")

    candidate_id: str
    job_id: str
    outcome: Outcome
    ghost_onset: datetime | None = None

    _utc_onset = field_validator("ghost_onset")(_require_utc)

    @model_validator(mode="after")
    def _onset_only_for_ghosts(self) -> "GoldLabel":
        if self.outcome == "ghosted" and self.ghost_onset is None:
            raise ValueError("ghosted label requires ghost_onset")
        if self.outcome != "ghosted" and self.ghost_onset is not None:
            raise ValueError(f"{self.outcome} label must not carry ghost_onset")
        return self
