"""Schema guarantees for the frozen §2 contracts."""

import json
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from ea.generate import GOLD_LABELS_PATH, PIPELINES_DIR
from ea.schemas import Event, GoldLabel, Pipeline, Score

UTC = timezone.utc


def _pipeline(**overrides):
    base = {
        "candidate_id": "cand-9001",
        "job_id": "job-01",
        "job_title": "Registered Nurse - ICU",
        "current_stage": "screen",
        "do_not_contact": False,
        "events": [{"id": 1, "ts": "2026-05-01T10:00:00Z", "type": "stage_change", "stage": "sourced"}],
    }
    base.update(overrides)
    return base


def test_plan_example_pipeline_validates():
    """The literal §2.1 example must parse."""
    example = _pipeline(
        candidate_id="cand-0001",
        current_stage="interview_2",
        events=[
            {"id": 1, "ts": "2026-05-01T10:00:00Z", "type": "stage_change", "stage": "sourced"},
            {"id": 2, "ts": "2026-05-01T10:05:00Z", "type": "message", "direction": "outbound",
             "channel": "email", "kind": "personal", "text": "Hi! I came across your profile..."},
            {"id": 3, "ts": "2026-05-01T14:22:00Z", "type": "message", "direction": "inbound",
             "channel": "email", "kind": "personal", "text": "Thanks for reaching out, I'd love to hear more!"},
            {"id": 4, "ts": "2026-05-08T09:00:00Z", "type": "interview", "stage": "interview_1", "outcome": "completed"},
        ],
    )
    assert len(Pipeline.model_validate(example).events) == 4


def test_naive_timestamp_is_rejected():
    """§4 edge 12: a `ts` without a timezone is a rejected file, not a guess."""
    with pytest.raises(ValidationError, match="no timezone"):
        Pipeline.model_validate(_pipeline(events=[{"id": 1, "ts": "2026-05-01T10:00:00", "type": "stage_change", "stage": "sourced"}]))


def test_unknown_field_is_rejected():
    with pytest.raises(ValidationError):
        Pipeline.model_validate(_pipeline(recruiter_notes="hallucinated"))


def test_unknown_event_type_is_rejected():
    with pytest.raises(ValidationError):
        Pipeline.model_validate(_pipeline(events=[{"id": 1, "ts": "2026-05-01T10:00:00Z", "type": "phone_call"}]))


def test_message_requires_direction_channel_kind_text():
    with pytest.raises(ValidationError, match="missing"):
        Event.model_validate({"id": 1, "ts": "2026-05-01T10:00:00Z", "type": "message", "direction": "inbound"})


def test_exact_duplicate_events_allowed_but_id_collision_is_not():
    """§4 edge 6: dedupe exact duplicates; a reused id with new content is unrecoverable."""
    dup = {"id": 1, "ts": "2026-05-01T10:00:00Z", "type": "stage_change", "stage": "sourced"}
    Pipeline.model_validate(_pipeline(events=[dup, dict(dup)]))

    with pytest.raises(ValidationError, match="reused with different content"):
        Pipeline.model_validate(_pipeline(events=[dup, {**dup, "stage": "screen"}]))


def test_empty_events_allowed():
    """§4 edge 19: nothing has happened yet is a valid file."""
    assert Pipeline.model_validate(_pipeline(events=[])).events == []


def test_score_requires_reasons():
    """Rule 0.6: a score without reasons is a bug."""
    score = {
        "candidate_id": "cand-0001", "job_id": "job-01", "as_of": "2026-05-20T00:00:00Z",
        "score": 71, "band": "amber", "ball_in_court": "candidate",
        "reasons": [{"signal": "days_since_inbound_norm", "value": 6.5, "detail": "vs baseline 0.8 days"}],
        "recommended_action": "nudge", "snoozed_until": None, "status": "ok",
    }
    assert Score.model_validate(score).score == 71
    with pytest.raises(ValidationError, match="at least one reason"):
        Score.model_validate({**score, "reasons": []})


def test_gold_label_onset_only_for_ghosts():
    GoldLabel.model_validate({"candidate_id": "c", "job_id": "j", "outcome": "completed"})
    with pytest.raises(ValidationError, match="requires ghost_onset"):
        GoldLabel.model_validate({"candidate_id": "c", "job_id": "j", "outcome": "ghosted"})
    with pytest.raises(ValidationError, match="must not carry ghost_onset"):
        GoldLabel.model_validate({"candidate_id": "c", "job_id": "j", "outcome": "completed", "ghost_onset": "2026-05-01T00:00:00Z"})


def test_every_generated_file_on_disk_validates():
    """Phase 1 acceptance: pytest validates all files against schemas."""
    files = sorted(PIPELINES_DIR.glob("*.json"))
    assert len(files) == 60, "run `python -m ea.generate` first"
    for path in files:
        Pipeline.model_validate(json.loads(path.read_text(encoding="utf-8")))

    labels = json.loads(GOLD_LABELS_PATH.read_text(encoding="utf-8"))
    assert len(labels) == 60
    for label in labels:
        GoldLabel.model_validate(label)
