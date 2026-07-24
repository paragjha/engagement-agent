"""Weighted blend, bands, caps and reasons (PLAN.md §3.1). No LLM in this file (rule 0.4).

The signals in signals.py return ratios in candidate-relative units ("3x your own
median"). This module turns each ratio into an intensity in [0, 1], multiplies by
the configured weight, and normalizes to 0-100.

The fire/saturate thresholds live here as code constants on purpose: §2.4 freezes
the shape of `config/signals.yaml`, and the workflow rule says metrics get tuned by
changing *weights*, not by inventing config keys.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Iterable, Sequence

import yaml

from ea import signals
from ea.schemas import Event, Pipeline, Score

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "signals.yaml"

# A signal that returns None is *unavailable*, not calm, and is left out of both the
# numerator and the denominator. `last_sentiment` is None whenever sentiment hasn't
# been computed (no API key, no judgement for that message), so the score stays on a
# 0-100 scale either way instead of quietly capping itself at 85.

# (quiet_at, saturated_at) per signal, in the signal's own raw units.
# `hi < lo` means the signal fires as the value *falls* (shrinking messages).
THRESHOLDS: dict[str, tuple[float, float]] = {
    "days_since_inbound_norm": (1.0, 5.0),   # quiet for 5x your own reply latency
    "reply_latency_trend": (1.0, 4.0),       # latest gap 4x your median
    "stage_dwell_ratio": (1.0, 4.0),         # 4x the cohort's dwell for this stage
    "message_length_trend": (1.0, 0.25),     # replies shrunk to a quarter
    "last_sentiment": (0.0, 1.0),            # Phase 3 supplies this, 0 until then
    "interview_noshow": (0.0, 1.0),          # boolean
}


def load_config(path: Path | str = DEFAULT_CONFIG_PATH) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def load_pipelines(directory: Path | str) -> list[Pipeline]:
    """Load and validate every pipeline file, logging data-quality warnings (§4 edge 6)."""
    pipelines = []
    for path in sorted(Path(directory).glob("*.json")):
        pipeline = Pipeline.model_validate(json.loads(path.read_text(encoding="utf-8")))
        for warning in signals.data_quality_warnings(pipeline.events):
            log.warning("%s: %s", path.name, warning)
        pipelines.append(pipeline)
    return pipelines


def _intensity(name: str, value: float) -> float:
    lo, hi = THRESHOLDS[name]
    if hi == lo:
        return 0.0
    return max(0.0, min(1.0, (value - lo) / (hi - lo)))


def intensity(name: str, value: float) -> float:
    """How saturated this one signal is toward its own firing threshold, in [0, 1].

    Public wrapper around `_intensity` for view code (report.py): a signal's own
    saturation is derivable purely from its name and raw value, with none of the
    denominator ambiguity that an exact "+N points of the composite score" figure
    would have (the composite's total weight depends on whether `last_sentiment` was
    available for *this* candidate, which isn't reliably recoverable outside
    `score_pipeline()`). This is the honest number to show instead: not "how many
    points", but "how strong is this reason on its own terms" - and it can never
    disagree with the score math, because it's the exact same function.
    """
    return _intensity(name, value)


def sibling_inbound_index(pipelines: Iterable[Pipeline]) -> dict[str, list[tuple[str, datetime]]]:
    """§4 edge 5: inbound activity on either job counts as engagement for both."""
    index: dict[str, list[tuple[str, datetime]]] = {}
    for pipeline in pipelines:
        for event in pipeline.events:
            if event.type == "message" and event.kind == "personal" and event.direction == "inbound":
                index.setdefault(pipeline.candidate_id, []).append((pipeline.job_id, event.ts))
    return index


def _band(score: int, config: dict) -> str:
    for name, (low, high) in config["bands"].items():
        if low <= score <= high:
            return name
    raise ValueError(f"score {score} falls outside the configured bands")


def _cap(score: int, band_name: str, config: dict) -> int:
    return min(score, int(config["bands"][band_name][1]))


def score_pipeline(
    pipeline: Pipeline,
    as_of: datetime,
    config: dict,
    dwell_medians: dict[str, float] | None = None,
    sibling_inbound: Sequence[datetime] = (),
    sentiment_risk: dict[int, float] | None = None,
    snoozed_until: datetime | None = None,
    status: str = "ok",
) -> dict:
    """Score one candidate as of D, reading only events with ts <= D (rule 0.7).

    `sentiment_risk` and `snoozed_until` are computed in sentiment.py and passed in;
    this file never calls an LLM (rule 0.4).
    """
    events: Sequence[Event] = pipeline.events
    ball = signals.ball_in_court(events, as_of, config)
    base = {
        "candidate_id": pipeline.candidate_id,
        "job_id": pipeline.job_id,
        "as_of": as_of,
        "ball_in_court": ball,
        "snoozed_until": snoozed_until,
    }

    visible = signals.point_in_time(events, as_of)
    if not [e for e in visible if e.type == "message" and e.kind == "personal"]:
        # §4 edges 8 + 19: never personally touched, or nothing has happened at all.
        return {
            **base,
            "score": 0,
            "band": "green",
            "reasons": [{
                "signal": "insufficient_data",
                "value": 0.0,
                "detail": f"{len(visible)} event(s) and no personal message yet - nothing to judge",
            }],
            "recommended_action": "do_not_contact" if pipeline.do_not_contact else "none",
            "status": "insufficient_data",
        }

    computed = {
        "days_since_inbound_norm": signals.days_since_inbound_norm(events, as_of, config, sibling_inbound),
        "reply_latency_trend": signals.reply_latency_trend(events, as_of, config),
        "stage_dwell_ratio": signals.stage_dwell_ratio(events, as_of, config, dwell_medians),
        "message_length_trend": signals.message_length_trend(events, as_of, config),
        "last_sentiment": signals.last_sentiment(events, as_of, config, sentiment_risk),
        "interview_noshow": signals.interview_noshow(events, as_of, config),
    }
    values = {name: value for name, value in computed.items() if value is not None}

    weights = config["weights"]
    total_weight = sum(weights[name] for name in values)
    weighted = sum(weights[name] * _intensity(name, value) for name, value in values.items())
    score = round(100 * weighted / total_weight)

    reasons = [
        {"signal": name, "value": round(values[name], 2), "detail": _detail(name, pipeline, as_of, config, values[name])}
        for name in weights
        if name in values and _intensity(name, values[name]) > 0
    ]

    # --- caps (§3.1, §4 edges 1, 2, 7, 9) --------------------------------
    snoozing = snoozed_until is not None and as_of < snoozed_until
    if snoozing:
        # §4 edge 1: they told us when they'd be back. Waiting is not cooling.
        score = _cap(score, "green", config)
        reasons.append({"signal": "snoozed", "value": 0.0,
                        "detail": f"candidate said they are away; suppressed until "
                                  f"{snoozed_until.date()} - waiting is not cooling"})
    elif signals.has_withdrawn(events, as_of, config):
        score = _cap(score, "green", config)
        reasons.append({"signal": "withdrawn", "value": 1.0,
                        "detail": "candidate withdrew - that's an answer, not a ghost (§4 edge 2)"})
    elif ball == "company":
        score = _cap(score, "green", config)
        reasons.append({"signal": "ball_in_court", "value": 0.0,
                        "detail": "ball is in the company's court - the correct action is to reply, not to nudge"})
    elif signals.is_cold_start(events, as_of, config):
        score = _cap(score, "amber", config)
        reasons.append({"signal": "cold_start", "value": 1.0,
                        "detail": f"fewer than 2 inbound messages - capped at amber on thin evidence "
                                  f"(cohort baseline {config['cold_start']['use_cohort_median_latency_hours']}h)"})

    band = _band(score, config)

    if pipeline.do_not_contact:
        action = "do_not_contact"  # §4 edge 14: enforced in code, not in a prompt
    elif snoozing:
        action = "snooze"
    elif signals.has_withdrawn(events, as_of, config) or ball == "company" or band == "green":
        action = "none"
    elif signals.nudges_sent(events, as_of, config) >= config["nudge_policy"]["max_nudges_per_candidate"]:
        # §4 edge 15: past the cap a human takes over. A 4th nudge is not an answer.
        action = "escalate"
    else:
        action = "nudge"

    if not reasons:
        reasons.append({"signal": "no_signals_fired", "value": 0.0,
                        "detail": "every signal is within this candidate's normal range"})

    return {**base, "score": score, "band": band, "reasons": reasons,
            "recommended_action": action, "status": status}


def _detail(name: str, pipeline: Pipeline, as_of: datetime, config: dict, value: float) -> str:
    """Human-readable evidence for a fired signal - this is the product's whole pitch."""
    events = pipeline.events
    if name == "days_since_inbound_norm":
        quiet = signals.days_since_inbound_norm(events, as_of, config) * (
            signals.median_reply_latency_hours(events, as_of, config) / 24)
        baseline = signals.median_reply_latency_hours(events, as_of, config) / 24
        return f"{quiet:.1f} business days quiet vs {baseline:.1f}d median reply"
    if name == "reply_latency_trend":
        med = signals.median_reply_latency_hours(events, as_of, config)
        latencies = signals.reply_latencies_hours(events, as_of, config)
        last = f"{latencies[-1]:.0f}h" if latencies else "n/a"
        return f"median reply {med:.0f}h -> last reply {last} -> latest gap {signals.open_gap_hours(events, as_of, config):.0f}h"
    if name == "stage_dwell_ratio":
        stage, since = signals.current_stage(events, as_of)
        days = (as_of - since).total_seconds() / 86400 if since else 0
        return f"{days:.0f}d in {stage} vs cohort median ({value:.1f}x)"
    if name == "message_length_trend":
        return f"inbound replies shrank to {value:.0%} of their opening length"
    if name == "interview_noshow":
        return "an interview is marked no_show"
    if name == "last_sentiment":
        return f"last inbound sentiment {value:.2f}"
    return f"{name} = {value:.2f}"


def score_all(
    pipelines: Sequence[Pipeline],
    as_of: datetime,
    config: dict,
    sentiment_index: dict[tuple[str, str], dict] | None = None,
) -> list[dict]:
    """Score every pipeline as of D. Cohort stats are themselves point-in-time.

    `sentiment_index` comes from `sentiment.judge_dataset()` and is passed in by the
    caller, so no LLM work happens inside this module (rule 0.4). Without it the
    engine runs exactly as it did in Phase 2, on deterministic signals alone.
    """
    dwell_medians = signals.stage_dwell_medians([p.events for p in pipelines], as_of)
    index = sibling_inbound_index(pipelines)
    scores = []
    for pipeline in pipelines:
        siblings = [ts for job_id, ts in index.get(pipeline.candidate_id, []) if job_id != pipeline.job_id]
        bundle = (sentiment_index or {}).get((pipeline.candidate_id, pipeline.job_id)) or {}
        statuses = bundle.get("statuses") or []
        scores.append(score_pipeline(
            pipeline, as_of, config, dwell_medians, siblings,
            sentiment_risk=bundle.get("risk"),
            snoozed_until=signals.snoozed_until(pipeline.events, as_of, bundle.get("snooze")),
            # rule 0.5: a candidate whose every judgement fell back is flagged as such,
            # scored on the deterministic signals, and the run carries on.
            status="llm_error" if statuses and all(s != "ok" for s in statuses) else "ok",
        ))
    return scores


def write_scores(scores: Sequence[dict], run_dir: Path) -> Path:
    """Validate against §2.2 and write `runs/<run_id>/scores.jsonl`."""
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "scores.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for score in scores:
            handle.write(Score.model_validate(score).model_dump_json() + "\n")
    return path
