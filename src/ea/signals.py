"""Deterministic signals (PLAN.md §3.1). No LLM in this file, ever (rule 0.4).

Every signal is a pure function `(events, as_of, config) -> value` that filters the
event list to `ts <= as_of` itself. That filter is the point-in-time guarantee
(rule 0.7) and is why the leakage test (§4 edge 18) holds by construction rather
than by discipline.

Two signals take one extra argument because §3.1 defines them that way:
  * `stage_dwell_ratio` needs cohort dwell medians ("across all candidates in the
    dataset"), which one candidate's events cannot supply;
  * `days_since_inbound_norm` accepts sibling inbound timestamps so activity on a
    candidate's other job counts as engagement here too (§4 edge 5).
Both are passed in explicitly rather than smuggled into `config`, which is frozen
by §2.4.

Raw values are ratios, not scores: 1.0 means "normal for this candidate". score.py
turns them into 0-100. Values below the firing threshold mean the signal is quiet.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from statistics import median
from typing import Iterable, Sequence

from ea.schemas import Event

# Stages a candidate can sit in forever without it meaning anything.
TERMINAL_STAGES = {"hired", "withdrawn", "rejected"}

# §4 edge 1: "score suppressed until stated date + 2 days".
SNOOZE_GRACE_DAYS = 2


# --------------------------------------------------------------------------
# point-in-time plumbing
# --------------------------------------------------------------------------

def point_in_time(events: Sequence[Event], as_of: datetime) -> list[Event]:
    """Events at or before `as_of`, deduped and sorted (§4 edge 6, rule 0.7)."""
    seen: set[str] = set()
    kept: list[Event] = []
    for event in events:
        if event.ts > as_of:
            continue
        key = event.model_dump_json()
        if key in seen:
            continue
        seen.add(key)
        kept.append(event)
    return sorted(kept, key=lambda e: (e.ts, e.id))


def data_quality_warnings(events: Sequence[Event]) -> list[str]:
    """§4 edge 6: out-of-order and duplicate events are legal but worth logging."""
    warnings = []
    payloads = [e.model_dump_json() for e in events]
    duplicates = len(payloads) - len(set(payloads))
    if duplicates:
        warnings.append(f"{duplicates} exact duplicate event(s) deduped")
    if [e.ts for e in events] != sorted(e.ts for e in events):
        warnings.append("events out of chronological order; sorted by ts")
    return warnings


def _personal(events: Iterable[Event]) -> list[Event]:
    """§4 edge 8: bulk mail counts for nothing, in either direction."""
    return [e for e in events if e.type == "message" and e.kind == "personal"]


def _inbound(events: Iterable[Event]) -> list[Event]:
    return [e for e in _personal(events) if e.direction == "inbound"]


def business_seconds(start: datetime, end: datetime, skip_weekends: bool = True) -> float:
    """Elapsed seconds, optionally ignoring Saturdays and Sundays (§4 edge 10)."""
    if end <= start:
        return 0.0
    if not skip_weekends:
        return (end - start).total_seconds()
    total = 0.0
    cursor = start
    while cursor < end:
        midnight = (cursor + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        chunk_end = min(midnight, end)
        if cursor.weekday() < 5:
            total += (chunk_end - cursor).total_seconds()
        cursor = chunk_end
    return total


def _skip_weekends(config: dict) -> bool:
    return bool(config["nudge_policy"]["skip_weekends"])


# --------------------------------------------------------------------------
# candidate baselines
# --------------------------------------------------------------------------

def reply_latencies_hours(events: Sequence[Event], as_of: datetime, config: dict) -> list[float]:
    """Business hours between each personal outbound and the candidate's reply."""
    pending: Event | None = None
    latencies: list[float] = []
    for message in _personal(point_in_time(events, as_of)):
        if message.direction == "outbound":
            if pending is None:
                pending = message  # the first ask is what the candidate replies to
        elif pending is not None:
            latencies.append(business_seconds(pending.ts, message.ts, _skip_weekends(config)) / 3600)
            pending = None
    return latencies


def is_cold_start(events: Sequence[Event], as_of: datetime, config: dict) -> bool:
    """§4 edge 9: fewer than 2 inbound messages is too thin to judge."""
    return len(_inbound(point_in_time(events, as_of))) < 2


def median_reply_latency_hours(events: Sequence[Event], as_of: datetime, config: dict) -> float:
    """The candidate's own baseline, or the cohort median when they're cold-start."""
    latencies = reply_latencies_hours(events, as_of, config)
    if is_cold_start(events, as_of, config) or not latencies:
        return float(config["cold_start"]["use_cohort_median_latency_hours"])
    return max(median(latencies), 0.25)  # a sub-15-minute baseline is noise, not a baseline


def open_gap_hours(events: Sequence[Event], as_of: datetime, config: dict) -> float:
    """Business hours the candidate has left the current personal outbound unanswered."""
    messages = _personal(point_in_time(events, as_of))
    if not messages or messages[-1].direction != "outbound":
        return 0.0
    unanswered = messages[-1]
    for message in reversed(messages):
        if message.direction == "inbound":
            break
        unanswered = message
    return business_seconds(unanswered.ts, as_of, _skip_weekends(config)) / 3600


def current_stage(events: Sequence[Event], as_of: datetime) -> tuple[str | None, datetime | None]:
    """Stage as of D, derived from stage_change events - never from `current_stage`.

    The file's `current_stage` field is a fact about *now*; reading it while scoring
    a past date would leak the future (rule 0.7).
    """
    changes = [e for e in point_in_time(events, as_of) if e.type == "stage_change"]
    if not changes:
        return None, None
    return changes[-1].stage, changes[-1].ts


def stage_dwell_medians(all_events: Iterable[Sequence[Event]], as_of: datetime) -> dict[str, float]:
    """Median days spent in each stage across the dataset, using only events <= D."""
    spans: dict[str, list[float]] = {}
    for events in all_events:
        changes = [e for e in point_in_time(events, as_of) if e.type == "stage_change"]
        for current, following in zip(changes, changes[1:]):
            if current.stage is None:
                continue
            spans.setdefault(current.stage, []).append((following.ts - current.ts).total_seconds() / 86400)
    return {stage: max(median(values), 0.5) for stage, values in spans.items() if values}


# --------------------------------------------------------------------------
# the signals
# --------------------------------------------------------------------------

def ball_in_court(events: Sequence[Event], as_of: datetime, config: dict) -> str:
    """Whose turn is it? Last unanswered personal outbound -> candidate's court (§3.1)."""
    messages = _personal(point_in_time(events, as_of))
    if not messages:
        return "company"
    return "candidate" if messages[-1].direction == "outbound" else "company"


def days_since_inbound_norm(
    events: Sequence[Event],
    as_of: datetime,
    config: dict,
    sibling_inbound: Sequence[datetime] = (),
) -> float:
    """Business days quiet, divided by the candidate's own median reply latency."""
    inbound = _inbound(point_in_time(events, as_of))
    candidates = [e.ts for e in inbound] + [ts for ts in sibling_inbound if ts <= as_of]
    if not candidates:
        return 0.0  # never engaged: nothing has cooled (§4 edges 8, 19)
    quiet_days = business_seconds(max(candidates), as_of, _skip_weekends(config)) / 86400
    baseline_days = median_reply_latency_hours(events, as_of, config) / 24
    return quiet_days / baseline_days


def reply_latency_trend(events: Sequence[Event], as_of: datetime, config: dict) -> float:
    """Ratio of the latest reply gap to the candidate's median (>1 = slowing).

    "Latest" includes the currently open, unanswered gap - a reply that hasn't
    arrived yet is the strongest latency evidence there is, and it is what §2.2's
    example detail ("median reply 4h -> last reply 13h -> latest 41h") describes.
    """
    latencies = reply_latencies_hours(events, as_of, config)
    latest = max(latencies[-1] if latencies else 0.0, open_gap_hours(events, as_of, config))
    if latest <= 0:
        return 0.0
    return latest / median_reply_latency_hours(events, as_of, config)


def stage_dwell_ratio(
    events: Sequence[Event],
    as_of: datetime,
    config: dict,
    dwell_medians: dict[str, float] | None = None,
) -> float:
    """Days in the current stage over the cohort's median dwell for that stage."""
    stage, since = current_stage(events, as_of)
    if stage is None or since is None or stage in TERMINAL_STAGES:
        return 0.0
    cohort_median = (dwell_medians or {}).get(stage)
    if not cohort_median:
        return 0.0  # no cohort evidence yet -> the signal stays quiet
    return ((as_of - since).total_seconds() / 86400) / cohort_median


def message_length_trend(events: Sequence[Event], as_of: datetime, config: dict) -> float:
    """Mean length of the last 2 inbound messages over the first 2 (shrinking = cooling).

    Exactly §3.1's definition, windows included. With only two inbound messages the
    windows overlap and the ratio is a tautological 1.0 - the signal stays quiet on
    thin evidence, which is what keeps a lone "ok" out of red (§4 edge 11).
    """
    inbound = _inbound(point_in_time(events, as_of))
    if len(inbound) < 2:
        return 1.0  # nothing to compare: "normal"
    first = [len(e.text or "") for e in inbound[:2]]
    last = [len(e.text or "") for e in inbound[-2:]]
    opening = sum(first) / len(first)
    if opening <= 0:
        return 1.0
    return (sum(last) / len(last)) / opening


def interview_noshow(events: Sequence[Event], as_of: datetime, config: dict) -> float:
    """1 if any interview event has `outcome: "no_show"` (§3.1)."""
    return 1.0 if any(
        e.type == "interview" and e.outcome == "no_show" for e in point_in_time(events, as_of)
    ) else 0.0


def snoozed_until(
    events: Sequence[Event],
    as_of: datetime,
    snooze_hints: dict[int, "date"] | None = None,
) -> datetime | None:
    """§4 edge 1: suppress scoring until the candidate's stated date + 2 days.

    The hints come from the LLM sentiment pass (sentiment.py extracts the date);
    turning a hint into a suppression window is pure arithmetic, so it lives here.

    Only the candidate's *latest* inbound counts: if they said "back on the 20th" and
    then wrote again, the newer message is the current state of play. Point-in-time by
    construction (rule 0.7).
    """
    if not snooze_hints:
        return None
    inbound = _inbound(point_in_time(events, as_of))
    if not inbound:
        return None
    hint = snooze_hints.get(inbound[-1].id)
    if hint is None:
        return None
    return datetime.combine(hint + timedelta(days=SNOOZE_GRACE_DAYS), time.min, tzinfo=timezone.utc)


def nudges_sent(events: Sequence[Event], as_of: datetime, config: dict) -> int:
    """How many unanswered personal outbounds are stacked up right now (§4 edge 15).

    The event schema (§2.1) has no "nudge" type, so a nudge is what a nudge looks
    like in the data: a personal outbound the candidate never answered. Anything
    before their last reply was answered and doesn't count against the cap.
    """
    messages = _personal(point_in_time(events, as_of))
    count = 0
    for message in reversed(messages):
        if message.direction == "inbound":
            break
        count += 1
    return count


def last_outbound_ts(events: Sequence[Event], as_of: datetime) -> datetime | None:
    """When we last personally contacted them - the clock for min_days_between_nudges."""
    outbound = [e for e in _personal(point_in_time(events, as_of)) if e.direction == "outbound"]
    return outbound[-1].ts if outbound else None


def has_withdrawn(events: Sequence[Event], as_of: datetime, config: dict) -> bool:
    """§4 edge 2: a withdrawal is an answer, not a ghost."""
    return any(e.type == "withdrawal" for e in point_in_time(events, as_of))


def last_sentiment(
    events: Sequence[Event],
    as_of: datetime,
    config: dict,
    sentiment_risk: dict[int, float] | None = None,
) -> float | None:
    """Risk carried by the candidate's most recent inbound message (§3.2).

    The values are computed in sentiment.py and passed in - this file never calls an
    LLM (rule 0.4). Returns None when there is no judgement to read, which keeps the
    signal out of the score's denominator rather than silently scoring it as 0 (an
    unavailable signal and a calm one are not the same thing).

    Reads the last inbound *as of D*, so replaying an earlier day uses the sentiment
    of the message that was current then (rule 0.7).
    """
    if not sentiment_risk:
        return None
    inbound = _inbound(point_in_time(events, as_of))
    if not inbound:
        return None
    return sentiment_risk.get(inbound[-1].id)
