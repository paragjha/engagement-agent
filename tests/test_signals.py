"""Unit tests for the deterministic signals (PLAN.md §3.1)."""

from datetime import datetime, timedelta, timezone

import pytest

from ea import signals
from ea.score import load_config
from ea.schemas import Event, Pipeline

UTC = timezone.utc


@pytest.fixture(scope="module")
def config():
    return load_config()


def _events(*specs) -> list[Event]:
    out = []
    for i, (ts, kind, *rest) in enumerate(specs, start=1):
        if kind == "msg":
            direction, text = rest[0], rest[1]
            message_kind = rest[2] if len(rest) > 2 else "personal"
            out.append(Event(id=i, ts=ts, type="message", direction=direction,
                             channel="email", kind=message_kind, text=text))
        elif kind == "stage":
            out.append(Event(id=i, ts=ts, type="stage_change", stage=rest[0]))
        elif kind == "interview":
            out.append(Event(id=i, ts=ts, type="interview", stage="interview_1", outcome=rest[0]))
        elif kind == "withdrawal":
            out.append(Event(id=i, ts=ts, type="withdrawal", stage="screen", outcome="candidate_withdrew"))
    return out


def _dt(spec: str) -> datetime:
    return datetime.fromisoformat(spec).replace(tzinfo=UTC)


# --- business time (§4 edge 10) -------------------------------------------

def test_business_seconds_skips_the_weekend():
    """Friday 18:30 -> Monday 08:40 is about 14 business hours, not 62."""
    friday = _dt("2026-06-05T18:30:00")   # a Friday
    monday = _dt("2026-06-08T08:40:00")
    assert friday.weekday() == 4 and monday.weekday() == 0
    hours = signals.business_seconds(friday, monday) / 3600
    assert 14 < hours < 15
    assert signals.business_seconds(friday, monday, skip_weekends=False) / 3600 > 62


def test_business_seconds_is_zero_for_reversed_or_equal_bounds():
    a, b = _dt("2026-06-05T10:00:00"), _dt("2026-06-04T10:00:00")
    assert signals.business_seconds(a, b) == 0.0
    assert signals.business_seconds(a, a) == 0.0


# --- point-in-time (rule 0.7, §4 edge 6) ----------------------------------

def test_point_in_time_filters_sorts_and_dedupes():
    events = _events(
        ("2026-06-03T10:00:00Z", "stage", "screen"),
        ("2026-06-01T10:00:00Z", "stage", "sourced"),
        ("2026-06-20T10:00:00Z", "stage", "interview_1"),  # the future
    )
    events.append(events[0].model_copy())  # an exact duplicate
    visible = signals.point_in_time(events, _dt("2026-06-10T00:00:00"))
    assert [e.stage for e in visible] == ["sourced", "screen"]


def test_data_quality_warnings_name_both_problems():
    events = _events(
        ("2026-06-03T10:00:00Z", "stage", "screen"),
        ("2026-06-01T10:00:00Z", "stage", "sourced"),
    )
    events.append(events[0].model_copy())
    warnings = signals.data_quality_warnings(events)
    assert any("duplicate" in w for w in warnings)
    assert any("out of chronological order" in w for w in warnings)


def test_current_stage_is_derived_from_events_not_the_file_field(config):
    """Reading `current_stage` while scoring a past date would leak the future."""
    pipeline = Pipeline(
        candidate_id="c", job_id="j", job_title="t",
        current_stage="hired",  # true NOW, false as of the date below
        events=_events(
            ("2026-06-01T10:00:00Z", "stage", "sourced"),
            ("2026-06-20T10:00:00Z", "stage", "hired"),
        ),
    )
    stage, since = signals.current_stage(pipeline.events, _dt("2026-06-10T00:00:00"))
    assert stage == "sourced" and since == _dt("2026-06-01T10:00:00")


# --- ball in court (§3.1, §4 edges 4, 7, 8) -------------------------------

def test_ball_is_in_candidates_court_after_an_unanswered_outbound(config):
    events = _events(
        ("2026-06-01T10:00:00Z", "msg", "outbound", "Hi there, interested?"),
    )
    assert signals.ball_in_court(events, _dt("2026-06-10T00:00:00"), config) == "candidate"


def test_ball_is_in_companys_court_when_the_candidate_replied_last(config):
    events = _events(
        ("2026-06-01T10:00:00Z", "msg", "outbound", "Hi there, interested?"),
        ("2026-06-01T12:00:00Z", "msg", "inbound", "Yes! Tell me more."),
    )
    assert signals.ball_in_court(events, _dt("2026-06-10T00:00:00"), config) == "company"


def test_bulk_mail_never_moves_the_ball(config):
    """§4 edge 8: a newsletter is not a touch."""
    events = _events(
        ("2026-06-01T10:00:00Z", "msg", "outbound", "Monthly newsletter", "bulk"),
    )
    assert signals.ball_in_court(events, _dt("2026-06-10T00:00:00"), config) == "company"


# --- baselines ------------------------------------------------------------

def test_reply_latency_uses_the_first_unanswered_ask(config):
    events = _events(
        ("2026-06-01T09:00:00Z", "msg", "outbound", "Are you free Tuesday?"),
        ("2026-06-01T11:00:00Z", "msg", "outbound", "Or Wednesday?"),
        ("2026-06-01T15:00:00Z", "msg", "inbound", "Tuesday works"),
    )
    latencies = signals.reply_latencies_hours(events, _dt("2026-06-10T00:00:00"), config)
    assert latencies == pytest.approx([6.0])  # measured from the first ask, not the nag


def test_cold_start_falls_back_to_the_cohort_median(config):
    """§4 edge 9: fewer than 2 inbound messages -> config cohort median."""
    events = _events(
        ("2026-06-01T09:00:00Z", "msg", "outbound", "Interested?"),
        ("2026-06-01T10:00:00Z", "msg", "inbound", "Maybe, send details"),
    )
    as_of = _dt("2026-06-10T00:00:00")
    assert signals.is_cold_start(events, as_of, config)
    assert signals.median_reply_latency_hours(events, as_of, config) == pytest.approx(
        config["cold_start"]["use_cohort_median_latency_hours"]
    )


# --- the signals themselves -----------------------------------------------

def test_days_since_inbound_norm_is_relative_to_the_candidates_own_pace(config):
    """The same 4-day silence means different things for different people."""
    fast = _events(
        ("2026-06-01T09:00:00Z", "msg", "outbound", "Interested?"),
        ("2026-06-01T10:00:00Z", "msg", "inbound", "Yes, very!"),
        ("2026-06-01T11:00:00Z", "msg", "outbound", "Great, when can you talk?"),
        ("2026-06-01T12:00:00Z", "msg", "inbound", "Anytime this week works"),
        ("2026-06-01T13:00:00Z", "msg", "outbound", "Tuesday 2pm?"),
    )
    slow = _events(
        ("2026-06-01T09:00:00Z", "msg", "outbound", "Interested?"),
        ("2026-06-03T09:00:00Z", "msg", "inbound", "Yes, very!"),
        ("2026-06-03T10:00:00Z", "msg", "outbound", "Great, when can you talk?"),
        ("2026-06-05T10:00:00Z", "msg", "inbound", "Anytime this week works"),
        ("2026-06-05T11:00:00Z", "msg", "outbound", "Tuesday 2pm?"),
    )
    as_of = _dt("2026-06-09T09:00:00")
    assert signals.days_since_inbound_norm(fast, as_of, config) > 20   # 200x their pace
    assert signals.days_since_inbound_norm(slow, as_of, config) < 3    # normal for them


def test_sibling_inbound_counts_as_engagement(config):
    """§4 edge 5: activity on the candidate's other job counts here too."""
    events = _events(
        ("2026-06-01T09:00:00Z", "msg", "outbound", "Interested in this second role?"),
        ("2026-06-01T10:00:00Z", "msg", "inbound", "Let me focus on the first one"),
        ("2026-06-02T10:00:00Z", "msg", "outbound", "No rush at all"),
    )
    as_of = _dt("2026-06-12T09:00:00")
    alone = signals.days_since_inbound_norm(events, as_of, config)
    with_sibling = signals.days_since_inbound_norm(
        events, as_of, config, sibling_inbound=[_dt("2026-06-11T09:00:00")]
    )
    assert with_sibling < alone


def test_sibling_inbound_from_the_future_is_ignored(config):
    """Rule 0.7 applies to sibling files too."""
    events = _events(
        ("2026-06-01T09:00:00Z", "msg", "outbound", "Interested?"),
        ("2026-06-01T10:00:00Z", "msg", "inbound", "Yes"),
        ("2026-06-02T10:00:00Z", "msg", "outbound", "When can you talk?"),
    )
    as_of = _dt("2026-06-12T09:00:00")
    assert signals.days_since_inbound_norm(events, as_of, config, [_dt("2026-06-30T09:00:00")]) == (
        signals.days_since_inbound_norm(events, as_of, config)
    )


def test_message_length_trend_needs_more_than_two_replies(config):
    """§3.1's windows overlap on thin evidence, so the signal stays quiet (§4 edge 11)."""
    two = _events(
        ("2026-06-01T09:00:00Z", "msg", "outbound", "Interested?"),
        ("2026-06-01T10:00:00Z", "msg", "inbound", "Yes I am very interested in this role, tell me more!"),
        ("2026-06-02T09:00:00Z", "msg", "outbound", "Tuesday 2pm?"),
        ("2026-06-02T10:00:00Z", "msg", "inbound", "ok"),
    )
    as_of = _dt("2026-06-03T00:00:00")
    assert signals.message_length_trend(two, as_of, config) == 1.0

    four = two + _events(
        ("2026-06-03T09:00:00Z", "msg", "outbound", "Confirming Tuesday"),
        ("2026-06-03T10:00:00Z", "msg", "inbound", "k"),
    )
    for i, event in enumerate(four, start=1):
        event.id = i
    assert signals.message_length_trend(four, _dt("2026-06-04T00:00:00"), config) < 0.2


def test_interview_noshow_fires_only_on_a_no_show(config):
    as_of = _dt("2026-06-10T00:00:00")
    completed = _events(("2026-06-01T09:00:00Z", "interview", "completed"))
    no_show = _events(("2026-06-01T09:00:00Z", "interview", "no_show"))
    assert signals.interview_noshow(completed, as_of, config) == 0.0
    assert signals.interview_noshow(no_show, as_of, config) == 1.0


def test_stage_dwell_ratio_stays_quiet_without_cohort_evidence(config):
    events = _events(("2026-06-01T09:00:00Z", "stage", "screen"))
    as_of = _dt("2026-06-30T00:00:00")
    assert signals.stage_dwell_ratio(events, as_of, config, {}) == 0.0
    assert signals.stage_dwell_ratio(events, as_of, config, {"screen": 4.0}) == pytest.approx(28.625 / 4)


def test_stage_dwell_medians_only_count_completed_spans(config):
    a = _events(
        ("2026-06-01T00:00:00Z", "stage", "sourced"),
        ("2026-06-05T00:00:00Z", "stage", "screen"),
    )
    b = _events(
        ("2026-06-01T00:00:00Z", "stage", "sourced"),
        ("2026-06-03T00:00:00Z", "stage", "screen"),
    )
    medians = signals.stage_dwell_medians([a, b], _dt("2026-06-30T00:00:00"))
    assert medians == {"sourced": pytest.approx(3.0)}  # screen never exited -> no span
