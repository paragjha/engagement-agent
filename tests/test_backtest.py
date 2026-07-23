"""Backtest harness behaviour and the §5 Phase 2 acceptance bar (§3.4)."""

import json
from datetime import datetime, timedelta, timezone

import pytest

from ea.backtest import format_table, metrics, naive_baseline_red, replay, run_backtest, verdict
from ea.generate import GOLD_LABELS_PATH, NOW, build_dataset
from ea.schemas import GoldLabel
from ea.score import load_config, load_pipelines

UTC = timezone.utc
PIPELINES_DIR = "data/pipelines"


@pytest.fixture(scope="module")
def config():
    return load_config()


@pytest.fixture(scope="module")
def sentiment_index():
    """The sentiment pass as `ea backtest` runs it - deterministic, offline (see conftest)."""
    from ea import sentiment
    return sentiment.judge_dataset(load_pipelines(PIPELINES_DIR))


@pytest.fixture(scope="module")
def report(config, sentiment_index):
    return run_backtest(PIPELINES_DIR, GOLD_LABELS_PATH, config, NOW, sentiment_index)


@pytest.fixture(scope="module")
def scenarios():
    return {(p["candidate_id"], p["job_id"]): s for s, p in build_dataset()}


# --- the harness ----------------------------------------------------------

def test_naive_baseline_fires_after_seven_calendar_days(config):
    pipelines = {(p.candidate_id, p.job_id): p for p in load_pipelines(PIPELINES_DIR)}
    ghost = pipelines[("cand-0026", "job-01")]
    last_inbound = max(e.ts for e in ghost.events
                       if e.type == "message" and e.direction == "inbound" and e.kind == "personal")
    assert not naive_baseline_red(ghost, last_inbound + timedelta(days=6))
    assert naive_baseline_red(ghost, last_inbound + timedelta(days=8))


def test_metrics_denominators_exclude_company_ghosts_and_withdrawals(report):
    """§4 edges 2 + 7: neither is a candidate ghost, so neither is scored."""
    assert report["engine"]["ghosts"] == 15
    assert report["engine"]["completed"] == 33
    assert report["company_ghosted_excluded"] == 8
    assert report["withdrew_excluded"] == 4


def test_metrics_arithmetic():
    labels = [
        GoldLabel(candidate_id="g1", job_id="j", outcome="ghosted", ghost_onset=datetime(2026, 6, 10, tzinfo=UTC)),
        GoldLabel(candidate_id="g2", job_id="j", outcome="ghosted", ghost_onset=datetime(2026, 6, 10, tzinfo=UTC)),
        GoldLabel(candidate_id="c1", job_id="j", outcome="completed"),
    ]
    first_red = {
        ("g1", "j"): datetime(2026, 6, 4, tzinfo=UTC),   # 6 days early
        ("g2", "j"): datetime(2026, 6, 14, tzinfo=UTC),  # 4 days late
        ("c1", "j"): datetime(2026, 6, 1, tzinfo=UTC),   # a false alarm
    }
    result = metrics(first_red, labels)
    assert result["recall@3"] == 0.5 and result["recall@5"] == 0.5 and result["recall@7"] == 0.0
    assert result["ever_flagged_rate"] == 1.0
    assert result["false_alarm_rate"] == 1.0
    assert result["median_lead_days"] == pytest.approx(1.0)  # median of +6 and -4


def test_verdict_requires_every_part_of_the_amended_bar():
    """§3.4 as amended: strictly better false alarms, no worse detection or lead."""
    engine = {"false_alarm_rate": 0.1, "ever_flagged_rate": 1.0, "median_lead_days": -5.0}
    baseline = {"false_alarm_rate": 0.9, "ever_flagged_rate": 1.0, "median_lead_days": -6.0}
    assert verdict(engine, baseline)["passes"]

    assert not verdict({**engine, "false_alarm_rate": 0.9}, baseline)["passes"]   # a tie is not a win
    assert not verdict({**engine, "ever_flagged_rate": 0.8}, baseline)["passes"]  # caught fewer ghosts
    assert not verdict({**engine, "median_lead_days": -7.0}, baseline)["passes"]  # slower to notice
    assert not verdict({**engine, "median_lead_days": None}, baseline)["passes"]  # caught nothing


def test_format_table_renders_without_a_median_lead():
    """A detector that never fires must still print, not crash."""
    engine = {"recall@3": 0.0, "recall@5": 0.0, "recall@7": 0.0, "false_alarm_rate": 0.0,
              "ever_flagged_rate": 0.0, "median_lead_days": None, "ghosts": 15, "completed": 33}
    table = format_table({"as_of": "2026-06-15", "engine": engine, "baseline": engine,
                          "baseline_rule": "r", "company_ghosted_excluded": 8,
                          "withdrew_excluded": 4, "verdict": verdict(engine, engine)})
    assert "n/a" in table and "VERDICT" in table


def test_replay_is_point_in_time(config, sentiment_index):
    """A red flag must never be dated before the evidence for it exists."""
    pipelines = load_pipelines(PIPELINES_DIR)
    labels = [GoldLabel.model_validate(l) for l in json.loads(GOLD_LABELS_PATH.read_text(encoding="utf-8"))]
    first_red = replay(pipelines, labels, config, NOW, sentiment_index)["engine"]
    by_key = {(p.candidate_id, p.job_id): p for p in pipelines}
    for key, day in first_red.items():
        first_event = min(e.ts for e in by_key[key].events)
        assert day >= first_event.replace(hour=0, minute=0, second=0, microsecond=0)


# --- §5 Phase 2 acceptance -----------------------------------------------

def test_all_ghosts_are_eventually_caught(report):
    assert report["engine"]["ever_flagged_rate"] == 1.0
    assert report["engine"]["ghosts_flagged"] == 15


def test_engine_passes_the_amended_bar(report):
    """§3.4 as amended on 2026-07-16 — the Phase 2 acceptance gate."""
    assert report["verdict"]["passes"], report["verdict"]


def test_false_alarms_beat_the_baseline_outright(report):
    """The engine's actual claim: it flags the ghosts without crying wolf."""
    assert report["engine"]["false_alarm_rate"] < report["baseline"]["false_alarm_rate"]
    assert report["engine"]["false_alarm_rate"] <= 0.05
    assert report["baseline"]["false_alarm_rate"] > 0.5


def test_no_slow_but_steady_completer_is_ever_flagged(config, scenarios, sentiment_index):
    """§5 Phase 2, verbatim: 'zero completed slow-but-steady repliers flagged red'.

    Checked across the whole replay, not just today - a completer flagged red on any
    single day of their pipeline is a false alarm a recruiter would have acted on.
    """
    pipelines = load_pipelines(PIPELINES_DIR)
    labels = [GoldLabel.model_validate(l) for l in json.loads(GOLD_LABELS_PATH.read_text(encoding="utf-8"))]
    first_red = replay(pipelines, labels, config, NOW, sentiment_index)["engine"]
    offenders = [key for key in first_red if scenarios[key] in ("completer_slow", "completer_fast")]
    assert offenders == []


def test_engine_detects_earlier_than_the_naive_rule(report):
    """Not in §3.4's bar, but the reason anyone would run this instead of a drip tool."""
    assert report["engine"]["median_lead_days"] > report["baseline"]["median_lead_days"]


def test_the_only_false_alarm_is_the_vacation_case(config, scenarios, sentiment_index):
    """The remaining false alarm needs a real model, not better arithmetic.

    §4 edge 1 detects the snooze via the LLM sentiment pass. The suite runs with no
    API key, so every judgement here is the deterministic fallback - which by design
    never guesses a date (§3.2). With a live model this candidate is suppressed; see
    test_sentiment.py::test_vacation_snooze_suppresses_the_score for that path.
    """
    pipelines = load_pipelines(PIPELINES_DIR)
    labels = [GoldLabel.model_validate(l) for l in json.loads(GOLD_LABELS_PATH.read_text(encoding="utf-8"))]
    first_red = replay(pipelines, labels, config, NOW, sentiment_index)["engine"]
    completed = {(l.candidate_id, l.job_id) for l in labels if l.outcome == "completed"}
    flagged = {scenarios[key] for key in first_red if key in completed}
    assert flagged == {"vacation_snooze"}


def test_recall_at_lead_is_still_reported_even_though_it_no_longer_gates(report):
    """§3.4 amendment: the metric stays, the gate moved.

    Both detectors read 0% because recall@lead counts only ghosts flagged red before
    their final message (ghost_onset = last inbound + 1 day, §2.3). Silence-based
    signals cannot score on it by construction. This test pins the honest 0% so that
    a future dataset with genuinely telegraphing ghosts shows up as a change here.
    """
    for n in (3, 5, 7):
        assert report["engine"][f"recall@{n}"] == 0.0
        assert report["baseline"][f"recall@{n}"] == 0.0
    assert report["engine"]["median_lead_days"] < 0  # nobody is caught before they go quiet
