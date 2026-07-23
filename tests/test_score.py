"""Scoring behaviour and the §4 edge-case fixtures, incl. the leakage test (edge 18)."""

from datetime import datetime, timedelta, timezone

import pytest

from ea import signals
from ea.generate import NOW, build_dataset
from ea.schemas import Event, Score
from ea.score import load_config, load_pipelines, score_all, score_pipeline

UTC = timezone.utc
PIPELINES_DIR = "data/pipelines"


@pytest.fixture(scope="module")
def config():
    return load_config()


@pytest.fixture(scope="module")
def pipelines():
    return load_pipelines(PIPELINES_DIR)


@pytest.fixture(scope="module")
def scenarios():
    """(candidate_id, job_id) -> scenario name, straight from the generator."""
    return {(p["candidate_id"], p["job_id"]): s for s, p in build_dataset()}


@pytest.fixture(scope="module")
def sentiment_index(pipelines):
    """The sentiment pass exactly as `ea score` runs it.

    conftest strips the API keys, so every judgement takes the deterministic fallback
    (§3.2) and no test ever touches the network. Tests must exercise the pipeline the
    product actually runs: `last_sentiment` is in the denominator in production, and
    scoring without it runs ~11% hot.
    """
    from ea import sentiment
    return sentiment.judge_dataset(pipelines)


@pytest.fixture(scope="module")
def scores(pipelines, config, sentiment_index):
    return {(s["candidate_id"], s["job_id"]): s
            for s in score_all(pipelines, NOW, config, sentiment_index)}


def _of(scores, scenarios, name):
    return [s for key, s in scores.items() if scenarios[key] == name]


# --- rule 0.7 / §4 edge 18: the leakage test ------------------------------

def test_appending_a_future_event_cannot_change_a_score(pipelines, config, sentiment_index):
    """§4 edge 18, the test that keeps every other number honest.

    Scoring at D with an artificially appended future event must produce the
    identical score. Runs over the whole gold set, not one fixture, and with the
    sentiment pass live: the future message carries a maximal-risk judgement and a
    snooze hint, so anything that reads "the latest inbound" without checking the
    date will fail here.
    """
    as_of = datetime(2026, 5, 20, tzinfo=UTC)
    dwell = signals.stage_dwell_medians([p.events for p in pipelines], as_of)

    for pipeline in pipelines:
        bundle = sentiment_index[(pipeline.candidate_id, pipeline.job_id)]
        risk, snooze = dict(bundle["risk"]), dict(bundle["snooze"])
        before = score_pipeline(pipeline, as_of, config, dwell, sentiment_risk=risk,
                                snoozed_until=signals.snoozed_until(pipeline.events, as_of, snooze))

        future_id = max((e.id for e in pipeline.events), default=0) + 1
        future = Event(
            id=future_id,
            ts=as_of + timedelta(days=5),
            type="message", direction="inbound", channel="email", kind="personal",
            text="Surprise! I am very much still here and extremely engaged.",
        )
        risk[future_id] = 1.0                      # the future message reads as maximum risk
        snooze[future_id] = (as_of + timedelta(days=30)).date()  # and claims a snooze
        tampered = pipeline.model_copy(update={"events": list(pipeline.events) + [future]})

        after = score_pipeline(tampered, as_of, config, dwell, sentiment_risk=risk,
                               snoozed_until=signals.snoozed_until(tampered.events, as_of, snooze))
        assert after == before, pipeline.candidate_id


def test_a_future_stage_change_cannot_change_a_score(pipelines, config):
    """The same, for the signal most likely to sneak a peek at `current_stage`."""
    as_of = datetime(2026, 5, 20, tzinfo=UTC)
    dwell = signals.stage_dwell_medians([p.events for p in pipelines], as_of)
    pipeline = next(p for p in pipelines if p.events)
    before = score_pipeline(pipeline, as_of, config, dwell)
    future = Event(id=max(e.id for e in pipeline.events) + 1, ts=as_of + timedelta(days=3),
                   type="stage_change", stage="hired")
    tampered = pipeline.model_copy(update={"events": list(pipeline.events) + [future]})
    assert score_pipeline(tampered, as_of, config, dwell) == before


# --- rule 0.6 + §2.2 contract ---------------------------------------------

def test_every_score_validates_and_carries_reasons(scores):
    """Rule 0.6: a score without reasons is a bug."""
    for score in scores.values():
        Score.model_validate(score)
        assert score["reasons"], score["candidate_id"]
        for reason in score["reasons"]:
            assert reason["detail"].strip()


def test_scores_are_deterministic(pipelines, config, sentiment_index):
    """§4 edge 21."""
    assert (score_all(pipelines, NOW, config, sentiment_index)
            == score_all(pipelines, NOW, config, sentiment_index))


def test_one_ok_reply_sits_just_under_red(scores, scenarios):
    """§4 edge 11, with the margin made explicit.

    This candidate has been quiet 6.4 business days against a 4-hour baseline, which
    is structurally what a ghost looks like at day 6 - their `completed` label comes
    from §2.3's 14-day threshold, not from behaving differently. So the engine parks
    them at the top of amber rather than pretending to be sure. If a weight change
    ever pushes this over 70, that is a real decision to make, not a rounding error.
    """
    score = _of(scores, scenarios, "ok_replier")[0]
    assert 60 <= score["score"] <= 69


# --- §4 attribution fixtures ----------------------------------------------

def test_company_ghosts_are_never_flagged(scores, scenarios):
    """§4 edges 4 + 7: ball in the company's court -> capped green, never nudged."""
    company_ghosts = _of(scores, scenarios, "company_ghost")
    assert len(company_ghosts) == 8
    for score in company_ghosts:
        assert score["ball_in_court"] == "company"
        assert score["band"] == "green"
        assert score["recommended_action"] == "none"
        assert any(r["signal"] == "ball_in_court" for r in score["reasons"])


def test_ball_in_company_court_caps_even_a_hot_candidate(pipelines, config):
    """§4 edge 4: candidate replied last, 10 days pass -> NOT flagged."""
    hot = next(p for p in pipelines if p.candidate_id == "cand-0041")
    score = score_pipeline(hot, NOW, config, {"screen": 0.5, "interview_1": 0.5})
    assert score["band"] == "green" and score["ball_in_court"] == "company"


def test_withdrawals_are_excluded_from_the_queue(scores, scenarios):
    """§4 edge 2: that's not ghosting, that's an answer."""
    for score in _of(scores, scenarios, "withdrawal"):
        assert score["band"] == "green"
        assert score["recommended_action"] == "none"
        assert any(r["signal"] == "withdrawn" for r in score["reasons"])


def test_do_not_contact_is_enforced_in_code(scores, scenarios, pipelines):
    """§4 edge 14: hard-checked, not left to a prompt."""
    flagged = [s for key, s in scores.items()
               if next(p for p in pipelines if (p.candidate_id, p.job_id) == key).do_not_contact]
    assert len(flagged) == 1
    for score in flagged:
        assert score["recommended_action"] == "do_not_contact"
        assert score["band"] == "red"  # still visible as at-risk, just never contacted


# --- §4 signal fixtures ---------------------------------------------------

def test_bulk_only_candidate_is_not_touched(scores, scenarios):
    """§4 edge 8: a candidate who only got newsletters is not 'touched'."""
    score = _of(scores, scenarios, "bulk_only")[0]
    assert score["status"] == "insufficient_data"
    assert score["band"] == "green"
    assert score["score"] == 0


def test_cold_start_is_capped_at_amber(scores, scenarios):
    """§4 edge 9: never red on thin evidence."""
    score = _of(scores, scenarios, "cold_start")[0]
    assert score["band"] in ("green", "amber")
    assert score["score"] <= 69
    assert any(r["signal"] == "cold_start" for r in score["reasons"])


def test_one_ok_reply_does_not_make_a_red(scores, scenarios):
    """§4 edge 11: the fixture asserts band <= amber."""
    score = _of(scores, scenarios, "ok_replier")[0]
    assert score["band"] in ("green", "amber")


def test_weekend_gap_is_about_one_business_day(scores, scenarios):
    """§4 edge 10: Friday evening out, Monday morning back -> green."""
    score = _of(scores, scenarios, "weekend_gap")[0]
    assert score["band"] == "green"


def test_out_of_order_file_scores_like_a_clean_one(pipelines, config, scenarios):
    """§4 edge 6: sorting and deduping happen before any math."""
    key = next(k for k, s in scenarios.items() if s == "out_of_order")
    messy = next(p for p in pipelines if (p.candidate_id, p.job_id) == key)
    clean = messy.model_copy(update={"events": signals.point_in_time(messy.events, NOW)})
    assert score_pipeline(messy, NOW, config, {}) == score_pipeline(clean, NOW, config, {})


def test_empty_events_is_green_and_does_not_crash(scores, scenarios):
    """§4 edge 19."""
    score = _of(scores, scenarios, "empty_events")[0]
    assert score["band"] == "green"
    assert score["status"] == "insufficient_data"
    assert score["reasons"][0]["signal"] == "insufficient_data"


def test_dual_job_file_is_not_flagged_red(scores, scenarios):
    """§4 edge 5: the candidate is active on their other file."""
    score = _of(scores, scenarios, "dual_job_second_file")[0]
    assert score["band"] != "red"


# --- the headline behaviours ---------------------------------------------

def test_every_candidate_ghost_is_flagged_red(scores, scenarios):
    ghosts = [s for key, s in scores.items() if scenarios[key].startswith("ghost_")]
    assert len(ghosts) == 15
    assert all(s["band"] == "red" for s in ghosts)


def test_no_completer_is_flagged_red_today(scores, scenarios):
    """Including the slow-but-steady ones - they reply in their own time, not late."""
    for score in _of(scores, scenarios, "completer_slow") + _of(scores, scenarios, "completer_fast"):
        assert score["band"] == "green", score["candidate_id"]


def test_a_red_score_explains_itself(scores, scenarios):
    """The product's whole pitch: 'flagged because reply latency tripled'."""
    ghost = next(s for key, s in scores.items() if scenarios[key].startswith("ghost_"))
    fired = {r["signal"] for r in ghost["reasons"]}
    assert "days_since_inbound_norm" in fired
    assert all(any(ch.isdigit() for ch in r["detail"]) for r in ghost["reasons"])
