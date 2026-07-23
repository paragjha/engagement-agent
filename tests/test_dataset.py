"""Phase 1 acceptance: distribution, the label rule, and the lookalike trap."""

import json
from collections import Counter
from datetime import timedelta

import pytest

from ea.generate import (
    GOLD_LABELS_PATH,
    NOW,
    PIPELINES_DIR,
    _last_ts,
    _parse,
    _personal_messages,
    _sorted_events,
    ball_in_court,
    build_dataset,
    build_labels,
    label_pipeline,
)


@pytest.fixture(scope="module")
def dataset():
    return build_dataset()


@pytest.fixture(scope="module")
def labels(dataset):
    return build_labels(dataset)


def test_sixty_files_across_three_jobs(dataset):
    assert len(dataset) == 60
    assert len({p["job_id"] for _, p in dataset}) == 3
    keys = [(p["candidate_id"], p["job_id"]) for _, p in dataset]
    assert len(set(keys)) == 60, "one file per candidate per job"


def test_scenario_distribution_matches_the_spec(dataset):
    """25 completers, 15 candidate-ghosts, 8 company-ghosted, 4 withdrawals, 8 hard cases."""
    counts = Counter(scenario for scenario, _ in dataset)
    bucket = Counter()
    for scenario, count in counts.items():
        if scenario.startswith("completer_"):
            bucket["completers"] += count
        elif scenario.startswith("ghost_"):
            bucket["candidate_ghosts"] += count
        elif scenario == "company_ghost":
            bucket["company_ghosted"] += count
        elif scenario == "withdrawal":
            bucket["withdrawals"] += count
        else:
            bucket["hard_cases"] += count

    assert bucket == Counter(
        completers=25, candidate_ghosts=15, company_ghosted=8, withdrawals=4, hard_cases=8
    )


def test_ghost_onset_patterns_are_varied(dataset):
    """§5 Phase 1: sudden stop, gradual slowdown, post-interview fade, no-show."""
    patterns = {scenario for scenario, _ in dataset if scenario.startswith("ghost_")}
    assert patterns == {"ghost_sudden_stop", "ghost_gradual_slowdown", "ghost_post_interview_fade", "ghost_no_show"}


def test_label_distribution(labels):
    counts = Counter(l["outcome"] for l in labels)
    assert counts["ghosted"] == 15
    assert counts["company_ghosted"] == 8
    assert counts["withdrew"] == 4
    assert counts["completed"] == 33  # 25 completers + the 8 hard cases
    assert sum(counts.values()) == 60


def test_the_lookalike_trap_exists(dataset, labels):
    """Phase 1 acceptance: >= 3 company-ghosted cases with > 14 days of silence.

    These are the cases that LOOK like candidate ghosts. If ball-in-court is ever
    dropped from the labeler, this is what catches it (§4 edge 7).
    """
    by_key = {(l["candidate_id"], l["job_id"]): l for l in labels}
    long_silence = 0
    for scenario, pipeline in dataset:
        if scenario != "company_ghost":
            continue
        label = by_key[(pipeline["candidate_id"], pipeline["job_id"])]
        assert label["outcome"] == "company_ghosted"
        silence_days = (NOW - _last_ts(pipeline["events"])).total_seconds() / 86400
        if silence_days > 14:
            long_silence += 1
    assert long_silence >= 3


def test_company_ghosts_are_never_candidate_ghosts(dataset):
    """The single most important correctness test in the project (§4 edge 7)."""
    for scenario, pipeline in dataset:
        if scenario == "company_ghost":
            assert ball_in_court(pipeline["events"]) == "company"
            assert label_pipeline(pipeline)["outcome"] != "ghosted"


def test_candidate_ghosts_satisfy_the_frozen_rule(dataset, labels):
    """§2.3: last event = unanswered personal outbound, >= 14 days silence, no withdrawal."""
    by_key = {(l["candidate_id"], l["job_id"]): l for l in labels}
    for scenario, pipeline in dataset:
        if not scenario.startswith("ghost_"):
            continue
        events = _sorted_events(pipeline["events"])
        assert events[-1]["type"] == "message"
        assert events[-1]["direction"] == "outbound" and events[-1]["kind"] == "personal"
        assert ball_in_court(events) == "candidate"
        assert not any(e["type"] == "withdrawal" for e in events)

        last_inbound = [e for e in _personal_messages(events) if e["direction"] == "inbound"][-1]
        assert (NOW - _parse(last_inbound["ts"])).days >= 14

        label = by_key[(pipeline["candidate_id"], pipeline["job_id"])]
        assert label["outcome"] == "ghosted"
        assert _parse(label["ghost_onset"]) == _parse(last_inbound["ts"]) + timedelta(days=1)


def test_withdrawals_are_never_ghosts(dataset):
    """§4 edge 2: a withdrawal is an answer."""
    for scenario, pipeline in dataset:
        if scenario == "withdrawal":
            assert label_pipeline(pipeline)["outcome"] == "withdrew"


def test_hard_cases_are_present(dataset):
    scenarios = {scenario for scenario, _ in dataset}
    assert {
        "vacation_snooze", "bulk_only", "cold_start", "ok_replier",
        "weekend_gap", "dual_job_second_file", "out_of_order", "empty_events",
    } <= scenarios


def test_dual_job_candidate_has_two_files(dataset):
    """§4 edge 5: same candidate_id on two jobs."""
    counts = Counter(p["candidate_id"] for _, p in dataset)
    shared = [cid for cid, n in counts.items() if n > 1]
    assert len(shared) == 1
    jobs = {p["job_id"] for _, p in dataset if p["candidate_id"] == shared[0]}
    assert len(jobs) == 2


def test_bulk_only_candidate_was_never_personally_touched(dataset):
    """§4 edge 8: newsletters count for nothing."""
    pipeline = next(p for s, p in dataset if s == "bulk_only")
    assert _personal_messages(pipeline["events"]) == []
    assert all(e["kind"] == "bulk" for e in pipeline["events"] if e["type"] == "message")


def test_cold_start_has_one_inbound(dataset):
    """§4 edge 9: < 2 inbound messages."""
    pipeline = next(p for s, p in dataset if s == "cold_start")
    inbound = [e for e in _personal_messages(pipeline["events"]) if e["direction"] == "inbound"]
    assert len(inbound) == 1


def test_weekend_gap_reply_is_about_one_business_day(dataset):
    """§4 edge 10: Friday evening out, Monday morning back."""
    pipeline = next(p for s, p in dataset if s == "weekend_gap")
    events = _sorted_events(pipeline["events"])
    out, back = events[-2], events[-1]
    assert _parse(out["ts"]).weekday() == 4 and out["direction"] == "outbound"
    assert _parse(back["ts"]).weekday() == 0 and back["direction"] == "inbound"
    assert 2.5 < (_parse(back["ts"]) - _parse(out["ts"])).total_seconds() / 86400 < 3.5


def test_out_of_order_file_is_unsorted_and_has_an_exact_duplicate(dataset):
    """§4 edge 6: the fixture must actually be dirty."""
    pipeline = next(p for s, p in dataset if s == "out_of_order")
    raw = pipeline["events"]
    assert [e["ts"] for e in raw] != sorted(e["ts"] for e in raw)
    assert len(_sorted_events(raw)) == len(raw) - 1  # one exact duplicate removed


def test_empty_events_case_does_not_crash_the_labeler(dataset):
    """§4 edge 19."""
    pipeline = next(p for s, p in dataset if s == "empty_events")
    assert pipeline["events"] == []
    assert label_pipeline(pipeline)["outcome"] == "completed"


def test_a_do_not_contact_candidate_exists(dataset):
    """§4 edge 14 needs one in the dataset for Phase 3."""
    assert sum(1 for _, p in dataset if p["do_not_contact"]) == 1


def test_no_event_is_in_the_future(dataset):
    for _, pipeline in dataset:
        if pipeline["events"]:
            assert _last_ts(pipeline["events"]) <= NOW


def test_generation_is_deterministic():
    """§4 edge 21: seed 42 -> identical dataset."""
    assert json.dumps(build_dataset(), sort_keys=True) == json.dumps(build_dataset(), sort_keys=True)


def test_files_on_disk_match_a_fresh_generation(dataset, labels):
    """Guards against hand-edited data drifting from the generator."""
    for _, pipeline in dataset:
        path = PIPELINES_DIR / f"{pipeline['candidate_id']}__{pipeline['job_id']}.json"
        assert json.loads(path.read_text(encoding="utf-8")) == pipeline
    assert json.loads(GOLD_LABELS_PATH.read_text(encoding="utf-8")) == labels
