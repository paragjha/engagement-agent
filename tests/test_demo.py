"""The demo cast (PLAN.md Phase 5).

Phase 5 is "no code risk", but the demo reads from generated data and the script names
specific people. If the generator ever shifts, these fail here rather than in front of
an audience.
"""

import json
import re
import sys
from pathlib import Path

import pytest

from ea import nudge, sentiment
from ea.generate import NOW
from ea.report import build_view
from ea.schemas import GoldLabel
from ea.score import load_config, load_pipelines, score_all

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO = REPO_ROOT / "demo"
sys.path.insert(0, str(DEMO))

import curate  # noqa: E402


@pytest.fixture(scope="module")
def config():
    return load_config()


@pytest.fixture(scope="module")
def pipelines():
    return load_pipelines(DEMO / "pipelines")


@pytest.fixture(scope="module")
def view(pipelines, config):
    """The demo dashboard exactly as `ea report demo/pipelines` builds it."""
    index = sentiment.judge_dataset(pipelines)
    scores = score_all(pipelines, NOW, config, index)
    drafts = nudge.draft_queue(pipelines, scores, config, NOW)
    return build_view(pipelines, scores, config, NOW, drafts=drafts,
                      sentiment_index=index, with_sparklines=False)


@pytest.fixture(scope="module")
def names(pipelines):
    return {p.candidate_id: nudge.first_name(p) for p in pipelines}


# --- the cast -------------------------------------------------------------

def test_the_cast_is_fifteen_candidates(pipelines):
    """§5 Phase 5: 'curated 15-candidate subset'."""
    assert len(pipelines) == 15
    assert len(curate.CAST) == 15


def test_the_cast_composition_matches_the_brief():
    """3 glowing red, 1 vacation snooze, 2 waiting on YOU, rest green."""
    roles = [role for _, _, role, _ in curate.CAST]
    assert roles.count("red") == 3
    assert roles.count("snooze") == 1
    assert roles.count("waiting") == 2
    assert roles.count("green") == 9


def test_curate_rejects_a_cast_that_drifted(monkeypatch):
    """The self-check that keeps the demo honest when the generator moves."""
    monkeypatch.setattr(curate, "CAST", [("cand-0031", "completer_fast", "green", "wrong")])
    with pytest.raises(SystemExit, match="cast drift"):
        curate.curate()


def test_curate_rejects_a_name_collision(monkeypatch):
    """cand-0004 and cand-0034 are both Devon - two on one screen ruins the script."""
    monkeypatch.setattr(curate, "CAST", [
        ("cand-0034", "ghost_post_interview_fade", "red", "Devon the ghost"),
        ("cand-0004", "completer_fast", "green", "Devon the completer"),
    ])
    with pytest.raises(SystemExit, match="name collision"):
        curate.curate()


def test_curate_rejects_an_ambiguous_candidate(monkeypatch):
    """cand-0001 has two pipeline files (§4 edge 5), so casting it would show an
    arbitrary one. Keying the gold set by candidate_id alone hid this."""
    monkeypatch.setattr(curate, "CAST", [("cand-0001", "completer_fast", "green", "Sarah")])
    with pytest.raises(SystemExit, match="ambiguous"):
        curate.curate()


def test_every_cast_member_has_a_unique_first_name(names):
    """The script says "click Sarah". There must be exactly one Sarah."""
    assert len(set(names.values())) == len(names)


# --- the stories the script tells ----------------------------------------

def test_sarah_is_the_cooling_curve_and_she_escalates(view, names):
    """0:15-0:50 of the script: Sarah's timeline, her curve, and the nudge cap."""
    sarah = next(k for k, v in names.items() if v == "Sarah")
    assert sarah == "cand-0031"
    row = next(r for r in view["queue"] if r["candidate_id"] == sarah)
    assert row["band"] == "red"
    assert row["score"] >= 80, "the script calls her a glowing red"
    # §4 edge 15: chased three times already, so the fourth is refused in code.
    assert row["recommended_action"] == "escalate"
    assert row["blocked_reason"] == "nudge_cap_reached"


def test_jonah_carries_a_real_draft(view, names):
    """0:50-1:10: the one-click nudge needs an actual draft, not a blocked row."""
    jonah = next(k for k, v in names.items() if v == "Jonah")
    row = next(r for r in view["queue"] if r["candidate_id"] == jonah)
    assert row["recommended_action"] == "nudge"
    assert row["draft"] and row["draft"]["body"].strip()
    assert row["draft"]["source"] in ("llm", "template")


def test_the_three_reds_tell_three_different_stories():
    """A demo where all three reds are the same pattern proves nothing."""
    scenarios = {expected for _, expected, role, _ in curate.CAST if role == "red"}
    assert len(scenarios) == 3


def test_two_candidates_are_waiting_on_you(view, names):
    """1:10-1:30: the headline moment (§4 edge 3)."""
    assert len(view["waiting"]) == 2
    assert {names[r["candidate_id"]] for r in view["waiting"]} == {"Ivan", "Grace"}
    for row in view["waiting"]:
        assert row["days_waiting"] > 20, "the script says 'over a month'"
    queue_ids = {r["candidate_id"] for r in view["queue"]}
    assert not queue_ids & {r["candidate_id"] for r in view["waiting"]}


def test_nine_candidates_are_green_and_stay_quiet(view):
    assert view["summary"]["healthy"] == 9


def test_the_slow_but_steady_completers_are_never_flagged(view, names):
    """The script's best counter-example to a fixed 7-day rule."""
    slow = [c for c, expected, _, _ in curate.CAST if expected == "completer_slow"]
    assert len(slow) == 6
    flagged = {r["candidate_id"] for r in view["queue"]}
    assert not set(slow) & flagged


def test_iris_needs_a_live_model_and_the_script_says_so(view, names):
    """§4 edge 1: the snooze is an LLM job, so without a key she is a false alarm.

    The suite runs with no API key (see conftest), which is exactly the state a demo
    laptop is in by default. Pin the honest behaviour rather than pretend.
    """
    iris = next(k for k, v in names.items() if v == "Iris")
    assert iris == "cand-0053"
    row = next(r for r in view["queue"] if r["candidate_id"] == iris)
    assert row["band"] == "red", "without a key she reads red - the script must admit it"

    script = (DEMO / "DEMO_SCRIPT.md").read_text(encoding="utf-8")
    assert "Iris problem" in script
    assert "GEMINI_API_KEY" in script


# --- the artefacts --------------------------------------------------------

def test_demo_labels_cover_exactly_the_cast(pipelines):
    labels = [GoldLabel.model_validate(l)
              for l in json.loads((DEMO / "gold_labels.json").read_text(encoding="utf-8"))]
    assert {l.candidate_id for l in labels} == {p.candidate_id for p in pipelines}
    outcomes = [l.outcome for l in labels]
    assert outcomes.count("ghosted") == 3
    assert outcomes.count("company_ghosted") == 2
    assert outcomes.count("completed") == 10  # 9 green + the vacation case


def test_the_demo_subset_catches_its_ghosts_without_crying_wolf(config, pipelines):
    """True of what is on screen: 3 of 3 caught, and far quieter than the naive rule.

    Note what is NOT asserted: `verdict.passes`. The §3.4 bar is a release gate measured
    on the gold set; on 3 ghosts the median-lead comparison swings on one candidate and
    says nothing about the engine. That is why `ea report` takes --backtest-dir and the
    demo badge cites the full 60.
    """
    from ea.backtest import run_backtest
    report = run_backtest(DEMO / "pipelines", DEMO / "gold_labels.json", config, NOW,
                          sentiment.judge_dataset(pipelines))
    assert report["engine"]["ghosts_flagged"] == 3
    assert report["engine"]["false_alarm_rate"] < report["baseline"]["false_alarm_rate"]
    assert report["baseline"]["false_alarm_rate"] == 1.0, "the naive rule flags every completer"


def test_the_pitch_marks_the_unsourced_stats_as_unsourced():
    """The three drop-off figures come from the brief, not from anything measured.

    A pitch that presents them as findings is a pitch that dies on the first "says who?".
    """
    pitch = (DEMO / "PITCH_NOTES.md").read_text(encoding="utf-8")
    for claim in ("32%", "27%", "72%"):
        assert claim in pitch
    assert pitch.count("needs source") >= 3
    assert "needs citations" in pitch or "need citations" in pitch


def test_the_pitch_numbers_match_the_backtest(config):
    """Nothing in the pitch is allowed to be a number the code cannot reproduce."""
    from ea.backtest import run_backtest
    from ea.generate import GOLD_LABELS_PATH
    full = load_pipelines(REPO_ROOT / "data" / "pipelines")
    report = run_backtest(REPO_ROOT / "data" / "pipelines", GOLD_LABELS_PATH, config, NOW,
                          sentiment.judge_dataset(full))
    pitch = (DEMO / "PITCH_NOTES.md").read_text(encoding="utf-8")

    engine, baseline = report["engine"], report["baseline"]
    assert f"{engine['ghosts_flagged']} / {engine['ghosts']}" in pitch
    assert f"{engine['false_alarm_rate'] * 100:.0f}%" in pitch
    assert f"{baseline['false_alarm_rate'] * 100:.0f}%" in pitch
    assert f"{engine['median_lead_days']:.1f}d" in pitch
    assert f"{engine['completed_flagged']} of {engine['completed']}" in pitch
    assert f"{baseline['completed_flagged']} of {baseline['completed']}" in pitch


def test_the_demo_readme_lists_the_whole_cast(names):
    readme = (DEMO / "README_DEMO.md").read_text(encoding="utf-8")
    for candidate_id, name in names.items():
        assert candidate_id in readme, candidate_id
        assert name in readme, name
