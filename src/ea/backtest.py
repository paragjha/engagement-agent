"""Point-in-time backtest harness (PLAN.md §3.4). No LLM in this file (rule 0.4).

Replays each labeled candidate day by day. At every day D the engine sees only
events with `ts <= D` (rule 0.7), and we record the first day the score turns red.
The naive rule "red if no inbound for 7 calendar days" is replayed the same way, so
the comparison is apples to apples.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import median
from typing import Sequence

from ea import signals
from ea.score import load_pipelines, score_pipeline, sibling_inbound_index
from ea.schemas import GoldLabel, Pipeline

UTC = timezone.utc

# Outcomes the backtest scores. Withdrawals are an answer (§4 edge 2) and
# company_ghosted candidates are the company's fault (§4 edge 7) - neither is a
# candidate ghost, so neither belongs in a recall or false-alarm denominator.
SCORED_OUTCOMES = ("ghosted", "completed")

LEAD_TARGETS = (3, 5, 7)
BASELINE_SILENCE_DAYS = 7


def naive_baseline_red(pipeline: Pipeline, as_of: datetime) -> bool:
    """The rule this product has to beat: red if no inbound for 7 calendar days.

    Deliberately naive - no ball-in-court, no per-candidate baseline, no bulk
    filtering. That is the point of the comparison.
    """
    visible = signals.point_in_time(pipeline.events, as_of)
    if not visible:
        return False
    inbound = [e for e in visible if e.type == "message" and e.direction == "inbound"]
    anchor = inbound[-1].ts if inbound else visible[0].ts
    return (as_of - anchor).total_seconds() / 86400 >= BASELINE_SILENCE_DAYS


def _day_grid(pipelines: Sequence[Pipeline], now: datetime) -> list[datetime]:
    starts = [p.events[0].ts for p in pipelines if p.events]
    first = min(starts).replace(hour=0, minute=0, second=0, microsecond=0)
    days = []
    cursor = first
    while cursor <= now:
        days.append(cursor)
        cursor += timedelta(days=1)
    return days


def replay(
    pipelines: Sequence[Pipeline],
    labels: Sequence[GoldLabel],
    config: dict,
    now: datetime,
    sentiment_index: dict[tuple[str, str], dict] | None = None,
) -> dict[str, dict[tuple[str, str], datetime]]:
    """Return the first red day per candidate, for the engine and for the baseline.

    `sentiment_index` is computed by the caller (cli.py) and passed in, so this file
    never calls an LLM (rule 0.4). Sentiment is judged per message, and each day D
    reads only the judgement of the last inbound at D - so it cannot leak either.
    """
    scored = {
        (l.candidate_id, l.job_id) for l in labels if l.outcome in SCORED_OUTCOMES
    }
    by_key = {(p.candidate_id, p.job_id): p for p in pipelines if (p.candidate_id, p.job_id) in scored}
    index = sibling_inbound_index(pipelines)

    engine: dict[tuple[str, str], datetime] = {}
    baseline: dict[tuple[str, str], datetime] = {}

    for day in _day_grid(pipelines, now):
        # Cohort dwell medians are themselves point-in-time: scoring day D must not
        # borrow a median that only exists because of later candidates' timelines.
        dwell_medians = signals.stage_dwell_medians([p.events for p in pipelines], day)
        for key, pipeline in by_key.items():
            if key not in engine:
                bundle = (sentiment_index or {}).get(key) or {}
                result = score_pipeline(
                    pipeline, day, config, dwell_medians,
                    [ts for job_id, ts in index.get(pipeline.candidate_id, []) if job_id != pipeline.job_id],
                    sentiment_risk=bundle.get("risk"),
                    snoozed_until=signals.snoozed_until(pipeline.events, day, bundle.get("snooze")),
                )
                if result["band"] == "red":
                    engine[key] = day
            if key not in baseline and naive_baseline_red(pipeline, day):
                baseline[key] = day
    return {"engine": engine, "baseline": baseline}


def metrics(first_red: dict[tuple[str, str], datetime], labels: Sequence[GoldLabel]) -> dict:
    """§3.4 metrics for one detector."""
    ghosts = [l for l in labels if l.outcome == "ghosted"]
    completed = [l for l in labels if l.outcome == "completed"]

    def key(label: GoldLabel) -> tuple[str, str]:
        return (label.candidate_id, label.job_id)

    leads = {
        key(g): (g.ghost_onset - first_red[key(g)]).total_seconds() / 86400
        for g in ghosts
        if key(g) in first_red
    }

    recall = {
        f"recall@{n}": (
            sum(1 for lead in leads.values() if lead >= n) / len(ghosts) if ghosts else 0.0
        )
        for n in LEAD_TARGETS
    }
    return {
        **recall,
        "ever_flagged_rate": len(leads) / len(ghosts) if ghosts else 0.0,
        "false_alarm_rate": (
            sum(1 for c in completed if key(c) in first_red) / len(completed) if completed else 0.0
        ),
        "median_lead_days": median(leads.values()) if leads else None,
        "ghosts": len(ghosts),
        "completed": len(completed),
        "ghosts_flagged": len(leads),
        "completed_flagged": sum(1 for c in completed if key(c) in first_red),
    }


def run_backtest(
    pipelines_dir: Path | str,
    labels_path: Path | str,
    config: dict,
    now: datetime,
    sentiment_index: dict[tuple[str, str], dict] | None = None,
) -> dict:
    pipelines = load_pipelines(pipelines_dir)
    labels = [GoldLabel.model_validate(l) for l in json.loads(Path(labels_path).read_text(encoding="utf-8"))]
    first_red = replay(pipelines, labels, config, now, sentiment_index)

    engine = metrics(first_red["engine"], labels)
    baseline = metrics(first_red["baseline"], labels)
    report = {
        "as_of": now.isoformat(),
        "pipelines": len(pipelines),
        "engine": engine,
        "baseline": baseline,
        "baseline_rule": f"red if no inbound for {BASELINE_SILENCE_DAYS} calendar days",
        # §4 edge 3: these are the "you are the problem" cases, excluded from the
        # candidate-ghost metrics by construction.
        "company_ghosted_excluded": sum(1 for l in labels if l.outcome == "company_ghosted"),
        "withdrew_excluded": sum(1 for l in labels if l.outcome == "withdrew"),
        "verdict": verdict(engine, baseline),
    }
    return report


def verdict(engine: dict, baseline: dict) -> dict:
    """§3.4's bar, as amended on 2026-07-16: strictly beat the baseline's false-alarm
    rate, while matching or beating it on detection rate and median lead time.

    The original bar ("beat the baseline on recall@5") is unsatisfiable - see the
    amendment note in PLAN.md §3.4. recall@lead is still reported, just not gating.
    """
    def lead_no_worse() -> bool:
        ours, theirs = engine["median_lead_days"], baseline["median_lead_days"]
        if ours is None:
            return theirs is None  # caught nothing: only acceptable if they caught nothing
        return theirs is None or ours >= theirs

    beats_alarms = engine["false_alarm_rate"] < baseline["false_alarm_rate"]
    detection_ok = engine["ever_flagged_rate"] >= baseline["ever_flagged_rate"]
    lead_ok = lead_no_worse()
    return {
        "beats_baseline_false_alarms": beats_alarms,
        "detection_no_worse": detection_ok,
        "lead_no_worse": lead_ok,
        "passes": beats_alarms and detection_ok and lead_ok,
    }


def _pct(value: float) -> str:
    return f"{value * 100:.0f}%"


def format_table(report: dict) -> str:
    engine, baseline = report["engine"], report["baseline"]
    rows = [
        ("recall@3 (red >= 3d before onset)", _pct(engine["recall@3"]), _pct(baseline["recall@3"])),
        ("recall@5 (red >= 5d before onset)", _pct(engine["recall@5"]), _pct(baseline["recall@5"])),
        ("recall@7 (red >= 7d before onset)", _pct(engine["recall@7"]), _pct(baseline["recall@7"])),
        ("ghosts ever flagged red", _pct(engine["ever_flagged_rate"]), _pct(baseline["ever_flagged_rate"])),
        ("false-alarm rate (completed flagged)", _pct(engine["false_alarm_rate"]), _pct(baseline["false_alarm_rate"])),
        (
            "median lead time on caught ghosts",
            "n/a" if engine["median_lead_days"] is None else f"{engine['median_lead_days']:+.1f}d",
            "n/a" if baseline["median_lead_days"] is None else f"{baseline['median_lead_days']:+.1f}d",
        ),
    ]
    width = max(len(r[0]) for r in rows)
    lines = [
        "",
        f"Backtest as of {report['as_of']}  |  {engine['ghosts']} ghosts, {engine['completed']} completed",
        f"baseline rule: {report['baseline_rule']}",
        f"excluded: {report['company_ghosted_excluded']} company_ghosted (§4 edge 7), "
        f"{report['withdrew_excluded']} withdrew (§4 edge 2)",
        "",
        f"{'metric'.ljust(width)} | {'engine':>8} | {'baseline':>8}",
        f"{'-' * width}-+-{'-' * 8}-+-{'-' * 8}",
    ]
    for label, a, b in rows:
        lines.append(f"{label.ljust(width)} | {a:>8} | {b:>8}")
    v = report["verdict"]
    lines += [
        "",
        f"beats baseline on false alarms: {'YES' if v['beats_baseline_false_alarms'] else 'NO'}",
        f"detection no worse:             {'YES' if v['detection_no_worse'] else 'NO'}",
        f"median lead no worse:           {'YES' if v['lead_no_worse'] else 'NO'}",
        f"VERDICT: {'PASS' if v['passes'] else 'FAIL'}",
        "",
        "recall@lead is reported, not gating (PLAN.md §3.4 amendment): it counts only ghosts",
        "flagged before their final message, which the 7-day baseline can never do either.",
        "",
    ]
    return "\n".join(lines)
