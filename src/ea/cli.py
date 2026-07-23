"""CLI entry point (PLAN.md Phase 2).

    python -m ea.cli score data/pipelines --as-of 2026-06-15
    python -m ea.cli backtest data/pipelines
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from ea import llm, nudge, sentiment
from ea.backtest import format_table, run_backtest
from ea.score import DEFAULT_CONFIG_PATH, REPO_ROOT, load_config, load_pipelines, score_all, write_scores

UTC = timezone.utc
DEFAULT_LABELS = REPO_ROOT / "data" / "gold_labels.json"
RUNS_DIR = REPO_ROOT / "runs"


def _sentiment_index(pipelines, args) -> dict | None:
    """Run the sentiment pass unless asked not to (§3.2).

    With no API key every judgement falls back deterministically and the run still
    completes - that is rule 0.5 working, not a failure.
    """
    if args.no_llm:
        return None
    llm.load_dotenv()
    if not llm.api_key():
        print(f"note: no API key for provider {llm.provider_name()!r}; "
              f"sentiment will use the deterministic fallback (§3.2)")
    index = sentiment.judge_dataset(pipelines)
    fell_back = sum(1 for b in index.values() for s in b["statuses"] if s != llm.OK)
    judged = sum(len(b["statuses"]) for b in index.values())
    if judged:
        print(f"sentiment: {judged} inbound message(s) judged, {fell_back} via deterministic fallback")
    return index


def _parse_as_of(value: str) -> datetime:
    """Accept a date or a full ISO timestamp; a bare date means 00:00:00Z that day."""
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"--as-of must be ISO-8601 (e.g. 2026-06-15): {exc}") from exc
    return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)


def _run_dir(kind: str) -> Path:
    return RUNS_DIR / f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{kind}"


def cmd_score(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    pipelines = load_pipelines(args.pipelines)
    scores = score_all(pipelines, args.as_of, config, _sentiment_index(pipelines, args))
    path = write_scores(scores, _run_dir("score"))

    ranked = sorted(scores, key=lambda s: (-s["score"], s["candidate_id"]))
    print(f"\nscored {len(scores)} candidates as of {args.as_of.date()}\n")
    print(f"{'candidate':<12} {'job':<8} {'score':>5} {'band':<6} {'action':<15} top reason")
    print("-" * 100)
    for score in ranked:
        print(f"{score['candidate_id']:<12} {score['job_id']:<8} {score['score']:>5} "
              f"{score['band']:<6} {score['recommended_action']:<15} {score['reasons'][0]['detail'][:44]}")
    counts = {band: sum(1 for s in scores if s["band"] == band) for band in ("red", "amber", "green")}
    print(f"\nred {counts['red']}  amber {counts['amber']}  green {counts['green']}")
    print(f"wrote {path}\n")
    return 0


def cmd_backtest(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    report = run_backtest(args.pipelines, args.labels, config, args.as_of,
                          _sentiment_index(load_pipelines(args.pipelines), args))
    run_dir = _run_dir("backtest")
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "backtest_report.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(format_table(report))
    print(f"wrote {path}\n")
    return 0 if report["verdict"]["passes"] else 1


def cmd_nudge(args: argparse.Namespace) -> int:
    """Draft nudges for everyone the engine says to nudge (§3.3)."""
    config = load_config(args.config)
    pipelines = load_pipelines(args.pipelines)
    scores = {(s["candidate_id"], s["job_id"]): s
              for s in score_all(pipelines, args.as_of, config, _sentiment_index(pipelines, args))}
    templates = nudge.load_templates()

    drafted = 0
    print(f"\nnudge queue as of {args.as_of.date()}\n")
    for pipeline in pipelines:
        score = scores[(pipeline.candidate_id, pipeline.job_id)]
        if score["recommended_action"] != "nudge":
            continue
        result = nudge.draft_nudge(pipeline, args.as_of, config, args.channel, templates)
        if result["draft"] is None:
            print(f"{pipeline.candidate_id}  BLOCKED ({result['blocked_reason']})")
            continue
        drafted += 1
        print(f"--- {pipeline.candidate_id} {pipeline.job_id}  score {score['score']} "
              f"[{result['source']}{'/' + ','.join(result['violations']) if result['violations'] else ''}]")
        if result["draft"]["subject"]:
            print(f"    subject: {result['draft']['subject']}")
        for line in result["draft"]["body"].splitlines():
            print(f"    {line}")
        print(f"    send at: {nudge.next_send_time(args.as_of, config)}")
    counts = {a: sum(1 for s in scores.values() if s["recommended_action"] == a)
              for a in ("nudge", "escalate", "snooze", "do_not_contact", "none")}
    print(f"\ndrafted {drafted}; queue: " + "  ".join(f"{k} {v}" for k, v in counts.items()) + "\n")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    """Render the dashboard, or the weekly variant (§5 Phase 4)."""
    from ea import report

    config = load_config(args.config)
    pipelines = load_pipelines(args.pipelines)
    index = _sentiment_index(pipelines, args)
    run_dir = _run_dir("report")

    if args.weekly:
        view = report.weekly_view(pipelines, config, args.as_of, index)
        path = report.write_dashboard(report.render_weekly(view), run_dir / "weekly.html")
        print(f"\nweek to {args.as_of.date()}: {len(view['rescued'])} rescued, "
              f"{len(view['lost'])} lost, {len(view['at_risk'])} still at risk")
        print(f"wrote {path}\n")
        return 0

    scores = score_all(pipelines, args.as_of, config, index)
    drafts = nudge.draft_queue(pipelines, scores, config, args.as_of)

    backtest_report = None
    if args.labels.exists():
        # The badge claims accuracy "on the gold set", so it has to be measured there.
        # Backtesting whatever folder is on screen would judge the engine on that sample:
        # point it at 15 candidates and the median-lead comparison swings on 3 ghosts,
        # and the badge reports a verdict about the sample size, not about the engine.
        backtest_dir = args.backtest_dir or args.pipelines
        backtest_index = index
        if backtest_dir != args.pipelines:
            backtest_index = _sentiment_index(load_pipelines(backtest_dir), args)
        backtest_report = run_backtest(backtest_dir, args.labels, config, args.as_of, backtest_index)
    view = report.build_view(pipelines, scores, config, args.as_of, backtest_report, drafts, index)
    path = report.write_dashboard(report.render_dashboard(view), run_dir / "dashboard.html")

    print(f"\ndashboard as of {args.as_of.date()}: {view['summary']['red']} going cold, "
          f"{view['summary']['at_risk'] - view['summary']['red']} watch, "
          f"{view['summary']['waiting_on_you']} waiting on you, {view['summary']['healthy']} healthy")
    print(f"wrote {path}\n")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ea", description="Engagement Agent")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("-v", "--verbose", action="store_true", help="show data-quality warnings")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("pipelines", type=Path)
        p.add_argument("--no-llm", action="store_true",
                       help="skip the sentiment pass entirely (deterministic signals only)")

    score = sub.add_parser("score", help="score a folder of pipelines as of a date")
    add_common(score)
    score.add_argument("--as-of", type=_parse_as_of, required=True)
    score.set_defaults(func=cmd_score)

    backtest = sub.add_parser("backtest", help="point-in-time replay against the gold labels")
    add_common(backtest)
    backtest.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    backtest.add_argument("--as-of", type=_parse_as_of, default=_parse_as_of("2026-06-15"))
    backtest.set_defaults(func=cmd_backtest)

    nudge_cmd = sub.add_parser("nudge", help="draft nudges for the at-risk queue")
    add_common(nudge_cmd)
    nudge_cmd.add_argument("--as-of", type=_parse_as_of, default=_parse_as_of("2026-06-15"))
    nudge_cmd.add_argument("--channel", choices=("email", "sms"), default="email")
    nudge_cmd.set_defaults(func=cmd_nudge)

    report_cmd = sub.add_parser("report", help="render the self-contained dashboard")
    add_common(report_cmd)
    report_cmd.add_argument("--as-of", type=_parse_as_of, default=_parse_as_of("2026-06-15"))
    report_cmd.add_argument("--labels", type=Path, default=DEFAULT_LABELS,
                            help="gold labels, for the backtest accuracy badge")
    report_cmd.add_argument("--backtest-dir", type=Path, default=None,
                            help="measure the accuracy badge on this folder instead of the one "
                                 "being displayed (e.g. show a demo subset, cite the full gold set)")
    report_cmd.add_argument("--weekly", action="store_true",
                            help="the weekly variant: rescued / lost / at risk")
    report_cmd.set_defaults(func=cmd_report)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING if args.verbose else logging.ERROR, format="%(levelname)s %(message)s")
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
