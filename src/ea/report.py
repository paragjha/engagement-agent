"""Dashboard + weekly report (PLAN.md Phase 4). No LLM calls in this file.

Jinja2 -> one self-contained HTML file: no CDN, no external stylesheet, no remote
webfont, no image. It has to open from a filesystem on a laptop with no network.

Styled with the TrueReach design system. Its rules drive the markup, not just the
colours:
  * Warm paper, ink text. Verdict (green/yellow/red) is the only saturation, so a
    red score is the only thing on the page that shouts.
  * Verdict is never colour alone - every tier is hue + a labelled dot + a word, so
    it survives colour blindness, grayscale and glare.
  * Three type roles, no overlap: Helvetica Neue for copy, IBM Plex Mono for data and
    labels, Doto for hero numerals and nothing else.
  * Numbers do the talking: claims are figures, not adjectives.

Click-through is `<details>`, not JavaScript - it survives being emailed around, and
there is no script for a browser to block.

§4 edge 20: everything rendered here is PII-masked. The raw JSON is untouched.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence

from jinja2 import Environment
from markupsafe import Markup

from ea import signals
from ea.schemas import Event, Pipeline

UTC = timezone.utc

REPO_ROOT = Path(__file__).resolve().parents[2]
FONTS_PATH = REPO_ROOT / "config" / "fonts.css"

# §4 edge 20. Deliberately eager: a masked false positive costs a recruiter nothing,
# an unmasked phone number in a shared HTML file costs the candidate.
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE_RE = re.compile(r"(?<![\w-])(?:\+?\d[\d\s().-]{7,}\d)(?![\w-])")
# Licence/registration numbers read like IDs and are just as personal.
LICENCE_RE = re.compile(r"\b[A-Z]{2,4}[-\s]?\d{5,}\b")

SPARKLINE_DAYS = 30
TIMELINE_LIMIT = 12

# The design system forbids colour-only meaning, so every band carries a word.
VERDICT_WORD = {"red": "Cold", "amber": "Watch", "green": "Healthy"}
VERDICT_HUE = {"red": "red", "amber": "yellow", "green": "green"}


@lru_cache(maxsize=1)
def fonts_css(path: Path = FONTS_PATH) -> str:
    """The design system's faces, inlined as data: URIs.

    The system loads Doto and IBM Plex Mono from Google Fonts; a dashboard that must
    render offline cannot, so the latin subsets ship in the file. If the asset is
    missing the token stacks fall back to system fonts and the page still stands up.
    """
    return path.read_text(encoding="utf-8") if path.exists() else ""


def mask_pii(text: str | None) -> str:
    """Mask emails, phone numbers and licence numbers found in free text (§4 edge 20)."""
    if not text:
        return ""
    masked = EMAIL_RE.sub("[email hidden]", text)
    masked = PHONE_RE.sub("[phone hidden]", masked)
    masked = LICENCE_RE.sub("[id hidden]", masked)
    return masked


# --------------------------------------------------------------------------
# view building
# --------------------------------------------------------------------------

def score_history(
    pipeline: Pipeline,
    config: dict,
    as_of: datetime,
    dwell_by_day: dict[datetime, dict[str, float]],
    sentiment_risk: dict[int, float] | None = None,
    snooze_hints: dict | None = None,
    days: int = SPARKLINE_DAYS,
) -> list[tuple[datetime, int]]:
    """The candidate's score for each of the last N days - the cooling trend.

    Point-in-time like everything else: each day is scored on the events available
    that day (rule 0.7), so the curve is what the engine would actually have said.
    """
    from ea.score import score_pipeline  # local import: report is a consumer of score

    history = []
    for offset in range(days, -1, -1):
        day = (as_of - timedelta(days=offset)).replace(hour=0, minute=0, second=0, microsecond=0)
        if not signals.point_in_time(pipeline.events, day):
            continue
        result = score_pipeline(
            pipeline, day, config, dwell_by_day.get(day, {}),
            sentiment_risk=sentiment_risk,
            snoozed_until=signals.snoozed_until(pipeline.events, day, snooze_hints),
        )
        history.append((day, result["score"]))
    return history


def sparkline_points(history: Sequence[tuple[datetime, int]], width: int = 208, height: int = 40) -> str:
    """An inline SVG polyline. No charting library, no network."""
    if len(history) < 2:
        return ""
    step = width / (len(history) - 1)
    return " ".join(
        f"{i * step:.1f},{height - (score / 100) * height:.1f}"
        for i, (_, score) in enumerate(history)
    )


def timeline(pipeline: Pipeline, as_of: datetime) -> list[dict]:
    """The candidate's story, masked and most-recent-first (§4 edge 20)."""
    rows = []
    for event in reversed(signals.point_in_time(pipeline.events, as_of)[-TIMELINE_LIMIT:]):
        label = event.type.replace("_", " ")
        if event.type == "message":
            label = "we wrote" if event.direction == "outbound" else "they replied"
            if event.kind == "bulk":
                label += " (bulk)"
        elif event.stage:
            label = f"{label}: {event.stage}"
        if event.outcome:
            label = f"{label} ({event.outcome})"
        rows.append({
            "ts": event.ts,
            "label": label,
            "inbound": event.direction == "inbound",
            "bulk": event.kind == "bulk",
            "text": mask_pii(event.text),
        })
    return rows


# A friendly unit for each weighted signal's raw ratio, used only in the reasons
# panel's muted secondary line - the plain-English sentence in `detail` is always the
# primary line (P1-5). Signals not listed here (snoozed, withdrawn, ball_in_court,
# cold_start, no_signals_fired, insufficient_data) are cap/override statements, not
# weighted ratios, and get no bar or secondary figure - the sentence already says
# everything they mean.
_SIGNAL_UNIT = {
    "days_since_inbound_norm": "&times; their own reply pace",
    "reply_latency_trend": "&times; their median latency",
    "stage_dwell_ratio": "&times; the cohort's dwell",
    "message_length_trend": "of their opening length",
    "last_sentiment": "risk",
    "interview_noshow": "",
}


def _annotate_reason(reason: dict) -> dict:
    """Add a display-only intensity bar and a rounded, unit-labelled figure.

    P0-4/P1-6/P1-7: the raw `value` (a candidate-relative ratio, sometimes > 100) was
    being shown bare next to a *different*, correctly-computed number in the sentence
    (a day count, an hour count) with nothing explaining the two are related but not
    equal. `score.intensity()` re-derives "how strong is this reason" from the exact
    same function score_pipeline() itself uses, so the bar can never disagree with why
    the candidate is red - and it needs no knowledge of the composite's denominator
    (see score.intensity's docstring for why an exact "+N points" figure would).
    """
    from ea.score import THRESHOLDS, intensity  # local: report is a consumer of score

    name, value = reason["signal"], reason["value"]
    if name not in THRESHOLDS:
        return {**reason, "bar": None, "figure": None}
    return {
        **reason,
        "bar": round(intensity(name, value) * 100),
        "figure": f"{value:.1f} {_SIGNAL_UNIT.get(name, '')}".strip(),
    }


def days_waiting_on_us(pipeline: Pipeline, as_of: datetime, config: dict) -> float:
    """Business days the candidate has been waiting for *us* to reply."""
    inbound = [e for e in signals.point_in_time(pipeline.events, as_of)
               if e.type == "message" and e.kind == "personal" and e.direction == "inbound"]
    if not inbound:
        return 0.0
    return signals.business_seconds(inbound[-1].ts, as_of, config["nudge_policy"]["skip_weekends"]) / 86400


def build_view(
    pipelines: Sequence[Pipeline],
    scores: Sequence[dict],
    config: dict,
    as_of: datetime,
    backtest_report: dict | None = None,
    drafts: dict[tuple[str, str], dict] | None = None,
    sentiment_index: dict[tuple[str, str], dict] | None = None,
    with_sparklines: bool = True,
) -> dict:
    """Everything the template needs, already masked and sorted."""
    by_key = {(p.candidate_id, p.job_id): p for p in pipelines}
    scores_by_key = {(s["candidate_id"], s["job_id"]): s for s in scores}
    drafts = drafts or {}

    dwell_by_day: dict[datetime, dict[str, float]] = {}
    if with_sparklines:
        for offset in range(SPARKLINE_DAYS, -1, -1):
            day = (as_of - timedelta(days=offset)).replace(hour=0, minute=0, second=0, microsecond=0)
            dwell_by_day[day] = signals.stage_dwell_medians([p.events for p in pipelines], day)

    queue, waiting, rest = [], [], 0
    for key, score in scores_by_key.items():
        pipeline = by_key[key]
        bundle = (sentiment_index or {}).get(key) or {}
        stage, _ = signals.current_stage(pipeline.events, as_of)
        terminal = (stage in signals.TERMINAL_STAGES) or signals.has_withdrawn(pipeline.events, as_of, config)

        # §4 edge 3: the "you are the problem" section. Never the nudge queue.
        if score["ball_in_court"] == "company" and not terminal:
            waited = days_waiting_on_us(pipeline, as_of, config)
            if waited >= 2:
                waiting.append({
                    "candidate_id": key[0], "job_id": key[1], "job_title": pipeline.job_title,
                    "stage": stage or pipeline.current_stage, "days_waiting": waited,
                    "last_message": mask_pii(next(
                        (e.text for e in reversed(signals.point_in_time(pipeline.events, as_of))
                         if e.type == "message" and e.direction == "inbound"), "")),
                })
                continue

        if score["band"] in ("red", "amber"):
            history = score_history(pipeline, config, as_of, dwell_by_day,
                                    bundle.get("risk"), bundle.get("snooze")) if with_sparklines else []
            draft = drafts.get(key)
            annotated = [_annotate_reason(r) for r in score["reasons"]]
            queue.append({
                **score,
                "job_title": pipeline.job_title,
                "stage": stage or pipeline.current_stage,
                "verdict": VERDICT_WORD[score["band"]],
                "hue": VERDICT_HUE[score["band"]],
                "top_reasons": annotated[:2],   # §5: "score + top-2 reasons per row"
                "all_reasons": annotated,
                "timeline": timeline(pipeline, as_of),
                "sparkline": sparkline_points(history),
                "history": history,
                "trend": (history[-1][1] - history[0][1]) if len(history) > 1 else 0,
                "draft": {
                    "subject": mask_pii(draft["draft"]["subject"]),
                    "body": mask_pii(draft["draft"]["body"]),
                    "channel": draft["draft"]["channel"],
                    "source": draft["source"],
                } if draft and draft.get("draft") else None,
                "blocked_reason": (draft or {}).get("blocked_reason"),
            })
        else:
            rest += 1

    band_rank = {"red": 0, "amber": 1, "green": 2}
    queue.sort(key=lambda r: (band_rank[r["band"]], -r["score"], r["candidate_id"]))
    waiting.sort(key=lambda r: -r["days_waiting"])

    return {
        "as_of": as_of,
        "generated": datetime.now(UTC),
        "summary": {
            "pipelines": len(pipelines),
            "candidates": len({p.candidate_id for p in pipelines}),
            "jobs": len({p.job_id for p in pipelines}),
            "at_risk": len(queue),
            "red": sum(1 for r in queue if r["band"] == "red"),
            "amber": sum(1 for r in queue if r["band"] == "amber"),
            "waiting_on_you": len(waiting),
            "healthy": rest,
        },
        "queue": queue,
        "waiting": waiting,
        "badge": _badge(backtest_report),
        "method": _method(backtest_report),
    }


def _badge(report: dict | None) -> dict | None:
    """The one-line accuracy claim. Figures, not adjectives."""
    if not report:
        return None
    engine, baseline = report["engine"], report["baseline"]
    return {
        "caught": f"{engine['ghosts_flagged']}/{engine['ghosts']}",
        "false_alarms": f"{engine['false_alarm_rate'] * 100:.0f}%",
        "baseline_false_alarms": f"{baseline['false_alarm_rate'] * 100:.0f}%",
        "passes": report["verdict"]["passes"],
    }


def _method(report: dict | None) -> dict | None:
    """The backtest, in full, so the badge is checkable rather than a boast.

    `median_lead_days` (backtest.py) is `ghost_onset - first_red_day`. Silence-based
    detection can only fire once silence has accumulated, so `first_red_day` is
    structurally always at or after `ghost_onset` - the value is negative by
    construction, for every detector, always. That's correct maths, but "Median lead
    time: -4.6d" reads to a lay audience as "found out 4.6 days too late", the exact
    opposite of the product's pitch (audit P0-2). The number was never wrong; the
    label and sign were arguing against the story. Reframed as a positive number of
    days to detect (smaller is better, matching how a reader's eye already reads
    numbers), with the win/lose comparison computed from the *same* underlying
    values, unchanged - only the presentation moved, not the metric (rule: never
    change what a metric measures to make it read better).
    """
    if not report:
        return None
    engine, baseline = report["engine"], report["baseline"]

    def days_to_detect(value):
        return "n/a" if value is None else f"{abs(value):.1f}d"

    engine_lead, baseline_lead = engine["median_lead_days"], baseline["median_lead_days"]
    lead_win = (engine_lead if engine_lead is not None else -1e9) >= \
               (baseline_lead if baseline_lead is not None else -1e9)
    speed_advantage = None
    if engine_lead is not None and baseline_lead is not None:
        advantage = engine_lead - baseline_lead  # positive = engine detects sooner
        if advantage > 0.05:
            speed_advantage = f"detects ghosts {advantage:.1f} days sooner than the naive rule"
        elif advantage < -0.05:
            speed_advantage = f"detects ghosts {abs(advantage):.1f} days later than the naive rule"

    return {
        "baseline_rule": report["baseline_rule"],
        "excluded": f"{report['company_ghosted_excluded']} company-ghosted, "
                    f"{report['withdrew_excluded']} withdrawn",
        "speed_advantage": speed_advantage,
        "rows": [
            {"k": "Ghosts caught", "engine": f"{engine['ghosts_flagged']}/{engine['ghosts']}",
             "baseline": f"{baseline['ghosts_flagged']}/{baseline['ghosts']}",
             "win": engine["ever_flagged_rate"] >= baseline["ever_flagged_rate"]},
            {"k": "False alarms on healthy candidates",
             "engine": f"{engine['false_alarm_rate'] * 100:.0f}%",
             "baseline": f"{baseline['false_alarm_rate'] * 100:.0f}%",
             "win": engine["false_alarm_rate"] < baseline["false_alarm_rate"]},
            {"k": "Time to detect (after a candidate's last reply)",
             "engine": days_to_detect(engine_lead), "baseline": days_to_detect(baseline_lead),
             "win": lead_win},
        ],
    }


def weekly_view(
    pipelines: Sequence[Pipeline],
    config: dict,
    as_of: datetime,
    sentiment_index: dict[tuple[str, str], dict] | None = None,
    window_days: int = 7,
) -> dict:
    """§5 Phase 4: "candidates rescued / lost / at risk".

    Definitions, since live data has no gold labels:
      rescued - went red during the window, then replied. The intervention worked.
      lost    - went red during the window and has since crossed 14 days of silence
                with the ball in their court, i.e. ghosted by §2.3's rule.
      at_risk - red right now, neither rescued nor lost. Still winnable.
    """
    from ea.score import score_pipeline

    start = (as_of - timedelta(days=window_days)).replace(hour=0, minute=0, second=0, microsecond=0)
    rescued, lost, at_risk = [], [], []

    for pipeline in pipelines:
        bundle = (sentiment_index or {}).get((pipeline.candidate_id, pipeline.job_id)) or {}
        first_red = None
        for offset in range(window_days, -1, -1):
            day = (as_of - timedelta(days=offset)).replace(hour=0, minute=0, second=0, microsecond=0)
            dwell = signals.stage_dwell_medians([p.events for p in pipelines], day)
            result = score_pipeline(pipeline, day, config, dwell, sentiment_risk=bundle.get("risk"),
                                    snoozed_until=signals.snoozed_until(pipeline.events, day, bundle.get("snooze")))
            if result["band"] == "red":
                first_red = day
                break
        if first_red is None:
            continue

        row = {"candidate_id": pipeline.candidate_id, "job_id": pipeline.job_id,
               "job_title": pipeline.job_title, "flagged": first_red}
        replied_after = [e for e in signals.point_in_time(pipeline.events, as_of)
                         if e.type == "message" and e.kind == "personal"
                         and e.direction == "inbound" and e.ts >= first_red]
        if replied_after:
            row["replied"] = replied_after[-1].ts
            rescued.append(row)
            continue

        inbound = [e for e in signals.point_in_time(pipeline.events, as_of)
                   if e.type == "message" and e.kind == "personal" and e.direction == "inbound"]
        silent_days = (as_of - inbound[-1].ts).total_seconds() / 86400 if inbound else 0
        row["silent_days"] = round(silent_days)
        if silent_days >= 14 and signals.ball_in_court(pipeline.events, as_of, config) == "candidate":
            lost.append(row)
        else:
            at_risk.append(row)

    return {"as_of": as_of, "generated": datetime.now(UTC), "window_days": window_days,
            "start": start, "rescued": rescued, "lost": lost, "at_risk": at_risk}


# --------------------------------------------------------------------------
# rendering
# --------------------------------------------------------------------------

_STYLE = """
/* TrueReach design system. Tokens are copied verbatim from the spec; only the
   components this product needs are carried over. */
:root{
  --paper-0:#f4f3ef; --paper-1:#edebe6; --paper-2:#e4e2db;
  --surface-0:#ffffff; --surface-1:#fbfaf8;
  --ink-1:#191817; --ink-2:#57544e; --ink-4:#b5b1a9;
  /* ink-3 (system default #8b8780) is used for every caption, label and micro-copy on
     this page - stat labels, section eyebrows, table headers, timestamps, the footer
     note - none of it decorative, all of it informational. Measured: 3.22:1 on
     --paper-0 and 3.57:1 on --surface-0, both below the 4.5:1 AA floor for normal-size
     text (audit A11y-17). The product claims grayscale/colour-blind-safe accessibility
     as a feature; captions failing AA undercuts that claim directly. Darkened by a
     uniform 18% (same hue, same "muted" character, just enough less light) until both
     backgrounds clear 4.5:1 with margin - not a redesign, the smallest change that
     actually passes. */
  --ink-3:#716e68;
  --line-1:#e6e4de; --line-2:#d8d5cd; --line-3:#c3bfb6;
  --green-600:oklch(0.55 0.12 155); --green-500:oklch(0.63 0.13 155); --green-100:oklch(0.94 0.04 155);
  --yellow-600:oklch(0.62 0.12 80); --yellow-500:oklch(0.72 0.13 80); --yellow-100:oklch(0.95 0.05 90);
  --red-600:oklch(0.52 0.15 30); --red-500:oklch(0.60 0.17 30); --red-100:oklch(0.94 0.04 30);
  --accent-600:oklch(0.52 0.12 255); --accent-500:oklch(0.60 0.12 255); --accent-100:oklch(0.94 0.04 255);
  /* -700: verdict text sitting on its own -100 tint. The system sets the bar at "AA or
     better", but measured in Chrome the -600 text misses it on the lighter tints -
     Watch was 3.19:1 and Healthy 3.89:1 against a 4.5 bar for 12px. These keep each
     tier's hue and chroma exactly and move lightness only, until the pair clears AA.
     Verified in-browser and asserted by tests/test_report.py. */
  --red-700:oklch(0.51 0.15 30);      /* on --red-100    -> 5.06:1 */
  --yellow-700:oklch(0.53 0.12 80);   /* on --yellow-100 -> 4.62:1 */
  --green-700:oklch(0.51 0.12 155);   /* on --green-100  -> 4.65:1 */
  --sans:"Helvetica Neue",Helvetica,Arial,sans-serif;
  --mono:"IBM Plex Mono","SF Mono",Menlo,monospace;
  --dot-face:"Doto","IBM Plex Mono",monospace;
  --sh-card:0 1px 2px rgba(25,24,23,.04);
  --ease:cubic-bezier(.2,.8,.2,1);
}
*{margin:0;padding:0;box-sizing:border-box}
html{scroll-behavior:smooth}
body{background:var(--paper-0);color:var(--ink-1);font-family:var(--sans);
  -webkit-font-smoothing:antialiased;line-height:1.5}
h1,h2,h3,h4{letter-spacing:-.02em;line-height:1.08}
a{color:var(--accent-600);text-decoration:none}
a:hover{color:var(--accent-500)}
:focus-visible{outline:2px solid var(--accent-500);outline-offset:2px;border-radius:6px}
::selection{background:var(--ink-1);color:#fff}
.dot{width:8px;height:8px;border-radius:50%;display:inline-block;flex:none;background:currentColor}

/* ---------- layout ---------- */
.shell{display:flex;min-height:100vh}
.side{position:fixed;top:0;left:0;bottom:0;width:264px;background:var(--paper-0);
  border-right:1px solid var(--line-2);display:flex;flex-direction:column;padding:24px 20px;z-index:30}
.main{margin-left:264px;flex:1;min-width:0}
.wrap{max-width:1080px;margin:0 auto;padding:0 48px}

/* ---------- sidebar ---------- */
.brand{display:flex;align-items:center;gap:11px;padding:4px 8px 18px}
.brand .mark{width:32px;height:32px;border-radius:9px;background:var(--ink-1);color:#fff;
  display:flex;align-items:center;justify-content:center;flex:none;
  font-family:var(--mono);font-size:11px;font-weight:500;letter-spacing:.04em}
.brand .name{font-size:15px;font-weight:600;letter-spacing:-.02em;line-height:1.2}
.ver{font-family:var(--mono);font-size:11px;letter-spacing:.06em;color:var(--ink-3);
  padding:0 8px 16px;text-transform:uppercase}
.nav{display:flex;flex-direction:column;gap:2px;flex:1}
.nav a{display:flex;align-items:center;gap:12px;padding:9px 12px;border-radius:999px;
  color:var(--ink-2);font-size:14px;min-height:38px;
  transition:background .12s var(--ease),color .12s var(--ease)}
.nav a .idx{font-family:var(--mono);font-size:11px;color:var(--ink-4);width:18px;flex:none}
.nav a .lbl{flex:1;min-width:0}
.nav a .n{font-family:var(--mono);font-size:12px;color:var(--ink-3)}
.nav a:hover{background:var(--paper-2);color:var(--ink-1)}
.side .foot{padding-top:16px;border-top:1px solid var(--line-2);margin-top:12px;
  font-family:var(--mono);font-size:11px;line-height:1.6;color:var(--ink-3)}

/* ---------- cards & sections ---------- */
.card{background:var(--surface-0);border:1px solid var(--line-1);border-radius:14px;box-shadow:var(--sh-card)}
.page-head{padding:44px 0 28px}
.page-head h1{font-size:40px}
.page-head .lede{font-size:17px;color:var(--ink-2);margin-top:14px;max-width:620px}
/* Section headings sit under nothing sticky in this layout (the sidebar is a left
   rail, not a top bar) - scroll-margin-top is defensive insurance for the in-page
   nav links regardless, so a heading is never flush with the viewport edge. */
.sec{padding:52px 0;border-top:1px solid var(--line-2);scroll-margin-top:24px}
.sec-head{margin-bottom:20px}
.sec-head .kick{display:flex;align-items:center;gap:10px;margin-bottom:12px}
.sec-head .kick .n{font-family:var(--mono);font-size:12px;color:var(--red-600);font-weight:500}
.sec-head .kick .l{font-family:var(--mono);font-size:11px;letter-spacing:.1em;
  text-transform:uppercase;color:var(--ink-3)}
.sec-head h2{font-size:28px}
.sec-head p{font-size:15px;color:var(--ink-2);max-width:620px;margin-top:10px}

/* ---------- stats ---------- */
.strip{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px}
.stat{padding:20px}
.stat .k{font-family:var(--mono);font-size:11px;letter-spacing:.06em;text-transform:uppercase;color:var(--ink-3)}
.stat .v{display:flex;align-items:baseline;gap:8px;margin-top:8px}
.stat .v .n{font-family:var(--dot-face);font-weight:700;font-size:44px;line-height:1;color:var(--ink-1)}
.stat .c{font-size:13px;color:var(--ink-2);margin-top:6px}
.stat.is-red .v .n{color:var(--red-600)}
.stat.is-yellow .v .n{color:var(--yellow-600)}
.stat.is-green .v .n{color:var(--green-600)}
.stat.is-accent .v .n{color:var(--accent-600)}
/* A zero-count card in full saturated color reads as "this is broken", not "this is
   good news" - muted here so an empty bucket looks intentional. */
.stat.is-zero{opacity:.55}
.stat.is-zero .v .n{color:var(--ink-3)}
.stat.is-zero .badge{display:none}

/* ---------- badges ---------- */
/* The dot inherits currentColor, so text and dot darken together and the badge stays
   one object. Verdict is hue + dot + word; the -700 text is what makes the word AA. */
.badge{display:inline-flex;align-items:center;gap:6px;padding:3px 12px;border-radius:999px;
  font-family:var(--mono);font-size:12px;font-weight:500;white-space:nowrap}
.badge.green{background:var(--green-100);color:var(--green-700)}
.badge.yellow{background:var(--yellow-100);color:var(--yellow-700)}
.badge.red{background:var(--red-100);color:var(--red-700)}
.pill{display:inline-flex;align-items:center;gap:6px;padding:3px 12px;border-radius:999px;
  font-family:var(--mono);font-size:11px;border:1px solid var(--line-2);
  background:var(--surface-0);color:var(--ink-2);letter-spacing:.04em}

/* ---------- trust ---------- */
/* Prose (P1-9): this is a full sentence a reader has to parse, not a data caption -
   mono is reserved for figures and short labels, so this is sans like the rest of
   the page's body copy. Only the numbers stay bold, not the whole line. */
.trust{margin-top:12px;padding:14px 18px;display:flex;align-items:center;gap:8px;flex-wrap:wrap;
  font-family:var(--sans);font-size:13px;color:var(--ink-2)}
.trust b{color:var(--ink-1);font-weight:600}
.trust a{font-family:var(--mono);font-size:11px;letter-spacing:.04em}
/* The point-in-time / masking note (P2-12): previously only in the sidebar's foot,
   which sits below the fold on any normal-height screen - easy to miss, despite being
   a genuine selling point (compliance-friendly). Surfaced here too, right under the
   summary strip where it's actually seen; the sidebar keeps its own copy as well. */
.trust-line{margin-top:10px;font-size:12px;color:var(--ink-3)}

/* ---------- queue ---------- */
.row{margin-bottom:8px;overflow:hidden}
.row summary{cursor:pointer;padding:14px 16px;display:grid;
  grid-template-columns:86px 40px minmax(0,1fr) 220px;gap:16px;align-items:center;
  list-style:none;min-height:64px}
.row summary::-webkit-details-marker{display:none}
.row summary:hover{background:var(--surface-1)}
.row[open] summary{border-bottom:1px solid var(--line-1);background:var(--surface-1)}
.row .score{font-family:var(--mono);font-size:20px;font-weight:500;text-align:right;color:var(--ink-1)}
/* The grid item wrapping .who + .why: a grid track's default min-width is auto (its
   content's natural size), not 0 - so a long, unwrapped .why line could demand more
   room than the minmax(0,1fr) track actually has, forcing the whole grid wider than
   the row and pushing .spark past the card's right edge to be sliced by the row's
   own overflow:hidden. min-width:0 here is what lets the track actually shrink to
   fit, so nothing after it can be pushed off the card. */
.row .info{min-width:0;overflow:hidden}
.row .who{font-size:14px;font-weight:600;letter-spacing:-.01em}
.row .who .meta{font-weight:400;color:var(--ink-3)}
/* Plain English leads (P1-5): this is prose, not a data label, so it is sans, not
   mono - mono is reserved for figures and short data captions (see .reasons .s). */
.row .why{color:var(--ink-2);font-size:12.5px;margin-top:4px;font-family:var(--sans);
  overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.row .why b{color:var(--ink-1);font-weight:600}
.spark{text-align:right}
.spark .cap{font-family:var(--mono);font-size:10.5px;color:var(--ink-3);letter-spacing:.04em}
.body{padding:20px 16px;display:grid;grid-template-columns:1fr 1fr;gap:24px;background:var(--surface-1)}
.body h4{font-family:var(--mono);font-size:11px;letter-spacing:.08em;text-transform:uppercase;
  color:var(--ink-3);margin-bottom:12px}
.body h4 + h4{margin-top:20px}

/* ---------- timeline & reasons ---------- */
.tl{list-style:none;font-size:13px}
.tl li{padding:6px 0 6px 14px;border-left:2px solid var(--line-2);color:var(--ink-2)}
.tl li.in{border-left-color:var(--accent-500)}
.tl li.bulk{opacity:.5}
.tl time{font-family:var(--mono);font-size:11px;color:var(--ink-3);display:block}
.tl q{color:var(--ink-2);display:block;font-style:italic}
/* Each reason leads with the plain-English sentence (P1-5); the raw signal name and
   ratio are demoted to a small, muted caption underneath (P0-4/P1-6) instead of
   sitting unexplained next to a second, different-looking number. The bar is the
   signal's own saturation toward its firing threshold (score.intensity()) - "how
   strong is this reason", derivable with no denominator ambiguity, so it can never
   contradict the composite score the way an invented "+N points" figure risked doing. */
.reasons{list-style:none;font-size:13px;color:var(--ink-1)}
.reasons li{padding:8px 0;border-bottom:1px solid var(--line-1)}
.reasons li:last-child{border-bottom:0}
.reasons .sentence{line-height:1.45}
/* flex-wrap + a non-zero flex-basis on .bar: on a narrow panel the two label spans
   alone can consume the full row width, and a plain flex:1 (basis 0%) bar has
   nothing left to size into and silently renders at 0 width - found live at 390px,
   where the signal name + figure totalled exactly the row's width. Wrapping lets the
   bar drop to its own line instead of being squeezed out of existence. */
.reasons .meta{display:flex;align-items:center;gap:8px;margin-top:6px;flex-wrap:wrap}
.reasons .bar{flex:1 1 60px;max-width:120px;height:4px;border-radius:99px;background:var(--line-1);overflow:hidden}
.reasons .bar i{display:block;height:100%;border-radius:99px;background:var(--ink-3)}
.reasons.is-red .bar i{background:var(--red-500)}
.reasons.is-yellow .bar i{background:var(--yellow-500)}
.reasons .s{font-family:var(--mono);font-size:10.5px;letter-spacing:.06em;text-transform:uppercase;
  color:var(--ink-3);display:block}

/* ---------- draft ---------- */
.draft{background:var(--surface-0);border:1px solid var(--line-1);border-radius:12px;padding:14px}
.draft .subject{font-size:13px;font-weight:600;margin:10px 0 6px}
.draft pre{white-space:pre-wrap;font:400 13px/1.55 var(--sans);color:var(--ink-2)}
.note{font-size:13px;color:var(--ink-2);background:var(--paper-1);border-radius:12px;padding:14px}
.note b{color:var(--ink-1)}

/* ---------- waiting on you ---------- */
.wait{padding:16px;margin-bottom:8px;display:grid;grid-template-columns:1fr 96px;gap:16px;align-items:center}
.wait .who{font-size:14px;font-weight:600;letter-spacing:-.01em}
.wait .who .meta{font-weight:400;color:var(--ink-3)}
.wait q{display:block;color:var(--ink-2);font-size:13px;font-style:italic;margin-top:6px}
.wait .days{text-align:right}
.wait .days .n{font-family:var(--mono);font-size:20px;font-weight:500;color:var(--accent-600)}
.wait .days .u{font-family:var(--mono);font-size:10.5px;color:var(--ink-3);display:block;letter-spacing:.04em}

/* ---------- table ---------- */
.tbl{width:100%;border-collapse:collapse;font-size:13px}
.tbl th{text-align:left;padding:10px 14px;background:var(--paper-1);color:var(--ink-3);
  font-family:var(--mono);font-size:11px;font-weight:500;letter-spacing:.06em;
  text-transform:uppercase;white-space:nowrap}
.tbl th.r{text-align:right}
.tbl th:first-child{border-radius:10px 0 0 10px}
.tbl th:last-child{border-radius:0 10px 10px 0}
.tbl td{padding:11px 14px;border-bottom:1px solid var(--line-1);color:var(--ink-2)}
.tbl tr:last-child td{border-bottom:0}
.tbl td.m{font-family:var(--mono);font-size:12px;text-align:right;color:var(--ink-1)}
.tbl td.win{color:var(--green-600)}
.empty{color:var(--ink-3);font-size:14px;padding:24px;text-align:center}
.foot-note{padding:32px 0 64px;color:var(--ink-3);font-family:var(--mono);font-size:11px;line-height:1.7}

/* The system specifies a 44px minimum tap target. On a mouse the 38px nav row is
   fine and matches the spec's own nav; on touch it is not. */
@media (pointer:coarse){
  .nav a{min-height:44px}
  .row summary{min-height:72px}
}
@media (max-width:900px){
  .shell{flex-direction:column}
  .side{position:static;width:auto;border-right:0;border-bottom:1px solid var(--line-2);
    flex-direction:row;align-items:center;gap:12px;padding:12px 20px;flex-wrap:wrap}
  .side .ver,.side .foot{display:none}
  .brand{padding:0}
  .nav{flex-direction:row;flex-wrap:wrap;gap:6px}
  .main{margin-left:0}
  .wrap{padding:0 20px}
  .page-head h1{font-size:32px}
  .row summary{grid-template-columns:86px 40px minmax(0,1fr);row-gap:8px}
  .spark{display:none}
  .body{grid-template-columns:1fr}
  .reasons .bar{max-width:80px}
}
"""

_DASHBOARD = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Going cold - Engagement Agent</title>
<style>{{ style }}</style>
</head><body>
<div class="shell">

  <aside class="side">
    <div class="brand">
      <div class="mark">EA</div>
      <div class="name">Engagement<br>Agent</div>
    </div>
    <div class="ver">Going cold &middot; {{ view.as_of.strftime('%d %b %Y') }}</div>
    <nav class="nav">
      <a href="#cold"><span class="idx">01</span><span class="lbl">Going cold</span>
        <span class="n">{{ view.summary.red }}</span></a>
      <a href="#waiting"><span class="idx">02</span><span class="lbl">Waiting on you</span>
        <span class="n">{{ view.summary.waiting_on_you }}</span></a>
      {% if view.method %}
      <a href="#method"><span class="idx">03</span><span class="lbl">How this scores</span></a>
      {% endif %}
    </nav>
    <div class="foot">
      Point-in-time: every number reflects only what was known on the day it is dated.
      Emails, phones and licence numbers are masked here; the source JSON is untouched.
    </div>
  </aside>

  <main class="main"><div class="wrap">

    <header class="page-head">
      <h1>{{ view.summary.red }} candidate{{ 's' if view.summary.red != 1 }} going cold</h1>
      <p class="lede">{{ view.summary.pipelines }} pipelines, {{ view.summary.candidates }} candidates,
        {{ view.summary.jobs }} jobs. Scored as of {{ view.as_of.strftime('%d %b %Y') }} on reply
        latency and silence, measured against each candidate's own pace.</p>
    </header>

    <div class="strip">
      <div class="card stat is-red">
        <div class="k">Going cold</div>
        <div class="v"><span class="n">{{ view.summary.red }}</span>
          <span class="badge red"><span class="dot"></span>Cold</span></div>
        <div class="c">Quiet, and the ball is in their court.</div>
      </div>
      <div class="card stat is-yellow {{ 'is-zero' if view.summary.amber == 0 }}">
        <div class="k">Watch</div>
        <div class="v"><span class="n">{{ view.summary.amber }}</span>
          <span class="badge yellow"><span class="dot"></span>Watch</span></div>
        <div class="c">{{ 'Nothing slowing right now.' if view.summary.amber == 0 else 'Slowing, not gone.' }}</div>
      </div>
      <div class="card stat is-accent">
        <div class="k">Waiting on you</div>
        <div class="v"><span class="n">{{ view.summary.waiting_on_you }}</span></div>
        <div class="c">They replied. Nobody replied back.</div>
      </div>
      <div class="card stat is-green">
        <div class="k">Healthy</div>
        <div class="v"><span class="n">{{ view.summary.healthy }}</span>
          <span class="badge green"><span class="dot"></span>Healthy</span></div>
        <div class="c">Responding at their normal pace.</div>
      </div>
    </div>

    <p class="trust-line">Point-in-time: every number above reflects only what was known on the
      day it is dated. Emails, phone numbers and licence numbers are masked on this page; the
      source data is untouched.</p>

    {% if view.badge %}
    <div class="card trust">
      <span class="badge {{ 'green' if view.badge.passes else 'red' }}"><span class="dot"></span>
        {{ 'Backtested' if view.badge.passes else 'Below bar' }}</span>
      <span>Caught <b>{{ view.badge.caught }}</b> ghosts on the gold set with
        <b>{{ view.badge.false_alarms }}</b> false alarms. The naive "7 days quiet" rule:
        <b>{{ view.badge.baseline_false_alarms }}</b>.</span>
      {% if view.method %}<a href="#method">See the numbers &rarr;</a>{% endif %}
    </div>
    {% endif %}

    <section class="sec" id="cold">
      <div class="sec-head">
        <div class="kick"><span class="n">01</span><span class="l">Act on these</span></div>
        <h2>Going cold &mdash; ranked</h2>
        <p>Reddest first. Each row opens to the timeline, the full reasoning, and a draft
          you can send. Nobody here has been contacted more than the policy allows.</p>
      </div>

      {% for row in view.queue %}
      <details class="card row">
        <summary>
          <span class="badge {{ row.hue }}"><span class="dot"></span>{{ row.verdict }}</span>
          <span class="score">{{ row.score }}</span>
          <span class="info">
            <span class="who">{{ row.candidate_id }}
              <span class="meta">&middot; {{ row.job_title }} &middot; {{ row.stage }}</span></span>
            {% for reason in row.top_reasons %}
            <span class="why">{{ reason.detail }}</span>
            {% endfor %}
          </span>
          <span class="spark">
            {% if row.sparkline %}
            <svg width="208" height="40" viewBox="0 0 208 40" role="img"
                 aria-label="score over the last {{ row.history|length }} days">
              <line x1="0" y1="12" x2="208" y2="12" stroke="var(--line-3)" stroke-width="1" stroke-dasharray="2 3"/>
              <polyline points="{{ row.sparkline }}" fill="none" stroke-width="2"
                        stroke-linejoin="round" stroke-linecap="round"
                        stroke="{{ 'var(--red-500)' if row.band == 'red' else 'var(--yellow-500)' }}"/>
            </svg>
            <span class="cap">{{ row.history|length }}d {{ '+' if row.trend > 0 }}{{ row.trend }}
              &middot; red at 70</span>
            {% endif %}
          </span>
        </summary>
        <div class="body">
          <div>
            <h4>Timeline</h4>
            <ul class="tl">
              {% for event in row.timeline %}
              <li class="{{ 'in' if event.inbound }} {{ 'bulk' if event.bulk }}">
                <time>{{ event.ts.strftime('%d %b %H:%M') }}</time>
                {{ event.label }}
                {% if event.text %}<q>{{ event.text|truncate(150) }}</q>{% endif %}
              </li>
              {% endfor %}
            </ul>
          </div>
          <div>
            <h4>Why {{ row.score }}</h4>
            <ul class="reasons is-{{ row.hue }}">
              {% for reason in row.all_reasons %}
              <li>
                <div class="sentence">{{ reason.detail }}</div>
                {% if reason.bar is not none %}
                <div class="meta">
                  <span class="s">{{ reason.signal.replace('_', ' ') }}</span>
                  <span class="bar"><i style="width:{{ reason.bar }}%"></i></span>
                  <span class="s">{{ reason.figure|safe }}</span>
                </div>
                {% endif %}
              </li>
              {% endfor %}
            </ul>
            <h4>Next step &mdash; {{ row.recommended_action.replace('_', ' ') }}</h4>
            {% if row.draft %}
            <div class="draft">
              <span class="pill">{{ row.draft.channel }}</span>
              <span class="pill">{{ 'ai draft' if row.draft.source == 'llm' else 'safe template' }}</span>
              {% if row.draft.subject %}<div class="subject">{{ row.draft.subject }}</div>{% endif %}
              <pre>{{ row.draft.body }}</pre>
            </div>
            {% elif row.blocked_reason %}
            <p class="note">{{ {
              "do_not_contact": "No draft: this candidate opted out. Never contacted, no exceptions.",
              "withdrew": "No draft: they already withdrew. That's an answer, not a ghost.",
              "ball_in_company_court": "No draft: they're waiting on a reply from us, not the other way round.",
              "nudge_cap_reached": "No draft: already nudged the maximum number of times. Handed to a person instead.",
              "too_soon": "No draft: nudged too recently. Give it a few more days."
            }.get(row.blocked_reason, "No draft: blocked (" + row.blocked_reason.replace('_', ' ') + ").") }}</p>
            {% else %}
            <p class="note">No nudge recommended.</p>
            {% endif %}
          </div>
        </div>
      </details>
      {% else %}
      <div class="card empty">Nobody is going cold.</div>
      {% endfor %}
    </section>

    <section class="sec" id="waiting">
      <div class="sec-head">
        <div class="kick"><span class="n">02</span><span class="l">Your move</span></div>
        <h2>Waiting on YOU</h2>
        <p>They replied and nobody replied back. Not their fault, and not a nudge:
          the correct action is to answer them. These never enter the queue above.</p>
      </div>
      {% for row in view.waiting %}
      <div class="card wait">
        <div>
          <div class="who">{{ row.candidate_id }}
            <span class="meta">&middot; {{ row.job_title }} &middot; {{ row.stage }}</span></div>
          {% if row.last_message %}<q>{{ row.last_message|truncate(150) }}</q>{% endif %}
        </div>
        <div class="days"><span class="n">{{ row.days_waiting|round(1) }}</span>
          <span class="u">business days</span></div>
      </div>
      {% else %}
      <div class="card empty">Nobody is waiting on you.</div>
      {% endfor %}
    </section>

    {% if view.method %}
    <section class="sec" id="method">
      <div class="sec-head">
        <div class="kick"><span class="n">03</span><span class="l">Evidence</span></div>
        <h2>How this scores</h2>
        <p>Replayed day by day over the labelled set, reading only the events available on
          each day. The baseline is the rule most tools already ship:
          {{ view.method.baseline_rule }}.</p>
      </div>
      <div class="card" style="padding:8px">
        <table class="tbl">
          <thead><tr><th>Metric</th><th class="r">This engine</th><th class="r">Naive rule</th></tr></thead>
          <tbody>
            {% for row in view.method.rows %}
            <tr>
              <td>{{ row.k }}</td>
              <td class="m {{ 'win' if row.win }}">{{ row.engine }}</td>
              <td class="m">{{ row.baseline }}</td>
            </tr>
            {% endfor %}
          </tbody>
        </table>
      </div>
      {% if view.method.speed_advantage %}
      <p class="trust-line" style="margin-top:14px">This engine {{ view.method.speed_advantage }}.</p>
      {% endif %}
      <p class="foot-note" style="padding-bottom:0">
        Excluded from these figures: {{ view.method.excluded }} &mdash; neither is a candidate ghost.
      </p>
    </section>
    {% endif %}

    <footer class="foot-note">
      Generated {{ view.generated.strftime('%d %b %Y %H:%M') }} UTC.<br>
      Every verdict carries a dot and a word, so it survives grayscale and colour blindness.
    </footer>

  </div></main>
</div>
</body></html>
"""

_WEEKLY = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Weekly report - Engagement Agent</title>
<style>{{ style }}</style>
</head><body>
<div class="shell">

  <aside class="side">
    <div class="brand">
      <div class="mark">EA</div>
      <div class="name">Engagement<br>Agent</div>
    </div>
    <div class="ver">Weekly &middot; {{ view.as_of.strftime('%d %b %Y') }}</div>
    <nav class="nav">
      <a href="#rescued"><span class="idx">01</span><span class="lbl">Rescued</span>
        <span class="n">{{ view.rescued|length }}</span></a>
      <a href="#lost"><span class="idx">02</span><span class="lbl">Lost</span>
        <span class="n">{{ view.lost|length }}</span></a>
      <a href="#atrisk"><span class="idx">03</span><span class="lbl">Still at risk</span>
        <span class="n">{{ view.at_risk|length }}</span></a>
    </nav>
    <div class="foot">Counts candidates flagged red inside the window, then what happened next.</div>
  </aside>

  <main class="main"><div class="wrap">

    <header class="page-head">
      <h1>Week to {{ view.as_of.strftime('%d %b') }}</h1>
      <p class="lede">{{ view.start.strftime('%d %b') }} &ndash; {{ view.as_of.strftime('%d %b %Y') }}.
        {{ view.rescued|length }} rescued, {{ view.lost|length }} lost,
        {{ view.at_risk|length }} still winnable.</p>
    </header>

    <div class="strip">
      <div class="card stat is-green"><div class="k">Rescued</div>
        <div class="v"><span class="n">{{ view.rescued|length }}</span></div>
        <div class="c">Flagged, then they replied.</div></div>
      <div class="card stat is-red"><div class="k">Lost</div>
        <div class="v"><span class="n">{{ view.lost|length }}</span></div>
        <div class="c">14+ days silent, ball in their court.</div></div>
      <div class="card stat is-yellow"><div class="k">Still at risk</div>
        <div class="v"><span class="n">{{ view.at_risk|length }}</span></div>
        <div class="c">Flagged and still winnable.</div></div>
    </div>

    <section class="sec" id="rescued">
      <div class="sec-head">
        <div class="kick"><span class="n">01</span><span class="l">Won back</span></div>
        <h2>Rescued</h2>
        <p>Flagged red this week, and they came back.</p>
      </div>
      {% for row in view.rescued %}
      <div class="card wait">
        <div><div class="who">{{ row.candidate_id }} <span class="meta">&middot; {{ row.job_title }}</span></div>
          <q>Flagged {{ row.flagged.strftime('%d %b') }} &middot; replied {{ row.replied.strftime('%d %b') }}</q></div>
        <div class="days"><span class="badge green"><span class="dot"></span>Back</span></div>
      </div>
      {% else %}<div class="card empty">Nobody was rescued this week.</div>{% endfor %}
    </section>

    <section class="sec" id="lost">
      <div class="sec-head">
        <div class="kick"><span class="n">02</span><span class="l">Gone</span></div>
        <h2>Lost</h2>
        <p>Flagged red, never replied, now past 14 days of silence with the ball in their court.</p>
      </div>
      {% for row in view.lost %}
      <div class="card wait">
        <div><div class="who">{{ row.candidate_id }} <span class="meta">&middot; {{ row.job_title }}</span></div>
          <q>Flagged {{ row.flagged.strftime('%d %b') }}</q></div>
        <div class="days"><span class="n" style="color:var(--red-600)">{{ row.silent_days }}</span>
          <span class="u">days silent</span></div>
      </div>
      {% else %}<div class="card empty">Nobody was lost this week.</div>{% endfor %}
    </section>

    <section class="sec" id="atrisk">
      <div class="sec-head">
        <div class="kick"><span class="n">03</span><span class="l">Still winnable</span></div>
        <h2>Still at risk</h2>
        <p>Flagged red and not yet gone.</p>
      </div>
      {% for row in view.at_risk %}
      <div class="card wait">
        <div><div class="who">{{ row.candidate_id }} <span class="meta">&middot; {{ row.job_title }}</span></div>
          <q>Flagged {{ row.flagged.strftime('%d %b') }}</q></div>
        <div class="days"><span class="n" style="color:var(--yellow-600)">{{ row.silent_days }}</span>
          <span class="u">days silent</span></div>
      </div>
      {% else %}<div class="card empty">Nobody is at risk.</div>{% endfor %}
    </section>

    <footer class="foot-note">
      Generated {{ view.generated.strftime('%d %b %Y %H:%M') }} UTC &middot; PII masked.
    </footer>

  </div></main>
</div>
</body></html>
"""


def _env() -> Environment:
    # autoescape is not cosmetic: message text is untrusted input that lands in HTML.
    return Environment(autoescape=True, trim_blocks=True, lstrip_blocks=True)


def _stylesheet() -> Markup:
    """The CSS, exempted from autoescaping.

    It has to be: autoescape turns `font-family:'Doto'` into `font-family:&#39;Doto&#39;`,
    which is invalid CSS the browser drops on the floor - taking every font declaration
    with it. These two strings are module constants and a generated asset, never user
    input, so marking them safe is a statement of fact rather than a hole.
    """
    return Markup(fonts_css() + _STYLE)


def render_dashboard(view: dict) -> str:
    return _env().from_string(_DASHBOARD).render(view=view, style=_stylesheet())


def render_weekly(view: dict) -> str:
    return _env().from_string(_WEEKLY).render(view=view, style=_stylesheet())


def write_dashboard(html: str, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path
