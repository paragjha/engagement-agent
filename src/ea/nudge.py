"""LLM use #2 - nudge drafting (PLAN.md §3.3, §4 edges 14, 15, 16).

Rule 0.8: nudge safety is code, not prompts. The prompt asks for the guardrails, but
`guardrail_violations()` is what enforces them, and `nudge_gate()` decides who may be
contacted at all. A model that ignores every instruction cannot get a draft out of
this module: it fails the post-check, gets one regeneration, and then loses to a safe
template from `config/templates.yaml`.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from typing import Callable, Sequence

import yaml
from jinja2 import Template
from pydantic import BaseModel, ConfigDict, Field

from ea import llm, signals
from ea.schemas import Event, Pipeline

log = logging.getLogger(__name__)

UTC = timezone.utc
REPO_ROOT = Path(__file__).resolve().parents[2]
PROMPT_PATH = REPO_ROOT / "config" / "prompts" / "nudge.md"
TEMPLATES_PATH = REPO_ROOT / "config" / "templates.yaml"

SMS_MAX_CHARS = 320  # §3.3
POSITIVE_INTERVIEW_OUTCOMES = {"completed", "passed", "strong", "positive"}

# §3.3's guardrails, as regexes over the whole draft. Deliberately blunt: a false
# positive costs one regeneration and then a safe template, which is a fine trade
# against sending a candidate a fabricated compliment or a fake deadline.
DEADLINE_PATTERNS = [
    r"\bexpir(e|es|ed|ing|ation)\b",
    r"\blast chance\b",
    r"\bfinal (notice|call|offer|reminder)\b",
    r"\bmust (decide|respond|reply|confirm|act)\b",
    r"\bdeadline\b",
    r"\bact (now|fast|today)\b",
    r"\burgent(ly)?\b",
    r"\bclos(e|es|ing) (soon|tomorrow|today|this week)\b",
    r"\b(running|runs) out\b",
    r"\btime[- ]sensitive\b",
    r"\bimmediately\b",
    r"\bbefore (it'?s too late|end of (day|week))\b",
    r"\b(24|48|72) hours?\b",
]
COMPENSATION_PATTERNS = [
    r"[$£€]\s?\d",
    r"\b\d[\d,.]*\s?(k|K)\b(?!\w)",
    r"\b\d[\d,.]*\s?(usd|eur|gbp|dollars?|euros?|pounds?)\b",
    r"\b(salary|salaries|compensation|pay rate|hourly rate|wage|bonus|sign[- ]on)\b",
    r"\bper (hour|year|annum)\b",
    r"\b(an|/)\s?(hour|hr)\b",
]
FABRICATED_PRAISE_PATTERNS = [
    r"\b(the )?(team|panel|manager|hiring manager|they|we) (loved|adored|raved about|really liked|were impressed (by|with)|was impressed (by|with))\b",
    r"\bloved (you|your|meeting you)\b",
    r"\b(glowing|great|excellent|strong|wonderful) (feedback|reviews?|impressions?)\b",
    r"\byou (impressed|wowed|blew (us|them) away)\b",
    r"\b(everyone|the whole team) (is|was) excited\b",
    r"\bwe'?re? (really )?impressed\b",
    r"\byou'?re? (a )?(top|our (top|leading)) candidate\b",
    r"\bmoved? (you )?to the (top|front)\b",
]

_COMPILED = {
    "deadline_pressure": [re.compile(p, re.I) for p in DEADLINE_PATTERNS],
    "compensation_figure": [re.compile(p, re.I) for p in COMPENSATION_PATTERNS],
    "fabricated_praise": [re.compile(p, re.I) for p in FABRICATED_PRAISE_PATTERNS],
}


class NudgeDraft(BaseModel):
    """The §3.3 contract. Keep in sync with `config/prompts/nudge.md`."""

    model_config = ConfigDict(extra="forbid")

    subject: str = Field(default="")
    body: str
    channel: str = Field(pattern="^(email|sms)$")


def load_templates(path: Path = TEMPLATES_PATH) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def had_positive_interview(events: Sequence[Event], as_of: datetime) -> bool:
    """§3.3: praise is only allowed if there is an interview that actually went well."""
    return any(
        e.type == "interview" and (e.outcome or "").lower() in POSITIVE_INTERVIEW_OUTCOMES
        for e in signals.point_in_time(events, as_of)
    )


def guardrail_violations(
    draft: NudgeDraft,
    pipeline: Pipeline,
    as_of: datetime,
) -> list[str]:
    """§3.3's post-check. Returns the names of every rule the draft breaks."""
    text = f"{draft.subject}\n{draft.body}"
    violations = []

    for name, patterns in _COMPILED.items():
        if name == "fabricated_praise" and had_positive_interview(pipeline.events, as_of):
            # A real completed interview exists, so referencing it isn't fabrication.
            continue
        if any(p.search(text) for p in patterns):
            violations.append(name)

    if draft.channel == "sms":
        if len(draft.body) > SMS_MAX_CHARS:
            violations.append("sms_too_long")
        if draft.subject.strip():
            violations.append("sms_has_subject")
    if not draft.body.strip():
        violations.append("empty_body")
    return violations


def safe_template(pipeline: Pipeline, as_of: datetime, channel: str, templates: dict | None = None) -> NudgeDraft:
    """§3.3's floor: the draft we are always willing to send."""
    templates = templates or load_templates()
    variant = "post_interview" if had_positive_interview(pipeline.events, as_of) else "default"
    chosen = templates[channel][variant]
    fields = {
        "first_name": first_name(pipeline),
        "job_title": pipeline.job_title,
        "stage": (signals.current_stage(pipeline.events, as_of)[0] or pipeline.current_stage),
        "days_quiet": round(days_quiet(pipeline, as_of)),
    }
    return NudgeDraft(
        subject=chosen["subject"].format(**fields),
        body=chosen["body"].format(**fields).strip(),
        channel=channel,
    )


def first_name(pipeline: Pipeline) -> str:
    """Recover the candidate's name from our own outbound text, else stay neutral.

    §2.1 has no name field and inventing one is out (rule 0.2), so a greeting we
    already sent is the only honest source.
    """
    for event in pipeline.events:
        if event.type == "message" and event.direction == "outbound" and event.text:
            match = re.match(r"\s*(?:hi|hello|hey)\s+([A-Z][a-z]+)", event.text, re.I)
            if match:
                return match.group(1)
    return "there"


def days_quiet(pipeline: Pipeline, as_of: datetime) -> float:
    inbound = [e for e in signals.point_in_time(pipeline.events, as_of)
               if e.type == "message" and e.kind == "personal" and e.direction == "inbound"]
    if not inbound:
        return 0.0
    return (as_of - inbound[-1].ts).total_seconds() / 86400


def last_exchange(pipeline: Pipeline, as_of: datetime, limit: int = 2) -> str:
    """The last couple of personal messages, as prompt context (§3.3's input list)."""
    messages = [e for e in signals.point_in_time(pipeline.events, as_of)
                if e.type == "message" and e.kind == "personal"]
    lines = [f"{'Recruiter' if e.direction == 'outbound' else 'Candidate'}: {(e.text or '').strip()}"
             for e in messages[-limit:]]
    return "\n".join(lines)


def build_prompt(pipeline: Pipeline, as_of: datetime, channel: str) -> str:
    template = Template(PROMPT_PATH.read_text(encoding="utf-8"), keep_trailing_newline=True)
    return template.render(
        job_title=pipeline.job_title,
        stage=(signals.current_stage(pipeline.events, as_of)[0] or pipeline.current_stage),
        days_quiet=round(days_quiet(pipeline, as_of)),
        channel=channel,
        last_exchange=last_exchange(pipeline, as_of),
        interview_completed=had_positive_interview(pipeline.events, as_of),
    )


# --------------------------------------------------------------------------
# the gate (rule 0.8: code, not prompts)
# --------------------------------------------------------------------------

def nudge_gate(pipeline: Pipeline, as_of: datetime, config: dict) -> tuple[bool, str]:
    """May we contact this candidate right now? Returns (allowed, reason).

    Checked here as well as in score.py on purpose: `score.py` decides what to
    recommend, this decides what may actually be sent. Nothing reaches a model or a
    send queue without passing this.
    """
    policy = config["nudge_policy"]
    if pipeline.do_not_contact:
        return False, "do_not_contact"  # §4 edge 14
    if signals.has_withdrawn(pipeline.events, as_of, config):
        return False, "withdrew"  # §4 edge 2
    if signals.ball_in_court(pipeline.events, as_of, config) == "company":
        return False, "ball_in_company_court"  # §4 edge 7: reply, don't nudge

    sent = signals.nudges_sent(pipeline.events, as_of, config)
    if sent >= policy["max_nudges_per_candidate"]:
        return False, "nudge_cap_reached"  # §4 edge 15 -> escalate to a human

    last_out = signals.last_outbound_ts(pipeline.events, as_of)
    if last_out is not None:
        days = (as_of - last_out).total_seconds() / 86400
        if days < policy["min_days_between_nudges"]:
            return False, "too_soon"
    return True, "ok"


def next_send_time(as_of: datetime, config: dict) -> datetime:
    """The next moment that respects quiet hours and weekends (§2.4 nudge_policy)."""
    policy = config["nudge_policy"]
    start, end = policy["quiet_hours_utc"]  # e.g. [20, 7]: quiet from 20:00 to 07:00
    when = as_of
    for _ in range(14):  # bounded: a fortnight of skipping is a bug, not a schedule
        if policy["skip_weekends"] and when.weekday() >= 5:
            when = datetime.combine((when + timedelta(days=1)).date(), time(hour=end), tzinfo=UTC)
            continue
        in_quiet = when.hour >= start or when.hour < end
        if in_quiet:
            day = when.date() if when.hour < end else (when + timedelta(days=1)).date()
            when = datetime.combine(day, time(hour=end), tzinfo=UTC)
            continue
        return when
    return when  # pragma: no cover - the loop always settles


# --------------------------------------------------------------------------
# drafting
# --------------------------------------------------------------------------

def draft_nudge(
    pipeline: Pipeline,
    as_of: datetime,
    config: dict,
    channel: str = "email",
    templates: dict | None = None,
    judge: Callable[..., tuple[NudgeDraft | None, str]] = llm.judge,
    **judge_kwargs,
) -> dict:
    """§3.3: draft -> post-check -> regenerate once -> safe template.

    Always returns a sendable draft. `source` says where it came from, which is what
    the §4 edge 16 fixture asserts on.
    """
    allowed, reason = nudge_gate(pipeline, as_of, config)
    if not allowed:
        return {"draft": None, "source": "blocked", "status": "blocked",
                "blocked_reason": reason, "violations": []}

    templates = templates or load_templates()
    prompt = build_prompt(pipeline, as_of, channel)
    attempts: list[dict] = []

    for attempt in (1, 2):  # §3.3: one regeneration, then the template wins
        current = prompt if attempt == 1 else prompt + _violation_feedback(attempts[-1]["violations"])
        draft, status = judge(current, NudgeDraft, **judge_kwargs)
        if status != llm.OK or draft is None:
            attempts.append({"violations": ["llm_error"]})
            break  # a broken model won't be fixed by asking again with more words
        if draft.channel != channel:
            draft = draft.model_copy(update={"channel": channel})
        violations = guardrail_violations(draft, pipeline, as_of)
        attempts.append({"violations": violations})
        if not violations:
            return {"draft": draft.model_dump(), "source": "llm", "status": llm.OK,
                    "violations": [], "attempts": attempt}
        log.warning("nudge draft for %s failed post-check: %s", pipeline.candidate_id, violations)

    fallback = safe_template(pipeline, as_of, channel, templates)
    # The template is written to pass, but never ship a fallback nobody checked.
    residual = guardrail_violations(fallback, pipeline, as_of)
    if residual:  # pragma: no cover - a broken templates.yaml is a build error
        raise ValueError(f"config/templates.yaml violates its own guardrails: {residual}")
    return {
        "draft": fallback.model_dump(),
        "source": "template",
        "status": "llm_error" if attempts and attempts[-1]["violations"] == ["llm_error"] else "guardrail_fallback",
        "violations": attempts[-1]["violations"] if attempts else [],
        "attempts": len(attempts),
    }


def draft_queue(
    pipelines: Sequence[Pipeline],
    scores: Sequence[dict],
    config: dict,
    as_of: datetime,
    channel: str = "email",
    templates: dict | None = None,
    judge: Callable[..., tuple[NudgeDraft | None, str]] = llm.judge,
    **judge_kwargs,
) -> dict[tuple[str, str], dict]:
    """Draft for everyone the engine says to act on, keyed by (candidate_id, job_id).

    `escalate` and `do_not_contact` go through `draft_nudge` too, on purpose: the gate
    turns them into a blocked result carrying its reason, which is what the dashboard
    shows instead of a draft. A row that explains why it is silent beats a missing row.
    """
    templates = templates or load_templates()
    by_key = {(s["candidate_id"], s["job_id"]): s for s in scores}
    drafts = {}
    for pipeline in pipelines:
        key = (pipeline.candidate_id, pipeline.job_id)
        if by_key[key]["recommended_action"] in ("nudge", "escalate", "do_not_contact"):
            drafts[key] = draft_nudge(pipeline, as_of, config, channel, templates, judge, **judge_kwargs)
    return drafts


def _violation_feedback(violations: Sequence[str]) -> str:
    rules = {
        "deadline_pressure": "You used deadline or urgency language. Remove it entirely.",
        "compensation_figure": "You mentioned money. Remove every figure and every reference to pay.",
        "fabricated_praise": "You invented feedback or praise. Remove it - you have no such information.",
        "sms_too_long": f"The SMS body exceeded {SMS_MAX_CHARS} characters. Shorten it.",
        "sms_has_subject": "SMS drafts must have an empty subject.",
        "empty_body": "The body was empty.",
    }
    listed = "\n".join(f"- {rules.get(v, v)}" for v in violations)
    return f"\n\n---\nYour previous draft was rejected:\n{listed}\nWrite a new one that fixes this."
