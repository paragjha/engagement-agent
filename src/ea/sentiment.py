"""LLM use #1 - sentiment of inbound messages (PLAN.md §3.2, §4 edges 1 and 13).

Sentiment feeds the `last_sentiment` signal and nothing else, so it can never move a
score by more than its configured weight (15 of 100). Every judgement has a
deterministic fallback: if the model errors, is unconfigured, or the message isn't
English, we still produce a value and the run completes (rules 0.5, 0.7).
"""

from __future__ import annotations

import logging
import re
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Callable, Iterable, Sequence

from jinja2 import Template
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ea import llm, signals
from ea.schemas import Event, Pipeline

log = logging.getLogger(__name__)

UTC = timezone.utc
REPO_ROOT = Path(__file__).resolve().parents[2]
PROMPT_PATH = REPO_ROOT / "config" / "prompts" / "sentiment.md"

# §4 edge 1: "score suppressed until stated date + 2 days".
SNOOZE_GRACE_DAYS = 2

# How much risk each label carries, in [0, 1]. Multiplied by the configured weight.
SENTIMENT_RISK = {
    "engaged": 0.0,
    "neutral": 0.25,
    "cooling": 0.75,
    "negative": 1.0,
}

# §3.2's fallback: "message length + presence of a question mark".
FALLBACK_LONG_ENOUGH = 60
FALLBACK_TERSE = 15

# §4 edge 13: no LLM guessing at languages we can't check. Detection has to be
# deterministic, so it is deliberately crude: a message is treated as English only if
# it is mostly ASCII and uses at least one very common English function word. Anything
# else falls back. False negatives (an English message judged deterministically) cost
# us a little accuracy; false positives would mean the model guessing at a language it
# was told not to guess at.
ENGLISH_STOPWORDS = {
    "the", "and", "you", "i", "to", "a", "is", "it", "for", "in", "im", "i'm", "we",
    "me", "my", "of", "on", "be", "have", "has", "not", "so", "but", "with", "this",
    "that", "at", "was", "are", "will", "can", "would", "just", "thanks", "thank",
    "hi", "hello", "yes", "no", "ok", "okay", "sorry",
}
_WORD = re.compile(r"[a-z']+")


class SentimentJudgement(BaseModel):
    """The §3.2 contract, plus the `snooze_hint` that §4 edge 1 requires.

    Keep this in sync with `config/prompts/sentiment.md`.
    """

    model_config = ConfigDict(extra="forbid")

    sentiment: str = Field(pattern="^(engaged|neutral|cooling|negative)$")
    confidence: float = Field(ge=0.0, le=1.0)
    snooze_hint: date | None = None

    @field_validator("sentiment", mode="before")
    @classmethod
    def _normalize(cls, value):
        return value.strip().lower() if isinstance(value, str) else value


def looks_english(text: str) -> bool:
    """§4 edge 13. Conservative by design - see ENGLISH_STOPWORDS."""
    stripped = text.strip()
    if not stripped:
        return False
    ascii_share = sum(1 for ch in stripped if ord(ch) < 128) / len(stripped)
    if ascii_share < 0.9:
        return False
    words = _WORD.findall(stripped.lower())
    if not words:
        return False
    if len(words) <= 2:
        return True  # "ok", "sure" - too short to judge, and ASCII already passed
    return any(word in ENGLISH_STOPWORDS for word in words)


def deterministic_sentiment(text: str) -> SentimentJudgement:
    """§3.2's fallback: message length + presence of a question mark.

    Never guesses a snooze_hint - reading intent out of prose is exactly the job we
    delegate to the model, and §4 edge 1 assigns snooze detection to the LLM pass.
    """
    stripped = text.strip()
    if "?" in stripped:
        return SentimentJudgement(sentiment="engaged", confidence=0.5)  # questions = engaged
    if len(stripped) >= FALLBACK_LONG_ENOUGH:
        return SentimentJudgement(sentiment="neutral", confidence=0.4)
    if len(stripped) < FALLBACK_TERSE:
        return SentimentJudgement(sentiment="cooling", confidence=0.4)
    return SentimentJudgement(sentiment="neutral", confidence=0.3)


def preceding_outbound(event: Event, pipeline: Pipeline) -> str | None:
    """The recruiter message this inbound is most likely answering.

    Without it, a bare date in the reply is ambiguous: "probably mid-July" answers
    "what's your earliest start date?" very differently than it answers "when will
    you be reachable again?" - and a model judging the reply in isolation has no way
    to tell which. Found live: a gradual-slowdown ghost's ordinary answer to a
    start-date question was misread as a vacation notice and suppressed her score to
    green (§4 edge 1 firing on the wrong candidate). See PROGRESS.md.
    """
    earlier = [e for e in pipeline.events
               if e.type == "message" and e.kind == "personal"
               and e.direction == "outbound" and e.ts < event.ts]
    return earlier[-1].text if earlier else None


def build_prompt(event: Event, pipeline: Pipeline, as_of_stage: str | None) -> str:
    template = Template(PROMPT_PATH.read_text(encoding="utf-8"), keep_trailing_newline=True)
    return template.render(
        sent_at=event.ts.date().isoformat(),
        stage=as_of_stage or pipeline.current_stage,
        job_title=pipeline.job_title,
        text=(event.text or "").strip(),
        preceding_message=(preceding_outbound(event, pipeline) or "").strip() or None,
    )


def judge_message(
    event: Event,
    pipeline: Pipeline,
    judge: Callable[..., tuple[SentimentJudgement | None, str]] = llm.judge,
    **judge_kwargs,
) -> tuple[SentimentJudgement, str]:
    """Classify one inbound message. Always returns a usable judgement."""
    text = event.text or ""
    if not looks_english(text):
        log.info("message %s is not detectably English; using the deterministic fallback", event.id)
        return deterministic_sentiment(text), "fallback_non_english"

    stage, _ = signals.current_stage(pipeline.events, event.ts)
    result, status = judge(build_prompt(event, pipeline, stage), SentimentJudgement, **judge_kwargs)
    if status != llm.OK or result is None:
        return deterministic_sentiment(text), llm.LLM_ERROR

    if result.snooze_hint and result.snooze_hint < event.ts.date():
        # A "back on the 3rd" that resolves into the past is a model slip, not a snooze.
        log.warning("discarding snooze_hint %s that precedes the message date", result.snooze_hint)
        result = result.model_copy(update={"snooze_hint": None})
    return result, llm.OK


def judge_pipeline(
    pipeline: Pipeline,
    judge: Callable[..., tuple[SentimentJudgement | None, str]] = llm.judge,
    **judge_kwargs,
) -> dict:
    """Judge every inbound personal message once. ~1 call per message (§6)."""
    risk: dict[int, float] = {}
    snooze: dict[int, date] = {}
    statuses: list[str] = []
    for event in pipeline.events:
        if not (event.type == "message" and event.kind == "personal" and event.direction == "inbound"):
            continue
        judgement, status = judge_message(event, pipeline, judge, **judge_kwargs)
        statuses.append(status)
        # Confidence scales the risk: a hesitant "cooling" should not hit as hard as a
        # certain one, and the deterministic fallback is never confident.
        risk[event.id] = SENTIMENT_RISK[judgement.sentiment] * judgement.confidence
        if judgement.snooze_hint:
            snooze[event.id] = judgement.snooze_hint
    return {"risk": risk, "snooze": snooze, "statuses": statuses}


def judge_dataset(
    pipelines: Sequence[Pipeline],
    judge: Callable[..., tuple[SentimentJudgement | None, str]] = llm.judge,
    **judge_kwargs,
) -> dict[tuple[str, str], dict]:
    """Sentiment for a whole folder, keyed by (candidate_id, job_id)."""
    return {
        (p.candidate_id, p.job_id): judge_pipeline(p, judge, **judge_kwargs)
        for p in pipelines
    }


def llm_call_status(bundle: dict) -> str:
    """`ok` unless every judgement in this pipeline fell back (rule 0.5's status)."""
    statuses = bundle.get("statuses") or []
    if statuses and all(s != llm.OK for s in statuses):
        return llm.LLM_ERROR
    return llm.OK
