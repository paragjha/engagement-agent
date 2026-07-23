"""Sentiment pass, snooze detection, and the deterministic fallback (§3.2, §4 edges 1, 13)."""

from datetime import date, datetime, timedelta, timezone

import pytest

from ea import llm, sentiment, signals
from ea.generate import NOW, build_dataset
from ea.schemas import Event, Pipeline
from ea.score import load_config, load_pipelines, score_all, score_pipeline

UTC = timezone.utc


@pytest.fixture(scope="module")
def config():
    return load_config()


@pytest.fixture(scope="module")
def pipelines():
    return load_pipelines("data/pipelines")


@pytest.fixture(scope="module")
def scenarios():
    return {(p["candidate_id"], p["job_id"]): s for s, p in build_dataset()}


def stub_judge(**by_substring):
    """A fake model: returns a canned judgement based on the prompt's message text."""
    def _judge(prompt, schema, **kwargs):
        for needle, payload in by_substring.items():
            if needle in prompt:
                return schema.model_validate(payload), llm.OK
        return schema.model_validate({"sentiment": "neutral", "confidence": 0.9, "snooze_hint": None}), llm.OK
    return _judge


def always_failing_judge(prompt, schema, **kwargs):
    return None, llm.LLM_ERROR


# --- §3.2 deterministic fallback -----------------------------------------

def test_fallback_treats_questions_as_engaged():
    """§3.2, verbatim: 'questions = engaged'."""
    judgement = sentiment.deterministic_sentiment("Sounds good - what time works for you?")
    assert judgement.sentiment == "engaged"


def test_fallback_reads_a_terse_reply_as_cooling():
    assert sentiment.deterministic_sentiment("ok").sentiment == "cooling"


def test_fallback_reads_a_long_reply_as_neutral():
    long_text = "Thanks for the update, I have read through the details you sent over and " \
                "will come back to you once I have spoken with my current manager about timing."
    assert sentiment.deterministic_sentiment(long_text).sentiment == "neutral"


def test_fallback_never_invents_a_snooze_hint():
    """§4 edge 1 assigns snooze detection to the LLM; the fallback must not guess."""
    judgement = sentiment.deterministic_sentiment("I'm traveling till the 20th, back after that.")
    assert judgement.snooze_hint is None


def test_fallback_is_never_confident():
    for text in ("ok", "why?", "a much longer message about the role and the team and so on"):
        assert sentiment.deterministic_sentiment(text).confidence <= 0.5


# --- §4 edge 13: non-English ---------------------------------------------

def test_non_english_messages_skip_the_model(config, pipelines):
    """§4 edge 13: 'no LLM guessing'."""
    calls = []

    def counting_judge(prompt, schema, **kwargs):
        calls.append(prompt)
        return schema.model_validate({"sentiment": "engaged", "confidence": 1.0, "snooze_hint": None}), llm.OK

    pipeline = pipelines[0]
    event = Event(id=999, ts=NOW, type="message", direction="inbound", channel="email",
                  kind="personal", text="Vielen Dank für Ihre Nachricht, ich melde mich bald bei Ihnen.")
    judgement, status = sentiment.judge_message(event, pipeline, counting_judge)
    assert status == "fallback_non_english"
    assert calls == [], "the model must not be asked to guess at a language"
    assert judgement.confidence <= 0.5


def test_english_detection_accepts_normal_replies_and_rejects_other_scripts():
    assert sentiment.looks_english("Thanks for reaching out, I'd love to hear more!")
    assert sentiment.looks_english("ok")
    assert not sentiment.looks_english("请给我发送更多关于这个职位的信息")
    assert not sentiment.looks_english("Спасибо, я свяжусь с вами позже")
    assert not sentiment.looks_english("")


# --- the LLM path ---------------------------------------------------------

def test_llm_error_falls_back_and_never_raises(config, pipelines):
    """Rule 0.5: a broken model degrades, it does not crash the run."""
    pipeline = pipelines[0]
    event = next(e for e in pipeline.events if e.type == "message" and e.direction == "inbound")
    judgement, status = sentiment.judge_message(event, pipeline, always_failing_judge)
    assert status == llm.LLM_ERROR
    assert judgement.sentiment in ("engaged", "neutral", "cooling", "negative")


def test_a_snooze_hint_in_the_past_is_discarded(config, pipelines):
    """A 'back on the 3rd' that resolves before the message was sent is a model slip."""
    pipeline = pipelines[0]
    event = next(e for e in pipeline.events if e.type == "message" and e.direction == "inbound")
    judge = stub_judge(**{event.text[:20]: {"sentiment": "neutral", "confidence": 0.9,
                                            "snooze_hint": "2020-01-01"}})
    judgement, status = sentiment.judge_message(event, pipeline, judge)
    assert status == llm.OK
    assert judgement.snooze_hint is None


def test_sentiment_risk_is_scaled_by_confidence(config, pipelines):
    pipeline = next(p for p in pipelines if any(
        e.type == "message" and e.direction == "inbound" for e in p.events))
    event = next(e for e in pipeline.events if e.type == "message" and e.direction == "inbound")
    confident = sentiment.judge_pipeline(pipeline, stub_judge(**{
        event.text[:20]: {"sentiment": "cooling", "confidence": 1.0, "snooze_hint": None}}))
    hesitant = sentiment.judge_pipeline(pipeline, stub_judge(**{
        event.text[:20]: {"sentiment": "cooling", "confidence": 0.2, "snooze_hint": None}}))
    assert max(confident["risk"].values()) > max(hesitant["risk"].values())


def test_only_inbound_personal_messages_are_judged(config, pipelines):
    """§6's cost model: ~1 call per inbound message, not per event."""
    pipeline = next(p for p in pipelines if len(p.events) > 6)
    bundle = sentiment.judge_pipeline(pipeline, stub_judge())
    expected = sum(1 for e in pipeline.events
                   if e.type == "message" and e.kind == "personal" and e.direction == "inbound")
    assert len(bundle["statuses"]) == expected


# --- prompt context: disambiguating a date in the reply -------------------
#
# Found live against Groq/llama-3.3-70b-versatile: cand-0031 (a real gradual-slowdown
# ghost, demo/pipelines) answers "what's your earliest start date?" with "Probably
# mid-July?" - and without the recruiter's question for context, the model read that
# as a vacation notice and suppressed her score to green. See PROGRESS.md.

def test_preceding_outbound_returns_the_question_being_answered():
    events = [
        Event(id=1, ts=datetime(2026, 5, 1, 9, tzinfo=UTC), type="message", direction="outbound",
              channel="email", kind="personal", text="Quick one - what's your earliest start date?"),
        Event(id=2, ts=datetime(2026, 5, 1, 10, tzinfo=UTC), type="message", direction="inbound",
              channel="email", kind="personal", text="Probably mid-July?"),
    ]
    pipeline = Pipeline(candidate_id="c", job_id="j", job_title="Nurse", current_stage="screen", events=events)
    assert sentiment.preceding_outbound(events[1], pipeline) == "Quick one - what's your earliest start date?"


def test_preceding_outbound_is_none_for_the_opening_message():
    events = [Event(id=1, ts=datetime(2026, 5, 1, 9, tzinfo=UTC), type="message", direction="inbound",
                    channel="email", kind="personal", text="Hi, saw your posting!")]
    pipeline = Pipeline(candidate_id="c", job_id="j", job_title="Nurse", current_stage="screen", events=events)
    assert sentiment.preceding_outbound(events[0], pipeline) is None


def test_preceding_outbound_ignores_bulk_and_looks_only_backward():
    events = [
        Event(id=1, ts=datetime(2026, 5, 1, 9, tzinfo=UTC), type="message", direction="outbound",
              channel="email", kind="personal", text="What's your earliest start date?"),
        Event(id=2, ts=datetime(2026, 5, 1, 9, 30, tzinfo=UTC), type="message", direction="outbound",
              channel="email", kind="bulk", text="Monthly newsletter"),
        Event(id=3, ts=datetime(2026, 5, 1, 10, tzinfo=UTC), type="message", direction="inbound",
              channel="email", kind="personal", text="Probably mid-July?"),
        Event(id=4, ts=datetime(2026, 5, 2, 9, tzinfo=UTC), type="message", direction="outbound",
              channel="email", kind="personal", text="Great, thank you!"),
    ]
    pipeline = Pipeline(candidate_id="c", job_id="j", job_title="Nurse", current_stage="screen", events=events)
    # Not the bulk message, and not the outbound that comes *after* the reply.
    assert sentiment.preceding_outbound(events[2], pipeline) == "What's your earliest start date?"


def test_the_prompt_includes_the_question_being_answered():
    events = [
        Event(id=1, ts=datetime(2026, 5, 1, 9, tzinfo=UTC), type="message", direction="outbound",
              channel="email", kind="personal", text="What's your earliest start date?"),
        Event(id=2, ts=datetime(2026, 5, 1, 10, tzinfo=UTC), type="message", direction="inbound",
              channel="email", kind="personal", text="Probably mid-July?"),
    ]
    pipeline = Pipeline(candidate_id="c", job_id="j", job_title="Nurse", current_stage="screen", events=events)
    prompt = sentiment.build_prompt(events[1], pipeline, "screen")
    assert "What's your earliest start date?" in prompt
    assert "never about the JOB" in prompt  # the disambiguation rule is present


def test_the_prompt_omits_the_context_block_for_an_opening_message():
    event = Event(id=1, ts=datetime(2026, 5, 1, 9, tzinfo=UTC), type="message", direction="inbound",
                  channel="email", kind="personal", text="Hi, saw your posting!")
    pipeline = Pipeline(candidate_id="c", job_id="j", job_title="Nurse", current_stage="screen", events=[event])
    prompt = sentiment.build_prompt(event, pipeline, "screen")
    assert "replying to" not in prompt


# --- §4 edge 1: the vacation fixture -------------------------------------

def test_vacation_snooze_suppresses_the_score(config, pipelines, scenarios):
    """§5 Phase 3 acceptance: 'vacation fixture suppresses correctly'.

    The candidate said they're away until the 20th; §4 edge 1 suppresses until the
    stated date + 2 days. Without the LLM pass this candidate is the engine's only
    false alarm, so this is the fix landing.
    """
    key = next(k for k, s in scenarios.items() if s == "vacation_snooze")
    pipeline = next(p for p in pipelines if (p.candidate_id, p.job_id) == key)

    judge = stub_judge(**{"traveling till the 20th": {
        "sentiment": "engaged", "confidence": 0.9, "snooze_hint": "2026-06-20"}})
    bundle = sentiment.judge_pipeline(pipeline, judge)
    assert bundle["snooze"], "the LLM pass must tag the snooze_hint"

    until = signals.snoozed_until(pipeline.events, NOW, bundle["snooze"])
    assert until == datetime(2026, 6, 22, tzinfo=UTC), "stated date + 2 days (§4 edge 1)"

    score = score_pipeline(pipeline, NOW, config, {"screen": 4.0, "sourced": 2.0},
                           sentiment_risk=bundle["risk"], snoozed_until=until)
    assert score["band"] == "green"
    assert score["recommended_action"] == "snooze"
    assert score["snoozed_until"] == until
    assert any(r["signal"] == "snoozed" for r in score["reasons"])


def test_the_snooze_expires_and_scoring_resumes(config, pipelines, scenarios):
    """Suppressed until the stated date + 2 days - not forever."""
    key = next(k for k, s in scenarios.items() if s == "vacation_snooze")
    pipeline = next(p for p in pipelines if (p.candidate_id, p.job_id) == key)
    bundle = sentiment.judge_pipeline(pipeline, stub_judge(**{"traveling till the 20th": {
        "sentiment": "engaged", "confidence": 0.9, "snooze_hint": "2026-06-20"}}))

    after = datetime(2026, 6, 23, tzinfo=UTC)
    until = signals.snoozed_until(pipeline.events, after, bundle["snooze"])
    score = score_pipeline(pipeline, after, config, {"screen": 4.0, "sourced": 2.0},
                           sentiment_risk=bundle["risk"], snoozed_until=until)
    assert score["recommended_action"] != "snooze"
    assert not any(r["signal"] == "snoozed" for r in score["reasons"])


def test_a_newer_reply_cancels_an_older_snooze(config):
    """Only the latest inbound counts - they came back early."""
    events = [
        Event(id=1, ts=datetime(2026, 6, 1, 9, tzinfo=UTC), type="message", direction="outbound",
              channel="email", kind="personal", text="Hi Sam, interested?"),
        Event(id=2, ts=datetime(2026, 6, 2, 9, tzinfo=UTC), type="message", direction="inbound",
              channel="email", kind="personal", text="Away till the 20th, will reply after"),
        Event(id=3, ts=datetime(2026, 6, 5, 9, tzinfo=UTC), type="message", direction="inbound",
              channel="email", kind="personal", text="Back early actually - let's talk"),
    ]
    hints = {2: date(2026, 6, 20)}
    assert signals.snoozed_until(events, datetime(2026, 6, 4, tzinfo=UTC), hints) is not None
    assert signals.snoozed_until(events, datetime(2026, 6, 10, tzinfo=UTC), hints) is None


# --- wiring into the score ------------------------------------------------

def test_sentiment_cannot_exceed_its_configured_weight(config, pipelines):
    """§3.2: 'it can never exceed its configured weight'."""
    pipeline = next(p for p in pipelines if any(
        e.type == "message" and e.kind == "personal" and e.direction == "inbound" for e in p.events))
    event = next(e for e in pipeline.events
                if e.type == "message" and e.kind == "personal" and e.direction == "inbound")
    dwell = {"screen": 4.0, "sourced": 2.0, "interview_1": 5.0}
    engaged = sentiment.judge_pipeline(pipeline, stub_judge(**{
        event.text[:20]: {"sentiment": "engaged", "confidence": 1.0, "snooze_hint": None}}))
    negative = sentiment.judge_pipeline(pipeline, stub_judge(**{
        event.text[:20]: {"sentiment": "negative", "confidence": 1.0, "snooze_hint": None}}))

    low = score_pipeline(pipeline, NOW, config, dwell, sentiment_risk=engaged["risk"])
    high = score_pipeline(pipeline, NOW, config, dwell, sentiment_risk=negative["risk"])
    assert high["score"] - low["score"] <= config["weights"]["last_sentiment"]


def test_an_unavailable_sentiment_leaves_the_score_on_a_0_100_scale(config, pipelines):
    """Unavailable is not the same as calm: it leaves the denominator, not scores 0."""
    pipeline = next(p for p in pipelines if p.candidate_id == "cand-0026")
    dwell = {"screen": 4.0}
    without = score_pipeline(pipeline, NOW, config, dwell, sentiment_risk=None)
    quiet = score_pipeline(pipeline, NOW, config, dwell, sentiment_risk={
        e.id: 0.0 for e in pipeline.events})
    assert not any(r["signal"] == "last_sentiment" for r in without["reasons"])
    assert without["score"] > quiet["score"], "a calm signal should dilute; an absent one should not"


def test_llm_error_marks_the_status_but_still_scores(config, pipelines):
    """Rule 0.5: record llm_error and continue with the deterministic fallback."""
    index = {(p.candidate_id, p.job_id): sentiment.judge_pipeline(p, always_failing_judge)
             for p in pipelines}
    scores = score_all(pipelines, NOW, config, index)
    errored = [s for s in scores if s["status"] == "llm_error"]
    assert errored, "a run where every judgement failed must say so"
    for score in scores:
        assert score["reasons"]
        assert 0 <= score["score"] <= 100


def _sentiment_transport(calls):
    """A live-looking model that answers every sentiment prompt."""
    import httpx

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{
            "text": '{"sentiment": "cooling", "confidence": 0.8, "snooze_hint": null}'}]}}]})
    return httpx.MockTransport(handler)


def test_a_warm_cache_rerun_makes_zero_api_calls_end_to_end(config, pipelines, tmp_path, monkeypatch):
    """§5 Phase 3 acceptance: 'warm-cache rerun makes 0 API calls'.

    The whole dataset, through the real judge() - not a stub.
    """
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-a-real-secret")
    calls = []
    subset = pipelines[:6]

    def judge(prompt, schema, **kwargs):
        return llm.judge(prompt, schema, cache_dir=tmp_path,
                         transport=_sentiment_transport(calls), sleeper=lambda s: None)

    cold = sentiment.judge_dataset(subset, judge)
    assert calls, "the cold run must actually call the model"
    cold_calls = len(calls)

    warm = sentiment.judge_dataset(subset, judge)
    assert len(calls) == cold_calls, "a warm-cache rerun must make zero API calls"
    assert warm == cold, "and must produce identical judgements (§4 edge 21)"


def test_pulling_the_api_key_mid_run_still_completes(config, pipelines, tmp_path, monkeypatch):
    """§5 Phase 3 acceptance: 'pulling the API key mid-run still completes with fallbacks'."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-a-real-secret")
    calls = []
    subset = pipelines[:8]

    def judge(prompt, schema, **kwargs):
        if len(calls) >= 3:  # the quota dies / the key is revoked, mid-run
            monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        return llm.judge(prompt, schema, cache_dir=tmp_path,
                         transport=_sentiment_transport(calls), sleeper=lambda s: None)

    index = sentiment.judge_dataset(subset, judge)
    statuses = [s for b in index.values() for s in b["statuses"]]
    assert llm.OK in statuses and llm.LLM_ERROR in statuses, "the run must span both paths"

    scores = score_all(subset, NOW, config, index)
    assert len(scores) == len(subset), "the run completes for every candidate"
    for score in scores:
        assert score["reasons"] and 0 <= score["score"] <= 100


def test_sentiment_is_read_point_in_time(config, pipelines):
    """Rule 0.7: replaying day D uses the sentiment of the message current at D."""
    pipeline = next(p for p in pipelines if p.candidate_id == "cand-0026")
    inbound = [e for e in pipeline.events
               if e.type == "message" and e.kind == "personal" and e.direction == "inbound"]
    risk = {e.id: (1.0 if e is inbound[-1] else 0.0) for e in inbound}
    before_last = inbound[-1].ts - timedelta(days=1)
    assert signals.last_sentiment(pipeline.events, before_last, config, risk) == 0.0
    assert signals.last_sentiment(pipeline.events, NOW, config, risk) == 1.0
