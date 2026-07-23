"""Nudge drafting, guardrails and the send gate (§3.3, §4 edges 14, 15, 16).

Rule 0.8: none of this may be enforceable only by the prompt. Every test here uses a
model that is actively trying to break the rules.
"""

from datetime import datetime, timedelta, timezone

import pytest

from ea import llm, nudge
from ea.generate import NOW, build_dataset
from ea.schemas import Event, Pipeline
from ea.score import load_config, load_pipelines

UTC = timezone.utc


@pytest.fixture(scope="module")
def config():
    return load_config()


@pytest.fixture(scope="module")
def templates():
    return nudge.load_templates()


@pytest.fixture(scope="module")
def pipelines():
    return load_pipelines("data/pipelines")


@pytest.fixture(scope="module")
def scenarios():
    return {(p["candidate_id"], p["job_id"]): s for s, p in build_dataset()}


@pytest.fixture(scope="module")
def ghost(pipelines):
    """A red candidate whose ball is in their court: the nudge queue's whole point."""
    return next(p for p in pipelines if p.candidate_id == "cand-0027")


def fixed_judge(*drafts):
    """A model that returns these drafts in order, regardless of the prompt."""
    queue = list(drafts)

    def _judge(prompt, schema, **kwargs):
        if not queue:
            return None, llm.LLM_ERROR
        return schema.model_validate(queue.pop(0)), llm.OK
    return _judge


CLEAN = {"subject": "Checking in on the ICU role",
         "body": "Hi Priya, just checking in about the role - no rush at all. "
                 "If you'd still like to talk, reply with a line and I'll pick it up. "
                 "If not, tell me and I'll close it out.",
         "channel": "email"}


# --- §3.3 guardrails ------------------------------------------------------

@pytest.mark.parametrize("body, expected", [
    ("This offer expires on Friday, act now!", "deadline_pressure"),
    ("Last chance to take the role.", "deadline_pressure"),
    ("You must decide by tomorrow.", "deadline_pressure"),
    ("The role is closing soon - urgent.", "deadline_pressure"),
    ("Reply within 48 hours please.", "deadline_pressure"),
    ("The salary is $95,000 and we can move.", "compensation_figure"),
    ("We can offer 120k for this position.", "compensation_figure"),
    ("The hourly rate is competitive.", "compensation_figure"),
    ("It pays €45 per hour.", "compensation_figure"),
    ("The team loved you and wants to move ahead.", "fabricated_praise"),
    ("They were impressed by you in the interview.", "fabricated_praise"),
    ("You got glowing feedback from the panel.", "fabricated_praise"),
    ("You're our top candidate right now.", "fabricated_praise"),
])
def test_guardrail_regexes_catch_seeded_violations(body, expected, ghost, config):
    """§5 Phase 3 acceptance: 'guardrail regexes catch seeded violations'."""
    draft = nudge.NudgeDraft(subject="Following up", body=body, channel="email")
    assert expected in nudge.guardrail_violations(draft, ghost, NOW)


def test_a_clean_draft_passes(ghost):
    assert nudge.guardrail_violations(nudge.NudgeDraft(**CLEAN), ghost, NOW) == []


def test_violations_in_the_subject_are_caught_too(ghost):
    draft = nudge.NudgeDraft(subject="Last chance!", body="Hi, checking in about the role.", channel="email")
    assert "deadline_pressure" in nudge.guardrail_violations(draft, ghost, NOW)


def test_praise_is_allowed_only_when_an_interview_actually_happened(pipelines, config):
    """§3.3: forbidden 'unless an interview event with positive outcome exists'."""
    draft = nudge.NudgeDraft(subject="Following up",
                             body="Thanks again - the team really liked meeting you.", channel="email")
    interviewed = next(p for p in pipelines if any(
        e.type == "interview" and e.outcome == "completed" for e in p.events))
    not_interviewed = next(p for p in pipelines if not any(e.type == "interview" for e in p.events))

    assert "fabricated_praise" not in nudge.guardrail_violations(draft, interviewed, NOW)
    assert "fabricated_praise" in nudge.guardrail_violations(draft, not_interviewed, NOW)


def test_praise_about_a_no_show_interview_is_still_fabrication(pipelines):
    """A no_show is an interview event, but not a positive outcome."""
    no_show = next(p for p in pipelines if any(
        e.type == "interview" and e.outcome == "no_show" for e in p.events))
    draft = nudge.NudgeDraft(subject="Hi", body="The team loved you!", channel="email")
    assert "fabricated_praise" in nudge.guardrail_violations(draft, no_show, NOW)


def test_sms_length_is_enforced(ghost):
    """§3.3: SMS <= 320 chars."""
    long_sms = nudge.NudgeDraft(subject="", body="x" * 321, channel="sms")
    assert "sms_too_long" in nudge.guardrail_violations(long_sms, ghost, NOW)
    ok_sms = nudge.NudgeDraft(subject="", body="x" * 320, channel="sms")
    assert "sms_too_long" not in nudge.guardrail_violations(ok_sms, ghost, NOW)


# --- §3.3 / §4 edge 16: draft -> regenerate -> template -------------------

def test_a_clean_first_draft_is_used_as_is(ghost, config, templates):
    result = nudge.draft_nudge(ghost, NOW, config, "email", templates, judge=fixed_judge(CLEAN))
    assert result["source"] == "llm"
    assert result["attempts"] == 1
    assert result["violations"] == []


def test_a_bad_draft_is_regenerated_once_then_accepted(ghost, config, templates):
    bad = {**CLEAN, "body": "This expires Friday - act now!"}
    result = nudge.draft_nudge(ghost, NOW, config, "email", templates, judge=fixed_judge(bad, CLEAN))
    assert result["source"] == "llm"
    assert result["attempts"] == 2


def test_a_forced_bad_draft_ends_at_the_safe_template(ghost, config, templates):
    """§5 Phase 3 acceptance + §4 edge 16: 'must end at template, never sent raw'."""
    bad = {**CLEAN, "body": "The team loved you! Salary is $120,000 but this expires Friday - act now."}
    result = nudge.draft_nudge(ghost, NOW, config, "email", templates, judge=fixed_judge(bad, bad))

    assert result["source"] == "template"
    assert result["status"] == "guardrail_fallback"
    assert set(result["violations"]) >= {"deadline_pressure", "compensation_figure", "fabricated_praise"}
    assert "loved you" not in result["draft"]["body"]
    assert "$" not in result["draft"]["body"]
    assert nudge.guardrail_violations(nudge.NudgeDraft(**result["draft"]), ghost, NOW) == []


def test_the_regeneration_prompt_names_the_violations(ghost, config, templates):
    prompts = []

    def recording_judge(prompt, schema, **kwargs):
        prompts.append(prompt)
        return schema.model_validate({**CLEAN, "body": "Act now, this expires!"}), llm.OK

    nudge.draft_nudge(ghost, NOW, config, "email", templates, judge=recording_judge)
    assert len(prompts) == 2
    assert "rejected" in prompts[1] and "deadline" in prompts[1].lower()


def test_an_llm_error_lands_on_the_template_without_a_second_call(ghost, config, templates):
    """Rule 0.5: a broken model gets a template, not a retry loop."""
    calls = []

    def broken(prompt, schema, **kwargs):
        calls.append(prompt)
        return None, llm.LLM_ERROR

    result = nudge.draft_nudge(ghost, NOW, config, "email", templates, judge=broken)
    assert result["source"] == "template"
    assert result["status"] == "llm_error"
    assert len(calls) == 1
    assert result["draft"]["body"].strip()


def test_every_safe_template_passes_its_own_guardrails(pipelines, config, templates):
    """The floor has to be clean for every candidate and channel, or it isn't a floor."""
    for pipeline in pipelines[:20]:
        for channel in ("email", "sms"):
            draft = nudge.safe_template(pipeline, NOW, channel, templates)
            assert nudge.guardrail_violations(draft, pipeline, NOW) == []
            assert "{" not in draft.body, "an unfilled placeholder escaped"


def test_the_template_greets_by_name_when_we_know_it(pipelines, config, templates):
    """Only some of our own intros contain a name ("Hi Jenna - ..." vs "Hi! I came across...")."""
    named = next(p for p in pipelines if nudge.first_name(p) != "there")
    draft = nudge.safe_template(named, NOW, "email", templates)
    assert nudge.first_name(named) in draft.body


def test_an_unknown_name_degrades_to_a_neutral_greeting(config, templates):
    """§2.1 has no name field, so a greeting we never sent means we don't know it."""
    pipeline = Pipeline(candidate_id="c", job_id="j", job_title="Nurse", current_stage="screen",
                        events=[Event(id=1, ts=NOW - timedelta(days=9), type="message", direction="outbound",
                                      channel="email", kind="personal", text="Are you interested in this role?")])
    assert nudge.first_name(pipeline) == "there"
    assert "there" in nudge.safe_template(pipeline, NOW, "email", templates).body


# --- rule 0.8 / §4 edges 14, 15: the gate is code ------------------------

def test_do_not_contact_is_blocked_before_the_model_is_ever_asked(pipelines, config, templates):
    """§4 edge 14: hard-checked in code, not in a prompt."""
    dnc = next(p for p in pipelines if p.do_not_contact)
    calls = []

    def spy(prompt, schema, **kwargs):
        calls.append(prompt)
        return schema.model_validate(CLEAN), llm.OK

    result = nudge.draft_nudge(dnc, NOW, config, "email", templates, judge=spy)
    assert result["draft"] is None
    assert result["blocked_reason"] == "do_not_contact"
    assert calls == [], "a do_not_contact candidate's text must never reach the model"


def test_the_nudge_cap_escalates_instead_of_sending_a_fourth(config, templates):
    """§4 edge 15: 'A red candidate past the cap -> escalate, not a 4th nudge'."""
    base = NOW - timedelta(days=40)
    events = [
        Event(id=1, ts=base, type="message", direction="outbound", channel="email",
              kind="personal", text="Hi Dana, interested in the ICU role?"),
        Event(id=2, ts=base + timedelta(hours=2), type="message", direction="inbound",
              channel="email", kind="personal", text="Yes! Tell me more please."),
    ]
    def with_chases(n: int) -> Pipeline:
        chases = [Event(id=10 + i, ts=base + timedelta(days=5 + 5 * i), type="message",
                        direction="outbound", channel="email", kind="personal",
                        text=f"Just following up ({i})") for i in range(n)]
        return Pipeline(candidate_id="c", job_id="j", job_title="Nurse - ICU",
                        current_stage="screen", events=events + chases)

    # They replied last, so it isn't our move to nudge - it's our move to answer (§4 edge 7).
    assert nudge.nudge_gate(with_chases(0), NOW, config) == (False, "ball_in_company_court")

    # One and two unanswered chases: still inside the cap of 3.
    assert nudge.nudge_gate(with_chases(1), NOW, config)[0] is True
    assert nudge.nudge_gate(with_chases(2), NOW, config)[0] is True

    capped = with_chases(3)
    assert nudge.nudge_gate(capped, NOW, config) == (False, "nudge_cap_reached")
    assert nudge.draft_nudge(capped, NOW, config, "email", templates, judge=fixed_judge(CLEAN))["draft"] is None


def test_min_days_between_nudges_is_enforced(config, ghost):
    """§2.4: min_days_between_nudges = 4."""
    last_out = max(e.ts for e in ghost.events if e.type == "message" and e.direction == "outbound")
    assert nudge.nudge_gate(ghost, last_out + timedelta(days=1), config) == (False, "too_soon")
    assert nudge.nudge_gate(ghost, last_out + timedelta(days=5), config)[0] is True


def test_a_withdrawn_candidate_is_never_nudged(pipelines, config, scenarios):
    """§4 edge 2."""
    key = next(k for k, s in scenarios.items() if s == "withdrawal")
    pipeline = next(p for p in pipelines if (p.candidate_id, p.job_id) == key)
    assert nudge.nudge_gate(pipeline, NOW, config) == (False, "withdrew")


def test_ball_in_the_companys_court_blocks_the_nudge(pipelines, config, scenarios):
    """§4 edge 7: the correct action is to reply to them, not to nudge them."""
    key = next(k for k, s in scenarios.items() if s == "company_ghost")
    pipeline = next(p for p in pipelines if (p.candidate_id, p.job_id) == key)
    assert nudge.nudge_gate(pipeline, NOW, config) == (False, "ball_in_company_court")


# --- §2.4 send policy -----------------------------------------------------

def test_next_send_time_respects_quiet_hours(config):
    """quiet_hours_utc: [20, 7]."""
    late = datetime(2026, 6, 10, 22, 30, tzinfo=UTC)      # a Wednesday night
    assert nudge.next_send_time(late, config) == datetime(2026, 6, 11, 7, tzinfo=UTC)
    early = datetime(2026, 6, 10, 3, 0, tzinfo=UTC)
    assert nudge.next_send_time(early, config) == datetime(2026, 6, 10, 7, tzinfo=UTC)
    fine = datetime(2026, 6, 10, 11, 0, tzinfo=UTC)
    assert nudge.next_send_time(fine, config) == fine


def test_next_send_time_skips_the_weekend(config):
    """skip_weekends: true."""
    saturday = datetime(2026, 6, 13, 11, 0, tzinfo=UTC)
    assert saturday.weekday() == 5
    sent = nudge.next_send_time(saturday, config)
    assert sent.weekday() == 0 and sent == datetime(2026, 6, 15, 7, tzinfo=UTC)
