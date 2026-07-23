"""Synthetic pipeline generator + gold labeler (PLAN.md Phase 1).

No LLM, no network. Deterministic: `random.seed(42)` -> byte-identical output.

Produces 60 pipeline files across 3 jobs:
    25 completers, 15 candidate-ghosts, 8 company-ghosted, 4 withdrawals,
    8 hard cases from §4.
The dual-job hard case is a second job file for a candidate who is already a
completer, so the dataset is 60 files across 59 unique candidates.

Labels are derived by `label_pipeline()`, which implements the frozen rule in
§2.3 — the generator never writes an intended label straight to disk, it asserts
that the rule reproduces what each scenario meant to build.
"""

from __future__ import annotations

import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ea.schemas import GoldLabel, Pipeline

UTC = timezone.utc

# Everything is generated relative to this instant so the dataset is stable.
NOW = datetime(2026, 6, 15, 0, 0, 0, tzinfo=UTC)

SEED = 42

JOBS = [
    ("job-01", "Registered Nurse - ICU"),
    ("job-02", "Physical Therapist - Outpatient"),
    ("job-03", "Medical Assistant - Cardiology"),
]

REPO_ROOT = Path(__file__).resolve().parents[2]
PIPELINES_DIR = REPO_ROOT / "data" / "pipelines"
GOLD_LABELS_PATH = REPO_ROOT / "data" / "gold_labels.json"
README_DATA_PATH = REPO_ROOT / "README_DATA.md"

OUTBOUND_INTRO = [
    "Hi {first}! I came across your profile and thought of our {title} opening. Do you have 15 minutes this week?",
    "Hi {first} - we're hiring a {title} and your background lines up well. Would you be open to a quick chat?",
    "Hello {first}, I'm recruiting for a {title} role and would love to tell you about the team. Any interest?",
]
INBOUND_WARM = [
    "Thanks for reaching out, I'd love to hear more!",
    "Hi! Yes, I'm interested - the schedule is what matters most to me. When can we talk?",
    "Appreciate you thinking of me. I'm open to hearing about it, what does the shift pattern look like?",
]
OUTBOUND_SCHEDULE = [
    "Great - are you free Tuesday at 2pm or Wednesday at 10am for a 30 minute call?",
    "Wonderful. I have Thursday morning open, does 9am work on your end?",
]
INBOUND_CONFIRM = [
    "Tuesday at 2pm works for me, thank you!",
    "Thursday 9am is perfect. Looking forward to it.",
]
OUTBOUND_DEBRIEF = [
    "Thanks for making time today - how did the conversation feel from your side?",
    "Great speaking with you. Any questions that came up after our call?",
]
INBOUND_POSITIVE = [
    "It went really well, the unit sounds like a great fit. What are the next steps?",
    "I enjoyed it a lot - I'd be excited to keep going.",
]
INBOUND_ACCEPT = [
    "I've reviewed the offer and I'm accepting - thank you so much!",
    "Yes! I'm in. Please send the paperwork whenever you're ready.",
]
OUTBOUND_FOLLOWUP = [
    "Just checking in on my note from last week - still interested in moving forward?",
    "Hi {first}, wanted to make sure this didn't get buried. Are you still keen on the {title} role?",
    "Following up here - happy to answer anything that's on your mind.",
    "Hi {first} - circling back one more time in case the timing was off.",
]
BULK_NEWSLETTER = [
    "This month at Cedar Health: 40 new openings, our nurse residency program, and a note from our CNO.",
    "Newsletter: shift bonuses are back for summer, plus three ways to grow your clinical career with us.",
]
FIRST_NAMES = [
    "Sarah", "Marcus", "Priya", "Devon", "Elena", "Tomas", "Amara", "Jonah",
    "Nadia", "Caleb", "Rosa", "Ivan", "Leah", "Owen", "Farah", "Grace",
    "Miles", "Dana", "Hugo", "Beatriz", "Noor", "Sam", "Iris", "Theo",
    "Malik", "Jenna", "Ravi", "Clara", "Otto", "Yusuf",
]

TERMINAL_SUCCESS_STAGES = {"hired"}


# --------------------------------------------------------------------------
# tiny event builders
# --------------------------------------------------------------------------

def _iso(ts: datetime) -> str:
    return ts.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _add(events: list[dict], ts: datetime, **fields) -> dict:
    event = {"id": len(events) + 1, "ts": _iso(ts), **fields}
    events.append(event)
    return event


def _msg(events: list[dict], ts: datetime, direction: str, text: str, kind: str = "personal", channel: str = "email") -> dict:
    return _add(events, ts, type="message", direction=direction, channel=channel, kind=kind, text=text)


def _pipeline(candidate_id: str, job: tuple[str, str], current_stage: str, events: list[dict], do_not_contact: bool = False) -> dict:
    return {
        "candidate_id": candidate_id,
        "job_id": job[0],
        "job_title": job[1],
        "current_stage": current_stage,
        "do_not_contact": do_not_contact,
        "events": events,
    }


def _business_hours(ts: datetime) -> datetime:
    """Nudge a timestamp onto a weekday between 08:00 and 18:00 UTC."""
    while ts.weekday() >= 5:
        ts += timedelta(days=1)
    if ts.hour < 8:
        ts = ts.replace(hour=8 + (ts.minute % 3))
    if ts.hour > 18:
        ts = (ts + timedelta(days=1)).replace(hour=9)
        while ts.weekday() >= 5:
            ts += timedelta(days=1)
    return ts


def _business_hours_back(ts: datetime) -> datetime:
    """Like `_business_hours` but nudges backwards.

    Anchors measured back from NOW (a silence window) must never drift forward -
    that would silently shorten the silence they are meant to guarantee.
    """
    while ts.weekday() >= 5:
        ts -= timedelta(days=1)
    if ts.hour < 8 or ts.hour > 18:
        ts = ts.replace(hour=16, minute=20)
        while ts.weekday() >= 5:
            ts -= timedelta(days=1)
    return ts


def _friday_before(ts: datetime) -> datetime:
    while ts.weekday() != 4:
        ts -= timedelta(days=1)
    return ts


# --------------------------------------------------------------------------
# the frozen label rule (§2.3)
# --------------------------------------------------------------------------

def _parse(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


def _personal_messages(events: list[dict]) -> list[dict]:
    return [e for e in events if e["type"] == "message" and e.get("kind") == "personal"]


def _sorted_events(events: list[dict]) -> list[dict]:
    # §4 edge 6: out-of-order files are legal on disk; labeling reads them in ts order.
    seen: list[str] = []
    unique: list[dict] = []
    for event in events:
        key = json.dumps(event, sort_keys=True)
        if key in seen:
            continue
        seen.append(key)
        unique.append(event)
    return sorted(unique, key=lambda e: (_parse(e["ts"]), e["id"]))


def ball_in_court(events: list[dict]) -> str:
    """Whose turn is it? Last unanswered personal outbound -> candidate's court."""
    personal = _personal_messages(_sorted_events(events))
    if not personal:
        return "company"
    return "candidate" if personal[-1]["direction"] == "outbound" else "company"


def label_pipeline(pipeline: dict, now: datetime = NOW) -> dict:
    """Apply the frozen §2.3 label rule to one pipeline. Returns a GoldLabel dict."""
    events = _sorted_events(pipeline["events"])
    key = {"candidate_id": pipeline["candidate_id"], "job_id": pipeline["job_id"]}

    if any(e["type"] == "withdrawal" for e in events):
        # §4 edge 2: a withdrawal is an answer, not a ghost.
        return {**key, "outcome": "withdrew"}

    if pipeline["current_stage"] in TERMINAL_SUCCESS_STAGES:
        return {**key, "outcome": "completed"}

    personal = _personal_messages(events)
    if not personal:
        # §4 edge 8: never personally touched -> nothing to ghost on.
        return {**key, "outcome": "completed"}

    inbound = [e for e in personal if e["direction"] == "inbound"]
    if not inbound:
        # Never engaged at all. §2.3 derives ghost_onset from the last inbound, so
        # with no inbound there is no basis for a ghost label either way.
        return {**key, "outcome": "completed"}

    # "Silence" is the candidate's silence, measured from their last personal message -
    # the same anchor §2.3 uses for ghost_onset. Unanswered chase outbounds do not
    # reset it, and bulk mail is not a touch (§4 edge 8).
    last_inbound = _parse(inbound[-1]["ts"])
    silence_days = (now - last_inbound).total_seconds() / 86400
    if silence_days < 14:
        return {**key, "outcome": "completed"}

    if ball_in_court(events) == "company":
        # §4 edge 7: looks like a ghost, isn't one. Never a candidate ghost.
        return {**key, "outcome": "company_ghosted"}

    return {**key, "outcome": "ghosted", "ghost_onset": _iso(last_inbound + timedelta(days=1))}


# --------------------------------------------------------------------------
# scenario builders
# --------------------------------------------------------------------------

def _opening_exchange(events: list[dict], t: datetime, first: str, title: str, rng: random.Random, latency_h: float) -> datetime:
    _add(events, t, type="stage_change", stage="sourced")
    t = _business_hours(t + timedelta(minutes=5))
    _msg(events, t, "outbound", rng.choice(OUTBOUND_INTRO).format(first=first, title=title))
    t = _business_hours(t + timedelta(hours=latency_h))
    _msg(events, t, "inbound", rng.choice(INBOUND_WARM))
    return t


def _screen_exchange(events: list[dict], t: datetime, rng: random.Random, latency_h: float) -> datetime:
    t = _business_hours(t + timedelta(days=1))
    _add(events, t, type="stage_change", stage="screen")
    t = _business_hours(t + timedelta(minutes=10))
    _msg(events, t, "outbound", rng.choice(OUTBOUND_SCHEDULE))
    t = _business_hours(t + timedelta(hours=latency_h))
    _msg(events, t, "inbound", rng.choice(INBOUND_CONFIRM))
    return t


def build_completer(candidate_id: str, job: tuple[str, str], first: str, rng: random.Random, slow: bool) -> dict:
    latency_h = rng.uniform(38, 58) if slow else rng.uniform(2, 6)
    t = _business_hours(NOW - timedelta(days=rng.randint(44, 60)))
    t = _opening_exchange(events := [], t, first, job[1], rng, latency_h)
    t = _screen_exchange(events, t, rng, latency_h)

    t = _business_hours(t + timedelta(days=3))
    _add(events, t, type="stage_change", stage="interview_1")
    _add(events, t + timedelta(hours=2), type="interview", stage="interview_1", outcome="completed")
    t = _business_hours(t + timedelta(days=1))
    _msg(events, t, "outbound", rng.choice(OUTBOUND_DEBRIEF))
    t = _business_hours(t + timedelta(hours=latency_h))
    _msg(events, t, "inbound", rng.choice(INBOUND_POSITIVE))

    t = _business_hours(t + timedelta(days=2))
    _add(events, t, type="stage_change", stage="interview_2")
    _add(events, t + timedelta(days=3), type="interview", stage="interview_2", outcome="completed")
    t = _business_hours(t + timedelta(days=5))
    _add(events, t, type="offer", stage="offer", outcome="extended")
    t = _business_hours(t + timedelta(minutes=15))
    _msg(events, t, "outbound", "The team would like to move forward - I've sent the offer details over. Take your time reviewing it.")
    t = _business_hours(t + timedelta(hours=latency_h))
    _msg(events, t, "inbound", rng.choice(INBOUND_ACCEPT))
    t = _business_hours(t + timedelta(hours=3))
    _add(events, t, type="offer", stage="offer", outcome="accepted")
    _add(events, t + timedelta(minutes=5), type="stage_change", stage="hired")
    return _pipeline(candidate_id, job, "hired", events)


def build_candidate_ghost(candidate_id: str, job: tuple[str, str], first: str, rng: random.Random, pattern: str, do_not_contact: bool = False) -> dict:
    """Ends on unanswered personal outbounds with >= 14 days of candidate silence."""
    quiet_days = rng.randint(16, 40)
    events: list[dict] = []
    stage = "screen"

    if pattern == "sudden_stop":
        latency_h = rng.uniform(2, 5)
        t = _business_hours(NOW - timedelta(days=quiet_days + rng.randint(10, 18)))
        t = _opening_exchange(events, t, first, job[1], rng, latency_h)
        t = _screen_exchange(events, t, rng, latency_h)
        last_inbound = t
        stage = "screen"

    elif pattern == "gradual_slowdown":
        latency_h = rng.uniform(2, 4)
        t = _business_hours(NOW - timedelta(days=quiet_days + rng.randint(20, 30)))
        t = _opening_exchange(events, t, first, job[1], rng, latency_h)
        t = _screen_exchange(events, t, rng, latency_h * 4)
        t = _business_hours(t + timedelta(days=2))
        _msg(events, t, "outbound", "Quick one - what's your earliest available start date?")
        t = _business_hours(t + timedelta(hours=latency_h * 12))
        _msg(events, t, "inbound", "Sorry for the slow reply, it's been a week. Probably mid-July?")
        last_inbound = t
        stage = "screen"

    elif pattern == "post_interview_fade":
        latency_h = rng.uniform(2, 6)
        t = _business_hours(NOW - timedelta(days=quiet_days + rng.randint(14, 22)))
        t = _opening_exchange(events, t, first, job[1], rng, latency_h)
        t = _screen_exchange(events, t, rng, latency_h)
        t = _business_hours(t + timedelta(days=3))
        _add(events, t, type="stage_change", stage="interview_1")
        _add(events, t + timedelta(hours=2), type="interview", stage="interview_1", outcome="completed")
        t = _business_hours(t + timedelta(days=1))
        _msg(events, t, "outbound", rng.choice(OUTBOUND_DEBRIEF))
        t = _business_hours(t + timedelta(hours=latency_h * 8))
        _msg(events, t, "inbound", "It was fine. I need to think about the commute honestly.")
        last_inbound = t
        stage = "interview_1"

    elif pattern == "no_show":
        latency_h = rng.uniform(3, 8)
        t = _business_hours(NOW - timedelta(days=quiet_days + rng.randint(8, 14)))
        t = _opening_exchange(events, t, first, job[1], rng, latency_h)
        t = _screen_exchange(events, t, rng, latency_h)
        last_inbound = t
        t = _business_hours(t + timedelta(days=2))
        _add(events, t, type="stage_change", stage="interview_1")
        _add(events, t + timedelta(hours=4), type="interview", stage="interview_1", outcome="no_show")
        stage = "interview_1"

    else:  # pragma: no cover - guarded by the scenario table
        raise ValueError(f"unknown ghost pattern {pattern}")

    # The company chases promptly - a recruiter who lets a lead sit for two weeks is
    # a company ghost (§4 edge 7), not a candidate ghost. §2.3 defines candidate
    # ghosting as silence *while the ball is in the candidate's court*, so the ball
    # has to land there right after their last reply and stay there.
    chase = _business_hours(max(
        last_inbound + timedelta(days=2 + rng.random() * 2),
        _last_ts(events) + timedelta(hours=18),
    ))
    for i in range(rng.randint(2, 3)):
        if chase >= NOW:
            break
        _msg(events, chase, "outbound", OUTBOUND_FOLLOWUP[i % len(OUTBOUND_FOLLOWUP)].format(first=first, title=job[1]))
        chase = _business_hours(chase + timedelta(days=rng.randint(4, 6)))

    assert _sorted_events(events)[-1]["direction"] == "outbound", "a ghost ends on an unanswered outbound"
    assert (NOW - last_inbound).days >= 14, "a candidate ghost must show >= 14 days of silence"
    return _pipeline(candidate_id, job, stage, events, do_not_contact=do_not_contact)


def _last_ts(events: list[dict]) -> datetime:
    return _parse(_sorted_events(events)[-1]["ts"])


def build_company_ghost(candidate_id: str, job: tuple[str, str], first: str, rng: random.Random) -> dict:
    """Candidate replied last and the company went quiet. Looks like a ghost, isn't one."""
    quiet_days = rng.randint(16, 45)
    latency_h = rng.uniform(1, 6)
    events: list[dict] = []
    t = _business_hours(NOW - timedelta(days=quiet_days + rng.randint(12, 22)))
    t = _opening_exchange(events, t, first, job[1], rng, latency_h)
    t = _screen_exchange(events, t, rng, latency_h)

    stage = "screen"
    if rng.random() < 0.5:
        t = _business_hours(t + timedelta(days=2))
        _add(events, t, type="stage_change", stage="interview_1")
        _add(events, t + timedelta(hours=3), type="interview", stage="interview_1", outcome="completed")
        stage = "interview_1"

    # The candidate's last message lands `quiet_days` before now, and nobody answers it.
    last = _business_hours_back(NOW - timedelta(days=quiet_days))
    assert last > _last_ts(events), "the candidate's final message must close the timeline"
    assert (NOW - last).days >= 14, "a company ghost must show >= 14 days of silence"
    _msg(events, last, "inbound", rng.choice([
        "That went great! Just following up on next steps whenever you have them.",
        "Hi - any update from the team? Still very interested.",
        "Checking in! I'm ready whenever you are, happy to do another round.",
    ]))
    return _pipeline(candidate_id, job, stage, events)


def build_withdrawal(candidate_id: str, job: tuple[str, str], first: str, rng: random.Random) -> dict:
    latency_h = rng.uniform(2, 10)
    events: list[dict] = []
    t = _business_hours(NOW - timedelta(days=rng.randint(25, 45)))
    t = _opening_exchange(events, t, first, job[1], rng, latency_h)
    t = _screen_exchange(events, t, rng, latency_h)
    t = _business_hours(t + timedelta(days=rng.randint(3, 9)))
    _msg(events, t, "inbound", rng.choice([
        "I have to be honest - I accepted another offer this morning. Thank you for everything.",
        "I've decided to stay at my current hospital, so I'd like to withdraw. Appreciate your time!",
    ]))
    _add(events, t + timedelta(minutes=5), type="withdrawal", stage="screen", outcome="candidate_withdrew")
    return _pipeline(candidate_id, job, "withdrawn", events)


# ---- the 8 hard cases (§4) ----------------------------------------------

def build_vacation_snooze(candidate_id: str, job: tuple[str, str], first: str, rng: random.Random) -> dict:
    """§4 edge 1: candidate announced a delay. Quiet, but not cooling."""
    events: list[dict] = []
    t = _business_hours(NOW - timedelta(days=13))
    t = _opening_exchange(events, t, first, job[1], rng, 3)
    t = _business_hours(t + timedelta(days=1))
    _msg(events, t, "outbound", rng.choice(OUTBOUND_SCHEDULE))
    t = _business_hours(t + timedelta(hours=4))
    _msg(events, t, "inbound", "I'm traveling till the 20th and won't have signal - I'll respond after that. Still very interested!")
    t = _business_hours(t + timedelta(hours=2))
    _msg(events, t, "outbound", "No problem at all, enjoy the trip. I'll reach out after the 20th.")
    _add(events, t + timedelta(minutes=10), type="stage_change", stage="screen")
    return _pipeline(candidate_id, job, "screen", events)


def build_bulk_only(candidate_id: str, job: tuple[str, str], first: str, rng: random.Random) -> dict:
    """§4 edge 8: newsletters are not a touch. This candidate was never contacted."""
    events: list[dict] = []
    t = _business_hours(NOW - timedelta(days=18))
    _add(events, t, type="stage_change", stage="sourced")
    for i in range(3):
        t = _business_hours(t + timedelta(days=4))
        _msg(events, t, "outbound", BULK_NEWSLETTER[i % len(BULK_NEWSLETTER)], kind="bulk")
    return _pipeline(candidate_id, job, "sourced", events)


def build_cold_start(candidate_id: str, job: tuple[str, str], first: str, rng: random.Random) -> dict:
    """§4 edge 9: one inbound message total - too thin to ever justify red."""
    events: list[dict] = []
    t = _business_hours(NOW - timedelta(days=12))
    _add(events, t, type="stage_change", stage="sourced")
    t = _business_hours(t + timedelta(minutes=5))
    _msg(events, t, "outbound", OUTBOUND_INTRO[0].format(first=first, title=job[1]))
    t = _business_hours(t + timedelta(hours=30))
    _msg(events, t, "inbound", "Maybe - can you send details?")
    t = _business_hours(t + timedelta(hours=2))
    _msg(events, t, "outbound", "Of course, here's the unit overview and shift pattern. Happy to talk it through.")
    return _pipeline(candidate_id, job, "sourced", events)


def build_ok_replier(candidate_id: str, job: tuple[str, str], first: str, rng: random.Random) -> dict:
    """§4 edge 11: terse but present. One 'ok' must never carry a red on its own."""
    events: list[dict] = []
    t = _business_hours(NOW - timedelta(days=9))
    t = _opening_exchange(events, t, first, job[1], rng, 3)
    t = _business_hours(t + timedelta(days=1))
    _msg(events, t, "outbound", rng.choice(OUTBOUND_SCHEDULE))
    t = _business_hours(t + timedelta(hours=5))
    _msg(events, t, "inbound", "ok")
    t = _business_hours(t + timedelta(hours=1))
    _msg(events, t, "outbound", "Booked - calendar invite is on its way.")
    _add(events, t + timedelta(minutes=10), type="stage_change", stage="screen")
    return _pipeline(candidate_id, job, "screen", events)


def build_weekend_gap(candidate_id: str, job: tuple[str, str], first: str, rng: random.Random) -> dict:
    """§4 edge 10: Friday-evening outbound, Monday-morning reply = ~1 business day."""
    events: list[dict] = []
    friday = _friday_before(NOW - timedelta(days=6)).replace(hour=18, minute=30)
    start = (friday - timedelta(days=11)).replace(hour=9, minute=0)  # the Monday before
    _add(events, start, type="stage_change", stage="sourced")
    _msg(events, start + timedelta(minutes=5), "outbound", OUTBOUND_INTRO[1].format(first=first, title=job[1]))
    _msg(events, start + timedelta(hours=3), "inbound", INBOUND_WARM[0])
    _add(events, start + timedelta(hours=4), type="stage_change", stage="screen")
    _msg(events, friday, "outbound", "One more thing before the weekend - can you confirm your license number when you get a chance?")
    monday = (friday + timedelta(days=3)).replace(hour=8, minute=40)
    _msg(events, monday, "inbound", "Morning! Sure - it's RN-4471209. Anything else you need?")
    return _pipeline(candidate_id, job, "screen", events)


def build_dual_job_second_file(candidate_id: str, job: tuple[str, str], first: str, rng: random.Random) -> dict:
    """§4 edge 5: same candidate, second job. Quiet here, but active on the other file."""
    events: list[dict] = []
    t = _business_hours(NOW - timedelta(days=13))
    _add(events, t, type="stage_change", stage="sourced")
    t = _business_hours(t + timedelta(minutes=5))
    _msg(events, t, "outbound", "Since we're already talking about the ICU role - would you also consider our {title} opening?".format(title=job[1]))
    t = _business_hours(t + timedelta(hours=6))
    _msg(events, t, "inbound", "Interesting! Let me focus on the first one and come back to this.")
    t = _business_hours(t + timedelta(days=6))
    _msg(events, t, "outbound", "No rush - the {title} req is still open if you want to look.".format(title=job[1]))
    return _pipeline(candidate_id, job, "sourced", events)


def build_out_of_order(candidate_id: str, job: tuple[str, str], first: str, rng: random.Random) -> dict:
    """§4 edge 6: shuffled timestamps and one exact duplicate event."""
    events: list[dict] = []
    t = _business_hours(NOW - timedelta(days=10))
    t = _opening_exchange(events, t, first, job[1], rng, 4)
    t = _business_hours(t + timedelta(days=1))
    _msg(events, t, "outbound", rng.choice(OUTBOUND_SCHEDULE))
    t = _business_hours(t + timedelta(hours=3))
    _msg(events, t, "inbound", INBOUND_CONFIRM[0])
    _add(events, t + timedelta(minutes=20), type="stage_change", stage="screen")

    scrambled = [events[2], events[0], events[4], events[1], events[3], events[3], events[5]]
    return _pipeline(candidate_id, job, "screen", [dict(e) for e in scrambled])


def build_empty_events(candidate_id: str, job: tuple[str, str], first: str, rng: random.Random) -> dict:
    """§4 edge 19: nothing has happened yet. Must not crash anything."""
    return _pipeline(candidate_id, job, "sourced", [])


HARD_CASES = [
    ("vacation_snooze", build_vacation_snooze),
    ("bulk_only", build_bulk_only),
    ("cold_start", build_cold_start),
    ("ok_replier", build_ok_replier),
    ("weekend_gap", build_weekend_gap),
    ("dual_job_second_file", build_dual_job_second_file),
    ("out_of_order", build_out_of_order),
    ("empty_events", build_empty_events),
]

GHOST_PATTERNS = (
    ["sudden_stop"] * 4 + ["gradual_slowdown"] * 4 + ["post_interview_fade"] * 4 + ["no_show"] * 3
)

# What each scenario is supposed to label as, so the generator can check itself.
EXPECTED_OUTCOME = {
    "completer_fast": "completed",
    "completer_slow": "completed",
    "ghost_sudden_stop": "ghosted",
    "ghost_gradual_slowdown": "ghosted",
    "ghost_post_interview_fade": "ghosted",
    "ghost_no_show": "ghosted",
    "company_ghost": "company_ghosted",
    "withdrawal": "withdrew",
    "vacation_snooze": "completed",
    "bulk_only": "completed",
    "cold_start": "completed",
    "ok_replier": "completed",
    "weekend_gap": "completed",
    "dual_job_second_file": "completed",
    "out_of_order": "completed",
    "empty_events": "completed",
}


# --------------------------------------------------------------------------
# dataset assembly
# --------------------------------------------------------------------------

def build_dataset() -> list[tuple[str, dict]]:
    """Return [(scenario, pipeline_dict)] for all 60 files. Pure - writes nothing."""
    rng = random.Random(SEED)
    out: list[tuple[str, dict]] = []
    next_id = 1

    def cid() -> str:
        nonlocal next_id
        value = f"cand-{next_id:04d}"
        next_id += 1
        return value

    def name(index: int) -> str:
        return FIRST_NAMES[index % len(FIRST_NAMES)]

    # 25 completers - 10 of them slow-but-steady repliers who must stay green.
    completer_ids: list[str] = []
    for i in range(25):
        candidate_id = cid()
        completer_ids.append(candidate_id)
        slow = i >= 15
        scenario = "completer_slow" if slow else "completer_fast"
        out.append((scenario, build_completer(candidate_id, JOBS[i % 3], name(i), rng, slow=slow)))

    # 15 candidate ghosts (one marked do_not_contact for the §4 edge 14 fixture).
    for i, pattern in enumerate(GHOST_PATTERNS):
        out.append((
            f"ghost_{pattern}",
            build_candidate_ghost(cid(), JOBS[i % 3], name(i + 25), rng, pattern, do_not_contact=(i == 0)),
        ))

    # 8 company ghosts - the lookalike trap (§4 edge 7).
    for i in range(8):
        out.append(("company_ghost", build_company_ghost(cid(), JOBS[i % 3], name(i + 40), rng)))

    # 4 withdrawals.
    for i in range(4):
        out.append(("withdrawal", build_withdrawal(cid(), JOBS[i % 3], name(i + 48), rng)))

    # 8 hard cases. The dual-job one reuses a completer's candidate_id on another job.
    for i, (scenario, builder) in enumerate(HARD_CASES):
        if scenario == "dual_job_second_file":
            dual_id = completer_ids[0]  # cand-0001 is on job-01; this file is job-02.
            out.append((scenario, builder(dual_id, JOBS[1], name(0), rng)))
        else:
            out.append((scenario, builder(cid(), JOBS[i % 3], name(i + 52), rng)))

    return out


def build_labels(dataset: list[tuple[str, dict]]) -> list[dict]:
    """Label every file with the frozen rule and assert scenarios came out as meant."""
    labels = []
    for scenario, pipeline in dataset:
        label = label_pipeline(pipeline)
        expected = EXPECTED_OUTCOME[scenario]
        if label["outcome"] != expected:
            raise AssertionError(
                f"generator bug: {pipeline['candidate_id']}/{pipeline['job_id']} built as "
                f"'{scenario}' but the §2.3 rule labels it '{label['outcome']}' (expected '{expected}')"
            )
        labels.append(label)
    return labels


def _readme(dataset: list[tuple[str, dict]], labels: list[dict]) -> str:
    notes = {
        "completer_fast": "Completer, fast replies. Ends hired.",
        "completer_slow": "Completer, slow-but-steady (~2 day replies). Must never flag red.",
        "ghost_sudden_stop": "Engaged, replied fast, then stopped dead mid-screen.",
        "ghost_gradual_slowdown": "Reply latency stretches out over weeks, then silence.",
        "ghost_post_interview_fade": "Lukewarm after interview_1, then silence.",
        "ghost_no_show": "Missed the interview (`outcome: no_show`), never resurfaced.",
        "company_ghost": "Candidate replied last; the COMPANY went quiet. Never a candidate ghost (§4 edge 7).",
        "withdrawal": "Explicit `withdrawal` event. Excluded from the risk queue (§4 edge 2).",
        "vacation_snooze": "Announced a delay ('traveling till the 15th'). Suppress, don't flag (§4 edge 1).",
        "bulk_only": "Only bulk newsletters - never personally touched (§4 edge 8).",
        "cold_start": "One inbound message total; cap at amber (§4 edge 9).",
        "ok_replier": "Replied 'ok'. Length/sentiment fire but band must stay <= amber (§4 edge 11).",
        "weekend_gap": "Friday 18:30 outbound, Monday 08:40 reply = ~1 business day (§4 edge 10).",
        "dual_job_second_file": "Second job file for cand-0001; activity on either file counts (§4 edge 5).",
        "out_of_order": "Shuffled ts order plus one exact duplicate event (§4 edge 6).",
        "empty_events": "Empty events array - insufficient data, no crash (§4 edge 19).",
    }
    by_key = {(l["candidate_id"], l["job_id"]): l for l in labels}

    counts: dict[str, int] = {}
    for scenario, _ in dataset:
        counts[scenario] = counts.get(scenario, 0) + 1
    outcome_counts: dict[str, int] = {}
    for label in labels:
        outcome_counts[label["outcome"]] = outcome_counts.get(label["outcome"], 0) + 1

    lines = [
        "# Dataset map (generated - do not edit by hand)",
        "",
        f"Generated by `python -m ea.generate` with `random.seed({SEED})`. Reference instant `NOW = {_iso(NOW)}`.",
        f"{len(dataset)} pipeline files across {len({p['candidate_id'] for _, p in dataset})} unique candidates and {len(JOBS)} jobs.",
        "",
        "## Scenario counts",
        "",
        "| Scenario | Files |",
        "|---|---|",
    ]
    for scenario in sorted(counts):
        lines.append(f"| `{scenario}` | {counts[scenario]} |")
    lines += [
        "",
        "## Gold label counts (`data/gold_labels.json`, frozen rule §2.3)",
        "",
        "| Outcome | Count |",
        "|---|---|",
    ]
    for outcome in sorted(outcome_counts):
        lines.append(f"| `{outcome}` | {outcome_counts[outcome]} |")
    lines += [
        "",
        "## Candidate map",
        "",
        "| candidate_id | job_id | Scenario | Gold outcome | Notes |",
        "|---|---|---|---|---|",
    ]
    for scenario, pipeline in dataset:
        label = by_key[(pipeline["candidate_id"], pipeline["job_id"])]
        flag = " **do_not_contact**" if pipeline["do_not_contact"] else ""
        lines.append(
            f"| `{pipeline['candidate_id']}` | `{pipeline['job_id']}` | `{scenario}` | "
            f"`{label['outcome']}` | {notes[scenario]}{flag} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_dataset() -> None:
    dataset = build_dataset()
    labels = build_labels(dataset)

    PIPELINES_DIR.mkdir(parents=True, exist_ok=True)
    for existing in PIPELINES_DIR.glob("*.json"):
        existing.unlink()

    for _, pipeline in dataset:
        Pipeline.model_validate(pipeline)
        path = PIPELINES_DIR / f"{pipeline['candidate_id']}__{pipeline['job_id']}.json"
        path.write_text(json.dumps(pipeline, indent=2) + "\n", encoding="utf-8")

    for label in labels:
        GoldLabel.model_validate(label)
    GOLD_LABELS_PATH.write_text(json.dumps(labels, indent=2) + "\n", encoding="utf-8")
    README_DATA_PATH.write_text(_readme(dataset, labels), encoding="utf-8")

    print(f"wrote {len(dataset)} pipelines -> {PIPELINES_DIR}")
    print(f"wrote {len(labels)} labels    -> {GOLD_LABELS_PATH}")
    print(f"wrote dataset map          -> {README_DATA_PATH}")


if __name__ == "__main__":
    write_dataset()
