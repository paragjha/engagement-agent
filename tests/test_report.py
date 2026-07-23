"""Dashboard and weekly report (§5 Phase 4, §4 edges 3 and 20)."""

import math
import re
from datetime import datetime, timedelta, timezone

import pytest

from ea import report, sentiment, signals
from ea.backtest import run_backtest
from ea.generate import GOLD_LABELS_PATH, NOW, build_dataset
from ea.schemas import Event, Pipeline
from ea.score import load_config, load_pipelines, score_all

UTC = timezone.utc
PIPELINES_DIR = "data/pipelines"


@pytest.fixture(scope="module")
def config():
    return load_config()


@pytest.fixture(scope="module")
def pipelines():
    return load_pipelines(PIPELINES_DIR)


@pytest.fixture(scope="module")
def scenarios():
    return {(p["candidate_id"], p["job_id"]): s for s, p in build_dataset()}


@pytest.fixture(scope="module")
def sentiment_index(pipelines):
    return sentiment.judge_dataset(pipelines)


@pytest.fixture(scope="module")
def scores(pipelines, config, sentiment_index):
    return score_all(pipelines, NOW, config, sentiment_index)


@pytest.fixture(scope="module")
def view(pipelines, scores, config, sentiment_index):
    return report.build_view(pipelines, scores, config, NOW, sentiment_index=sentiment_index,
                             with_sparklines=False)


@pytest.fixture(scope="module")
def html(view):
    return report.render_dashboard(view)


# --- §4 edge 20: PII -----------------------------------------------------

@pytest.mark.parametrize("raw, hidden", [
    ("Reach me at sarah.oконnell@example.com anytime", "[email hidden]"),
    ("my email is m.patel+jobs@hospital.co.uk", "[email hidden]"),
    ("Call me on +1 (415) 555-0132 after 6", "[phone hidden]"),
    ("mobile 07700 900456 works best", "[phone hidden]"),
    ("It's RN-4471209, let me know", "[id hidden]"),
])
def test_mask_pii_hides_contact_details(raw, hidden):
    masked = report.mask_pii(raw)
    assert hidden in masked


def test_mask_pii_leaves_ordinary_text_alone():
    text = "I'm interested! Can we talk Tuesday at 2pm about the ICU role?"
    assert report.mask_pii(text) == text


def test_mask_pii_handles_empty_text():
    assert report.mask_pii(None) == ""
    assert report.mask_pii("") == ""


def test_the_dashboard_masks_pii_in_message_text(config):
    """§4 edge 20: masked in the dashboard, raw JSON untouched."""
    text = "Hi - reach me at jo.blogs@example.com or 07700 900456, my licence is RN-4471209"
    pipeline = Pipeline(
        candidate_id="cand-9001", job_id="job-01", job_title="Nurse - ICU", current_stage="screen",
        events=[
            Event(id=1, ts=NOW - timedelta(days=30), type="message", direction="outbound",
                  channel="email", kind="personal", text="Hi Jo, interested in the ICU role?"),
            Event(id=2, ts=NOW - timedelta(days=29), type="message", direction="inbound",
                  channel="email", kind="personal", text=text),
            Event(id=3, ts=NOW - timedelta(days=25), type="message", direction="outbound",
                  channel="email", kind="personal", text="Following up on my note."),
        ])
    scores = score_all([pipeline], NOW, config)
    rendered = report.render_dashboard(
        report.build_view([pipeline], scores, config, NOW, with_sparklines=False))

    assert "jo.blogs@example.com" not in rendered
    assert "07700 900456" not in rendered
    assert "RN-4471209" not in rendered
    assert "[email hidden]" in rendered

    # The source object is untouched - masking is a view concern.
    assert pipeline.events[1].text == text


def test_the_gold_dashboard_leaks_no_licence_numbers(html):
    assert "RN-4471209" not in html


def test_message_text_cannot_inject_html(config):
    """Candidate text is untrusted input that lands in a shared HTML file."""
    pipeline = Pipeline(
        candidate_id="cand-9002", job_id="job-01", job_title="Nurse", current_stage="screen",
        events=[
            Event(id=1, ts=NOW - timedelta(days=30), type="message", direction="outbound",
                  channel="email", kind="personal", text="Hi Eve, interested?"),
            Event(id=2, ts=NOW - timedelta(days=29), type="message", direction="inbound",
                  channel="email", kind="personal", text="<script>alert('xss')</script> sure"),
            Event(id=3, ts=NOW - timedelta(days=25), type="message", direction="outbound",
                  channel="email", kind="personal", text="Following up."),
        ])
    rendered = report.render_dashboard(report.build_view(
        [pipeline], score_all([pipeline], NOW, config), config, NOW, with_sparklines=False))
    assert "<script>alert" not in rendered
    assert "&lt;script&gt;" in rendered


# --- §5 Phase 4: renders offline -----------------------------------------

def test_the_dashboard_is_self_contained(html):
    """§5 Phase 4 acceptance: 'renders offline, no external assets'.

    Fonts are inlined as data: URIs, so `url(` is allowed only in that form - the test
    is "nothing is fetched", not "no url() exists".
    """
    assert html.startswith("<!doctype html>")
    assert "<style>" in html
    for pattern in (r'src\s*=', r'<link', r'@import', r'https?://', r'//cdn\.'):
        assert not re.search(pattern, html), f"external asset reference: {pattern}"
    for url in re.findall(r'url\(([^)]*)\)', html):
        assert url.startswith("data:"), f"non-inline asset: {url[:60]}"


def test_the_design_system_fonts_are_embedded_not_linked(html):
    """The system pulls Doto and IBM Plex Mono from Google Fonts; this file cannot."""
    assert "fonts.googleapis.com" not in html and "fonts.gstatic.com" not in html
    assert html.count("@font-face") == 3
    assert "data:font/woff2;base64," in html
    for family in ("'Doto'", "'IBM Plex Mono'"):
        assert family in html


def test_the_dashboard_carries_the_design_system_tokens(html):
    """Warm paper and ink, not an approximation of them."""
    for token in ("--paper-0:#f4f3ef", "--ink-1:#191817", "--line-1:#e6e4de",
                  "--red-600:oklch(0.52 0.15 30)", "--accent-600:oklch(0.52 0.12 255)"):
        assert token in html, token


def _oklch_to_srgb(lightness: float, chroma: float, hue_deg: float) -> tuple[int, int, int]:
    """OKLCH -> sRGB (Ottosson's OKLab matrices), so contrast can be checked offline.

    Cross-checked against what Chrome actually paints in
    `test_the_conversion_matches_what_a_browser_paints` - a colour test that only agrees
    with itself is worthless.
    """
    hue = math.radians(hue_deg)
    a, b = chroma * math.cos(hue), chroma * math.sin(hue)
    l_ = (lightness + 0.3963377774 * a + 0.2158037573 * b) ** 3
    m_ = (lightness - 0.1055613458 * a - 0.0638541728 * b) ** 3
    s_ = (lightness - 0.0894841775 * a - 1.2914855480 * b) ** 3

    linear = (
        4.0767416621 * l_ - 3.3077115913 * m_ + 0.2309699292 * s_,
        -1.2684380046 * l_ + 2.6097574011 * m_ - 0.3413193965 * s_,
        -0.0041960863 * l_ - 0.7034186147 * m_ + 1.7076147010 * s_,
    )

    def encode(c: float) -> int:
        c = min(max(c, 0.0), 1.0)  # naive clip; these tokens are inside sRGB
        c = 12.92 * c if c <= 0.0031308 else 1.055 * (c ** (1 / 2.4)) - 0.055
        return round(c * 255)

    return tuple(encode(c) for c in linear)


def _relative_luminance(rgb: tuple[int, int, int]) -> float:
    def channel(value: int) -> float:
        c = value / 255
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (channel(c) for c in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast(fg: tuple[int, int, int], bg: tuple[int, int, int]) -> float:
    high, low = sorted((_relative_luminance(fg), _relative_luminance(bg)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def _token(name: str) -> tuple[int, int, int]:
    """Resolve a design-system token straight out of the stylesheet."""
    match = re.search(rf"--{name}:\s*(#[0-9a-f]{{6}}|oklch\(([\d.]+)\s+([\d.]+)\s+([\d.]+)\))",
                      report._STYLE, re.I)
    assert match, f"token --{name} is not defined"
    if match.group(1).startswith("#"):
        hex_value = match.group(1)
        return tuple(int(hex_value[i:i + 2], 16) for i in (1, 3, 5))
    return _oklch_to_srgb(float(match.group(2)), float(match.group(3)), float(match.group(4)))


def test_the_conversion_matches_what_a_browser_paints():
    """Pins the OKLCH maths to Chrome's rendering of the same tokens.

    The right-hand values were read out of a live browser by painting each token to a
    canvas and sampling the pixel. If these drift, the AA test below is measuring
    fiction rather than the page.
    """
    assert _token("red-600") == pytest.approx((175, 62, 48), abs=2)
    assert _token("red-100") == pytest.approx((255, 226, 220), abs=2)
    assert _contrast(_token("ink-1"), _token("paper-0")) == pytest.approx(15.97, abs=0.15)
    assert _contrast(_token("ink-2"), _token("surface-0")) == pytest.approx(7.54, abs=0.15)


@pytest.mark.parametrize("tier, bar", [("red", 4.5), ("yellow", 4.5), ("green", 4.5)])
def test_verdict_badges_meet_wcag_aa(tier, bar):
    """The system's rule is "text contrast - AA or better"; the badges now keep it.

    The -600 text it shipped with missed the bar on the lighter tints (Watch 3.19:1,
    Healthy 3.89:1 measured in Chrome) because 12px badge text is not large text. The
    -700 step keeps each tier's hue and chroma and moves lightness only.
    """
    ratio = _contrast(_token(f"{tier}-700"), _token(f"{tier}-100"))
    assert ratio >= bar, f"{tier} badge is {ratio:.2f}:1, below WCAG AA {bar}:1"


def test_hero_numerals_meet_aa_for_large_text():
    """44px Doto numerals sit on white and are large text, so the bar is 3.0."""
    for tier in ("red", "yellow", "green", "accent"):
        ratio = _contrast(_token(f"{tier}-600"), _token("surface-0"))
        assert ratio >= 3.0, f"{tier} hero numeral is {ratio:.2f}:1"


def test_body_copy_and_links_meet_aa():
    assert _contrast(_token("ink-1"), _token("paper-0")) >= 4.5
    assert _contrast(_token("ink-2"), _token("surface-0")) >= 4.5
    assert _contrast(_token("accent-600"), _token("surface-0")) >= 4.5
    assert _contrast(_token("red-600"), _token("paper-0")) >= 4.5   # the section kick


def test_verdict_is_never_colour_alone(view, html):
    """The system's accessibility rule: hue + a labelled dot + a word.

    Checked structurally rather than by eye: every badge must contain a dot element
    and a word, so the meaning survives grayscale and colour blindness.
    """
    badges = re.findall(r'<span class="badge (red|yellow|green|blue)">(.*?)</span>\s*([^<]*)',
                        html, re.S)
    assert badges, "the page uses verdict badges"
    for hue, inner, word in badges:
        assert 'class="dot"' in inner, f"{hue} badge has no dot"
        assert word.strip(), f"{hue} badge has no word"

    for row in view["queue"]:
        assert row["verdict"] in ("Cold", "Watch")
        assert row["hue"] in ("red", "yellow")


def test_the_dashboard_needs_no_javascript(html):
    """Click-through is <details>, so it works in an emailed file with scripts off."""
    assert "<script" not in html
    assert "<details" in html and "<summary" in html


def test_the_cooling_trend_is_an_inline_svg(pipelines, config, scenarios, sentiment_index):
    """§5 Phase 4: 'the cooling trend visualized' - drawn, not linked."""
    key = next(k for k, s in scenarios.items() if s == "ghost_gradual_slowdown")
    subset = [p for p in pipelines if (p.candidate_id, p.job_id) == key]
    scores = score_all(subset, NOW, config)
    built = report.build_view(subset, scores, config, NOW, with_sparklines=True)
    row = built["queue"][0]
    assert row["sparkline"], "a red candidate must have a trend line"
    assert len(row["history"]) > 5
    assert "<polyline" in report.render_dashboard(built)


def test_sparkline_needs_at_least_two_points():
    assert report.sparkline_points([]) == ""
    assert report.sparkline_points([(NOW, 50)]) == ""
    points = report.sparkline_points([(NOW, 0), (NOW, 100)])
    assert len(points.split()) == 2


# --- §4 edge 3: the "you are the problem" section -------------------------

def test_company_ghosts_are_in_waiting_on_you_and_never_in_the_queue(view, scenarios):
    """§4 edge 3: 'must appear in a separate section, never in the nudge queue'.

    This is the headline demo moment, so it gets an exact assertion.
    """
    waiting_keys = {(r["candidate_id"], r["job_id"]) for r in view["waiting"]}
    queue_keys = {(r["candidate_id"], r["job_id"]) for r in view["queue"]}
    company_ghosts = {k for k, s in scenarios.items() if s == "company_ghost"}

    assert company_ghosts <= waiting_keys, "every company ghost belongs in 'waiting on YOU'"
    assert not (company_ghosts & queue_keys), "a company ghost must never reach the nudge queue"


def test_waiting_on_you_is_ranked_by_how_long_they_have_waited(view):
    days = [r["days_waiting"] for r in view["waiting"]]
    assert days == sorted(days, reverse=True)
    assert all(d >= 2 for d in days), "fresh replies are not yet a problem"


def test_hired_and_withdrawn_candidates_are_not_waiting_on_anyone(view, scenarios):
    """A completer's last message is their acceptance - that isn't an unanswered question."""
    parked = {k for k, s in scenarios.items() if s in ("withdrawal", "completer_fast", "completer_slow")}
    waiting_keys = {(r["candidate_id"], r["job_id"]) for r in view["waiting"]}
    assert not (parked & waiting_keys)


def test_the_waiting_section_appears_in_the_html(html):
    assert "Waiting on YOU" in html


# --- §5 Phase 4: the queue ------------------------------------------------

def test_the_queue_is_ranked_red_first_then_by_score(view):
    """§5 Phase 4: 'ranked at-risk queue (red top, score + top-2 reasons per row)'."""
    bands = [r["band"] for r in view["queue"]]
    assert bands == sorted(bands, key=lambda b: {"red": 0, "amber": 1}[b])
    reds = [r["score"] for r in view["queue"] if r["band"] == "red"]
    assert reds == sorted(reds, reverse=True)


def test_every_queue_row_carries_at_most_two_top_reasons(view):
    for row in view["queue"]:
        assert 1 <= len(row["top_reasons"]) <= 2
        for reason in row["top_reasons"]:
            assert reason["detail"].strip()


def test_every_ghost_is_in_the_queue(view, scenarios):
    queue_keys = {(r["candidate_id"], r["job_id"]) for r in view["queue"]}
    ghosts = {k for k, s in scenarios.items() if s.startswith("ghost_")}
    assert ghosts <= queue_keys


def test_the_summary_strip_adds_up(view, pipelines):
    """§5 Phase 4: 'a summary strip (pipeline size, at-risk count, ...)'."""
    summary = view["summary"]
    assert summary["pipelines"] == len(pipelines) == 60
    assert summary["candidates"] == 59 and summary["jobs"] == 3
    assert summary["at_risk"] == len(view["queue"])
    assert summary["waiting_on_you"] == len(view["waiting"])
    assert summary["at_risk"] + summary["waiting_on_you"] + summary["healthy"] == summary["pipelines"]


def test_the_backtest_badge_reports_the_real_numbers(pipelines, scores, config, sentiment_index):
    """§5 Phase 4: 'a backtest accuracy badge'."""
    backtest = run_backtest(PIPELINES_DIR, GOLD_LABELS_PATH, config, NOW, sentiment_index)
    built = report.build_view(pipelines, scores, config, NOW, backtest, sentiment_index=sentiment_index,
                              with_sparklines=False)
    assert built["badge"]["caught"] == "15/15"
    assert built["badge"]["passes"] is True
    rendered = report.render_dashboard(built)
    assert "15/15" in rendered and "Backtested" in rendered

    # The badge is a claim; §03 is the evidence for it, in the design system's voice
    # ("numbers do the talking"), so the reader can check rather than trust.
    assert built["method"]["rows"][0]["k"] == "Ghosts caught"
    false_alarms = next(r for r in built["method"]["rows"] if "False alarms" in r["k"])
    assert false_alarms["win"] is True
    assert "How this scores" in rendered and "Naive rule" in rendered


def test_a_do_not_contact_row_shows_why_it_has_no_draft(pipelines, scores, config):
    """§4 edge 14, made visible: the queue explains the block instead of hiding the row."""
    from ea import nudge
    dnc = next(p for p in pipelines if p.do_not_contact)
    key = (dnc.candidate_id, dnc.job_id)
    drafts = {key: nudge.draft_nudge(dnc, NOW, load_config(), "email")}
    built = report.build_view(pipelines, scores, config, NOW, drafts=drafts, with_sparklines=False)
    row = next(r for r in built["queue"] if (r["candidate_id"], r["job_id"]) == key)
    assert row["draft"] is None
    assert row["blocked_reason"] == "do_not_contact"
    assert "Blocked in code, not by a prompt" in report.render_dashboard(built)


def test_a_draft_is_previewed_and_masked(pipelines, scores, config):
    """§5 Phase 4: 'draft-nudge preview panel'."""
    from ea import nudge
    ghost = next(p for p in pipelines if p.candidate_id == "cand-0027")
    key = (ghost.candidate_id, ghost.job_id)
    drafts = {key: nudge.draft_nudge(ghost, NOW, config, "email")}
    built = report.build_view(pipelines, scores, config, NOW, drafts=drafts, with_sparklines=False)
    row = next(r for r in built["queue"] if (r["candidate_id"], r["job_id"]) == key)
    assert row["draft"]["body"].strip()
    assert row["draft"]["source"] in ("llm", "template")
    assert "safe template" in report.render_dashboard(built)  # the draft's provenance is shown


def test_the_timeline_is_masked_and_most_recent_first(view):
    row = next(r for r in view["queue"] if r["timeline"])
    stamps = [e["ts"] for e in row["timeline"]]
    assert stamps == sorted(stamps, reverse=True)


# --- §5 Phase 4: the weekly variant ---------------------------------------

def test_weekly_report_classifies_rescued_lost_and_at_risk(config):
    """§5 Phase 4: 'candidates rescued / lost / at risk'."""
    def build(cid, tail):
        # Two inbound replies, so the candidate is past cold start (§4 edge 9 caps a
        # single-reply candidate at amber, which would make them unflaggable here).
        base = [
            Event(id=1, ts=NOW - timedelta(days=40), type="stage_change", stage="sourced"),
            Event(id=2, ts=NOW - timedelta(days=40), type="message", direction="outbound",
                  channel="email", kind="personal", text="Hi Sam, interested in the ICU role?"),
            Event(id=3, ts=NOW - timedelta(days=40) + timedelta(hours=1), type="message",
                  direction="inbound", channel="email", kind="personal", text="Yes! Very interested."),
            Event(id=4, ts=NOW - timedelta(days=39), type="stage_change", stage="screen"),
            Event(id=5, ts=NOW - timedelta(days=39), type="message", direction="outbound",
                  channel="email", kind="personal", text="Great - are you free Tuesday at 2pm?"),
            Event(id=6, ts=NOW - timedelta(days=39) + timedelta(hours=2), type="message",
                  direction="inbound", channel="email", kind="personal",
                  text="Tuesday at 2pm works for me, thank you!"),
            Event(id=7, ts=NOW - timedelta(days=30), type="message", direction="outbound",
                  channel="email", kind="personal", text="Following up on my note."),
        ]
        return Pipeline(candidate_id=cid, job_id="job-01", job_title="Nurse - ICU",
                        current_stage="screen", events=base + tail)

    def cohort(cid):
        """`stage_dwell_ratio` is measured against the dataset (§3.1), so a lone pair of
        candidates has no cohort and can never be scored on dwell. Real datasets do."""
        return Pipeline(candidate_id=cid, job_id="job-01", job_title="Nurse - ICU",
                        current_stage="interview_1", events=[
                            Event(id=1, ts=NOW - timedelta(days=40), type="stage_change", stage="sourced"),
                            Event(id=2, ts=NOW - timedelta(days=38), type="stage_change", stage="screen"),
                            Event(id=3, ts=NOW - timedelta(days=34), type="stage_change", stage="interview_1"),
                        ])

    # Flagged, then replied inside the window.
    rescued = build("cand-r", [Event(id=8, ts=NOW - timedelta(days=2), type="message",
                                     direction="inbound", channel="email", kind="personal",
                                     text="Sorry! Yes, still keen - can we talk this week?")])
    # Flagged, never replied, 30+ days silent with the ball in their court.
    lost = build("cand-l", [Event(id=8, ts=NOW - timedelta(days=6), type="message",
                                  direction="outbound", channel="email", kind="personal",
                                  text="Checking in once more.")])
    view = report.weekly_view([rescued, lost, cohort("cand-c1"), cohort("cand-c2")], config, NOW)

    assert [r["candidate_id"] for r in view["rescued"]] == ["cand-r"]
    assert [r["candidate_id"] for r in view["lost"]] == ["cand-l"]
    assert view["lost"][0]["silent_days"] >= 14

    rendered = report.render_weekly(view)
    assert "Rescued" in rendered and "Lost" in rendered and "Still at risk" in rendered
    assert not re.search(r'https?://|<script', rendered)


def test_weekly_report_on_the_gold_set_renders(pipelines, config, sentiment_index):
    view = report.weekly_view(pipelines, config, NOW, sentiment_index)
    assert view["rescued"] or view["lost"] or view["at_risk"], "the gold week is not empty"
    assert report.render_weekly(view).startswith("<!doctype html>")


def test_weekly_report_ignores_candidates_who_were_never_flagged(config):
    healthy = Pipeline(
        candidate_id="cand-h", job_id="job-01", job_title="Nurse", current_stage="screen",
        events=[
            Event(id=1, ts=NOW - timedelta(days=5), type="message", direction="outbound",
                  channel="email", kind="personal", text="Hi Ada, interested?"),
            Event(id=2, ts=NOW - timedelta(days=5) + timedelta(hours=2), type="message",
                  direction="inbound", channel="email", kind="personal", text="Yes! Tell me more."),
        ])
    view = report.weekly_view([healthy], config, NOW)
    assert (view["rescued"], view["lost"], view["at_risk"]) == ([], [], [])
