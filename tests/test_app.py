"""FastAPI UI, CSV adapter and the /ingest webhook stub (§5 Phase 4)."""

import json
import re
from datetime import timedelta

import pytest
from fastapi.testclient import TestClient

from ea.app import app, csv_to_pipelines, parse_upload, run_dashboard
from ea.generate import NOW, PIPELINES_DIR
from ea.score import load_config, load_pipelines, score_all

CSV_HEADER = "candidate_id,job_id,ts,type,direction,channel,kind,stage,text"


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


@pytest.fixture(scope="module")
def gold_json():
    return json.dumps([json.loads(p.read_text(encoding="utf-8"))
                       for p in sorted(PIPELINES_DIR.glob("*.json"))])


# --- the CSV adapter ------------------------------------------------------

def test_csv_adapter_maps_the_specified_columns():
    """§1: `candidate_id,job_id,ts,type,direction,channel,kind,stage,text` -> schema."""
    csv_text = "\n".join([
        CSV_HEADER,
        "cand-1,job-01,2026-05-01T10:00:00Z,stage_change,,,,sourced,",
        "cand-1,job-01,2026-05-01T10:05:00Z,message,outbound,email,personal,,Hi Ada! Interested?",
        "cand-1,job-01,2026-05-01T14:22:00Z,message,inbound,email,personal,,Yes - tell me more!",
        "cand-1,job-01,2026-05-08T09:00:00Z,interview,,,,interview_1,",
    ])
    # The interview row needs an outcome to satisfy §2.1, so this one must fail loudly.
    with pytest.raises(ValueError, match="outcome"):
        csv_to_pipelines(csv_text)


def test_csv_adapter_builds_a_valid_pipeline():
    csv_text = "\n".join([
        CSV_HEADER,
        "cand-1,job-01,2026-05-01T10:00:00Z,stage_change,,,,sourced,",
        "cand-1,job-01,2026-05-01T10:05:00Z,message,outbound,email,personal,,Hi Ada! Interested?",
        "cand-1,job-01,2026-05-01T14:22:00Z,message,inbound,email,personal,,Yes - tell me more!",
        "cand-1,job-01,2026-05-04T09:00:00Z,stage_change,,,,screen,",
        "cand-2,job-02,2026-05-02T09:00:00Z,stage_change,,,,sourced,",
    ])
    pipelines = csv_to_pipelines(csv_text)
    assert len(pipelines) == 2

    first = next(p for p in pipelines if p.candidate_id == "cand-1")
    assert first.job_id == "job-01"
    assert first.current_stage == "screen", "the last stage_change wins"
    assert [e.id for e in first.events] == [1, 2, 3, 4], "ids are assigned per file, in order"
    assert first.events[2].direction == "inbound" and first.events[2].kind == "personal"
    assert first.do_not_contact is False


def test_csv_adapter_names_a_missing_column():
    bad = "candidate_id,job_id,ts,type\ncand-1,job-01,2026-05-01T10:00:00Z,stage_change"
    with pytest.raises(ValueError, match="missing column"):
        csv_to_pipelines(bad)


def test_csv_adapter_rejects_a_naive_timestamp():
    """§4 edge 12 survives the connector: a `ts` without a timezone is rejected."""
    bad = "\n".join([CSV_HEADER, "cand-1,job-01,2026-05-01T10:00:00,stage_change,,,,sourced,"])
    with pytest.raises(ValueError, match="timezone"):
        csv_to_pipelines(bad)


def test_csv_adapter_requires_ids():
    bad = "\n".join([CSV_HEADER, ",job-01,2026-05-01T10:00:00Z,stage_change,,,,sourced,"])
    with pytest.raises(ValueError, match="required"):
        csv_to_pipelines(bad)


def test_csv_and_json_describe_the_same_pipeline():
    """The adapter is a shape change, not a semantic one."""
    csv_text = "\n".join([
        CSV_HEADER,
        "cand-1,job-01,2026-05-01T10:00:00Z,stage_change,,,,sourced,",
        "cand-1,job-01,2026-05-01T10:05:00Z,message,outbound,email,personal,,Hi Ada! Interested?",
        "cand-1,job-01,2026-05-01T14:22:00Z,message,inbound,email,personal,,Yes - tell me more!",
    ])
    from_csv = csv_to_pipelines(csv_text)[0]
    from_json = parse_upload(json.dumps({
        "candidate_id": "cand-1", "job_id": "job-01", "job_title": "job-01",
        "current_stage": "sourced", "do_not_contact": False,
        "events": [
            {"id": 1, "ts": "2026-05-01T10:00:00Z", "type": "stage_change", "stage": "sourced"},
            {"id": 2, "ts": "2026-05-01T10:05:00Z", "type": "message", "direction": "outbound",
             "channel": "email", "kind": "personal", "text": "Hi Ada! Interested?"},
            {"id": 3, "ts": "2026-05-01T14:22:00Z", "type": "message", "direction": "inbound",
             "channel": "email", "kind": "personal", "text": "Yes - tell me more!"},
        ],
    }).encode())[0]
    assert from_csv == from_json


def test_parse_upload_sniffs_json_and_csv():
    assert parse_upload(b'{"candidate_id": "c", "job_id": "j", "job_title": "t", '
                        b'"current_stage": "sourced", "events": []}')[0].candidate_id == "c"
    assert parse_upload(("\n".join([CSV_HEADER, "c,j,2026-05-01T10:00:00Z,stage_change,,,,sourced,"]))
                        .encode())[0].candidate_id == "c"


def test_parse_upload_tolerates_a_utf8_bom():
    """Excel exports carry one, and a BOM is not a data error."""
    body = ("﻿" + "\n".join([CSV_HEADER, "c,j,2026-05-01T10:00:00Z,stage_change,,,,sourced,"]))
    assert parse_upload(body.encode("utf-8"))[0].candidate_id == "c"


def test_parse_upload_rejects_an_empty_body():
    with pytest.raises(ValueError, match="empty"):
        parse_upload(b"")


# --- GET / ----------------------------------------------------------------

def test_index_serves_a_self_contained_upload_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    body = response.text
    assert not re.search(r'https?://|<link|@import', body), "no external assets"
    assert "candidate_id,job_id,ts,type" in body, "the CSV contract is documented on the page"


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


# --- POST /run ------------------------------------------------------------

def test_uploading_the_gold_set_reproduces_the_cli_results(client, gold_json):
    """§5 Phase 4 acceptance: 'uploading the gold set via UI reproduces CLI results'.

    Same `as_of` on both sides - otherwise this compares two different questions.
    """
    response = client.post(f"/run?filename=gold.json&as_of={NOW.date()}", content=gold_json,
                           headers={"content-type": "text/plain"})
    assert response.status_code == 200
    html = response.text

    # The CLI path, computed independently.
    config = load_config()
    pipelines = load_pipelines(PIPELINES_DIR)
    from ea import sentiment
    scores = score_all(pipelines, NOW, config, sentiment.judge_dataset(pipelines))
    expected = {(s["candidate_id"], s["score"]) for s in scores if s["band"] == "red"}
    assert expected, "the gold set has red candidates"

    # Every red candidate the CLI found, with the same score and verdict, is in the
    # dashboard the UI returned.
    for candidate_id, score in expected:
        row = re.search(
            rf'<span class="badge red"><span class="dot"></span>Cold</span>\s*'
            rf'<span class="score">{score}</span>.*?<span class="who">{candidate_id}',
            html, re.S)
        assert row, f"{candidate_id} scored {score} by the CLI but not in the UI dashboard"

    assert f"<h1>{len(expected)} candidates going cold</h1>" in html


def test_uploading_a_csv_returns_a_dashboard(client):
    csv_text = "\n".join([
        CSV_HEADER,
        "cand-1,job-01,2026-05-01T10:00:00Z,stage_change,,,,sourced,",
        "cand-1,job-01,2026-05-01T10:05:00Z,message,outbound,email,personal,,Hi Ada! Interested?",
        "cand-1,job-01,2026-05-01T14:22:00Z,message,inbound,email,personal,,Yes - tell me more!",
        "cand-1,job-01,2026-05-20T09:00:00Z,message,outbound,email,personal,,Following up on my note.",
    ])
    response = client.post("/run?filename=export.csv&as_of=2026-06-15", content=csv_text,
                           headers={"content-type": "text/plain"})
    assert response.status_code == 200
    assert "Going cold" in response.text  # P2-14: the bucket's one name, page title included
    assert "cand-1" in response.text


def test_a_malformed_upload_is_a_422_not_a_500(client):
    for body in (b"", b"{not json", b"col_a,col_b\n1,2"):
        response = client.post("/run", content=body, headers={"content-type": "text/plain"})
        assert response.status_code == 422, body
        assert response.json()["detail"]


def test_run_masks_pii(client):
    """§4 edge 20 holds through the UI, not just the CLI."""
    csv_text = "\n".join([
        CSV_HEADER,
        "cand-1,job-01,2026-05-01T10:00:00Z,stage_change,,,,sourced,",
        "cand-1,job-01,2026-05-01T10:05:00Z,message,outbound,email,personal,,Hi Ada! Interested?",
        "cand-1,job-01,2026-05-01T14:22:00Z,message,inbound,email,personal,,Reach me at ada@example.com",
        "cand-1,job-01,2026-05-20T09:00:00Z,message,outbound,email,personal,,Following up.",
    ])
    response = client.post("/run?as_of=2026-06-15", content=csv_text,
                           headers={"content-type": "text/plain"})
    assert "ada@example.com" not in response.text
    assert "[email hidden]" in response.text


# --- POST /ingest ---------------------------------------------------------

def test_ingest_accepts_a_valid_pipeline(client):
    """§5 Phase 4 acceptance: 'webhook returns 200/422 correctly'."""
    payload = {
        "candidate_id": "cand-0001", "job_id": "job-01", "job_title": "Registered Nurse - ICU",
        "current_stage": "screen", "do_not_contact": False,
        "events": [
            {"id": 1, "ts": "2026-05-01T10:00:00Z", "type": "stage_change", "stage": "sourced"},
            {"id": 2, "ts": "2026-05-01T10:05:00Z", "type": "message", "direction": "outbound",
             "channel": "email", "kind": "personal", "text": "Hi! I came across your profile..."},
        ],
    }
    response = client.post("/ingest", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "accepted"
    assert body["pipelines"] == 1 and body["events"] == 2
    assert body["candidates"] == ["cand-0001"]


def test_ingest_accepts_a_csv_body(client):
    csv_text = "\n".join([CSV_HEADER, "cand-1,job-01,2026-05-01T10:00:00Z,stage_change,,,,sourced,"])
    response = client.post("/ingest", content=csv_text, headers={"content-type": "text/csv"})
    assert response.status_code == 200
    assert response.json()["pipelines"] == 1


@pytest.mark.parametrize("payload, why", [
    ({"candidate_id": "c"}, "missing required fields"),
    ({"candidate_id": "c", "job_id": "j", "job_title": "t", "current_stage": "s",
      "events": [{"id": 1, "ts": "2026-05-01T10:00:00", "type": "stage_change", "stage": "sourced"}]},
     "naive timestamp (§4 edge 12)"),
    ({"candidate_id": "c", "job_id": "j", "job_title": "t", "current_stage": "s",
      "events": [{"id": 1, "ts": "2026-05-01T10:00:00Z", "type": "telepathy"}]},
     "unknown event type"),
    ({"candidate_id": "c", "job_id": "j", "job_title": "t", "current_stage": "s",
      "events": [], "recruiter_notes": "hallucinated field"}, "extra field"),
])
def test_ingest_rejects_bad_payloads_with_422(client, payload, why):
    response = client.post("/ingest", json=payload)
    assert response.status_code == 422, why
    assert response.json()["status"] == "rejected"
    assert response.json()["detail"], why


def test_ingest_rejects_junk(client):
    for body in (b"", b"{{{", b"just some text"):
        assert client.post("/ingest", content=body).status_code == 422


def test_ingest_does_not_persist(client, tmp_path):
    """A stub is a stub: §0.3 says the filesystem is the database, and writing to it
    is not this phase's job. The response says so out loud."""
    payload = {"candidate_id": "cand-9999", "job_id": "job-99", "job_title": "t",
               "current_stage": "sourced", "events": []}
    response = client.post("/ingest", json=payload)
    assert response.status_code == 200
    assert "not persisted" in response.json()["note"]
    assert not list(PIPELINES_DIR.glob("cand-9999*")), "the stub must not write to the dataset"


# --- GET /demo --------------------------------------------------------------
#
# Not part of PLAN.md §1 - added post-build so a shared link opens straight to a
# working dashboard, no upload step, for live demos.

def test_demo_renders_without_an_upload(client):
    response = client.get("/demo")
    assert response.status_code == 200
    assert "Going cold" in response.text  # P2-14: the bucket's one name, page title included


def test_demo_defaults_to_offline_and_never_calls_a_live_model(client, monkeypatch):
    """The one thing this route cannot be allowed to do is hang mid-demo.

    52 sequential LLM calls in a single request risks Vercel's execution-time limit;
    `live` defaults to False specifically so the shared link is always fast and always
    works, regardless of whether a key is configured in the deployment.
    """
    def explode(*a, **k):
        raise AssertionError("GET /demo must not call the LLM unless ?live=1")
    monkeypatch.setattr("ea.sentiment.llm.judge", explode)
    response = client.get("/demo")
    assert response.status_code == 200


def test_demo_shows_the_curated_cast(client):
    """Sarah, Jonah and Devon red; Ivan and Grace waiting on you (see demo/README_DEMO.md)."""
    html = client.get("/demo").text
    for candidate_id in ("cand-0031", "cand-0038", "cand-0034"):
        assert candidate_id in html
    assert "Waiting on YOU" in html


def test_demo_badge_cites_the_full_gold_set_not_just_the_quested_subset(client):
    """The badge claims accuracy "on the gold set" - it has to measure the full 60,
    not the 15 on screen, or a 3-ghost sample would swing the numbers it's citing."""
    html = client.get("/demo").text
    assert "15/15" in html
    assert "Backtested" in html


def test_demo_is_linked_from_the_upload_page(client):
    assert '/demo' in client.get("/").text


def test_demo_scores_as_of_the_gold_sets_reference_date_not_its_own_subset(client):
    """The demo pipelines are a *subset* of the 60-candidate gold set, so their own
    last event lands earlier than the documented 2026-06-15. Scoring from that earlier
    date would print different badge numbers here than PITCH_NOTES.md's static table -
    a live page visibly disagreeing with the leave-behind doc during a demo.
    """
    html = client.get("/demo").text
    assert "04 Jun 2026" not in html, "as_of drifted back to the demo subset's own last event"
    assert "15 Jun 2026" in html


def test_demo_badge_is_the_real_deterministic_only_number_not_the_pitch_notes_figure(client):
    """PITCH_NOTES.md's "3% false alarms, -5.6d lead" was measured WITH live sentiment
    across all 184 gold-set messages. `/demo` deliberately runs sentiment_index=None
    (rule: never let the badge risk a timeout), and the weights in config/signals.yaml
    were tuned assuming sentiment IS normally available - so a deterministic-only run
    on the same weights is a genuinely different, still-passing number: 15/15 caught,
    6% false alarms (2/33) vs the naive rule's 91%, -4.6d median lead.

    Pinned to what this exact code path actually produces, not to PITCH_NOTES.md's
    separately-documented, live-sentiment figure - showing a number the badge can't
    presently prove would be exactly the kind of drift this project has been careful
    to avoid everywhere else.
    """
    html = client.get("/demo").text
    assert "<b>15/15</b> ghosts" in html
    assert "<b>6%</b>" in html
    assert "<b>91%</b>" in html
    # P0-2: a bare "-4.6d" reads as "found out 4.6 days too late" to a lay reader -
    # reframed as a positive days-to-detect figure plus an explicit comparison
    # sentence, with the same underlying (unchanged) metric driving both.
    assert "-4.6d" not in html
    assert 'class="m win">4.6d</td>' in html
    assert "detects ghosts 1.8 days sooner than the naive rule" in html
