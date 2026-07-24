"""FastAPI UI + connector stubs (PLAN.md Phase 4). One file, per §1's stack table.

`GET /` is an upload form; the browser reads the file and POSTs its bytes to `/run`,
which scores it and returns the same dashboard the CLI writes. `POST /ingest` is the
webhook stub.

The upload is a raw body rather than a multipart form on purpose: multipart needs
`python-multipart`, which is not on rule 0.9's allowed list, and reading the file in
the browser costs one line of inline JS instead of a dependency.
"""

from __future__ import annotations

import csv
import io
import json
import logging
from datetime import date, datetime, timedelta, timezone
from typing import Iterable

from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import ValidationError

from ea import nudge as nudge_module
from ea import report, sentiment
from ea.backtest import run_backtest
from ea.generate import NOW as GOLD_SET_NOW
from ea.schemas import Pipeline
from ea.score import DEFAULT_CONFIG_PATH, REPO_ROOT, load_config, load_pipelines, score_all

log = logging.getLogger(__name__)
UTC = timezone.utc

# §1: the CSV adapter's columns, exactly as specified. No others are accepted.
CSV_COLUMNS = ["candidate_id", "job_id", "ts", "type", "direction", "channel", "kind", "stage", "text"]

DEMO_PIPELINES_DIR = REPO_ROOT / "demo" / "pipelines"
DEMO_SENTIMENT_FIXTURE = REPO_ROOT / "demo" / "sentiment_fixture.json"
GOLD_PIPELINES_DIR = REPO_ROOT / "data" / "pipelines"
GOLD_LABELS_PATH = REPO_ROOT / "data" / "gold_labels.json"

app = FastAPI(title="Engagement Agent", docs_url="/docs")


def load_demo_sentiment_fixture() -> dict[tuple[str, str], dict] | None:
    """Real sentiment judgements for demo/pipelines, computed once and checked in.

    Not a mock and not invented data (rule: never fabricate scores or copy) - this is
    the genuine output of a live Groq call against every one of the demo set's 52
    inbound messages, captured on 2026-07-24 and saved so `/demo`'s default (`live=
    False`) path can show real, correct judgements - including Iris's "traveling till
    the 20th" snooze - with zero LLM calls and zero timeout risk at request time.
    Regenerate with the snippet in demo/README_DEMO.md if demo/pipelines ever changes.
    """
    if not DEMO_SENTIMENT_FIXTURE.exists():
        return None
    raw = json.loads(DEMO_SENTIMENT_FIXTURE.read_text(encoding="utf-8"))
    index = {}
    for key, bundle in raw.items():
        candidate_id, _, job_id = key.partition("__")
        index[(candidate_id, job_id)] = {
            "risk": {int(event_id): risk for event_id, risk in bundle["risk"].items()},
            "snooze": {int(event_id): date.fromisoformat(iso)
                      for event_id, iso in bundle["snooze"].items()},
            "statuses": bundle["statuses"],
        }
    return index


# --------------------------------------------------------------------------
# connectors
# --------------------------------------------------------------------------

def csv_to_pipelines(text: str, job_title_by_id: dict[str, str] | None = None) -> list[Pipeline]:
    """`candidate_id,job_id,ts,type,direction,channel,kind,stage,text` -> §2.1 schema.

    One row per event; rows group into one pipeline per (candidate_id, job_id). Event
    ids are assigned in file order because the CSV shape has no id column - §2.1 only
    requires them to be unique within a file.

    Raises ValueError with a readable message; the caller turns that into a 422.
    """
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None:
        raise ValueError("the CSV is empty")
    missing = [c for c in CSV_COLUMNS if c not in reader.fieldnames]
    if missing:
        raise ValueError(f"missing column(s): {', '.join(missing)}. Expected: {','.join(CSV_COLUMNS)}")

    grouped: dict[tuple[str, str], list[dict]] = {}
    for line_no, row in enumerate(reader, start=2):
        key = ((row.get("candidate_id") or "").strip(), (row.get("job_id") or "").strip())
        if not key[0] or not key[1]:
            raise ValueError(f"line {line_no}: candidate_id and job_id are required")
        event = {
            "id": len(grouped.setdefault(key, [])) + 1,
            "ts": (row.get("ts") or "").strip(),
            "type": (row.get("type") or "").strip(),
        }
        for field in ("direction", "channel", "kind", "stage", "text"):
            value = (row.get(field) or "").strip()
            if value:
                event[field] = value
        grouped[key].append(event)

    pipelines = []
    for (candidate_id, job_id), events in grouped.items():
        stages = [e["stage"] for e in events if e["type"] == "stage_change" and e.get("stage")]
        try:
            pipelines.append(Pipeline.model_validate({
                "candidate_id": candidate_id,
                "job_id": job_id,
                "job_title": (job_title_by_id or {}).get(job_id, job_id),
                "current_stage": stages[-1] if stages else "sourced",
                "do_not_contact": False,  # the CSV shape carries no such column
                "events": events,
            }))
        except ValidationError as exc:
            raise ValueError(f"{candidate_id}/{job_id}: {exc.errors()[0]['msg']}") from exc
    return pipelines


def json_to_pipelines(payload: object) -> list[Pipeline]:
    """One §2.1 pipeline object, or a list of them."""
    items = payload if isinstance(payload, list) else [payload]
    if not items:
        raise ValueError("no pipelines in the payload")
    try:
        return [Pipeline.model_validate(item) for item in items]
    except ValidationError as exc:
        error = exc.errors()[0]
        raise ValueError(f"{'.'.join(str(p) for p in error['loc'])}: {error['msg']}") from exc


def parse_upload(body: bytes, filename: str = "") -> list[Pipeline]:
    """Sniff JSON vs CSV. Filename is a hint; content decides."""
    text = body.decode("utf-8-sig", errors="replace").strip()
    if not text:
        raise ValueError("the upload is empty")
    if text[0] in "[{":
        try:
            return json_to_pipelines(json.loads(text))
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON: {exc}") from exc
    return csv_to_pipelines(text)


# --------------------------------------------------------------------------
# the run
# --------------------------------------------------------------------------

def run_dashboard(pipelines: list[Pipeline], as_of: datetime | None = None, use_llm: bool = True) -> str:
    """Score, draft, render - the same path `ea report` takes, so results match."""
    config = load_config(DEFAULT_CONFIG_PATH)
    as_of = as_of or _latest_event(pipelines)
    index = sentiment.judge_dataset(pipelines) if use_llm else None
    scores = score_all(pipelines, as_of, config, index)

    drafts = nudge_module.draft_queue(pipelines, scores, config, as_of)
    view = report.build_view(pipelines, scores, config, as_of, drafts=drafts, sentiment_index=index)
    return report.render_dashboard(view)


def _latest_event(pipelines: Iterable[Pipeline]) -> datetime:
    """Default scoring date for an upload that didn't name one.

    The last event in the file, rounded up to the end of that day - not `now`, because
    an export's own timeline is the only date context it carries, and not the raw last
    timestamp, because at that instant the outbound we just sent has been unanswered
    for zero seconds and nobody looks quiet.
    """
    stamps = [e.ts for p in pipelines for e in p.events]
    if not stamps:
        return datetime.now(UTC)
    return max(stamps).replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)


def parse_as_of(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)


# --------------------------------------------------------------------------
# routes
# --------------------------------------------------------------------------

_UPLOAD_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Engagement Agent</title><style>%s%s
/* One screen, one job: point at an export, press Run. Everything else is optional. */
body{display:flex;align-items:center;justify-content:center;min-height:100vh}
.upload{width:100%%;max-width:620px;padding:32px 20px}
.head{display:flex;align-items:center;gap:12px;margin-bottom:28px}
.head .mark{width:36px;height:36px;border-radius:10px;background:var(--ink-1);color:#fff;
  display:flex;align-items:center;justify-content:center;font-family:var(--mono);font-size:12px}
.head h1{font-size:22px}
.head p{font-size:13px;color:var(--ink-3);margin-top:2px}
.drop{padding:32px;text-align:center}
.drop .k{font-family:var(--mono);font-size:11px;letter-spacing:.06em;text-transform:uppercase;
  color:var(--ink-3);margin-bottom:14px}
.drop p{font-size:14px;color:var(--ink-2);margin-bottom:20px}
.drop code{font-family:var(--mono);font-size:11.5px;background:var(--paper-1);
  border:1px solid var(--line-1);border-radius:6px;padding:2px 6px;color:var(--ink-2)}
input[type=file]{font-family:var(--mono);font-size:12px;color:var(--ink-2);max-width:100%%;
  margin-bottom:18px;cursor:pointer}
input[type=file]::file-selector-button{font-family:var(--sans);font-size:12px;font-weight:500;
  height:32px;padding:0 14px;margin-right:10px;border-radius:999px;border:1px solid var(--line-2);
  background:var(--surface-0);color:var(--ink-1);cursor:pointer}
input[type=file]::file-selector-button:hover{background:var(--surface-1)}
.opts{display:flex;align-items:center;justify-content:center;gap:8px;margin-bottom:20px;
  font-family:var(--mono);font-size:11px;color:var(--ink-3);letter-spacing:.04em}
input[type=date]{font-family:var(--mono);font-size:12px;height:32px;padding:0 10px;
  border-radius:999px;border:1px solid var(--line-2);background:var(--surface-0);color:var(--ink-1)}
.btn{display:inline-flex;align-items:center;justify-content:center;height:44px;padding:0 22px;
  border-radius:999px;font-family:var(--sans);font-size:14px;font-weight:500;cursor:pointer;
  border:1px solid transparent;background:var(--ink-1);color:#fff;
  transition:background .12s var(--ease)}
.btn:hover{background:#2e2c29}
.btn[disabled]{opacity:.45;cursor:not-allowed}
#err{font-family:var(--mono);font-size:12px;margin-top:14px;white-space:pre-wrap;color:var(--red-600)}
#err.busy{color:var(--ink-3)}
.api{margin-top:20px;font-family:var(--mono);font-size:11px;color:var(--ink-3);text-align:center;line-height:1.8}
</style></head><body>
<div class="upload">
  <div class="head">
    <div class="mark">EA</div>
    <div><h1>Engagement Agent</h1><p>Nothing leaves this machine.</p></div>
  </div>

  <div class="card drop">
    <div class="k">Step 1 &middot; point at an export</div>
    <p>A <b>.json</b> pipeline file (or a list of them), or a <b>.csv</b> of events:<br>
      <code>candidate_id,job_id,ts,type,direction,channel,kind,stage,text</code></p>
    <div><input type="file" id="f" accept=".json,.csv,application/json,text/csv"></div>
    <div class="opts"><label for="d">SCORE AS OF</label>
      <input type="date" id="d" title="Defaults to the end of the export"></div>
    <div><button class="btn" id="go" disabled>Run</button></div>
    <div id="err"></div>
  </div>

  <p class="api">Want to see it pre-loaded? &rarr; <a href="/demo">/demo</a><br>
    POST the same body to <code>/run</code> &middot; webhook stub at <code>/ingest</code></p>
</div>
<script>
const file = document.getElementById('f'), go = document.getElementById('go'),
      err = document.getElementById('err'), date = document.getElementById('d');
file.onchange = () => { go.disabled = !file.files.length; err.textContent = ''; err.className = ''; };
go.onclick = async () => {
  go.disabled = true; err.className = 'busy'; err.textContent = 'Scoring...';
  try {
    const body = await file.files[0].text();
    const q = new URLSearchParams({filename: file.files[0].name});
    if (date.value) q.set('as_of', date.value);
    const res = await fetch('/run?' + q, {method: 'POST', headers: {'Content-Type': 'text/plain'}, body});
    if (!res.ok) { const j = await res.json(); throw new Error(j.detail || res.statusText); }
    document.open(); document.write(await res.text()); document.close();
  } catch (e) { err.className = ''; err.textContent = e.message; go.disabled = false; }
};
</script>
</body></html>
""" % (report.fonts_css(), report._STYLE)


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    """§5 Phase 4: upload JSON or CSV -> run -> dashboard."""
    return HTMLResponse(_UPLOAD_PAGE)


@app.get("/demo", response_class=HTMLResponse)
def demo(live: bool = Query(default=False, description="call the LLM live instead of using the checked-in fixture")) -> HTMLResponse:
    """The curated 15-candidate demo (demo/), pre-scored - no upload needed.

    Not part of PLAN.md §1 - added post-build so the deployed link can go straight to
    a working dashboard for a live audience, instead of a blank upload form.

    `live` defaults to False, and that no longer means "no sentiment" - it means "use
    demo/sentiment_fixture.json", a real Groq judgement of all 52 demo-set messages,
    computed once and checked in (see load_demo_sentiment_fixture). Iris's "traveling
    till the 20th" snooze is genuinely detected from it, with zero LLM calls and zero
    timeout risk at request time: Vercel's serverless functions have a hard execution
    limit, and 52 sequential live calls in one request risks hanging mid-demo - the
    one failure mode most worth designing against for a link whose entire job is
    "click it and it just works". `?live=1` calls the LLM for real instead, for
    checking the live path itself still works; the fixture is what a shared link uses.

    The backtest badge is computed live, for real, on every request - but only over
    the deterministic signals (no LLM, no network), so it can never quietly drift from
    what the code actually produces the way a hardcoded number could. It will *not*
    match PITCH_NOTES.md's "3% false alarms, -5.6d lead": that figure was measured
    with live sentiment across all 184 gold-set messages, and config/signals.yaml's
    weights were tuned assuming sentiment is normally available - so leaving it out
    here is a genuinely different (still-passing) number, not a bug. This route shows
    what it can actually prove without a network call, not what a fully-live run once
    proved elsewhere.

    `as_of` is pinned to the gold set's own reference date (`ea.generate.NOW`), not
    derived from the demo subset's last event the way an uploaded export would be:
    the demo pipelines are a *subset* of the 60-candidate gold set, so their own last
    event lands earlier, and scoring from that earlier date instead of the documented
    2026-06-15 would show different numbers here than in PITCH_NOTES.md and
    DEMO_SCRIPT.md - a live demo page that visibly disagrees with the leave-behind doc.
    """
    pipelines = load_pipelines(DEMO_PIPELINES_DIR)
    config = load_config(DEFAULT_CONFIG_PATH)
    as_of = GOLD_SET_NOW

    if live:
        index = sentiment.judge_dataset(pipelines)
    else:
        index = load_demo_sentiment_fixture()
    scores = score_all(pipelines, as_of, config, index)
    drafts = nudge_module.draft_queue(pipelines, scores, config, as_of)

    backtest_report = None
    if GOLD_PIPELINES_DIR.exists() and GOLD_LABELS_PATH.exists():
        backtest_report = run_backtest(GOLD_PIPELINES_DIR, GOLD_LABELS_PATH, config, as_of)

    view = report.build_view(pipelines, scores, config, as_of, backtest_report,
                             drafts=drafts, sentiment_index=index)
    return HTMLResponse(report.render_dashboard(view))


@app.post("/run", response_class=HTMLResponse)
async def run(request: Request, filename: str = Query(default=""),
              as_of: str = Query(default="", description="ISO date; defaults to the end of the export"),
              no_llm: bool = Query(default=False)) -> HTMLResponse:
    """Score an uploaded export and return the dashboard.

    Given the same `as_of`, this is the same code path as `ea report`, so the UI and
    the CLI cannot disagree.
    """
    body = await request.body()
    try:
        pipelines = parse_upload(body, filename)
        when = parse_as_of(as_of) if as_of else None
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return HTMLResponse(run_dashboard(pipelines, when, use_llm=not no_llm))


@app.post("/ingest")
async def ingest(request: Request) -> JSONResponse:
    """Webhook stub: validate against §2.1 and acknowledge. 200 or 422, nothing else.

    A stub by design (§1: "Phase 4 adds a CSV adapter and a POST /ingest webhook
    stub"). It validates and reports; it does not persist, because the filesystem is
    the database (§0.3) and inventing a write path is not this phase's job.
    """
    body = await request.body()
    try:
        pipelines = parse_upload(body, request.headers.get("x-filename", ""))
    except ValueError as exc:
        return JSONResponse(status_code=422, content={"status": "rejected", "detail": str(exc)})

    return JSONResponse(status_code=200, content={
        "status": "accepted",
        "pipelines": len(pipelines),
        "events": sum(len(p.events) for p in pipelines),
        "candidates": sorted({p.candidate_id for p in pipelines}),
        "note": "stub: validated against PLAN.md §2.1 and acknowledged, not persisted",
    })


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
