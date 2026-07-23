# Engagement Agent — Build Plan

Predictive candidate drop-off detection + automated re-engagement. Pipeline events in → per-candidate ghost-risk score → at-risk queue → AI-drafted nudge → backtest-proven accuracy.

Written to be executed by a lower-capability coding agent, one phase at a time. Each phase is self-contained with explicit acceptance criteria. **Do not start a phase until the previous phase's acceptance criteria pass.**

Core design principle: **the risk model is deterministic arithmetic, not an LLM.** The LLM appears only in two small, guardrailed places (sentiment scoring, nudge drafting). This keeps the product explainable ("flagged because reply latency tripled"), cheap, and hallucination-proof where it matters.

---

## 0. Ground rules for the coding agent

1. **Never invent APIs, fields, endpoints, or config keys.** Everything external is defined in this document. If something is missing, stop and ask — do not guess.
2. **CLI-first.** No web framework, no database, no auth before Phase 4.
3. **Filesystem is the database.** Inputs and outputs are JSON/YAML files.
4. **Every LLM call is cached to disk** (key = SHA256 of model + prompt). Reruns must cost zero API calls.
5. **Every LLM call demands JSON output and validates it** against a Pydantic schema. Parse failure → one retry with the error appended → then record `"status": "llm_error"` and continue with the deterministic fallback (§3.4). Never crash a run.
6. **Every risk score must carry `reasons`** — the list of fired signals with their values. A score without reasons is a bug.
7. **The backtest must be point-in-time.** When scoring a candidate as of date D, the code may only read events with `timestamp <= D`. Reading future events is data leakage and invalidates everything (§4, edge case 18).
8. Dependencies allowed: `pydantic`, `pyyaml`, `httpx`, `jinja2`, `pytest` (+ `fastapi`/`uvicorn` in Phase 4 only). Nothing else without approval.

---

## 1. Tech stack (all free)

| Layer | Choice | Why / free tier |
|---|---|---|
| Language | Python 3.11+ | agent-friendly, no build step |
| Validation | Pydantic v2 | schema enforcement kills hallucinated fields |
| Risk engine | plain Python arithmetic + YAML config | zero cost, fully explainable |
| LLM (primary) | **Google Gemini Flash** via REST | free tier, JSON mode |
| LLM (fallback) | **Groq** (Llama 3.x) via REST | free tier, OpenAI-compatible |
| Dashboard/report | Jinja2 → single self-contained HTML | opens anywhere, demos well |
| UI (Phase 4 only) | FastAPI + same templates | one file |
| Hosting (optional) | localhost for demo | $0 |

LLM access via one function `judge(prompt, schema) -> dict` (provider switch by env `EA_PROVIDER=gemini|groq`, backoff on 429, disk cache). Same pattern as CallProof — if CallProof's `llm.py` exists, copy it verbatim.

**Connectors (thin by design):**
- v1 input = a folder of pipeline-event JSON files (§2). Any ATS export or webhook can produce this shape — that *is* the integration story.
- Phase 4 adds a CSV adapter and a `POST /ingest` webhook stub.
- No OAuth, no vendor SDKs.

---

## 2. Data contracts (fixed — no phase may change these)

### 2.1 Candidate pipeline file (`data/pipelines/*.json`) — one file per candidate per job

```json
{
  "candidate_id": "cand-0001",
  "job_id": "job-01",
  "job_title": "Registered Nurse - ICU",
  "current_stage": "interview_2",
  "do_not_contact": false,
  "events": [
    {"id": 1, "ts": "2026-05-01T10:00:00Z", "type": "stage_change", "stage": "sourced"},
    {"id": 2, "ts": "2026-05-01T10:05:00Z", "type": "message", "direction": "outbound", "channel": "email", "kind": "personal", "text": "Hi! I came across your profile..."},
    {"id": 3, "ts": "2026-05-01T14:22:00Z", "type": "message", "direction": "inbound", "channel": "email", "kind": "personal", "text": "Thanks for reaching out, I'd love to hear more!"},
    {"id": 4, "ts": "2026-05-08T09:00:00Z", "type": "interview", "stage": "interview_1", "outcome": "completed"}
  ]
}
```

`type` ∈ `stage_change | message | interview | offer | withdrawal`. `direction` ∈ `outbound` (company→candidate) | `inbound`. `kind` ∈ `personal | bulk` (bulk = mass mail/newsletter — see edge case 8). Event `id`s unique per file, `ts` ISO-8601 UTC.

### 2.2 Risk score output (`runs/<run_id>/scores.jsonl`)

```json
{
  "candidate_id": "cand-0001",
  "job_id": "job-01",
  "as_of": "2026-05-20T00:00:00Z",
  "score": 71,
  "band": "amber",
  "ball_in_court": "candidate",
  "reasons": [
    {"signal": "reply_latency_trend", "value": 3.2, "detail": "median reply 4h -> last reply 13h -> latest 41h"},
    {"signal": "days_since_inbound", "value": 6.5, "detail": "vs candidate baseline 0.8 days"}
  ],
  "recommended_action": "nudge",
  "snoozed_until": null,
  "status": "ok"
}
```

`band` ∈ `green | amber | red`. `recommended_action` ∈ `none | nudge | escalate | snooze | do_not_contact`.

### 2.3 Gold labels for backtest (`data/gold_labels.json`)

```json
[
  {"candidate_id": "cand-0007", "job_id": "job-01", "outcome": "ghosted", "ghost_onset": "2026-05-14T00:00:00Z"},
  {"candidate_id": "cand-0002", "job_id": "job-01", "outcome": "completed"},
  {"candidate_id": "cand-0019", "job_id": "job-02", "outcome": "company_ghosted"}
]
```

`outcome` ∈ `ghosted | completed | withdrew | company_ghosted`. **Label rule (frozen):** `ghosted` = candidate stopped responding while the ball was in the *candidate's* court (last event = unanswered personal outbound, ≥14 days silence, no withdrawal). `company_ghosted` = silence began while ball was in the *company's* court — these are NEVER counted as candidate ghosts (§4, edge case 7). `ghost_onset` = timestamp of the last inbound message + 1 day.

### 2.4 Signal config (`config/signals.yaml`)

```yaml
weights:                    # sum used for 0-100 score; tune in Phase 2 only
  days_since_inbound_norm: 30
  reply_latency_trend: 25
  stage_dwell_ratio: 15
  message_length_trend: 10
  last_sentiment: 15
  interview_noshow: 5
bands: {green: [0, 39], amber: [40, 69], red: [70, 100]}
nudge_policy:
  max_nudges_per_candidate: 3
  min_days_between_nudges: 4
  quiet_hours_utc: [20, 7]
  skip_weekends: true
cold_start:                 # candidate has < 2 inbound messages
  use_cohort_median_latency_hours: 24
```

---

## 3. Engine spec

### 3.1 Signals (deterministic — Phase 2)

| Signal | Definition |
|---|---|
| `days_since_inbound_norm` | business-days since last inbound *personal* message, divided by candidate's own median reply latency (cold start: cohort median from config) |
| `reply_latency_trend` | ratio of last reply latency to candidate's median reply latency (>1 = slowing) |
| `stage_dwell_ratio` | days in current stage ÷ median dwell for that stage across all candidates in dataset |
| `message_length_trend` | ratio of mean length of last 2 inbound messages to mean of first 2 (shrinking = cooling) |
| `interview_noshow` | 1 if any interview event has `outcome: "no_show"` |
| `ball_in_court` | derived: whose turn is it? Last unanswered personal outbound → candidate's court. **If ball is in company's court, cap score at green** — the company is the problem, and the correct action is "reply to them," not "nudge them" (edge case 7) |

Score = weighted sum normalized to 0–100. Every fired signal goes into `reasons` with its value.

### 3.2 LLM use #1 — sentiment of inbound messages (Phase 3)

Per inbound personal message: `{"sentiment": "engaged|neutral|cooling|negative", "confidence": 0-1}`. Deterministic fallback if `llm_error`: message length + presence of a question mark (questions = engaged). Sentiment feeds the `last_sentiment` signal only — it can never exceed its configured weight.

### 3.3 LLM use #2 — nudge drafting (Phase 3)

Input: job title, stage, days quiet, last exchange excerpt, channel. Output: `{"subject": "...", "body": "...", "channel": "email|sms"}`. Hard guardrails in the prompt AND post-checked by regex: no deadlines/pressure ("expires", "last chance", "must decide"), no compensation figures, no fabricated updates ("the team loved you" is forbidden unless an interview event with positive outcome exists), SMS ≤ 320 chars. A draft failing post-checks is regenerated once, then dropped to a safe template from `config/templates.yaml`.

### 3.4 Backtest harness (Phase 2 — the validation centerpiece)

For each labeled candidate: replay the timeline day by day; at each day D score using only events ≤ D (rule 0.7). Record the first day the score enters `red`.
Metrics:
- **recall@lead** — % of `ghosted` candidates flagged red ≥ N days before `ghost_onset` (report N = 3, 5, 7)
- **false-alarm rate** — % of `completed` candidates ever flagged red
- **median lead time** on caught ghosts
- **baseline comparison** — same metrics for the naive rule "red if no inbound for 7 calendar days". **The engine must strictly beat the baseline's false-alarm rate, while matching or beating it on both detection rate (`ghosted` candidates ever flagged red) and median lead time.** If it can't, the weights get tuned (Phase 2), not the metric.
Output: `runs/<run_id>/backtest_report.json` + a printed table.

> **Amendment (2026-07-16, during Phase 2 — decision by the plan author).** The bar above replaces the original: *"The engine must beat the baseline on recall@5 while matching or beating its false-alarm rate."* That bar is unsatisfiable as written. `recall@lead` is unchanged as a **metric** — still computed and printed for N = 3, 5, 7 — it just no longer gates the phase.
>
> Why: §2.3 freezes `ghost_onset` at "last inbound message + 1 day", so `recall@5` counts only ghosts flagged red **4+ days before the candidate's final message** — genuine precognition. The naive baseline needs 7 days of silence, which by construction begins *after* that message, so its `recall@N` is structurally **0 for every N**; "beat the baseline on recall@5" therefore reduces to "predict at least one ghost before it goes quiet". Three of the four ghost onset patterns Phase 1 mandates (sudden stop, post-interview fade, no-show) emit no pre-silence evidence at all, so no weighting can score on it. (Measuring lead from the 14-day confirmation point instead makes the baseline score 100% and unbeatable, so that reading fails too.)
>
> Reinstate the original bar once the gold set contains ghosts that genuinely telegraph — weeks-long reply-latency stretching before a final terse reply. `recall@lead` stays in the report meanwhile, reading an honest 0%.

---

## 4. Edge cases (each becomes a test fixture)

**Attribution & labeling**
1. Candidate announced a delay ("traveling till the 15th, will respond after") → detect via LLM sentiment pass tagging `snooze_hint`; score suppressed until stated date + 2 days. Fixture required.
2. Candidate explicitly withdrew → `withdrawal` event → excluded from risk queue and from ghost labels (that's not ghosting, that's an answer).
3. `company_ghosted` candidates must appear in a separate "you are the problem" section of the report, never in the nudge queue. This is a headline demo moment — keep it.
4. Ball in company's court → score capped green (§3.1). Fixture: candidate replied last, 10 days pass → NOT flagged.
5. Candidate active on another job with same company (two pipeline files, same `candidate_id`) → inbound activity on either counts as engagement for both.
6. Out-of-order or duplicate event ids/timestamps → sort by `ts`, dedupe exact duplicates, log a data-quality warning.
7. Ghost-label integrity: generator must include company-ghosted cases that *look* like candidate ghosts (long silence) — the labeler must classify them correctly via ball-in-court. This is the single most important correctness test in the project.

**Signals**
8. `kind: "bulk"` messages count for nothing — neither as company touch nor as candidate engagement trigger. Fixture: candidate who only received newsletters is not "touched."
9. Cold start (0–1 inbound messages) → cohort median latency; score capped amber (never red on thin evidence).
10. Weekends/quiet hours excluded from silence-day counts (`skip_weekends`). Fixture: Friday-evening outbound + Monday-morning reply = ~1 business day, green.
11. Single very short reply ("ok") → length/sentiment signals fire but score is a weighted blend — one "ok" alone must not produce red. Fixture asserts band ≤ amber.
12. Timezone: all math in UTC; `ts` without timezone → reject file with clear error.
13. Non-English messages → sentiment falls back to deterministic (length/question-mark); no LLM guessing.

**Nudges**
14. `do_not_contact: true` → never in nudge queue, action = `do_not_contact`, hard-checked in code (not just prompt).
15. Nudge fatigue: max 3 nudges per candidate, ≥4 days apart (config). A red candidate past the cap → `escalate` (human takes over), not a 4th nudge.
16. Nudge guardrail post-check failures → regenerate once → safe template (§3.3). Fixture: forced bad draft must end at template, never sent raw.

**Pipeline/ops**
17. LLM invalid JSON / quota exhausted → retry once → deterministic fallback + `llm_error` status; run always completes.
18. **Leakage test:** scoring at date D with an artificially appended future event must produce the identical score as without it. Automated test, run in CI every phase after 2.
19. Empty events array / candidate with only stage_changes → "insufficient data", green, no crash.
20. PII: dashboard and reports mask emails/phones found in message text; raw JSON untouched.
21. Determinism: fixed `random.seed(42)` in generator; LLM `temperature: 0` + cache → identical reruns.

---

## 5. Phases

Repo layout (created in Phase 1, never restructured):

```
engagement-agent/
  config/signals.yaml  config/templates.yaml  config/prompts/
  data/pipelines/  data/gold_labels.json
  src/ea/
    schemas.py               # Phase 1
    generate.py              # Phase 1
    signals.py  score.py     # Phase 2
    backtest.py  cli.py      # Phase 2
    llm.py  sentiment.py  nudge.py   # Phase 3
    report.py                # Phase 4
    app.py                   # Phase 4
  runs/                      # gitignored
  tests/
```

### Phase 1 — Schemas + synthetic pipeline generator *(no LLM, no network)*

Build `schemas.py` (Pydantic models for §2 exactly) and `generate.py` producing **60 candidate pipelines across 3 jobs**: 25 completers (varied reply speeds — some slow-but-steady, they must stay green), 15 candidate-ghosts (varied onset patterns: sudden stop, gradual slowdown, post-interview fade, no-show), 8 company-ghosted (look like ghosts, aren't), 4 withdrawals, 8 hard cases from §4 (vacation snooze, bulk-only, cold start, "ok" replier, weekend gap, dual-job candidate, out-of-order events, empty events). Deterministic via `random.seed(42)`; hand-write the tricky message text into templates. Emit `gold_labels.json` applying the frozen label rule (§2.3).
**Accept when:** `pytest` validates all files against schemas; label distribution matches the spec above; `README_DATA.md` table maps candidate_id → scenario; at least 3 company-ghosted cases have >14 days silence (the lookalike trap exists).

### Phase 2 — Risk engine + backtest harness *(no LLM)*

Build `signals.py` (each signal a pure function: `(events, as_of, config) -> value`), `score.py` (weighted blend, bands, ball-in-court cap, reasons list), `backtest.py` (§3.4 point-in-time replay, metrics, naive-baseline comparison), `cli.py` with `ea score <dir> --as-of <date>` and `ea backtest <dir>`.
**Accept when:** leakage test (edge 18) passes; all §4 signal/attribution fixtures pass; backtest on the gold set beats the naive baseline on recall@5 with ≤ equal false alarms; zero `completed` slow-but-steady repliers flagged red; every score's `reasons` is non-empty; backtest prints the comparison table.

### Phase 3 — LLM layer *(smallest possible surface)*

Build `llm.py` (the cached `judge()` — copy from CallProof if present), `sentiment.py` (per-inbound-message classification + snooze_hint detection + deterministic fallback), `nudge.py` (draft → regex post-check → regenerate once → safe template), prompts in `config/prompts/` with JSON schemas pasted in. Wire sentiment into the `last_sentiment` signal and snooze into scoring.
**Accept when:** vacation fixture suppresses correctly; forced-bad-draft fixture ends at safe template; guardrail regexes catch seeded violations (deadline pressure, comp figure, fabricated praise); warm-cache rerun makes 0 API calls; pulling the API key mid-run still completes with deterministic fallbacks.

### Phase 4 — Dashboard + report + connector stubs

Build `report.py` → one self-contained `dashboard.html`: ranked at-risk queue (red top, score + top-2 reasons per row), click-through candidate timeline with the cooling trend visualized, draft-nudge preview panel, separate **"waiting on YOU"** section (company_ghosted / ball-in-company-court), and a summary strip (pipeline size, at-risk count, backtest accuracy badge). Weekly report variant: "candidates rescued / lost / at risk." Then `app.py`: FastAPI `GET /` (upload JSON or CSV → run → dashboard) and `POST /ingest` webhook stub. CSV adapter: `candidate_id,job_id,ts,type,direction,channel,kind,stage,text` → schema.
**Accept when:** dashboard renders offline, no external assets; PII masked; uploading the gold set via UI reproduces CLI results; webhook returns 200/422 correctly.

### Phase 5 — Demo + pitch packaging *(no code risk)*

`demo/` folder: curated 15-candidate subset (3 glowing red with obvious stories, 1 vacation snooze, 2 "waiting on YOU", rest green); 90-second demo script (queue → Sarah's timeline → the cooling curve → one-click nudge → weekly report); `PITCH_NOTES.md` with the backtest table, the drop-off stats (32% interview-stage leak, 27% top-challenge, 72% 30-day silence), the Sense/Bullhorn differentiation line ("they send scheduled drips; this predicts who's going cold and intervenes"), and the upsell framing ("protects the 12hrs/role your platform already saved").

---

## 6. Cost ceiling

LLM calls: ~1 sentiment call per inbound message (~250 messages in the gold set) + ~20 nudge drafts ≈ **~270 calls per cold run** — inside Gemini Flash's free daily quota. Warm reruns: 0 calls (cache). Total cash cost of the build: **$0**.
