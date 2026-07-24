# Progress

## Phase 1 — Schemas + synthetic pipeline generator (done)

Built `src/ea/schemas.py` (Pydantic v2 models for PLAN.md §2 exactly — `Event`, `Pipeline`,
`Reason`, `Score`, `GoldLabel`, all `extra="forbid"`, naive timestamps rejected per §4 edge 12,
`Score.reasons` enforced non-empty per rule 0.6) and `src/ea/generate.py`, which emits 60
pipeline files across 3 jobs and 59 unique candidates: 25 completers (15 fast, 10
slow-but-steady), 15 candidate-ghosts (4 sudden stop, 4 gradual slowdown, 4 post-interview
fade, 3 no-show), 8 company-ghosted, 4 withdrawals, and the 8 hard cases from §4 (vacation
snooze, bulk-only, cold start, "ok" replier, weekend gap, dual-job, out-of-order, empty
events). One candidate-ghost carries `do_not_contact: true` so the §4 edge 14 fixture has real
data to stand on. Gold labels are not hand-assigned: `label_pipeline()` implements the frozen
§2.3 rule and the generator asserts that the rule reproduces each scenario's intent, so a
labeling bug fails the build rather than silently poisoning the backtest — that check already
caught two real bugs (silence measured from the last *event* instead of the candidate's last
inbound, and weekend-nudging that shortened silence windows below 14 days). Output: 33
`completed` / 15 `ghosted` / 8 `company_ghosted` / 4 `withdrew`; all 8 company-ghosted
lookalikes carry 16–37 days of silence (acceptance needs ≥ 3 over 14), so the §4 edge 7 trap is
real. `pytest` is green at 29 passed, covering schema validation of every file on disk, the
scenario distribution, ghost-rule conformance, the lookalike trap, each hard case, and
determinism under `seed(42)`.

**Two judgement calls worth knowing about:** (1) the plan asks for exactly 60 pipeline files
*and* a dual-job candidate with two files — these only reconcile if the dual-job file is a
second job for a candidate already among the 25 completers, which is what I did (it is
`cand-0001` on `job-02`); (2) `config/templates.yaml` was left uncreated — the layout lists it,
but its contents are only specified in §3.3 (Phase 3), and inventing them now would be guessing.

Run with `PYTHONPATH=src python -m ea.generate`; tests with `python -m pytest`.

## Phase 2 — Risk engine + backtest harness (done)

Built `signals.py` (each signal a pure `(events, as_of, config) -> value` that applies its own
`ts <= as_of` filter, which is what makes the leakage test hold by construction rather than by
discipline), `score.py` (intensity mapping, weighted blend, bands, the ball-in-court/cold-start/
withdrawal caps, and a reasons list that never comes back empty), `backtest.py` (day-by-day
point-in-time replay, §3.4 metrics, naive-baseline comparison, printed table) and `cli.py`
(`score <dir> --as-of <date>`, `backtest <dir>`, both writing `runs/<run_id>/`). 77 tests green,
including the leakage test (§4 edge 18) run across all 60 files for both a future message and a
future stage_change, and fixtures for §4 edges 2, 4, 5, 6, 7, 8, 9, 10, 11, 14, 19. Final
backtest: **all 15 ghosts caught, false alarms 3% vs the naive rule's 91%, median lead -5.5d vs
-6.4d** — zero completers flagged red on any day of the replay, and the single false alarm is
the vacation-snooze case that §4 edge 1 explicitly assigns to Phase 3's LLM snooze detection.

Three findings worth carrying forward. **(1) A Phase 1 fixture bug, found by the engine:** the
generator anchored ghost chase-outbounds to `NOW - quiet_days`, so every "candidate ghost" spent
its first ~14 days with the ball in the *company's* court — the engine correctly capped those days
green, and detection was 17 days late. §2.3 defines candidate ghosting as silence *while the ball
is in the candidate's court*, so the fixtures contradicted their own labels. Ghosts are now chased
2–4 days after their last reply; gold labels came out byte-identical (onset keys off the last
inbound, which didn't move). **(2) A missing-feature bug in scoring:** `last_sentiment` (weight 15)
can't be computed until Phase 3, but the score divided by the full weight total of 100, so red
demanded 70 of a reachable 85 and the engine detected *later* than the naive rule. Phase 2 now
normalizes over computable weights (`AVAILABLE_SIGNALS`); Phase 3 adds `last_sentiment` to that
tuple and the denominator returns to 100. **(3) `message_length_trend` follows §3.1 literally**
(last 2 inbound over first 2) — an earlier "improvement" of mine narrowed the window to 1 message
on thin evidence, which fired a lone "ok" at ~97% intensity and pushed §4 edge 11's fixture into
red. The literal windows overlap on two messages and stay quiet, which is exactly the guard the
edge case asks for.

**The one plan change:** §3.4's acceptance bar was amended (author's decision, recorded inline in
PLAN.md §3.4 with the reasoning). The original — "beat the baseline on recall@5" — is
unsatisfiable: `ghost_onset` is frozen at "last inbound + 1 day", so recall@5 counts only ghosts
flagged red 4+ days *before the candidate's final message*, and the 7-day baseline can never do
that either, making its recall@N structurally 0 for every N. Three of the four mandated ghost
patterns emit no pre-silence evidence, so no weighting scores on it. The bar is now: strictly beat
the baseline's false-alarm rate, while matching or beating detection rate and median lead. The
recall@lead **metric definition is untouched** and still printed at its honest 0%, with a test
pinning it so that a future dataset of genuinely telegraphing ghosts shows up as a change.

CLI: `PYTHONPATH=src python -m ea.cli backtest data/pipelines` (exit 0 = bar met).

## Phase 3 — LLM layer (done)

Built `llm.py` (the cached `judge()`: JSON mode, temperature 0, Pydantic-validated, SHA256(model+prompt)
disk cache, one retry with the error appended, exponential backoff on 429/5xx, `llm_error` instead of an
exception on every failure path — CallProof was not on this machine, so this is a fresh implementation of
the §1 contract), `sentiment.py` (per-inbound-message classification, snooze_hint extraction, deterministic
length/question-mark fallback, non-English detection) and `nudge.py` (draft → regex post-check →
regenerate once → safe template, plus the send gate), with prompts in `config/prompts/` and safe
templates in `config/templates.yaml`. Sentiment is wired into `last_sentiment` and snooze into scoring.
147 tests green. All five §5 Phase 3 criteria have named tests: the vacation fixture suppresses (scored
green/`snooze` until stated date + 2 days), a forced-bad draft ends at the safe template, 13 seeded
guardrail violations are each caught, a warm-cache rerun makes 0 API calls end-to-end through the real
`judge()`, and pulling the key mid-run completes with both `ok` and `llm_error` judgements in the same run.
Backtest with sentiment live: **15/15 ghosts caught, false alarms 3% vs 91%, median lead -5.6d vs -6.4d,
VERDICT PASS.**

Rule 0.4 is kept structurally: `signals.py`, `score.py` and `backtest.py` import no LLM module. Sentiment
is computed in `cli.py` and passed in as a `{event_id: risk}` map, so scoring stays pure and testable, and
the leakage test (§4 edge 18) now runs *with* sentiment live — the appended future message carries a
maximal-risk judgement and a bogus snooze hint, so any code reading "the latest inbound" without checking
the date fails it. `snoozed_until()` lives in `signals.py` because turning a hint into a window is
arithmetic, not inference.

**Weights were re-tuned (§2.4), which needs flagging.** Wiring `last_sentiment` in put all six signals in
the denominator for the first time and pushed median lead to -11.4d — worse than the naive 7-day rule,
because a ghost's last message is usually warm, so an available-but-calm sentiment *lowers* their score.
§3.4 prescribes tuning weights for exactly this, so I swept the sum-100 space against the gold set:
`{34, 28, 20, 5, 10, 3}` vs §2.4's `{30, 25, 15, 10, 15, 5}`. 321 of the swept weightings clear the bar,
so this sits on a plateau rather than a spike. The shape has a rationale beyond the numbers:
`message_length_trend` was cut because §3.1's windows mean it cannot fire below 4 inbound messages, and
`last_sentiment` because tone at the last message is weak evidence next to silence and is the only signal
that can be unavailable.

**Two things to know.** (1) `ok_replier` (§4 edge 11) now scores **69 — one point under red**. It has been
quiet 6.4 business days against a 4-hour baseline, which is structurally what a ghost looks like at day 6;
its `completed` label comes from §2.3's 14-day threshold, not from behaving differently. No weighting
separates them, so the engine parks it at the top of amber. A test pins it to 60–69 so a future weight
change surfaces as a decision. (2) `--no-llm` runs ~11% hot (denominator 90 vs 100) and pushes that same
candidate to 74/red. The tests therefore run the pipeline the product runs — with the sentiment pass — and
`--no-llm` is a diagnostic flag, not a supported mode for the §4 guarantees.

There is no `.env` and no CallProof on this machine, so every run so far has exercised the deterministic
fallback (184 inbound messages, 184 fallbacks). The live-model path is covered by `httpx.MockTransport`
and stub judges; it has never made a real API call. Add `GEMINI_API_KEY` (or `GROQ_API_KEY` +
`EA_PROVIDER=groq`) to `.env` to exercise it — expect ~184 sentiment calls + ~13 nudge drafts on the first
cold run, then zero.

CLI: `PYTHONPATH=src python -m ea.cli nudge data/pipelines` (13 nudge / 5 escalate / 1 do_not_contact).

## Phase 4 — Dashboard + report + connector stubs (done)

Built `report.py` (one self-contained `dashboard.html`: ranked at-risk queue with score and top-2
reasons per row, click-through timeline with the cooling trend as an inline SVG, draft-nudge
preview, the separate **"Waiting on YOU"** section, a summary strip and a backtest accuracy badge;
plus the weekly *rescued / lost / at risk* variant) and `app.py` (FastAPI `GET /` upload page,
`POST /run`, `POST /ingest` webhook stub, CSV adapter). `ea report [--weekly]` added to the CLI.
202 tests green. All four §5 Phase 4 criteria hold: the dashboard renders offline with no external
asset of any kind, PII is masked (through the UI as well as the CLI — verified in a real browser:
the raw address appears nowhere in the DOM), uploading the gold set via the UI reproduces the CLI
results candidate-for-candidate, and `/ingest` returns 200/422 correctly.

**Frontend is the TrueReach design system**, applied from its rules rather than just its palette:
warm paper with verdict as the only saturation; three type roles with no overlap (Helvetica Neue
for copy, IBM Plex Mono for data and labels, Doto for hero numerals and nothing else); 4px grid,
pills for controls and soft rectangles for containers; separation from hairlines, not shadows;
"numbers do the talking" copy. The system's accessibility rule — **verdict is never colour alone**
— is enforced structurally: every tier renders as hue + a labelled dot + a word, and a test asserts
it so a future edit cannot quietly drop back to colour-only. Information hierarchy: the headline is
the one number that matters ("16 candidates going cold"), then the queue ranked reddest-first, then
your own backlog, then the evidence; detail is progressive disclosure behind `<details>`. Navigation
is a fixed sidebar with counts, so the three questions a recruiter has each map to one click.

Two constraints forced real decisions. **Fonts:** the system loads Doto and IBM Plex Mono from
Google Fonts, which a "renders offline, no external assets" dashboard cannot do, so the latin
subsets are inlined as data: URIs in `config/fonts.css` (47 KB, both faces are OFL). The offline
test now asserts "nothing is fetched" rather than "no `url()` exists". **Uploads:** FastAPI needs
`python-multipart` for HTML file uploads and that is not on rule 0.9's allowed list, so the browser
reads the file and POSTs the bytes as a raw body — no new dependency.

**A bug the restyle exposed:** Jinja autoescape was escaping the `<style>` block, turning
`font-family:'Doto'` into `font-family:&#39;Doto&#39;` — invalid CSS that the browser drops, taking
every font declaration with it. The dark Phase 4 draft had shipped with it (its headings were
silently rendering in Times). The stylesheet is now marked `Markup`; autoescape still guards every
piece of candidate text, which is the thing that actually needs it.

**Badge contrast, found and fixed.** Measured in Chrome, the system's `-600` verdict text missed its
own "AA or better" bar on the lighter tints: Watch (yellow-600 on yellow-100) was **3.19:1** and
Healthy (green-600 on green-100) **3.89:1**, against a 4.5 bar for 12px text. (The system's
accessibility page claims "green on green-100 4.8:1"; that does not reproduce under Chrome's oklch
rendering.) Fixed by adding a `-700` step to the scale — one uniform rule, *verdict text on a verdict
tint uses -700* — which keeps each tier's hue and chroma exactly and moves lightness only. Measured on
the live page: Cold **5.06:1**, Watch **4.62:1**, Healthy **4.65:1**, all carrying dot + word. The
`-600` tokens are untouched everywhere they already passed (44px hero numerals on white are large text
at a 3.0 bar; the section kick is 5.32:1).

This is now an enforced invariant, not a one-off measurement: `tests/test_report.py` implements
OKLCH -> sRGB (Ottosson's matrices, no new dependency), reads the tokens out of the stylesheet, and
asserts every badge pair clears 4.5:1. The conversion is itself pinned to pixels sampled from a live
Chrome canvas, because a colour test that only agrees with itself proves nothing. `ink-3` micro-labels
remain at 3.57:1 — that is the system's own choice for de-emphasised labels, left as designed.

**One thing to know.** `_latest_event` defaults an upload's scoring date to the end of the export,
because at the last event's instant nobody has been quiet for any time at all; the UI exposes an
optional date field so it can match the CLI exactly.

CLI: `PYTHONPATH=src python -m ea.cli report data/pipelines [--weekly]`.
App: `python -m uvicorn ea.app:app --app-dir src` then open `/`.

## Phase 5 — Demo + pitch packaging (done)

`demo/curate.py` lifts a 15-candidate cast out of the gold set (3 glowing red telling three
*different* stories, 1 vacation snooze, 2 waiting on YOU, 9 green), writing `demo/pipelines/`,
`demo/gold_labels.json` and `demo/README_DEMO.md`. Plus `demo/DEMO_SCRIPT.md` (the 90-second
run: queue → Sarah's timeline → the cooling curve → one-click nudge → weekly) and
`demo/PITCH_NOTES.md`. 226 tests green, 18 of them pinning the demo to the data.

The cast is picked by hand but not maintained by hand: every pick declares the scenario it
expects and `curate.py` exits loudly on drift, on name collisions, and on ambiguous candidates.
That last guard exists because the first version keyed the gold set by `candidate_id` alone —
and cand-0001 has two files (§4 edge 5), so last-wins silently resolved Sarah to the wrong
pipeline. A test now covers each guard.

**The data cast three votes against the script, and the data won each time.** (1) The plan's
script says "Sarah's timeline → the cooling curve → one-click nudge", but Sarah has been chased
three times, so §4 edge 15 refuses a fourth and her action is `escalate`. That is a better beat
than the script asked for, so Sarah shows the fatigue cap and Jonah carries the draft.
(2) The gold set reuses first names across 60 files — there are two Sarahs, two Devons, two
Jonahs. Two of the same name on one screen would sink a 90-second demo, so the green cast is
picked around the collisions. (3) The weekend-gap candidate was cast green but renders under
"waiting on YOU" — correctly, since he replied on Monday and nobody replied back — so he was
swapped out rather than have three entries in a section the script introduces with two.

**A real design flaw the demo exposed.** The accuracy badge backtested whatever folder was on
screen, so pointing it at 15 candidates made a release gate (§3.4) swing on three ghosts and
report "Below bar" — a statement about the sample, not the engine. `ea report` now takes
`--backtest-dir`, so the demo shows 15 rows while the badge measures the full 60 it claims:
*"Caught 15/15 ghosts on the gold set with 3% false alarms. The naive rule: 91%."* Drafting was
also triplicated across `cli.py`, `app.py` and the tests; it now lives in `nudge.draft_queue`.

**Two things the demo tells the truth about rather than hiding.** Iris (the vacation snooze)
reads **red** without a `GEMINI_API_KEY`, because snooze detection is an LLM job (§4 edge 1) and
the fallback never guesses dates — the script turns that into the point ("note which way it
fails: it flags her rather than silently suppressing her"). And the weekly's *rescued* column is
empty on this dataset, because no generated candidate ever comes back after a nudge; the script
says so before the presenter clicks. `PITCH_NOTES.md` carries the reproducible backtest table
and marks the three drop-off stats from the brief (32% / 27% / 72%) as **needing citations** —
they are not measured here, and a test asserts they stay marked.

Demo: `PYTHONPATH=src python demo/curate.py` then
`... ea.cli report demo/pipelines --labels data/gold_labels.json --backtest-dir data/pipelines`.

## Post-build — first live key, and three latent bugs it surfaced

Walked the user through placing a real key. Gemini's free tier rejected a Google-Cloud-Console-issued
key with `limit: 0` (a project/region grant issue, not a code problem — the key authenticated fine,
the quota was just zero); a Groq key (`gsk_...`) worked. `EA_PROVIDER` now has to name whichever
provider the working key belongs to.

That first live run found three real bugs no mocked test had ever been able to catch, because each
one only manifests once a genuine warm cache and a genuine key exist:

1. **`llm.provider_name()` never read `.env`.** It read `os.environ` directly, so `EA_PROVIDER` set
   only in `.env` (rule 0.10's documented way to set it) was silently ignored in favour of the
   `gemini` default. `api_key()` and `model_name()` inherited the bug because they resolve the
   provider through this function. Fixed by having `provider_name()` call `load_dotenv()` itself.

2. **A sentiment-prompt gap suppressed a real ghost.** With a live model, `config/prompts/sentiment.md`
   misread a genuine gradual-slowdown ghost's "Sorry for the slow reply... Probably mid-July?" —
   an answer to "what's your earliest start date?" — as a vacation notice, and §4 edge 1's snooze
   suppression capped her to green. Root cause: the prompt only ever showed the candidate's message
   in isolation, never the recruiter's question it was answering, so "mid-July" was genuinely
   ambiguous. Fixed by adding the preceding outbound message as context plus an explicit rule
   ("a date answering a start-date question is not a snooze_hint"); verified live afterwards — she's
   back to red at 86, no regression to Iris's suppression. `sentiment.preceding_outbound()` is new.

3. **Two compounding disk-cache/env-var test-isolation bugs**, both invisible for as long as the
   real `.cache/llm/` stayed empty and both surfaced the moment a live run populated it:
   - `llm.judge/read_cache/write_cache` bound `cache_dir: Path = CACHE_DIR` as a literal default,
     captured once at import time. `conftest.py` monkeypatching `llm.CACHE_DIR` per test therefore
     never reached callers that omit the argument — exactly what `sentiment.judge_dataset`'s default
     `judge=llm.judge` does — so "offline" tests silently read real, live judgements off disk.
     Fixed the same way as bug 1: default to `None`, resolve the current module attribute inside the
     function body.
   - Once that was fixed, `conftest.py`'s isolation fixture itself needed splitting in two.
     `test_demo.py`/`test_backtest.py` have *module*-scoped fixtures that call `judge_dataset()` once
     per file; pytest builds broader-scoped fixtures before narrower ones, so a function-scoped
     autouse fixture ran one step too late for the first test in each of those modules. Moving the
     `.env`/cache redirection to session scope fixed that — but uncovered a second, narrower leak:
     `test_llm.py::test_dotenv_never_clobbers_a_real_env_var` deliberately exercises the real
     `load_dotenv()`, which fills gaps via `os.environ.setdefault()` - a direct mutation monkeypatch's
     undo stack never sees, so `EA_PROVIDER=groq` written that way survived past that test and leaked
     into every test after it for the rest of the session. `conftest.py` now has two fixtures:
     session-scoped for the `.env`/cache redirection (must run first), function-scoped for stripping
     the three provider/key env vars fresh before every test (closes the leak regardless of what an
     earlier test did to `os.environ` directly). One new regression test in `test_llm.py` pins the
     `cache_dir` resolution; 232 tests pass, confirmed stable across three consecutive full runs.

None of these three bugs were reachable by any test written before this point, because every one of
them requires bytes to already exist in the real `.cache/llm/` directory — which nothing could put
there until a real API key actually worked. That is the whole reason this walkthrough mattered
beyond just "getting the demo working live."

## Post-build — GitHub, then Vercel

Pushed to GitHub (`github.com/paragjha/engagement-agent`, `main`, commit `318b628`). No `gh` CLI on
this machine; init/commit/push instead, remote added by hand, push authenticated via Windows'
existing Git Credential Manager token (no password or key ever passed through the assistant).
`.env` and `runs/` stayed local, as gitignored.

The user then deployed that repo to Vercel and got a platform-level 404 at the root — expected,
since nothing in the repo was ever set up for Vercel. This is a FastAPI app (`src/ea/app.py`) meant
to run under `uvicorn`; there was no `vercel.json`, no serverless entrypoint, and no root
`requirements.txt` for Vercel's Python builder to find. Added the minimum needed to make it real:
`api/index.py` (puts `src/` on `sys.path` and re-exports the existing FastAPI `app` — no new routes,
no duplicated logic), `vercel.json` (explicit `builds`/`routes`, since this isn't a framework Vercel
auto-detects), and a root `requirements.txt` mirroring rule 9's allowed list minus `pytest`. Verified
by importing `api/index.py` directly and driving `GET /` and `GET /health` through `TestClient` the
same way Vercel's runtime would invoke it, before pushing.

**A real crash-on-deploy bug came out of this, not just missing plumbing.** `llm.write_cache()` sat
outside `judge()`'s `try/except` — a read-only filesystem would raise `OSError` straight through,
turning what rule 0.7 promises ("never crash a run") into an uncaught 500 the moment anyone
uploaded a file and triggered a live sentiment call on the deployed app. Vercel's serverless
functions can only write to `/tmp`; the rest of the deployed bundle is read-only. Fixed two ways:
`write_cache()` now catches `OSError` and degrades to "this run wasn't cached" rather than losing an
already-successfully-validated answer, and `CACHE_DIR` now resolves via `_default_cache_dir()`,
which redirects to `/tmp/ea-llm-cache` when the Vercel-provided `VERCEL` env var is set — so caching
still works within one warm container instead of silently no-op'ing on every single call. Four new
tests pin both halves, including one that reproduces the read-only-path failure portably (a file
occupying where a directory is needed) rather than relying on real OS permission semantics.

**What the user still has to do on Vercel's side, since it's theirs to do:** set `GEMINI_API_KEY` /
`GROQ_API_KEY` / `EA_PROVIDER` in Project Settings → Environment Variables if they want live
sentiment on the deployed site — `.env` is gitignored on purpose and never reaches Vercel. Without
it, the deployed app runs exactly as designed: every judgement falls back deterministically, nothing
crashes, it's just not live. Then trigger a redeploy (push already lands automatically if the
project is connected to the GitHub repo).

Confirmed fixed against the live deployment itself, not just locally: `GET /` renders the real
upload page and `GET /health` returns `{"status":"ok"}` on `engagement-agent-one.vercel.app`.

## Post-build — a bookmarkable demo link

The user wanted a link they could open directly in front of an audience, pre-loaded with the
curated cast, instead of live-uploading a file mid-demo (they'd hit `events.0.id: Field required`
on a hand-made `all_pipelines.json` - not worth chasing, since the real ask was a better path
entirely). Added `GET /demo` to `app.py`: not part of PLAN.md §1, added post-build for exactly this.

It scores `demo/pipelines/` (bundled in the deployment, no upload needed) and defaults `live=False`
- deliberately. The demo set has 52 inbound messages; 52 sequential LLM calls in one HTTP request
risks hitting Vercel's execution-time limit, and a shared demo link hanging mid-presentation is the
one failure mode worth designing around first. `?live=1` opts in once a key is configured and the
timing's been checked. The accuracy badge is computed for real on every request, over the full
60-candidate gold set - deterministic signals only, no LLM, so it can't drift from what the code
actually proves the way a hardcoded number could, and costs nothing to compute (~50ms, no network).
Timed end-to-end through the actual `api/index.py` entrypoint: **2.7s, 79KB, zero LLM calls.**

Linked from the upload page's footer too, so `/demo` is discoverable from either entry point.
241 tests passing (5 new, including one that monkeypatches `llm.judge` to raise if ever called
without `?live=1` - the route's core safety property, enforced, not just asserted by inspection).

## Post-build — UX audit fix pass (2026-07-24)

A UX audit of the deployed `/demo` (17 findings, P0/P1/P2/accessibility) came back before a
demo to a non-technical founder. Verified each claim against the live DOM/code before fixing
anything - some diagnoses were exactly right, some needed correction, one was wrong outright.

**Confirmed and fixed.** (P0-1) Row content clipped on the right: the grid track holding
`.who`/`.why` had no `min-width:0`, so a long nowrap `.why` line forced the track (and the whole
grid) past the row's width - measured live, 919.6px of grid columns inside an 844px row. Fixed
with `min-width:0` on the item; also found and fixed a second collapse this exposed on mobile
(the intensity bar's `flex:1` had nothing left to size into on a narrow panel and silently
rendered at 0 width - fixed with `flex-wrap` + a non-zero flex-basis). (P0-2) "Median lead time
-4.6d" read as "found out too late", arguing against the pitch; the metric was never wrong
(`ghost_onset - first_red_day` is structurally negative for any silence-based detector, always) -
only the label and sign were fighting the story. Reframed as a positive "time to detect" figure
plus a computed "detects ghosts 1.8 days sooner than the naive rule" sentence, metric untouched.
(P0-4/P1-6/P1-7) The same signal showed three genuinely different, all-correct numbers (a day
count, a ratio, an hour count) with nothing differentiating them. Rather than invent an exact
"+N points" contribution figure - which turned out to be **not reliably reconstructible** outside
`score_pipeline()`, since the composite's denominator depends on whether `last_sentiment` was
available for that specific candidate - added `score.intensity()`, a public wrapper with zero
denominator ambiguity, and used it to draw a bar showing each signal's own strength. Every
reason now leads with its plain-English sentence, rounded (1dp) and unit-labelled secondary
figure demoted below it (P1-5/P1-6 in the same pass). (P1-9) Full sentences (`.trust`'s banner,
`.row .why`) were set in mono, reserved for figures/labels per the design system's own rule -
switched to sans. (A11y-17) `--ink-3`, used for every caption/label/table-header/footnote on the
page, measured 3.22:1/3.57:1 against its two backgrounds - both below the 4.5:1 AA floor, on a
product whose pitch explicitly claims grayscale/colour-blind-safe accessibility. Darkened at the
token (18% uniform scale) so every usage clears AA at once, verified against the same OKLCH→sRGB
contrast harness built for the badges earlier. (P2-11/12/13/14) Muted the empty "Watch" card
instead of leaving it looking broken at zero; surfaced the point-in-time/masking note near the
data instead of only in the sidebar's foot (below the fold on any normal screen); softened
"Blocked in code, not by a prompt" to plain language for every `blocked_reason`, not just the one
the audit spotted; unified the page `<title>` and sidebar caption to "Going cold", matching the
h1/section/stat-card.

**The real fix for P1-8 (Iris shown cold despite an agreed snooze).** `/demo`'s `live=False`
default (deliberate, from the earlier Vercel timeout work) meant snooze detection - an LLM job -
never ran, so she read red every time, directly undercutting the "we suppress agreed pauses"
pitch in front of the one audience it mattered most for. The fix is not "call the LLM live by
default" (reintroduces the exact 52-call timeout risk `live=False` was built to avoid) and not
"hardcode her as green" (fabricating a score is out of bounds). Instead: ran the real sentiment
pass once against the actual demo set with a working Groq key, checked in the genuine output as
`demo/sentiment_fixture.json` (Iris's "traveling till the 20th" snooze_hint really was detected:
2026-06-20), and `/demo`'s default path now loads that fixture instead of calling the LLM at all.
Zero runtime calls, zero timeout risk, and Iris is correctly green - not faked, just durably
cached instead of ephemerally. `app.py` gained `load_demo_sentiment_fixture()`; `?live=1` still
calls the LLM for real when someone wants to check that path specifically.

**Confirmed correct, deliberately not changed.** (A11y-15) The audit asked for `<div>` +
`role="button"` + `aria-expanded` + JS. Tested directly: native `<details>/<summary>` is already
keyboard-focusable (`tabIndex: 0`), toggles on Enter/Space with no script, and carries an implicit
ARIA "button" role per the W3C HTML-AAM spec, honoured by every major screen reader. Converting to
a hand-rolled button+JS toggle would have been a **regression** - it breaks the page's deliberate
zero-JavaScript design (`report.py`'s own docstring: "there is no script for a browser to block")
for no accessibility gain the native element didn't already have. Verified this empirically before
declining the literal suggestion, rather than either blindly implementing or blindly dismissing it.

**Ambiguous, applied the safe fix regardless.** (P0-3) Nav links updating the URL hash without
scrolling reproduced with a real mouse click in this session's browser-automation harness, but
`target.scrollIntoView()` and keyboard scrolling both worked fine on the same page - a pattern
more consistent with the harness intercepting synthetic navigation than a real page bug. Could not
fully disambiguate from inside the tooling. Applied `scroll-margin-top` on section targets anyway
(zero-risk, standard practice, already had `scroll-behavior:smooth`); flagged the ambiguity rather
than claim a live-verified root cause I don't actually have. Worth one manual click-through in a
real browser to close out.

All fixes verified against the actual DOM with the same measurement technique that caught the
original bugs (`getBoundingClientRect`, `scrollWidth`/`clientWidth`, live contrast harness), at
both 1600px and 390px. 253 tests passing (1 skipped: the lead-time reframe test correctly no-ops
on a view built without a backtest report).
