# Pitch notes

## The one line

They send scheduled drips. **This predicts who's going cold and intervenes** — and stays
quiet about everyone else.

## The problem

Candidates don't quit loudly. They slow down, then stop. By the time a recruiter notices,
the candidate has taken another offer and the 12 hours the ATS saved on sourcing has been
spent filling the same req twice.

> **Sourcing note — these three figures need citations before this goes outside the room.**
> They come from the build brief, not from anything measured here, and a pitch that leans
> on an unsourced percentage loses the room the moment someone asks "says who?".
>
> | Claim | Status |
> |---|---|
> | 32% of drop-off happens at interview stage | **needs source** |
> | 27% cite it as their top challenge | **needs source** |
> | 72% of candidates go silent for 30 days | **needs source** |
>
> Everything below this box is measured on the gold set in this repo and reproducible with
> one command.

## The evidence

Point-in-time replay over 60 candidate pipelines: score each candidate day by day, reading
only the events that existed on that day, and record the first day they turn red. The
baseline is the rule most tools already ship — *red if no inbound for 7 calendar days*.

```bash
PYTHONPATH=src python -m ea.cli backtest data/pipelines
```

| Metric | This engine | Naive 7-day rule |
|---|---|---|
| Ghosts caught | **15 / 15** | 15 / 15 |
| False alarms on healthy candidates | **3%** (1 of 33) | **91%** (30 of 33) |
| Median lead time on caught ghosts | **-5.6d** | -6.4d |
| `recall@3 / @5 / @7` | 0% | 0% |

**Read that table honestly.** Both detectors catch every ghost eventually — silence is not
subtle. The difference is precision: the naive rule cries wolf on nine out of ten healthy
candidates, which is exactly why recruiters stop reading its alerts. This one is wrong once
in 33, and the one it gets wrong is a candidate who announced a holiday.

`recall@lead` is 0% for both, and that is not a hedge — it is the metric working. It counts
ghosts flagged **before their final message**, and the 7-day rule structurally cannot do
that. Neither can we on candidates who stop dead. Nobody in this category can. See
PLAN.md §3.4 for why the acceptance bar was rewritten around precision instead.

Excluded from the table by construction: 8 company-ghosted and 4 withdrawn candidates.
Neither is a candidate ghost, and counting them would flatter the numbers.

## Why it's believable

- **The risk engine has no model in it.** It's arithmetic over reply latency, silence,
  stage dwell and message length, weighted in a YAML file you can read. Every score lists
  the signals that fired with their values: *"median reply 4h → latest gap 206h"*.
- **The LLM is capped at 10 points of 100** and confined to two jobs: reading tone and
  drafting text. Pull the API key mid-run and the run completes on deterministic
  fallbacks.
- **Nudge safety is code, not prompts.** `do_not_contact`, the 3-nudge cap, and the
  guardrails against deadlines, salary figures and invented praise are Python. A model
  that ignores every instruction still cannot get a bad draft out.
- **Every number is point-in-time.** The leakage test appends a future event to all 60
  files and asserts the score does not move.

## The moments that sell it

1. **"Waiting on YOU."** Ivan and Grace have been silent for 37 days and look exactly like
   ghosts. They're not — they replied, and nobody replied back. Every drip tool on the
   market would nudge them. This one tells you to answer your own email.
2. **Sarah's cooling curve.** Her replies stretched 2h → 8h → 2d → nothing. The chart is
   her actual score history, not a fitted line.
3. **Sarah's escalation.** She's been chased three times. The fourth nudge is refused in
   code and handed to a human.
4. **The slow-but-steady completers.** Six candidates reply every two days and are never
   flagged, because the engine compares each candidate to themselves. The 7-day rule
   flags all of them.

## Where it sits commercially

**Against Sense / Bullhorn Automation:** they send scheduled drips — the same message to
everyone on day 3, 7, 14. This scores each candidate against their own history and only
surfaces the ones whose behaviour changed. Nine of the 15 in the demo get nothing at all.
That's the product: *not messaging people*.

**The upsell framing:** your platform already saves ~12 hours per role. This protects that
saving. A req that leaks at interview stage costs those hours back and then some, because
you re-source, re-screen and re-interview for a seat you'd already filled.

**Integration story:** the input is a folder of JSON events. Any ATS export or webhook can
produce that shape — that *is* the integration. There's a CSV adapter and a `POST /ingest`
stub. No OAuth, no vendor SDK, no data leaving the machine.

**Cost:** ~270 model calls for a cold run over 60 candidates, zero on reruns (everything is
cached by hash). Inside a free tier. The risk engine itself costs nothing to run.

## What to say when it's challenged

**"Your false-alarm rate isn't zero."** Correct — one in 33. She told us she was on
holiday, and reading that requires the language model. Without an API key the engine flags
her rather than silently suppressing her. It fails toward telling you.

**"This is a small, synthetic dataset."** Yes: 60 pipelines, seeded, generated by
`generate.py`, and every edge case in it was written on purpose — including 8 company-ghost
lookalikes built specifically to break the labeller. It is a correctness harness, not a
market study. The next milestone is a replay against one real ATS export.

**"What happens when the model is wrong?"** Sentiment moves a score by at most 10 of 100
points. A bad draft is caught by regex and replaced with a template. Neither can flag a
candidate on its own.
