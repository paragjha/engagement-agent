# 90-second demo

**Setup (before they're watching)**

```bash
PYTHONPATH=src python demo/curate.py
PYTHONPATH=src python -m ea.cli report demo/pipelines \
    --labels data/gold_labels.json --backtest-dir data/pipelines
PYTHONPATH=src python -m ea.cli report demo/pipelines --weekly
```

`--backtest-dir` points the accuracy badge at the full 60-candidate gold set while the
screen shows these 15. The badge claims accuracy "on the gold set", so it has to be
measured there: backtest the 15 on screen and the median-lead comparison swings on three
ghosts, which tells you about the sample, not the engine.

Open both files from `runs/<newest>-report/`. One browser, two tabs, no network needed —
the dashboard is a single self-contained file. Expand **Sarah**'s row before you start so
the click lands, then collapse it.

If you have a `GEMINI_API_KEY` in `.env`, use it — see *the Iris problem* at the bottom.

---

### 0:00 — 0:15 · The queue

> "This is 15 candidates in a live pipeline. The engine has read every message and
> scored each one against **their own** reply pace. Four are going cold. Nine are fine.
> Two are waiting on *you*."

Point at the strip. Don't explain the scoring yet — let the numbers land.

> "Ranked reddest first. Every row says why in the row itself — no clicking to find out."

### 0:15 — 0:35 · Sarah's timeline

Click **Sarah** (`cand-0031`, 84).

> "Sarah replied in two hours, every time. Then eight hours. Then two days. Then nothing
> for three weeks."

Point at the timeline on the left, then the reasons on the right.

> "The engine flagged her because *her* latency tripled — not because of a fixed
> 7-day rule. A candidate who always takes two days to reply is fine. Sarah taking two
> days is the alarm."

### 0:35 — 0:50 · The cooling curve

Point at the sparkline in her row.

> "That's her score, replayed day by day, using only what was known on each day. You're
> looking at what we *would* have told you, not a story fitted afterwards."

Then, still on Sarah:

> "Her next step says **escalate**, not nudge. She's been chased three times already.
> The cap is three, four days apart, and it's enforced in code — the model can't talk
> its way past it. A fourth message isn't persistence, it's harassment."

### 0:50 — 1:10 · One-click nudge

Collapse Sarah, click **Jonah** (`cand-0038`, 86).

> "Jonah confirmed an interview and no-showed. His draft is already written."

Point at the draft panel.

> "It references the actual last exchange. It has no deadline, no salary, no invented
> praise — and that's not because we asked the model nicely. Every draft is regex-checked
> after generation. Break a rule, it regenerates once, then it falls back to a safe
> template. The badge tells you which you're looking at."

### 1:10 — 1:30 · Waiting on you, then the weekly

Scroll to **Waiting on YOU**.

> "Ivan and Grace replied over a month ago and nobody replied back. They look exactly
> like ghosts — long silence — but the ball is in *our* court. They're not in the nudge
> queue and never will be. Nudging someone you owe an answer to is how you lose them."

Switch to the weekly tab.

> "And every Monday: who we rescued, who we lost, who's still winnable."

**Rescued reads zero on this data — know that before you click.** Nobody in the gold set
replies after being flagged, because the ghosts are ghosts and the completers were hired
before the window opened. The generator has no "came back after a nudge" scenario. If
that empty column bothers you in the room, say it plainly:

> "Rescued is empty because this set has no recoveries in it — it's a correctness
> harness, not a highlight reel. On live data this is the column you'd actually be
> paid on."

Land on the badge:

> "Backtested on 60 candidates, replayed day by day: **15 of 15** ghosts caught, **3%**
> false alarms. The naive '7 days quiet' rule catches the same 15 — and flags **91%** of
> the healthy ones to do it. That's the difference between an alert you read and an alert
> you mute."

If they want the working, click through to *How this scores* — the full table is on the
page, not in a slide.

---

## The Iris problem — say it, don't hide it

`cand-0053` (Iris) said she's travelling until the 20th. She's quiet, but she's not
cooling.

- **With `GEMINI_API_KEY` set:** she scores green, action `snooze`, suppressed until the
  20th + 2 days. Three red, as the script reads.
- **Without a key:** she reads **red** — a false alarm, and the fourth red on screen.

If you're demoing without a key, use it:

> "Iris told us she's travelling. Reading that takes a language model, and I'm running
> without a key right now, so she's flagged. Note which way it fails: it flags her rather
> than silently suppressing her. The arithmetic never guesses at prose — it just doesn't
> get the benefit of it."

That's a stronger moment than pretending. The deterministic fallback is message length
and question marks (PLAN.md §3.2); it will never invent a date.

## If someone asks

**"Is this just a drip campaign?"** — No. A drip sends on a schedule. This scores each
candidate against their own history and only surfaces the ones whose behaviour changed.
Nine of these 15 get nothing at all.

**"How do I know it's not guessing?"** — Every score lists the signals that fired with
their values. There's no model in the risk engine; it's arithmetic over reply latency,
silence, stage dwell and message length. The model reads tone and writes drafts, and it's
capped at 10 of 100 points.

**"What about the ones who ghost with no warning?"** — We catch them, but *after* they go
quiet, not before. Sudden stops are unpredictable by construction. The honest number is in
`PITCH_NOTES.md`: `recall@lead` reads 0%, and so does the baseline's.
