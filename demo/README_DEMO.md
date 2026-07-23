# Demo cast (generated - run `PYTHONPATH=src python demo/curate.py`)

15 candidates lifted out of the 60-pipeline gold set: 3 going cold, 1 snoozed, 2 waiting on you, 9 green.

```
PYTHONPATH=src python -m ea.cli report demo/pipelines \
    --labels data/gold_labels.json --backtest-dir data/pipelines
```

| # | candidate | name | job | role | story |
|---|---|---|---|---|---|
| 1 | `cand-0031` | Sarah | `job-03` | **red** | Sarah - replies stretched 2h -> 8h -> 2d, then nothing. The cooling curve is the whole pitch. Already chased 3 times, so the engine escalates instead of sending a 4th (edge 15). |
| 2 | `cand-0034` | Devon | `job-03` | **red** | Devon - interviewed, went lukewarm about the commute, then silence. |
| 3 | `cand-0038` | Jonah | `job-01` | **red** | Jonah - confirmed the interview, then no-showed and went quiet. Carries a live draft nudge. |
| 4 | `cand-0053` | Iris | `job-01` | **snooze** | Iris - said she is travelling until the 20th. Quiet, but not cooling. Needs a live model to suppress: the deterministic fallback never guesses dates. |
| 5 | `cand-0042` | Ivan | `job-02` | **waiting** | Ivan - replied 37 days ago and nobody replied back. Never enters the nudge queue. |
| 6 | `cand-0046` | Grace | `job-03` | **waiting** | Grace - replied 37 days ago. Same story, and the headline demo moment (edge 3). |
| 7 | `cand-0002` | Marcus | `job-02` | **green** | Marcus - fast replier, hired. |
| 8 | `cand-0003` | Priya | `job-03` | **green** | Priya - fast replier, hired. |
| 9 | `cand-0009` | Nadia | `job-03` | **green** | Nadia - fast replier, hired. |
| 10 | `cand-0017` | Miles | `job-02` | **green** | Miles - slow but steady. ~2 day replies, never flagged. |
| 11 | `cand-0018` | Dana | `job-03` | **green** | Dana - slow but steady. |
| 12 | `cand-0019` | Hugo | `job-01` | **green** | Hugo - slow but steady. |
| 13 | `cand-0020` | Beatriz | `job-02` | **green** | Beatriz - slow but steady. |
| 14 | `cand-0021` | Noor | `job-03` | **green** | Noor - slow but steady. |
| 15 | `cand-0022` | Sam | `job-01` | **green** | Sam - slow but steady. |

## What this subset is not

It is a viewing window, not the evidence. `--backtest-dir data/pipelines` is what keeps
the badge honest: it measures accuracy on the full 60-candidate gold set (15/15 caught,
3% false alarms against the naive rule's 91%) while the screen shows these 15. Backtest
the 15 instead (`--labels demo/gold_labels.json`) and you get 3/3 caught at 10% false
alarms - true, but n=3, and the median-lead comparison swings on a single candidate.
The full table is in `PITCH_NOTES.md` and on the dashboard under *How this scores*.

## The vacation case needs a key

Iris (`cand-0053`) reads **red** unless `GEMINI_API_KEY` is set. Snooze detection is an
LLM job (PLAN.md §4 edge 1); the deterministic fallback is length + question mark and
never guesses dates. Without a key the engine fails toward flagging her rather than
silently suppressing her, which is the safe direction - but it is a false alarm, and the
demo script says so out loud rather than hiding it.
