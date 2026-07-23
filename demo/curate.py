"""Curate the 15-candidate demo subset (PLAN.md Phase 5).

Selects a cast out of the 60-pipeline gold set: 3 glowing red with obvious and
*different* stories, 1 vacation snooze, 2 "waiting on YOU", 9 green. Copies their
pipeline files and their gold labels into `demo/`, and writes the cast list.

The cast is hand-picked but not hand-maintained: every pick states the scenario it
expects, and this script fails loudly if the generator ever produces something else.
A demo that silently drifts from the data is worse than no demo.

Run:  PYTHONPATH=src python demo/curate.py
Then: PYTHONPATH=src python -m ea.cli report demo/pipelines --labels demo/gold_labels.json
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from ea.generate import GOLD_LABELS_PATH, PIPELINES_DIR, build_dataset  # noqa: E402
from ea.nudge import first_name  # noqa: E402
from ea.schemas import Pipeline  # noqa: E402

DEMO_DIR = Path(__file__).resolve().parent
DEMO_PIPELINES = DEMO_DIR / "pipelines"
DEMO_LABELS = DEMO_DIR / "gold_labels.json"
DEMO_README = DEMO_DIR / "README_DEMO.md"

# (candidate_id, expected scenario, role, the story it tells in 90 seconds)
#
# Names matter here: the gold set reuses first names across 60 files, and two Sarahs
# on one screen ruins the script. Every pick below is checked for a unique first name.
CAST = [
    # --- 3 glowing red, three different ways of going cold -------------------
    ("cand-0031", "ghost_gradual_slowdown", "red",
     "Sarah - replies stretched 2h -> 8h -> 2d, then nothing. The cooling curve is the whole pitch. "
     "Already chased 3 times, so the engine escalates instead of sending a 4th (edge 15)."),
    ("cand-0038", "ghost_no_show", "red",
     "Jonah - confirmed the interview, then no-showed and went quiet. Carries a live draft nudge."),
    ("cand-0034", "ghost_post_interview_fade", "red",
     "Devon - interviewed, went lukewarm about the commute, then silence."),
    # --- 1 vacation snooze ---------------------------------------------------
    ("cand-0053", "vacation_snooze", "snooze",
     "Iris - said she is travelling until the 20th. Quiet, but not cooling. "
     "Needs a live model to suppress: the deterministic fallback never guesses dates."),
    # --- 2 waiting on YOU ----------------------------------------------------
    ("cand-0042", "company_ghost", "waiting",
     "Ivan - replied 37 days ago and nobody replied back. Never enters the nudge queue."),
    ("cand-0046", "company_ghost", "waiting",
     "Grace - replied 37 days ago. Same story, and the headline demo moment (edge 3)."),
    # --- 9 green -------------------------------------------------------------
    ("cand-0017", "completer_slow", "green", "Miles - slow but steady. ~2 day replies, never flagged."),
    ("cand-0018", "completer_slow", "green", "Dana - slow but steady."),
    ("cand-0019", "completer_slow", "green", "Hugo - slow but steady."),
    ("cand-0021", "completer_slow", "green", "Noor - slow but steady."),
    ("cand-0022", "completer_slow", "green", "Sam - slow but steady."),
    ("cand-0020", "completer_slow", "green", "Beatriz - slow but steady."),
    ("cand-0002", "completer_fast", "green", "Marcus - fast replier, hired."),
    ("cand-0003", "completer_fast", "green", "Priya - fast replier, hired."),
    ("cand-0009", "completer_fast", "green", "Nadia - fast replier, hired."),
]
# Not cast: cand-0057 (weekend_gap). He replied on Monday and nobody replied back, so the
# engine correctly files him under "waiting on YOU" - true, but it makes three entries in a
# section the script introduces with two, and the business-day arithmetic behind him needs a
# sentence the 90 seconds does not have. He stays in the gold set and in PITCH_NOTES.

ROLE_ORDER = {"red": 0, "snooze": 1, "waiting": 2, "green": 3}


def curate() -> list[dict]:
    # Keyed by candidate_id *and* job: cand-0001 has two files (the dual-job case, §4
    # edge 5), so a plain dict would silently keep whichever came last.
    dataset: dict[str, list[tuple[str, dict]]] = {}
    for scenario, pipeline in build_dataset():
        dataset.setdefault(pipeline["candidate_id"], []).append((scenario, pipeline))
    labels = {l["candidate_id"]: l for l in json.loads(GOLD_LABELS_PATH.read_text(encoding="utf-8"))}

    picked, seen_names = [], {}
    for candidate_id, expected, role, story in CAST:
        if candidate_id not in dataset:
            raise SystemExit(f"{candidate_id} is not in the gold set - regenerate or fix the cast")
        if len(dataset[candidate_id]) > 1:
            jobs = ", ".join(p["job_id"] for _, p in dataset[candidate_id])
            raise SystemExit(
                f"ambiguous: {candidate_id} has {len(dataset[candidate_id])} files ({jobs}). "
                f"Cast a candidate with one pipeline, or the demo shows an arbitrary one."
            )
        scenario, pipeline = dataset[candidate_id][0]
        if scenario != expected:
            raise SystemExit(
                f"cast drift: {candidate_id} was cast as '{expected}' but the generator now "
                f"produces '{scenario}'. Re-pick the cast rather than reword the script."
            )
        name = first_name(Pipeline.model_validate(pipeline))
        if name in seen_names:
            raise SystemExit(
                f"name collision: {candidate_id} and {seen_names[name]} are both '{name}'. "
                f"Two of the same name on one screen ruins a 90-second demo."
            )
        seen_names[name] = candidate_id
        picked.append({"id": candidate_id, "job": pipeline["job_id"], "name": name,
                       "scenario": scenario, "role": role, "story": story})

    if DEMO_PIPELINES.exists():
        shutil.rmtree(DEMO_PIPELINES)
    DEMO_PIPELINES.mkdir(parents=True)
    for row in picked:
        source = PIPELINES_DIR / f"{row['id']}__{row['job']}.json"
        shutil.copyfile(source, DEMO_PIPELINES / source.name)

    DEMO_LABELS.write_text(
        json.dumps([labels[row["id"]] for row in picked], indent=2) + "\n", encoding="utf-8")
    DEMO_README.write_text(_readme(picked), encoding="utf-8")
    return picked


def _readme(picked: list[dict]) -> str:
    counts: dict[str, int] = {}
    for row in picked:
        counts[row["role"]] = counts.get(row["role"], 0) + 1

    lines = [
        "# Demo cast (generated - run `PYTHONPATH=src python demo/curate.py`)",
        "",
        f"{len(picked)} candidates lifted out of the 60-pipeline gold set: "
        f"{counts.get('red', 0)} going cold, {counts.get('snooze', 0)} snoozed, "
        f"{counts.get('waiting', 0)} waiting on you, {counts.get('green', 0)} green.",
        "",
        "```",
        "PYTHONPATH=src python -m ea.cli report demo/pipelines \\",
        "    --labels data/gold_labels.json --backtest-dir data/pipelines",
        "```",
        "",
        "| # | candidate | name | job | role | story |",
        "|---|---|---|---|---|---|",
    ]
    for i, row in enumerate(sorted(picked, key=lambda r: (ROLE_ORDER[r["role"]], r["id"])), start=1):
        lines.append(f"| {i} | `{row['id']}` | {row['name']} | `{row['job']}` | "
                     f"**{row['role']}** | {row['story']} |")
    lines += [
        "",
        "## What this subset is not",
        "",
        "It is a viewing window, not the evidence. `--backtest-dir data/pipelines` is what keeps",
        "the badge honest: it measures accuracy on the full 60-candidate gold set (15/15 caught,",
        "3% false alarms against the naive rule's 91%) while the screen shows these 15. Backtest",
        "the 15 instead (`--labels demo/gold_labels.json`) and you get 3/3 caught at 10% false",
        "alarms - true, but n=3, and the median-lead comparison swings on a single candidate.",
        "The full table is in `PITCH_NOTES.md` and on the dashboard under *How this scores*.",
        "",
        "## The vacation case needs a key",
        "",
        "Iris (`cand-0053`) reads **red** unless `GEMINI_API_KEY` is set. Snooze detection is an",
        "LLM job (PLAN.md §4 edge 1); the deterministic fallback is length + question mark and",
        "never guesses dates. Without a key the engine fails toward flagging her rather than",
        "silently suppressing her, which is the safe direction - but it is a false alarm, and the",
        "demo script says so out loud rather than hiding it.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    rows = curate()
    print(f"wrote {len(rows)} pipelines -> {DEMO_PIPELINES}")
    print(f"wrote labels             -> {DEMO_LABELS}")
    print(f"wrote cast list          -> {DEMO_README}")
