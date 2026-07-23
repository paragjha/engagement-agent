# Engagement Agent — agent instructions

This repo is built from `PLAN.md`. Read it before doing anything. It is the single source of truth for schemas, signals, label rules, edge cases, and phase boundaries.

## Hard rules

1. **One phase at a time.** Work only on the phase the user names. Do not touch files owned by later phases. Do not start a phase until the previous phase's acceptance criteria pass.
2. **Never invent APIs, fields, endpoints, or config keys.** Everything external is defined in PLAN.md §1–§3. If something is missing or ambiguous, stop and ask.
3. **Data contracts in PLAN.md §2 are frozen.** Never add, rename, or remove schema fields. The ghost-label rule in §2.3 is frozen too.
4. **The risk model is deterministic.** No LLM calls inside `signals.py`, `score.py`, or `backtest.py` — ever. LLM use is confined to `sentiment.py` and `nudge.py`.
5. **Point-in-time discipline:** any function scoring as of date D may only read events with `ts <= D`. The leakage test (PLAN.md §4 edge 18) must pass in every phase from 2 onward.
6. **Every score must carry non-empty `reasons`.** A score without reasons is a bug.
7. **Every LLM call**: JSON mode, `temperature: 0`, validated against a Pydantic schema, cached to disk (key = SHA256 of model + prompt). Parse failure → one retry with the error appended → then `"status": "llm_error"` and the deterministic fallback. Never crash a run.
8. **Nudge safety is code, not prompts:** `do_not_contact`, nudge-fatigue caps, and the guardrail regex post-checks live in Python and cannot be bypassed by prompt output.
9. Dependencies allowed: `pydantic`, `pyyaml`, `httpx`, `jinja2`, `pytest` (+ `fastapi`/`uvicorn` in Phase 4 only). Ask before adding anything else.
10. Secrets live in `.env` (`GEMINI_API_KEY`, `GROQ_API_KEY`, `EA_PROVIDER`). Never hardcode keys. Never commit `.env` or `runs/`.

## Workflow

- Before writing code: state which phase you're in and list the files you'll create/modify.
- After writing code: run `pytest` and the phase's acceptance checks from PLAN.md §5. Show the output. If anything fails, fix it before declaring the phase done.
- Prefer small, plain functions over abstractions. Each signal in `signals.py` is a pure function `(events, as_of, config) -> value`. No classes where a function works. No speculative future-proofing.
- When editing prompts in `config/prompts/`, keep the embedded JSON schema in sync with the matching Pydantic model.
- If backtest metrics miss the acceptance bar, tune weights in `config/signals.yaml` — never change the metric definitions or the gold labels to make numbers pass.

## Definition of done (per phase)

Phase is done only when: acceptance criteria from PLAN.md §5 pass, `pytest` is green, the leakage test passes (Phase ≥ 2), and a one-paragraph summary is appended to `PROGRESS.md`.
