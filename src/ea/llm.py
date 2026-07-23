"""The only file in this repo that talks to a network (PLAN.md §1, rule 0.4-0.7).

`judge()` is the single entry point: JSON mode, temperature 0, Pydantic-validated,
SHA256-keyed disk cache, one retry with the error appended, backoff on 429, and
`llm_error` instead of an exception when anything goes wrong. A run never crashes
because a model was slow, broke, or was never configured at all.

CallProof's `llm.py` was to be copied verbatim if present (§1); it isn't on this
machine, so this is a fresh implementation of the same contract.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Callable, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _default_cache_dir() -> Path:
    """Where the disk cache lives absent an explicit override.

    Vercel's serverless functions can only write to `/tmp` - the rest of the deployed
    bundle is read-only. `VERCEL` is a stable, Vercel-provided env var set on every
    deployment. Redirecting there keeps the cache actually caching (within one warm
    container, across requests) instead of every single call falling through to
    `write_cache`'s best-effort failure path below.

    Pulled out as its own function, rather than inlined where `CACHE_DIR` is assigned,
    so it can be tested directly without touching the live module-level `CACHE_DIR`
    that `conftest.py`'s session-scoped fixture manages for the whole test run.
    """
    if os.environ.get("VERCEL"):
        return Path("/tmp") / "ea-llm-cache"
    return REPO_ROOT / ".cache" / "llm"


CACHE_DIR = _default_cache_dir()
ENV_PATH = REPO_ROOT / ".env"

T = TypeVar("T", bound=BaseModel)

OK = "ok"
LLM_ERROR = "llm_error"

DEFAULT_PROVIDER = "gemini"
MODELS = {
    "gemini": "gemini-2.0-flash",
    "groq": "llama-3.3-70b-versatile",
}
API_KEY_VARS = {
    "gemini": "GEMINI_API_KEY",
    "groq": "GROQ_API_KEY",
}

RETRY_SUFFIX = (
    "\n\n---\nYour previous response could not be used. The error was:\n{error}\n"
    "Reply with ONLY the JSON object described above. No prose, no markdown fence."
)

RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}
MAX_TRANSPORT_ATTEMPTS = 3

_warned: set[str] = set()


def _warn_once(key: str, message: str, *args) -> None:
    """Log a run-level condition once. Callers judge ~250 messages per run (§6)."""
    if key not in _warned:
        _warned.add(key)
        log.warning(message, *args)


def reset_warnings() -> None:
    """Test hook: forget which run-level warnings have already been emitted."""
    _warned.clear()


def load_dotenv(path: Path | None = None) -> None:
    """Read `.env` into the environment without clobbering real env vars.

    Rule 0.10: secrets live in `.env`, never in code. Anything already exported
    wins, so CI and shells stay in control. `ENV_PATH` is read at call time so tests
    can point it somewhere harmless.
    """
    path = path or ENV_PATH
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, _, value = line.partition("=")
        os.environ.setdefault(name.strip(), value.strip().strip("'\""))


def provider_name() -> str:
    """The active provider, from `.env` or the shell (rule 0.10).

    Loads `.env` itself rather than relying on a caller to have done it first:
    `api_key()`, `model_name()`, and `judge()` all resolve the provider through this
    function, so this is the one place that has to get the ordering right. Get it wrong
    here and `EA_PROVIDER` set only in `.env` (the documented, expected way) is silently
    ignored in favour of the gemini default - which is exactly what happened before this
    was pulled out into its own function.
    """
    load_dotenv()
    return os.environ.get("EA_PROVIDER", DEFAULT_PROVIDER).strip().lower()


def model_name(provider: str | None = None) -> str:
    provider = provider or provider_name()
    if provider not in MODELS:
        raise ValueError(f"unknown EA_PROVIDER {provider!r}; expected one of {sorted(MODELS)}")
    return MODELS[provider]


def api_key(provider: str | None = None) -> str | None:
    provider = provider or provider_name()
    load_dotenv()
    return os.environ.get(API_KEY_VARS[provider]) or None


def cache_key(model: str, prompt: str) -> str:
    """§1 rule 4: key = SHA256 of model + prompt. Reruns must cost zero API calls."""
    return hashlib.sha256(f"{model}\n{prompt}".encode("utf-8")).hexdigest()


def _cache_path(key: str, cache_dir: Path) -> Path:
    return cache_dir / f"{key}.json"


def read_cache(key: str, cache_dir: Path | None = None) -> dict | None:
    # `cache_dir: Path = CACHE_DIR` would bind CACHE_DIR's value once, at import
    # time - so a test monkeypatching `llm.CACHE_DIR` to an isolated tmp dir would be
    # silently ignored by every caller that omits the argument, and would fall
    # through to the real on-disk cache instead. `None` plus a body-level lookup
    # reads the *current* module attribute on every call.
    cache_dir = cache_dir if cache_dir is not None else CACHE_DIR
    path = _cache_path(key, cache_dir)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        log.warning("discarding corrupt cache entry %s", path.name)
        return None


def write_cache(key: str, payload: dict, cache_dir: Path | None = None) -> None:
    """Best-effort: caching is an optimization, never a correctness requirement (rule 0.7).

    Called from `judge()` *after* a successful, validated model response - the caller
    already has its answer. A read-only filesystem or a full disk must degrade to
    "this run wasn't cached", not throw away that answer with an uncaught OSError.
    """
    cache_dir = cache_dir if cache_dir is not None else CACHE_DIR
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        _cache_path(key, cache_dir).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except OSError as exc:
        log.warning("could not persist cache entry %s: %s", key[:8], exc)


# --------------------------------------------------------------------------
# providers
# --------------------------------------------------------------------------

def _gemini_request(model: str, key: str, prompt: str) -> tuple[str, dict, dict]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0, "responseMimeType": "application/json"},
    }
    return url, {"x-goog-api-key": key}, body


def _gemini_extract(payload: dict) -> str:
    return payload["candidates"][0]["content"]["parts"][0]["text"]


def _groq_request(model: str, key: str, prompt: str) -> tuple[str, dict, dict]:
    url = "https://api.groq.com/openai/v1/chat/completions"
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "response_format": {"type": "json_object"},
    }
    return url, {"Authorization": f"Bearer {key}"}, body


def _groq_extract(payload: dict) -> str:
    return payload["choices"][0]["message"]["content"]


PROVIDERS = {
    "gemini": (_gemini_request, _gemini_extract),
    "groq": (_groq_request, _groq_extract),
}


def _post(provider: str, model: str, key: str, prompt: str,
          transport: httpx.BaseTransport | None, sleeper: Callable[[float], None]) -> str:
    """POST with backoff on 429/5xx (§1). Returns the raw model text."""
    build, extract = PROVIDERS[provider]
    url, headers, body = build(model, key, prompt)
    last_error: Exception | None = None

    with httpx.Client(transport=transport, timeout=30.0) as client:
        for attempt in range(MAX_TRANSPORT_ATTEMPTS):
            try:
                response = client.post(url, headers=headers, json=body)
            except httpx.HTTPError as exc:
                last_error = exc
            else:
                if response.status_code in RETRYABLE_STATUS:
                    last_error = httpx.HTTPStatusError(
                        f"{response.status_code} from {provider}", request=response.request, response=response
                    )
                elif response.status_code >= 400:
                    raise httpx.HTTPStatusError(
                        f"{response.status_code} from {provider}: {response.text[:200]}",
                        request=response.request, response=response,
                    )
                else:
                    return extract(response.json())
            if attempt < MAX_TRANSPORT_ATTEMPTS - 1:
                sleeper(2 ** attempt)
    raise last_error or httpx.HTTPError("no response")


def _strip_fence(text: str) -> str:
    """Models sometimes wrap JSON in ```json fences despite being told not to."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1] if "\n" in cleaned else cleaned
        cleaned = cleaned.rsplit("```", 1)[0]
    return cleaned.strip()


def judge(
    prompt: str,
    schema: type[T],
    *,
    provider: str | None = None,
    transport: httpx.BaseTransport | None = None,
    sleeper: Callable[[float], None] = time.sleep,
    cache_dir: Path | None = None,
) -> tuple[T | None, str]:
    """Ask the model for JSON matching `schema`.

    Returns `(validated_model, "ok")` or `(None, "llm_error")` - never raises, and
    never returns unvalidated data. Callers fall back deterministically on
    `llm_error` (rule 0.7).

    §1 types this as `judge(prompt, schema) -> dict`; it returns a `(model, status)`
    pair instead because rule 0.5 requires callers to distinguish a real answer from
    an `llm_error`, and a bare dict cannot carry that without colliding with a
    schema field named "status".

    `cache_dir` defaults to `None`, resolved to the current `CACHE_DIR` module
    attribute below rather than bound as `= CACHE_DIR` in the signature - a bound
    default is captured once at import time, so a test monkeypatching `llm.CACHE_DIR`
    to an isolated tmp dir would be silently ignored by every caller that omits the
    argument (e.g. `sentiment.judge_dataset`'s default `judge=llm.judge`), falling
    through to the real on-disk cache instead. That was invisible for as long as the
    real cache was empty; it stopped being invisible the moment a real run populated
    it with live judgements, and offline tests started reading them back.
    """
    cache_dir = cache_dir if cache_dir is not None else CACHE_DIR
    provider = (provider or provider_name())
    if provider not in PROVIDERS:
        log.error("unknown EA_PROVIDER %r", provider)
        return None, LLM_ERROR
    model = MODELS[provider]

    key = cache_key(model, prompt)
    cached = read_cache(key, cache_dir)
    if cached is not None:
        try:
            return schema.model_validate(cached), OK
        except ValidationError:
            log.warning("cache entry %s no longer matches %s; refetching", key[:8], schema.__name__)

    secret = api_key(provider)
    if not secret:
        # §5 Phase 3: pulling the key mid-run must still complete the run. Warn once,
        # not once per message - a 250-message run should not print 250 lines.
        _warn_once(f"missing_key:{provider}", "%s is unset - every judgement will fall back "
                                              "deterministically for this run", API_KEY_VARS[provider])
        return None, LLM_ERROR

    attempt_prompt = prompt
    for attempt in (1, 2):  # rule 0.5: one retry, with the error appended
        try:
            raw = _post(provider, model, secret, attempt_prompt, transport, sleeper)
            payload = json.loads(_strip_fence(raw))
            validated = schema.model_validate(payload)
        except Exception as exc:  # noqa: BLE001 - a run must never die here
            log.warning("llm attempt %d failed (%s): %s", attempt, schema.__name__, exc)
            if attempt == 1:
                attempt_prompt = prompt + RETRY_SUFFIX.format(error=exc)
                continue
            return None, LLM_ERROR
        write_cache(key, validated.model_dump(mode="json"), cache_dir)
        return validated, OK
    return None, LLM_ERROR  # pragma: no cover - loop always returns
