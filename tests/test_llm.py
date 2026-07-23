"""The judge() contract: JSON mode, temperature 0, cached, validated, never fatal."""

import json
from pathlib import Path

import httpx
import pytest
from pydantic import BaseModel

from ea import llm


class Answer(BaseModel):
    verdict: str
    score: float


def _gemini_body(payload) -> dict:
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return {"candidates": [{"content": {"parts": [{"text": text}]}}]}


def _groq_body(payload) -> dict:
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return {"choices": [{"message": {"content": text}}]}


@pytest.fixture
def key(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-a-real-secret")
    monkeypatch.setenv("EA_PROVIDER", "gemini")


def _transport(responses, calls):
    """A MockTransport that pops one response per request and counts calls."""
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content))
        item = responses.pop(0)
        if isinstance(item, int):
            return httpx.Response(item, json={"error": "boom"})
        return httpx.Response(200, json=item)
    return httpx.MockTransport(handler)


def test_judge_returns_a_validated_model(key, tmp_path):
    calls = []
    result, status = llm.judge("say hi", Answer, cache_dir=tmp_path,
                               transport=_transport([_gemini_body({"verdict": "ok", "score": 0.5})], calls))
    assert status == llm.OK
    assert result == Answer(verdict="ok", score=0.5)


def test_every_call_demands_json_and_temperature_zero(key, tmp_path):
    """Rule 0.7: JSON mode, temperature 0 - determinism is not optional (§4 edge 21)."""
    calls = []
    llm.judge("say hi", Answer, cache_dir=tmp_path,
              transport=_transport([_gemini_body({"verdict": "ok", "score": 1})], calls))
    assert calls[0]["generationConfig"]["temperature"] == 0
    assert calls[0]["generationConfig"]["responseMimeType"] == "application/json"


def test_a_warm_cache_makes_zero_api_calls(key, tmp_path):
    """§5 Phase 3 acceptance + §1 rule 4: reruns must cost nothing."""
    calls = []
    transport = _transport([_gemini_body({"verdict": "ok", "score": 0.5})], calls)
    first, _ = llm.judge("identical prompt", Answer, cache_dir=tmp_path, transport=transport)
    assert len(calls) == 1

    second, status = llm.judge("identical prompt", Answer, cache_dir=tmp_path, transport=transport)
    assert (second, status) == (first, llm.OK)
    assert len(calls) == 1, "a warm cache must not call the API again"


def test_cache_key_is_sha256_of_model_and_prompt():
    """§1 rule 4, verbatim."""
    import hashlib
    expected = hashlib.sha256(b"m\np").hexdigest()
    assert llm.cache_key("m", "p") == expected
    assert llm.cache_key("m", "p") != llm.cache_key("m2", "p")
    assert llm.cache_key("m", "p") != llm.cache_key("m", "p2")


def test_bad_json_retries_once_with_the_error_appended(key, tmp_path):
    """Rule 0.5: parse failure -> one retry carrying the error -> then llm_error."""
    calls = []
    transport = _transport([_gemini_body("this is not json at all"),
                            _gemini_body({"verdict": "ok", "score": 0.2})], calls)
    result, status = llm.judge("prompt", Answer, cache_dir=tmp_path, transport=transport)
    assert status == llm.OK and result.verdict == "ok"
    assert len(calls) == 2
    retry_prompt = calls[1]["contents"][0]["parts"][0]["text"]
    assert "could not be used" in retry_prompt and "prompt" in retry_prompt


def test_two_bad_replies_end_in_llm_error_not_an_exception(key, tmp_path):
    calls = []
    transport = _transport([_gemini_body("nope"), _gemini_body("still nope")], calls)
    result, status = llm.judge("prompt", Answer, cache_dir=tmp_path, transport=transport)
    assert (result, status) == (None, llm.LLM_ERROR)
    assert len(calls) == 2, "exactly one retry"


def test_schema_violations_are_rejected_even_when_the_json_parses(key, tmp_path):
    """Hallucinated shapes must not reach the caller."""
    calls = []
    transport = _transport([_gemini_body({"verdict": "ok"}),           # missing `score`
                            _gemini_body({"verdict": "ok", "score": "high"})], calls)  # wrong type
    assert llm.judge("prompt", Answer, cache_dir=tmp_path, transport=transport) == (None, llm.LLM_ERROR)


def test_a_markdown_fence_is_tolerated(key, tmp_path):
    calls = []
    fenced = '```json\n{"verdict": "ok", "score": 0.9}\n```'
    result, status = llm.judge("p", Answer, cache_dir=tmp_path, transport=_transport([_gemini_body(fenced)], calls))
    assert status == llm.OK and result.score == 0.9


def test_429_backs_off_and_retries(key, tmp_path):
    """§1: backoff on 429."""
    calls, slept = [], []
    transport = _transport([429, 429, _gemini_body({"verdict": "ok", "score": 0.1})], calls)
    result, status = llm.judge("p", Answer, cache_dir=tmp_path, transport=transport, sleeper=slept.append)
    assert status == llm.OK
    assert len(calls) == 3
    assert slept == [1, 2], "exponential backoff between transport attempts"


def test_exhausted_quota_ends_in_llm_error(key, tmp_path):
    calls, slept = [], []
    transport = _transport([429, 429, 429, 429, 429, 429], calls)
    assert llm.judge("p", Answer, cache_dir=tmp_path, transport=transport, sleeper=slept.append) == (None, llm.LLM_ERROR)


def test_a_missing_api_key_is_an_llm_error_not_a_crash(tmp_path, monkeypatch):
    """§5 Phase 3: pulling the key mid-run still completes the run."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert llm.judge("p", Answer, cache_dir=tmp_path) == (None, llm.LLM_ERROR)


def test_a_network_failure_is_an_llm_error_not_a_crash(key, tmp_path):
    def explode(request):
        raise httpx.ConnectError("the internet is gone")
    result, status = llm.judge("p", Answer, cache_dir=tmp_path,
                               transport=httpx.MockTransport(explode), sleeper=lambda s: None)
    assert (result, status) == (None, llm.LLM_ERROR)


def test_an_unknown_provider_is_an_llm_error_not_a_crash(tmp_path, monkeypatch):
    monkeypatch.setenv("EA_PROVIDER", "definitely-not-a-provider")
    assert llm.judge("p", Answer, cache_dir=tmp_path) == (None, llm.LLM_ERROR)


def test_groq_is_wired_the_same_way(tmp_path, monkeypatch):
    """§1: provider switch by env, OpenAI-compatible shape."""
    monkeypatch.setenv("EA_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "test-key-not-a-real-secret")
    calls = []
    result, status = llm.judge("p", Answer, cache_dir=tmp_path,
                               transport=_transport([_groq_body({"verdict": "ok", "score": 0.3})], calls))
    assert status == llm.OK and result.score == 0.3
    assert calls[0]["temperature"] == 0
    assert calls[0]["response_format"] == {"type": "json_object"}


def test_cache_dir_redirects_to_tmp_under_vercel(monkeypatch):
    """Vercel's serverless functions can only write to /tmp; the rest is read-only."""
    monkeypatch.setenv("VERCEL", "1")
    assert llm._default_cache_dir() == Path("/tmp") / "ea-llm-cache"


def test_cache_dir_is_repo_relative_off_vercel(monkeypatch):
    monkeypatch.delenv("VERCEL", raising=False)
    assert llm._default_cache_dir() == llm.REPO_ROOT / ".cache" / "llm"


def test_write_cache_does_not_raise_when_the_path_is_unwritable(tmp_path):
    """Rule 0.7: caching is best-effort, never a correctness requirement.

    A file sitting where `write_cache` needs a directory reproduces the same failure
    shape as a read-only filesystem (Vercel outside /tmp), portably across OSes.
    """
    blocked = tmp_path / "occupied-by-a-file"
    blocked.write_text("a directory is needed here, not a file")
    llm.write_cache("some-key", {"a": 1}, blocked)  # must not raise


def test_a_cache_write_failure_does_not_lose_the_answer(key, tmp_path):
    """The model call already succeeded and validated - a broken cache_dir must not
    throw that answer away (rule 0.7: never crash a run)."""
    blocked = tmp_path / "occupied-by-a-file"
    blocked.write_text("occupied")
    calls = []
    result, status = llm.judge("p", Answer, cache_dir=blocked,
                               transport=_transport([_gemini_body({"verdict": "ok", "score": 0.5})], calls))
    assert status == llm.OK
    assert result.verdict == "ok"


def test_a_poisoned_cache_entry_is_refetched(key, tmp_path):
    """A cached payload that no longer matches the schema must not be served."""
    llm.write_cache(llm.cache_key(llm.model_name(), "p"), {"verdict": "ok"}, tmp_path)
    calls = []
    result, status = llm.judge("p", Answer, cache_dir=tmp_path,
                               transport=_transport([_gemini_body({"verdict": "fresh", "score": 1.0})], calls))
    assert status == llm.OK and result.verdict == "fresh"
    assert len(calls) == 1


def test_omitting_cache_dir_still_respects_a_monkeypatched_CACHE_DIR(monkeypatch, tmp_path):
    """Regression: `cache_dir` must resolve `CACHE_DIR` at call time, not at import time.

    `cache_dir: Path = CACHE_DIR` in the signature binds whatever `CACHE_DIR` was when
    llm.py was first imported. conftest.py's autouse fixture monkeypatches `llm.CACHE_DIR`
    to an isolated tmp dir for every test - but a caller that omits `cache_dir` entirely
    (which is exactly what `sentiment.judge_dataset`'s default `judge=llm.judge` does)
    would silently keep using the real, original directory instead. That was invisible
    for as long as the real `.cache/llm/` was empty. It stopped being invisible the
    first time a live run populated it: offline tests started reading real judgements
    back off disk, with no API key and no stub in sight.
    """
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path)
    key = llm.cache_key(llm.model_name(), "p")
    llm.write_cache(key, {"verdict": "from-monkeypatched-dir", "score": 1.0})  # cache_dir omitted
    assert (tmp_path / f"{key}.json").exists(), "write_cache ignored the monkeypatched CACHE_DIR"

    result, status = llm.judge("p", Answer)  # cache_dir omitted - must still find the entry
    assert status == llm.OK
    assert result.verdict == "from-monkeypatched-dir"


def test_dotenv_never_clobbers_a_real_env_var(tmp_path, monkeypatch):
    """Rule 0.10: secrets live in .env, but the shell stays in charge."""
    env = tmp_path / ".env"
    env.write_text("GEMINI_API_KEY=from-file\nEA_PROVIDER='groq'\n# a comment\n\n", encoding="utf-8")
    monkeypatch.setenv("GEMINI_API_KEY", "from-shell")
    monkeypatch.delenv("EA_PROVIDER", raising=False)

    llm.load_dotenv(env)
    import os
    assert os.environ["GEMINI_API_KEY"] == "from-shell"  # shell wins
    assert os.environ["EA_PROVIDER"] == "groq"           # file fills the gap
