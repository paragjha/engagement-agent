"""Test-wide safety rails.

The suite must never make a network call or touch the real LLM cache, whatever is
sitting in the developer's `.env`. Tests that want model behaviour inject a stub
judge or an httpx MockTransport explicitly.
"""

import pytest

from ea import llm


@pytest.fixture(scope="session", autouse=True)
def _sealed_env_and_cache(tmp_path_factory):
    """Redirect `.env` and the LLM cache away from the real ones - once, up front.

    Session-scoped, and that scope choice is load-bearing. Several test modules
    (test_demo.py, test_backtest.py) have *module*-scoped fixtures that call
    `sentiment.judge_dataset()` once and reuse the result across every test in the
    file. Pytest sets up fixtures broadest-scope-first: a function-scoped fixture,
    autouse or not, is instantiated *after* any module-scoped fixture the first test
    in that module requires - so a function-scoped version of this fixture would
    redirect the cache one step too late, letting that first module-scoped build run
    against the real `.env` and the real on-disk cache. That was invisible for as
    long as the real cache was empty; it stopped being invisible the moment a live
    run populated it. Session scope guarantees this runs before anything narrower
    ever can, so nothing in the suite ever sees the real paths, regardless of which
    test or fixture goes first.

    `load_dotenv` stays real - pointing ENV_PATH at a file that doesn't exist tests
    the same code path the product runs, rather than stubbing it out.
    """
    mp = pytest.MonkeyPatch()  # the builtin `monkeypatch` fixture is function-scoped only
    mp.setattr(llm, "ENV_PATH", tmp_path_factory.mktemp("env") / "absent.env")
    mp.setattr(llm, "CACHE_DIR", tmp_path_factory.mktemp("llm_cache"))
    llm.reset_warnings()
    yield
    mp.undo()


@pytest.fixture(autouse=True)
def no_live_llm(monkeypatch):
    """Strip provider/API-key env vars fresh before every test.

    Function-scoped on purpose, and safely so: by the time this or any other fixture
    runs, `_sealed_env_and_cache` has already redirected ENV_PATH/CACHE_DIR for the
    whole session, so there is no real `.env` or real cache left to race against.
    This fixture instead guards a narrower, same-session hazard: `test_llm.py`'s own
    `test_dotenv_never_clobbers_a_real_env_var` deliberately exercises the real
    `load_dotenv()`, which fills gaps via `os.environ.setdefault()` - a direct mutation
    of `os.environ` that monkeypatch's undo stack never sees, so `EA_PROVIDER=groq` set
    that way survives past that test's teardown and leaks into every test that runs
    after it. Wiping these three vars fresh before each test, rather than relying on
    monkeypatch to have undone whatever the previous test did, is what actually closes
    that gap.
    """
    for var in llm.API_KEY_VARS.values():
        monkeypatch.delenv(var, raising=False)
    monkeypatch.delenv("EA_PROVIDER", raising=False)
