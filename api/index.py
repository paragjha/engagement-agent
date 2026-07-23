"""Vercel serverless entrypoint.

The product lives in `src/ea/` and normally runs as `PYTHONPATH=src python -m
uvicorn ea.app:app`. Vercel's Python runtime instead looks for an ASGI `app`
object in a file under `api/`, so this just puts `src/` on the path and
re-exports the real app - no route or behavior lives in this file.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ea.app import app  # noqa: E402,F401
