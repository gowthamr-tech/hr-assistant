"""Helpers shared by eval/run.py (app venv) and eval/ragas_score.py (.venv-eval). Standard library only."""
from __future__ import annotations

import os
from pathlib import Path


def load_env_file(path: str | os.PathLike) -> None:
    """Load KEY=VALUE lines into os.environ without overriding variables already set,
    the way docker compose and `uvicorn --env-file` treat .env."""
    p = Path(path)
    if not p.is_file():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        else:
            value = value.split(" #", 1)[0].strip()
        if key and key not in os.environ:
            os.environ[key] = value
