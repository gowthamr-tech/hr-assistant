"""Deploy the HR Assistant as a free Hugging Face Docker Space (public demo).

    hf auth login                                   # once; a token with "write" access
    export GOOGLE_API_KEY=...                       # free key from https://aistudio.google.com/apikey
    export PINECONE_API_KEY=...                     # retrieval (free Starter plan is enough)
    .venv/bin/python -m scripts.deploy_hf           # -> https://<user>-hr-assistant.hf.space

Options: --space NAME (default hr-assistant), --private, --model gemini-2.5-flash,
--namespace NAME (Pinecone namespace, default hr-policies-demo), --dry-run (assemble the build
context in a temp folder and print its path, without uploading).

Both keys are stored as Space secrets. The Space uses its own Pinecone namespace, because the app
syncs and prunes its namespace at start-up, and has the documents upload page turned off, because
anyone can act as any employee (HR included) in this demo.

The Space builds deploy/huggingface/Dockerfile with ./app and a copy of ./data. The copy of
veltrix.db has local chat history, sessions, pending proposals and tickets removed, so the demo
starts clean. Run it again to redeploy; the Space rebuilds automatically.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPACE_DIR = ROOT / "deploy" / "huggingface"
# Tables holding local, per-run state that should not ship with the demo.
RESET_TABLES = ("assistant_turns", "assistant_session_agents", "assistant_sessions",
                "assistant_pending_actions", "assistant_ticket_events", "assistant_tickets")
DATA_ITEMS = ("corpus", "manifest.json", "veltrix.db")


def build_context(dest: Path) -> None:
    shutil.copytree(ROOT / "app", dest / "app", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy2(ROOT / "requirements.txt", dest)
    shutil.copy2(SPACE_DIR / "Dockerfile", dest)
    shutil.copy2(SPACE_DIR / "README.md", dest)
    (dest / "data").mkdir()
    for item in DATA_ITEMS:
        src = ROOT / "data" / item
        if not src.exists():
            sys.exit(f"missing {src}")
        if src.is_dir():
            shutil.copytree(src, dest / "data" / item)
        else:
            shutil.copy2(src, dest / "data" / item)

    db = dest / "data" / "veltrix.db"
    with sqlite3.connect(db) as conn:
        existing = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for table in RESET_TABLES:
            if table in existing:
                conn.execute(f'DELETE FROM "{table}"')  # noqa: S608 - fixed table names
    with sqlite3.connect(db) as conn:
        conn.execute("VACUUM")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--space", default="hr-assistant", help="Space name (default: hr-assistant)")
    parser.add_argument("--private", action="store_true", help="create the Space as private (only you can open it)")
    parser.add_argument("--model", default="", help="LLM_MODEL override, e.g. gemini-2.5-flash")
    parser.add_argument("--namespace", default="hr-policies-demo",
                        help="Pinecone namespace for the Space (default: hr-policies-demo; never your dev one)")
    parser.add_argument("--dry-run", action="store_true", help="assemble the build context only")
    args = parser.parse_args()

    dest = Path(tempfile.mkdtemp(prefix="hr-space-"))
    build_context(dest)
    if args.dry_run:
        print(f"build context assembled at {dest}")
        return

    from huggingface_hub import HfApi

    api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        sys.exit("Set GOOGLE_API_KEY (free key: https://aistudio.google.com/apikey)")
    pinecone_key = os.environ.get("PINECONE_API_KEY")
    if not pinecone_key:
        sys.exit("Set PINECONE_API_KEY: without it the Space has no retrieval and cannot answer policy questions")

    api = HfApi()
    user = api.whoami()["name"]
    repo_id = f"{user}/{args.space}"
    api.create_repo(repo_id, repo_type="space", space_sdk="docker", private=args.private, exist_ok=True)

    api.add_space_secret(repo_id, "GOOGLE_API_KEY", api_key)
    api.add_space_secret(repo_id, "PINECONE_API_KEY", pinecone_key)
    variables = {"LLM_PROVIDER": "gemini", "APP_ENV": "development", "AUTH_MODE": "header",
                 "UI_ENABLED": "true", "RATE_LIMIT_PER_MINUTE": "10",
                 # The app syncs (and prunes) its namespace at start-up: keep the demo out of local dev's.
                 "PINECONE_NAMESPACE": args.namespace,
                 # Anyone can act as any employee here (AUTH_MODE=header), HR included: no uploads or deletes.
                 "DOCUMENTS_ADMIN_ENABLED": "false",
                 # gemini-2.5-flash (the code default's second fallback) is closed to new API keys.
                 "GEMINI_FALLBACK_MODELS": "gemini-3.5-flash,gemini-3.1-flash-lite"}
    if args.model:
        variables["LLM_MODEL"] = args.model
    for key, value in variables.items():
        api.add_space_variable(repo_id, key, value)

    api.upload_folder(repo_id=repo_id, repo_type="space", folder_path=str(dest),
                      delete_patterns=["app/**", "data/**"], commit_message="Deploy HR Assistant")
    shutil.rmtree(dest, ignore_errors=True)

    print(f"Deployed. Build logs: https://huggingface.co/spaces/{repo_id}")
    print(f"App (ready in ~5 min): https://{user}-{args.space}.hf.space".lower().replace("_", "-"))


if __name__ == "__main__":
    main()
