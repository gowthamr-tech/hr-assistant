"""Deploy the HR Assistant as a free Render web service (public demo).

    gh auth login                                   # once; GitHub CLI with "repo" scope
    .venv/bin/python -m scripts.deploy_render       # assemble + push the deploy repo

Render builds from Git, but ./data (corpus, manifest, veltrix.db) is git-ignored in this repository.
So this script assembles a build context (the same one scripts/deploy_hf.py makes: ./app, a cleaned
copy of ./data, requirements.txt) plus deploy/render/{Dockerfile,render.yaml,README.md}, and pushes
it as a single commit to a separate PRIVATE GitHub repo (default: <your-user>/hr-assistant-demo).
It is private because it contains veltrix.db; Render builds private repos once GitHub is connected.

First deploy, in the Render dashboard: New > Blueprint > pick that repo > enter GOOGLE_API_KEY and
PINECONE_API_KEY when asked. After that, running this script again redeploys automatically
(autoDeploy on every push). Keys never go into the repo; Render stores them as secrets.

Options: --repo NAME (default hr-assistant-demo), --public (make a new repo public instead),
--dry-run (assemble and print the folder only).
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from scripts.deploy_hf import ROOT, build_context

RENDER_DIR = ROOT / "deploy" / "render"


def run(*cmd: str, cwd: Path, capture: bool = False) -> str:
    # Fixed commands (gh, git) resolved to absolute paths; arguments are ours, never user input.
    exe = shutil.which(cmd[0]) or cmd[0]
    out = subprocess.run([exe, *cmd[1:]], cwd=cwd, check=True, text=True, capture_output=capture)  # noqa: S603
    return out.stdout.strip() if capture else ""


def assemble(dest: Path) -> None:
    build_context(dest)
    for name in ("Dockerfile", "render.yaml", "README.md"):
        shutil.copy2(RENDER_DIR / name, dest / name)
    (dest / ".dockerignore").write_text(".git\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", default="hr-assistant-demo", help="GitHub repo name for the deploy repo")
    parser.add_argument("--public", action="store_true", help="create the deploy repo as public (default: private)")
    parser.add_argument("--dry-run", action="store_true", help="assemble the build context only")
    args = parser.parse_args()

    dest = Path(tempfile.mkdtemp(prefix="hr-render-"))
    assemble(dest)
    if args.dry_run:
        print(f"build context assembled at {dest}")
        return

    if shutil.which("gh") is None:
        sys.exit("GitHub CLI (gh) not found: install it and run `gh auth login`")
    user = run("gh", "api", "user", "-q", ".login", cwd=dest, capture=True)
    repo = f"{user}/{args.repo}"
    exists = subprocess.run([shutil.which("gh"), "repo", "view", repo], cwd=dest,  # noqa: S603
                            capture_output=True).returncode == 0
    if not exists:
        run("gh", "repo", "create", repo, "--public" if args.public else "--private", "--description",
            "HR Assistant demo: generated deploy repo for Render (see README)", cwd=dest)

    # One commit, force-pushed: this repo is a deploy artifact, its history carries no information.
    run("git", "init", "-q", "-b", "main", cwd=dest)
    run("git", "add", "-A", cwd=dest)
    run("git", "commit", "-q", "-m", "Deploy HR Assistant", cwd=dest)
    run("git", "push", "-q", "--force", f"https://github.com/{repo}.git", "main", cwd=dest)
    shutil.rmtree(dest, ignore_errors=True)

    print(f"Pushed https://github.com/{repo}")
    if exists:
        print("Render redeploys automatically; watch it in the Render dashboard.")
    else:
        print("Now in Render: New > Blueprint > connect GitHub > pick this repo > enter the two keys.")


if __name__ == "__main__":
    main()
