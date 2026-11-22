"""Run one chat turn through the real orchestrator and print what every agent did.

    python scripts/trace_turn.py "How many annual leave days do I have?"
    python scripts/trace_turn.py --employee E1002 --session s1 "Book Friday off"   # same session = follow-ups
    python scripts/trace_turn.py --prompts "..."   # also print system prompts and full model inputs

Uses .env (load it first, or run via the "Trace one chat turn" VS Code config). It writes the turn to
the real database, exactly like POST /chat, so use a throwaway --session when experimenting.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agents import runtime  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.db import repositories as repo  # noqa: E402
from app.db.database import connection  # noqa: E402
from app.llm.client import LLMClient  # noqa: E402
from app.llm.messages import AssistantMessage, ToolResultMessage, UserMessage  # noqa: E402
from app.logging_setup import setup_logging  # noqa: E402
from app.main import initialise  # noqa: E402
from app.state import STATE  # noqa: E402

DIM, BOLD, CYAN, GREEN, YELLOW, MAGENTA, RED, RESET = (
    "\033[2m", "\033[1m", "\033[36m", "\033[32m", "\033[33m", "\033[35m", "\033[31m", "\033[0m")
T0 = time.monotonic()


def say(colour: str, label: str, text: str = "") -> None:
    print(f"{DIM}{time.monotonic() - T0:6.2f}s{RESET} {colour}{label}{RESET} {text}", flush=True)


def short(value, limit: int) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit] + f"… (+{len(text) - limit} chars)"


def install_tracing(show_prompts: bool, width: int) -> None:
    """Wrap the three seams every agent step passes through: the LLM call, the tool run, agent messages."""
    original_chat = LLMClient.chat

    def chat(self, *, purpose, system, messages, tools, **kw):
        if show_prompts:
            print(f"\n{DIM}── system prompt ({purpose}) ──\n{system}\n── messages ──{RESET}")
            for m in messages:
                if isinstance(m, UserMessage):
                    print(f"{DIM}[user]{RESET} {m.text}")
                elif isinstance(m, AssistantMessage):
                    print(f"{DIM}[assistant]{RESET} {m.text} {[(c.name, c.args) for c in m.tool_calls]}")
                elif isinstance(m, ToolResultMessage):
                    print(f"{DIM}[tool {m.name}]{RESET} {m.content}")
            print(f"{DIM}── tools: {[t.name for t in tools]} ──{RESET}\n")
        started = time.monotonic()
        try:
            reply = original_chat(self, purpose=purpose, system=system, messages=messages, tools=tools, **kw)
        except Exception as exc:
            say(RED, f"LLM {purpose} FAILED", f"{type(exc).__name__}: {exc}")
            raise
        ms = int((time.monotonic() - started) * 1000)
        if reply.tool_calls:
            for c in reply.tool_calls:
                say(CYAN, f"LLM {purpose}", f"({ms} ms) → call {BOLD}{c.name}{RESET} {short(c.args, width)}")
        else:
            say(CYAN, f"LLM {purpose}", f"({ms} ms) → answer: {short(reply.text, width)}")
        return reply

    original_run = runtime._safe_run

    def safe_run(tool, conv, call):
        out = original_run(tool, conv, call)
        colour = RED if isinstance(out.content, dict) and "error" in out.content else GREEN
        stop = f" [stop={out.stop}]" if out.stop else ""
        say(colour, f"  tool {call.name}{stop}", short(out.content, width))
        return out

    original_post = runtime.Turn.post

    def post(self, sender, recipient, kind, text):
        say(MAGENTA, f"  {kind}: {sender} → {recipient}", short(text, width))
        return original_post(self, sender, recipient, kind, text)

    LLMClient.chat = chat
    runtime._safe_run = safe_run
    runtime.Turn.post = post


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("message")
    ap.add_argument("--employee", default="E1001")
    ap.add_argument("--session", default="", help="reuse a session id to test follow-ups (default: new)")
    ap.add_argument("--prompts", action="store_true", help="print system prompts and full model inputs")
    ap.add_argument("--width", type=int, default=220, help="truncate printed values to this many chars")
    ap.add_argument("--logs", action="store_true", help="also show the app's own INFO logs")
    args = ap.parse_args()

    settings = get_settings()
    setup_logging("INFO" if args.logs else "WARNING", "", "pretty")
    say(DIM, "config", f"provider={settings.llm_provider} model={settings.llm_model} "
                       f"url={settings.ollama_base_url if settings.llm_provider == 'ollama' else '-'}")
    say(DIM, "startup", "loading documents and building the agent team…")
    initialise(settings)
    if not STATE.ready:
        say(RED, "startup failed", "see the logs above (run with --logs for more)")
        return 1
    install_tracing(args.prompts, args.width)

    session = args.session or f"trace-{uuid.uuid4().hex[:8]}"
    with connection(settings.db_path) as conn:
        requester = repo.get_employee(conn, args.employee)
        if requester is None:
            say(RED, "unknown employee", args.employee)
            return 1
        if repo.claim_session(conn, session, requester.employee_id) != requester.employee_id:
            say(RED, "session belongs to another employee", session)
            return 1
        say(BOLD, f"USER {requester.employee_id} ({requester.role}) [{session}]", args.message)
        started = time.monotonic()
        result = STATE.orchestrator.handle(conn, requester, session, args.message, f"trace-{uuid.uuid4().hex[:8]}")
        total = time.monotonic() - started

    print()
    say(BOLD + YELLOW, "ANSWER", result.answer)
    say(YELLOW, "route", f"{result.route}  agent={result.agent}  pending_confirmation={result.pending_confirmation}")
    for c in result.tool_calls:
        say(YELLOW, "tool_call", f"{c['name']} {json.dumps(c['args'])} [{c['status']}]")
    for c in result.citations:
        say(YELLOW, "citation", short(c, args.width))
    say(DIM, "done", f"turn took {total:.1f}s · follow up with: --session {session}")
    return 0


if __name__ == "__main__":
    logging.getLogger("httpx").setLevel(logging.WARNING)
    sys.exit(main())
