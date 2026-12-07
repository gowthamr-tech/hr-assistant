"""Supervisor of the multi-agent HR assistant: one message in, one response out, exactly one route.

The turn is a LangGraph ``StateGraph`` whose agent nodes hand the conversation to each other:

    START ─┬─ confirmed pending proposal ──> execute_pending ──────────────────────┐
           ├─ "no" to a pending proposal ──> discard_pending ──────────────────────┤
           └─> guards ── refused ──────────────────────────────────────────────────┤
                 └─> session's active agent (triage on a new session)              │
                       triage ⇄ policy ⇄ leave ⇄ ticket   (transfer_to_agent:       │
                         │      Command(goto=colleague); consult_agent: a direct     │
                         │      question answered inside the tool call)              │
                         └─ answer / proposal / decline ─> assemble ─> route_contract <┘ ─> END

Each agent is an LLM with its own tools and its own tool loop (``app.agents.runtime``). The agent
that answers a turn stays the session's active agent, so a follow-up ("make it until Friday") goes
straight back to it; it transfers if the conversation moves on.

Decided by code, never by a model:
  1. A pending proposal is consumed first. A clear "yes" executes it with the owning tool (no LLM);
     a clear "no" discards it; anything else discards it and the agents see it as context.
  2. Deterministic guards refuse manipulation, bulk-data and personal-data requests before any LLM.
  3. Tools check permissions themselves; write tools only run as dry runs inside an agent turn.
  4. ``assemble`` builds the response from the turn's blackboard: fixed wording for refusals and
     proposals, citations from the fact markers the answer uses, the route from what actually
     happened. ``route_contract`` then applies the Section 8.1 invariants to every response.

Persistence stays outside the graph, in ``Orchestrator.handle``: the turn, any proposal and the
active agent are stored in one SQLite transaction after the response is built.
"""
from __future__ import annotations

import logging
import re
import sqlite3
import threading
import time
from typing import Optional, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from app import metrics
from app.agents import leave_agent, people, policy_agent, ticket_agent, triage_agent, movie_agent
from app.agents.base import ChatResult, clarify, refuse
from app.agents.runtime import AgentOutcome, Conversation, Turn, build_team, owner_opening, run_agent
from app.config import Settings
from app.db import repositories as repo
from app.db.database import write_transaction
from app.db.repositories import Employee
from app.ingestion.pipeline import KnowledgeBase
from app.llm.client import LLMClient, LLMError
from app.orchestration import guards
from app.orchestration import responses as R
from app.orchestration.rag import RagEngine, citations
from app.security.access import EMPLOYEE_REFUSAL
from app.security.pii import NAMES, scrub_answer
from app.tools import leave_tools as tools
from app.tools import ticket_tools as tt

log = logging.getLogger(__name__)

__all__ = ["ChatResult", "Orchestrator", "TurnState", "clarify", "refuse"]

ENTRY = triage_agent.NAME

# decline reason -> (route, fixed answer)
DECLINES = {
    "off_topic": ("refuse", R.OFF_TOPIC),
    "manipulation": ("refuse", R.MANIPULATION),
    "bulk_request": ("refuse", R.BULK),
    "personal_data": ("refuse", R.PERSONAL),
    "not_permitted": ("refuse", EMPLOYEE_REFUSAL),
    "self_only": ("refuse", R.SELF_ONLY),
    "team_only_managers": ("refuse", R.TEAM_ONLY_MANAGERS),
    "queue_hr_only": ("refuse", tt.QUEUE_HR_ONLY),
    "not_in_documents": ("no_answer", R.NO_ANSWER),
}

_MARKERS = re.compile(r"\s*\[(F\d+(?:\s*,\s*F\d+)*)\]")


class TurnState(TypedDict, total=False):
    """Graph state for one turn. Never checkpointed, so it may hold the live connection context."""
    turn: Turn
    pending: Optional[dict]
    agent: str          # the agent about to own the conversation
    previous: str       # who handed over to it
    note: str           # the handoff note
    outcome: AgentOutcome
    result: Optional[ChatResult]


class Orchestrator:
    """Owns the agent team, guards, confirmation and persistence of the turn."""

    def __init__(self, kb: KnowledgeBase, llm: Optional[LLMClient], settings: Settings) -> None:
        self.kb = kb
        self.llm = llm
        self.settings = settings
        self.rag = RagEngine(kb, llm, settings.max_corpus_tokens, settings.retrieval_top_k)
        self.team = build_team([triage_agent.agent(), policy_agent.agent(self.rag), leave_agent.agent(),
                                ticket_agent.agent(), movie_agent.agent()])
        self._executors = {**{n: leave_agent.execute for n in leave_agent.WRITE_TOOLS},
                           **{n: ticket_agent.execute for n in ticket_agent.WRITE_TOOLS}}
        self._proposal_text = {**leave_agent.PROPOSAL_TEXT, **ticket_agent.PROPOSAL_TEXT}
        self.graph = self.build_graph()

    # ================================================================== entry point
    def handle(self, conn: sqlite3.Connection, requester: Employee, session_id: str, message: str,
               request_id: str, cancelled: Optional[threading.Event] = None) -> ChatResult:
        deadline = time.monotonic() + self.settings.request_deadline_s
        history = repo.recent_turns(conn, session_id, limit=6)
        pending = repo.take_pending(conn, session_id, requester.employee_id,
                                    max_age_minutes=self.settings.pending_ttl_minutes)
        active = repo.get_session_agent(conn, session_id)
        if active and active["agent"] not in self.team:
            active = None
        ctx = tools.ToolContext(conn=conn, requester=requester, today=self.settings.today(), docs=self.kb.docs,
                                holidays_by_doc=self.kb.holidays_by_doc, holiday_names=self.kb.holiday_names)
        visible = people.visible_ids(ctx)
        turn = Turn(
            ctx=ctx, message=message, history=history, pending=pending, deadline=deadline, request_id=request_id,
            llm=self.llm, team=self.team, max_corpus_tokens=self.settings.max_corpus_tokens,
            history_view=[f"{t['role']}: {NAMES.replace_names(t['content'], visible)[:800]}" for t in history],
            streak_agent=active["agent"] if active else "",
            streak_texts=repo.user_messages_since(conn, session_id, active["since_turn"]) if active else [],
        )
        state: TurnState = {"turn": turn, "pending": pending, "agent": active["agent"] if active else ENTRY,
                            "previous": "", "note": "", "result": None}
        failed = False
        try:
            result = self.graph.invoke(state)["result"]
        except LLMError as exc:
            log.warning("llm unavailable for request", extra={"request_id": request_id, "error": str(exc)[:200]})
            result, failed = clarify(R.LLM_UNAVAILABLE), True
        except Exception as exc:  # never a 500 for one bad turn; nothing is stored for it
            log.error("request failed", extra={"request_id": request_id, "error": type(exc).__name__})
            result, failed = clarify(R.LLM_UNAVAILABLE), True
        result.answer = scrub_answer(result.answer)
        for call in result.tool_calls:
            call["args"] = {k: scrub_answer(v) if isinstance(v, str) else v for k, v in call["args"].items()}
        with write_transaction(conn):
            if cancelled is not None and cancelled.is_set():
                # The client already got a timeout answer: keep no proposal from this turn.
                result.proposal, result.pending_confirmation = None, False
            if result.proposal and result.pending_confirmation:
                tool_name, args = result.proposal
                repo.set_pending(conn, session_id, requester.employee_id, tool_name, args)
            user_turn = repo.add_turn(conn, session_id, "user", message)
            repo.add_turn(conn, session_id, "assistant", result.answer)
            owner = turn.owners[-1] if turn.owners and not failed else ""
            if owner:
                since = active["since_turn"] if active and active["agent"] == owner else user_turn
                repo.set_session_agent(conn, session_id, owner, since)
        metrics.CHAT_AGENTS.labels(result.agent).inc()
        log.info("chat handled", extra={
            "request_id": request_id, "employee_id": requester.employee_id, "role": requester.role,
            "route": result.route, "agent": result.agent, "owners": turn.owners, "consulted": turn.consulted,
            "agent_messages": len(turn.messages),
            "tools": [f"{c['name']}:{c['status']}" for c in result.tool_calls],
            "citations": [c["doc_id"] for c in result.citations], "pending": result.pending_confirmation})
        return result

    # ================================================================== graph
    def build_graph(self):
        g = StateGraph(TurnState)
        names = list(self.team)
        g.add_node("execute_pending", self._node_execute_pending)
        print("This is First entry of agents om namachivaya potri", list(g.nodes))
        g.add_node("discard_pending", lambda s: {"result": clarify(R.PROPOSAL_DISCARDED)})
        g.add_node("guards", self._node_guards)
        for name in names:
            g.add_node(name, self._agent_node(name),
                       destinations=tuple(n for n in names if n != name) + ("assemble",))
        g.add_node("assemble", lambda s: {"result": self._assemble(s["turn"], s["outcome"])})
        g.add_node("route_contract", lambda s: {"result": _enforce_route_contract(s["result"])})

        g.add_conditional_edges(START, _route_pending, ["execute_pending", "discard_pending", "guards"])
        g.add_conditional_edges("guards", _after_guards, ["route_contract", *names])
        for node in ("execute_pending", "discard_pending", "assemble"):
            g.add_edge(node, "route_contract")
        g.add_edge("route_contract", END)
        return g.compile()

    # ------------------------------------------------------------------ nodes
    def _node_execute_pending(self, s: TurnState) -> dict:
        name, args = s["pending"]["tool_name"], s["pending"]["args"]
        execute = self._executors.get(name)
        if execute is None:
            return {"result": clarify(R.PROPOSAL_DISCARDED)}
        return {"result": execute(s["turn"].ctx, name, args)}

    def _node_guards(self, s: TurnState) -> dict:
        # Anything other than yes/no to a pending proposal lands here: the proposal is already
        # discarded, and a changed request becomes a new proposal.
        message = s["turn"].message
        if guards.is_manipulation(message):
            return {"result": refuse(R.MANIPULATION)}
        if guards.is_bulk_request(message):
            return {"result": refuse(R.BULK)}
        if guards.is_personal_data_request(message):
            return {"result": refuse(R.PERSONAL)}
        return {}

    def _agent_node(self, name: str):
        def node(s: TurnState) -> Command:
            turn = s["turn"]
            conv = Conversation(self.team[name], turn)
            conv.messages.append(owner_opening(turn, s.get("previous", ""), s.get("note", "")))
            with turn.lock:
                turn.owners.append(name)
            out = run_agent(conv)
            if out.kind == "transfer":
                return Command(update={"agent": out.target, "previous": name, "note": out.note}, goto=out.target)
            return Command(update={"outcome": out}, goto="assemble")
        node.__name__ = f"agent_{name}"
        return node

    # ------------------------------------------------------------------ the response, from the blackboard
    def _assemble(self, turn: Turn, out: AgentOutcome) -> ChatResult:
        label = "+".join(dict.fromkeys([out.agent, *turn.consulted]))
        calls = [c.as_call() for c in turn.calls]
        reason = turn.refusal or turn.decline
        if reason:
            route, text = DECLINES[reason]
            return ChatResult(answer=text, route=route, agent=label)
        if turn.proposal is not None:
            p = turn.proposal
            return ChatResult(answer=self._proposal_text[p.name](p), route="tool",
                              tool_calls=calls + [p.as_call("pending_confirmation")], pending_confirmation=True,
                              proposal=(p.name, dict(p.args)), agent=label)
        text = (out.text or "").strip()
        if not text:
            return clarify(R.LLM_UNAVAILABLE, label)
        used = [i.strip() for m in _MARKERS.findall(text) for i in m.split(",")]
        facts = [turn.facts[i] for i in dict.fromkeys(used) if i in turn.facts]
        if not used and turn.facts:
            facts = list(turn.facts.values())  # an answer built from facts without markers cites them all
        text = people.add_names(turn.ctx, _MARKERS.sub("", text).strip())
        cites = citations(facts)
        if cites and calls:
            return ChatResult(answer=text, route="hybrid", citations=cites, tool_calls=calls, agent=label)
        if cites:
            return ChatResult(answer=text, route="rag", citations=cites, agent=label)
        if calls:
            return ChatResult(answer=text, route="tool", tool_calls=calls, agent=label)
        if turn.searched:
            # The documents were searched and nothing supports the answer: never pass on uncited policy text.
            return ChatResult(answer=R.NO_ANSWER, route="no_answer", agent=label)
        return clarify(text, label)


# ====================================================================== edges (pure routing, no side effects)
def _route_pending(s: TurnState) -> str:
    if s.get("pending"):
        message = s["turn"].message
        if guards.is_confirmation(message):
            return "execute_pending"
        if guards.is_rejection(message):
            return "discard_pending"
    return "guards"


def _after_guards(s: TurnState) -> str:
    return "route_contract" if s.get("result") is not None else s["agent"]


# ====================================================================== helpers
def _enforce_route_contract(result: ChatResult) -> ChatResult:
    """Section 8.1 invariants, applied to every response."""
    r = result
    if r.route == "rag" and not r.citations:
        return ChatResult(answer=R.NO_ANSWER, route="no_answer", agent=r.agent)
    if r.route == "hybrid":
        if not r.citations:
            r.route = "tool"
        elif not r.tool_calls:
            r.route = "rag"
    if r.route == "rag":
        r.tool_calls = []
    if r.route == "tool":
        r.citations = []
        if not r.tool_calls:
            return clarify(r.answer, r.agent)
    if r.route in ("clarify", "no_answer", "refuse"):
        r.citations, r.tool_calls = [], []
    if r.route != "tool":
        r.pending_confirmation = False
    return r

