"""A scripted, recording stand-in for the LLM provider of the multi-agent system.

Tests use it to (a) make agent behaviour deterministic without an API key and (b) spy on exactly
what would have been sent to a real model.

Scripts are written per employee message: ``ScriptedAgents({"volunteer": flow("policy", ...)})``.
A ``Flow`` says which agent should handle the message (``entry``) and what each agent does, step by
step. Any agent that is not the entry and has no moves of its own transfers to the entry agent, so
the triage agent (and an active agent from an earlier turn) hand over automatically. When an agent
runs out of moves it answers with ``summarize``: a plain rendering of every tool result it saw.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Callable, Optional, Union

from app.llm.client import LLMClient
from app.llm.messages import AssistantMessage, ToolCall, ToolResultMessage, UserMessage, new_call_id, render_text

# Claims the fake extractor recognises in source text: (rule, regex for the value).
# Like the real extractor, a rule is only reported when the question is about it.
_PATTERNS = [
    ("volunteer_days_per_year", "volunteer", re.compile(r"(\d+) volunteer days", re.I)),
    ("sick_leave_days_per_year", "sick", re.compile(r"(\d+) (?:working )?days of paid sick leave", re.I)),
    ("expense_claim_deadline_days", "expense", re.compile(r"within (\d+) days", re.I)),
    ("wfh_days_per_week", "home", re.compile(r"(\d+) days? (?:per|a) week", re.I)),
]


def fake_extract(user: str) -> dict:
    claims = []
    question = user.split("QUESTION:", 1)[-1].split("\n", 1)[0].lower()
    docs = user.split("<documents>", 1)[-1]
    for block in re.split(r"\n(?=\[S\d+\])", docs):
        m = re.match(r"\[(S\d+)\]", block.strip())
        if not m:
            continue
        for rule, topic, rx in _PATTERNS:
            if topic not in question:
                continue
            for vm in rx.finditer(block):
                claims.append({"rule": rule, "value": vm.group(1), "statement": vm.group(0), "source": m.group(1)})
    return {"claims": claims, "unanswered": ""}


# ====================================================================== moves
Move = Union[AssistantMessage, Callable[["View"], AssistantMessage]]


def call(name: str, **args) -> AssistantMessage:
    return AssistantMessage(tool_calls=[ToolCall(new_call_id(), name, args)])


def calls(*moves: AssistantMessage) -> AssistantMessage:
    """Several tool calls in one step (consults among them run in parallel)."""
    return AssistantMessage(tool_calls=[c for m in moves for c in m.tool_calls])


def say(text: str) -> AssistantMessage:
    return AssistantMessage(text=text)


def transfer(agent: str, note: str = "") -> AssistantMessage:
    return call("transfer_to_agent", agent=agent, note=note or "over to you")


def consult(agent: str, question: str) -> AssistantMessage:
    return call("consult_agent", agent=agent, question=question)


def decline(reason: str) -> AssistantMessage:
    return call("decline", reason=reason)


@dataclass
class View:
    agent: str
    consult: bool
    messages: list
    latest: str

    def results(self) -> list[ToolResultMessage]:
        return [m for m in self.messages if isinstance(m, ToolResultMessage)]


def summarize(view: View) -> AssistantMessage:
    """Answer from every tool result in the conversation, keeping fact markers."""
    parts = [p for m in view.results() for p in [_render_result(m)] if p]
    return say("\n".join(parts) or "Done.")


def _render_result(m: ToolResultMessage) -> str:
    if m.content.startswith("<documents>"):
        facts = [json.loads(line) for line in m.content.splitlines() if line.startswith('{"id"')]
        return "; ".join(f"{f['rule']}=" + " / ".join(s["value"] for s in f["sources"]) + f" [{f['status']}] [{f['id']}]"
                         for f in facts)
    try:
        data = json.loads(m.content)
    except json.JSONDecodeError:
        return m.content
    if "reply" in data:
        return data["reply"]
    if "needs_clarification" in data:
        return "Which employee do you mean: " + ", ".join(data.get("candidates", [])) + "?"
    if data.get("status") == "error" or "error" in data:
        return data.get("message", "")
    if data.get("status") in ("proposed", "transferred", "declined"):
        return ""
    r = data.get("result", {})
    if "balances" in r:
        who = "You have" if r.get("is_self") else f"{r['employee']['employee_id']} has"
        return f"{who} " + " and ".join(f"{v:g} days of {k} leave" for k, v in sorted(r["balances"].items()))
    if "requests" in r:
        return f"{len(r['requests'])} leave request(s): " + ", ".join(
            f"{q['request_id']} ({q['status']}, {q['start_date']} to {q['end_date']})" for q in r["requests"])
    if "leave" in r:
        return "On leave: " + ", ".join(f"{x['employee_id']} {x['leave_type']} {x['start_date']} to {x['end_date']}"
                                        for x in r["leave"]) if r["leave"] else "Nobody in your team is on leave."
    if "tickets" in r:
        return f"{len(r['tickets'])} ticket(s): " + ", ".join(
            f"{t['ticket_id']} {t['subject']} ({t['status']}, raised by {t['raised_by']})" for t in r["tickets"])
    if "ticket" in r:
        t = r["ticket"]
        return f"Ticket {t['ticket_id']}: {t['subject']}. Status: {t['status']}"
    return json.dumps(r)


# ====================================================================== flows and scripts
@dataclass
class Flow:
    entry: str
    moves: dict[str, list[Move]] = field(default_factory=dict)


def flow(entry: str, *moves: Move, consults: Optional[dict[str, list[Move]]] = None, **others: list[Move]) -> Flow:
    """``entry`` handles the message with ``moves``; ``others`` script other owner agents (after a
    transfer); ``consults`` script agents answering a consult."""
    table: dict[str, list[Move]] = {entry: list(moves), **{k: list(v) for k, v in others.items()}}
    for agent, consult_moves in (consults or {}).items():
        table[f"{agent}@consult"] = list(consult_moves)
    return Flow(entry, table)


def policy(query: str, reference_date: str = "") -> Flow:
    return flow("policy", call("search_policy", query=query, reference_date=reference_date))


class ScriptedAgents:
    """Maps message substrings to flows; the first matching key wins."""

    def __init__(self, rules: Optional[dict[str, Flow]] = None, default: Optional[Flow] = None) -> None:
        self.rules = rules or {}
        self.default = default or flow("triage", decline("off_topic"))

    def flow_for(self, message: str) -> Flow:
        low = message.lower()
        for key, value in self.rules.items():
            if key.lower() in low:
                return value
        return self.default

    def __call__(self, view: View) -> AssistantMessage:
        f = self.flow_for(view.latest)
        key = f"{view.agent}@consult" if view.consult else view.agent
        moves = f.moves.get(key)
        if moves is None:
            if view.consult:
                return summarize(view)
            if view.agent != f.entry:
                return transfer(f.entry)
            moves = []
        step = sum(isinstance(m, AssistantMessage) for m in view.messages)
        move = moves[step] if step < len(moves) else summarize
        return move(view) if callable(move) else move


# ====================================================================== the provider
@dataclass
class Call:
    purpose: str
    system: str
    user: str
    model: str
    agent: str = ""
    tools: list[str] = field(default_factory=list)


_AGENT = re.compile(r"You are the (\w+) agent")


def latest_message(text: str) -> str:
    tail = text.rsplit("LATEST MESSAGE:\n", 1)[-1]
    return re.split(r"\n\n(?:HANDOFF from|MESSAGE FROM)", tail, maxsplit=1)[0]


@dataclass
class FakeProvider:
    script: Callable[[View], AssistantMessage]
    extractor: Callable[[str], dict] = fake_extract
    calls: list[Call] = field(default_factory=list)
    fail: bool = False
    delay: float = 0.0
    name: str = "fake"

    def complete(self, *, system, user, schema, model, max_tokens, timeout) -> str:
        self.calls.append(Call("extract_claims", system, user, model))
        self._maybe_fail()
        return json.dumps(self.extractor(user))

    def chat(self, *, system, messages, tools, tool_choice, model, max_tokens, timeout) -> AssistantMessage:
        m = _AGENT.search(system)
        agent = m.group(1) if m else "?"
        opening = messages[0].text if messages and isinstance(messages[0], UserMessage) else ""
        consulted = "MESSAGE FROM the" in opening
        self.calls.append(Call(f"agent:{agent}" + (":consult" if consulted else ""), system,
                               render_text(messages), model, agent, [t.name for t in tools]))
        self._maybe_fail()
        view = View(agent, consulted, list(messages), latest_message(opening))
        if tool_choice == "none":
            return summarize(view)
        return self.script(view)

    def _maybe_fail(self) -> None:
        if self.delay:
            import time
            time.sleep(self.delay)
        if self.fail:
            raise RuntimeError("simulated provider outage")

    def all_text(self) -> str:
        return "\n".join(c.system + "\n" + c.user for c in self.calls)

    def agent_calls(self, agent: str = "") -> list[Call]:
        return [c for c in self.calls if c.purpose.startswith("agent:" + agent)]


def make_client(script: Callable[[View], AssistantMessage], **kw) -> tuple[LLMClient, FakeProvider]:
    provider = FakeProvider(script=script, **kw)
    return LLMClient(provider, "fake-model", "fake-router", 3000, 10.0), provider
