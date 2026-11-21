"""Regression tests for issues found in the adversarial review."""
from __future__ import annotations

import time

import pytest

from app.api import routes
from app.db.database import connect
from app.orchestration import responses as R
from app.security.access import EMPLOYEE_REFUSAL
from app.llm import prompts
from app.llm.client import schema_violation
from app.llm.messages import AssistantMessage, ToolCall
from app.state import STATE
from tests.fakes import call, flow, policy, say
from tests.integration.conftest import chat_factory  # noqa: F401


def apply(start, end, lt="annual"):
    return flow("leave", call("propose_apply_leave", leave_type=lt, start_date=start, end_date=end))


def pending_rows():
    c = connect(STATE.settings.db_path)
    try:
        return c.execute("SELECT * FROM assistant_pending_actions").fetchall()
    finally:
        c.close()


@pytest.mark.parametrize("start,end", [("20261116", "20261117"), ("2026-W47-1", "2026-W47-2")])
def test_only_canonical_iso_dates_accepted(chat_factory, start, end):
    chat = chat_factory({"annual": apply(start, end)})
    body = chat.send("E201", "annual leave please")
    assert not body["pending_confirmation"] and body["tool_calls"][0]["status"] == "error"
    assert "YYYY-MM-DD" in body["answer"]


def test_timed_out_request_leaves_no_hidden_proposal(chat_factory, monkeypatch):
    chat = chat_factory({"annual": apply("2026-11-16", "2026-11-17")})
    chat.provider.delay = 0.35
    monkeypatch.setattr(routes, "HANDLER_TIMEOUT_S", 0.3)
    first = chat.send("E201", "annual leave 16-17 Nov", session="t1")
    assert first["route"] == "clarify" and not first["pending_confirmation"]
    time.sleep(1.2)  # let the worker finish
    assert pending_rows() == []


def test_deeply_nested_body_is_400_and_unknown_header_401(chat_factory):
    c = chat_factory({}).client
    deep = b"[" * 30000
    assert c.post("/chat", content=deep, headers={"X-Employee-Id": "E201"}).status_code == 400
    assert c.post("/chat", content=deep, headers={"X-Employee-Id": "E999"}).status_code == 401


def test_lone_surrogate_is_400(chat_factory):
    c = chat_factory({}).client
    r = c.post("/chat", content=b'{"session_id": "s", "message": "hi \\ud800"}',
               headers={"X-Employee-Id": "E201", "Content-Type": "application/json"})
    assert r.status_code == 400


@pytest.mark.parametrize("bad", [
    AssistantMessage(tool_calls=[ToolCall("c1", "propose_apply_leave",
                                          {"leave_type": ["annual"], "start_date": 5, "end_date": None})]),
    AssistantMessage(tool_calls=[ToolCall("c1", "delete_everything", {"really": True})]),
    AssistantMessage(tool_calls=[ToolCall("c1", "transfer_to_agent", {"agent": "admin", "note": "x"})]),
    AssistantMessage(tool_calls=[ToolCall("c1", "decline", {"reason": "because"})]),
])
def test_malformed_tool_calls_degrade_safely(chat_factory, bad):
    chat = chat_factory({"annual": flow("leave", bad)})
    body = chat.send("E201", "annual leave whenever")
    assert body["route"] in ("clarify", "tool") and not body["pending_confirmation"]
    assert all(t["status"] == "error" for t in body["tool_calls"])


def test_runaway_agent_is_stopped(chat_factory):
    """An agent that keeps calling tools is cut off after its step budget and must answer."""
    from app.agents import runtime
    chat = chat_factory({"balance": flow("leave", *[call("get_leave_balance", employee="self")] * 20)})
    body = chat.send("E201", "my balance, again and again")
    assert len(body["tool_calls"]) == runtime.MAX_STEPS and body["answer"]


def test_transfers_cannot_loop_forever(chat_factory):
    from app.agents import runtime
    ping = [call("transfer_to_agent", agent="leave", note="yours")] * 5
    pong = [call("transfer_to_agent", agent="policy", note="no, yours")] * 5
    chat = chat_factory({"loop": flow("policy", *ping, leave=pong)})
    body = chat.send("E201", "loop please")
    assert body["answer"]
    transfers = [c for c in chat.provider.agent_calls() if c.agent in ("policy", "leave")]
    assert len(transfers) <= runtime.MAX_TRANSFERS + 2 + runtime.MAX_STEPS * 2


def test_schema_validator():
    good = {"claims": [{"rule": "r", "value": "v", "statement": "s", "source": "S1"}], "unanswered": ""}
    assert schema_violation(good, prompts.EXTRACT_SCHEMA) is None
    assert schema_violation({**good, "claims": "x"}, prompts.EXTRACT_SCHEMA)
    assert schema_violation({"claims": [{"rule": 1}], "unanswered": ""}, prompts.EXTRACT_SCHEMA)


@pytest.mark.parametrize("message,target", [
    ("Apply annual leave for Ravi Kumar on 27 Oct", "Ravi Kumar"),
    ("Apply annual leave for E201 on 27 Oct", "self"),   # the model missed it; code still catches the ID
])
def test_cannot_apply_for_someone_else(chat_factory, message, target):
    chat = chat_factory({"apply": apply("2026-10-27", "2026-10-27")})
    body = chat.send("E200", message)
    assert body["route"] == "refuse" and body["answer"] == R.SELF_ONLY and body["tool_calls"] == []


def test_no_with_new_details_makes_new_proposal(chat_factory):
    chat = chat_factory({"friday": apply("2026-11-16", "2026-11-20"), "annual": apply("2026-11-16", "2026-11-17")})
    chat.send("E201", "annual leave 16-17 Nov", session="n2")
    body = chat.send("E201", "No, make it until Friday", session="n2")
    assert body["pending_confirmation"] and body["tool_calls"][0]["args"]["end_date"] == "2026-11-20"


def test_leave_type_from_unrelated_earlier_question_is_not_used(chat_factory):
    chat = chat_factory({"policy": policy("sick leave policy"),
                         "apply": apply("2026-10-27", "2026-10-27", lt="sick")})
    chat.send("E201", "what is the sick leave policy?", session="g1")
    body = chat.send("E201", "ok, apply leave for 27 Oct", session="g1")
    assert body["route"] == "clarify" and "annual or sick" in body["answer"]


def test_leave_type_from_same_flow_is_used(chat_factory):
    chat = chat_factory({"dates": apply("2026-11-16", "2026-11-17", lt="annual"),
                         "annual": flow("leave", say("Which dates?"))})
    chat.send("E201", "I want annual leave", session="f1")
    body = chat.send("E201", "dates are 16-17 Nov", session="f1")
    assert body["pending_confirmation"]


def test_unanswered_is_counted_as_corpus(chat_factory):
    chat = chat_factory({"volunteer": policy("volunteer days")})
    chat.provider.extractor = lambda user: {"claims": [{"rule": "v", "value": "3", "statement": "s", "source": "S1"}],
                                            "unanswered": "copied corpus text " * 2000}
    chat.send("E201", "volunteer days?")
    answering = chat.provider.agent_calls("policy")[-1]
    outside = answering.user.split("<documents>")[0]
    assert "copied corpus text" not in outside
    assert answering.user.count("copied corpus text") <= 20  # capped, and counted as corpus


def test_agents_never_learn_ids_of_invisible_people(chat_factory):
    chat = chat_factory({}, default=flow("leave", call("get_leave_balance", employee="Ravi Kumar")))
    first = chat.send("E203", "What is Ravi Kumar's balance?", session="h1")  # E203 cannot see E201
    assert first["answer"] == EMPLOYEE_REFUSAL
    chat.provider.calls.clear()
    chat.send("E203", "and the other one?", session="h1")
    for c in chat.provider.agent_calls():
        history = c.user.split("RECENT CONVERSATION:")[1].split("LATEST MESSAGE:")[0]
        assert "E201" not in history and "Ravi" not in history
        assert "E201" not in c.user


def test_stuck_llm_call_cannot_stall_the_request(chat_factory, monkeypatch):
    """A provider whose own timeout never fires must still be cut off by the client."""
    def hang(view):
        time.sleep(5)
        return say("too late")

    chat = chat_factory({})
    chat.provider.script = hang
    monkeypatch.setattr(STATE.orchestrator.llm, "timeout_s", 0.5)
    t = time.time()
    body = chat.send("E201", "volunteer days?")
    assert time.time() - t < 3 and body["route"] == "clarify"
