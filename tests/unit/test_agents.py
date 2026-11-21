"""The multi-agent runtime and the provider adapters for native tool calling."""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest

from app.agents import runtime
from app.agents.runtime import AgentDef, Conversation, Turn, build_team, owner_opening, run_agent
from app.llm import client as llm_client
from app.llm.client import AnthropicProvider, OpenAIProvider, _anthropic_messages, _gemini_contents, _gemini_reply
from app.llm.messages import AssistantMessage, ToolCall, ToolResultMessage, ToolSpec, UserMessage
from app.orchestration import orchestrator as orch
from app.tools.leave_tools import ToolContext
from tests.conftest import TODAY, employee
from tests.fakes import ScriptedAgents, call, calls, consult, flow, make_client, say

SPEC = ToolSpec("get_leave_balance", "Balance.", {"type": "object", "properties": {"employee": {"type": "string"}}})


# ====================================================================== graph
def test_graph_has_an_agent_node_per_agent_and_ends_in_route_contract(settings, kb):
    o = orch.Orchestrator(kb, None, settings)
    g = o.graph.get_graph()
    assert {"execute_pending", "discard_pending", "guards", "triage", "policy", "leave", "ticket", "assemble",
            "route_contract"} <= set(g.nodes)
    assert {e.source for e in g.edges if e.target == "__end__"} == {"route_contract"}
    # every agent can hand over to every other agent
    for a in ("triage", "policy", "leave", "ticket"):
        targets = {e.target for e in g.edges if e.source == a}
        assert targets >= {"triage", "policy", "leave", "ticket", "assemble"} - {a}


@pytest.mark.parametrize("message,pending,expected", [
    ("yes", {"tool_name": "apply_leave", "args": {}}, "execute_pending"),
    ("no", {"tool_name": "apply_leave", "args": {}}, "discard_pending"),
    ("actually make it Friday", {"tool_name": "apply_leave", "args": {}}, "guards"),
    ("yes", None, "guards"),
])
def test_pending_proposal_routing(message, pending, expected):
    state = {"turn": SimpleNamespace(message=message), "pending": pending}
    assert orch._route_pending(state) == expected


def test_every_agent_knows_its_colleagues(settings, kb):
    team = orch.Orchestrator(kb, None, settings).team
    for name, agent in team.items():
        tools = {t.spec.name for t in agent.tools}
        assert {"transfer_to_agent", "consult_agent", "decline"} <= tools
        for other in set(team) - {name}:
            assert f"- {other}:" in agent.system
        assert f"- {name}:" not in agent.system


def test_fact_markers():
    assert orch._MARKERS.findall("A [F1]. B [F2, F3].") == ["F1", "F2, F3"]
    assert orch._MARKERS.sub("", "A [F1]. B [F2, F3].") == "A. B."


# ====================================================================== the runtime
def _turn(conn, llm, team, **kw) -> Turn:
    ctx = ToolContext(conn=conn, requester=employee(conn, "E201"), today=TODAY, docs={}, holidays_by_doc={})
    return Turn(ctx=ctx, message=kw.pop("message", "hi"), history=[], pending=None, deadline=time.monotonic() + 20,
                request_id="r", llm=llm, team=team, max_corpus_tokens=3000, **kw)


def _team():
    return build_team([AgentDef("alpha", "alpha agent", "first", "", []),
                       AgentDef("beta", "beta agent", "second", "", []),
                       AgentDef("gamma", "gamma agent", "third", "", [])])


def test_consults_in_one_step_run_in_parallel(conn):
    script = ScriptedAgents(default=flow("alpha", calls(consult("beta", "q1"), consult("gamma", "q2"))))
    llm, provider = make_client(script)
    turn = _turn(conn, llm, _team())
    conv = Conversation(turn.team["alpha"], turn)
    conv.messages.append(owner_opening(turn))
    provider.delay = 0.3
    t = time.monotonic()
    out = run_agent(conv)
    # alpha, then beta and gamma side by side, then alpha again: three rounds, not four
    assert time.monotonic() - t < 1.15
    assert out.kind == "answer" and sorted(turn.consulted) == ["beta", "gamma"]
    assert [m["kind"] for m in turn.messages].count("reply") == 2


def test_consulted_agent_cannot_consult_further(conn):
    script = ScriptedAgents(default=flow("alpha", consult("beta", "q"), consults={"beta": [consult("gamma", "q2")]}))
    llm, provider = make_client(script)
    turn = _turn(conn, llm, _team())
    conv = Conversation(turn.team["alpha"], turn)
    conv.messages.append(owner_opening(turn))
    run_agent(conv)
    beta = next(c for c in provider.calls if c.purpose == "agent:beta:consult" and "[tool consult_agent]" in c.user)
    assert "You cannot consult further" in beta.user
    assert turn.consulted == ["beta"]


def test_transfer_limit(conn):
    llm, _ = make_client(ScriptedAgents(default=flow("alpha", call("transfer_to_agent", agent="beta", note="n"))))
    turn = _turn(conn, llm, _team())
    turn.transfers = runtime.MAX_TRANSFERS
    conv = Conversation(turn.team["alpha"], turn)
    conv.messages.append(owner_opening(turn))
    out = run_agent(conv)
    assert out.kind == "answer"  # the transfer was refused, so alpha had to answer itself
    assert "too_many_transfers" in json.dumps([m.content for m in conv.messages if isinstance(m, ToolResultMessage)])


def test_corpus_flag_on_consult_replies(conn):
    team = _team()

    def fake_search(conv, args):
        return runtime.ToolOutcome("<documents>fact</documents>", corpus=True)
    team["beta"].tools.append(runtime.AgentTool(ToolSpec("search_policy", "s", {"type": "object"}), fake_search))
    llm, _ = make_client(ScriptedAgents(default=flow("alpha", consult("beta", "q"),
                                                     consults={"beta": [call("search_policy"), say("x [F1]")]})))
    turn = _turn(conn, llm, team)
    conv = Conversation(turn.team["alpha"], turn)
    conv.messages.append(owner_opening(turn))
    run_agent(conv)
    reply = next(m for m in conv.messages if isinstance(m, ToolResultMessage) and m.name == "consult_agent")
    assert reply.corpus and json.loads(reply.content)["reply"] == "x [F1]"


def test_strip_personal():
    data = {"employee": {"employee_id": "E1", "full_name": "A B", "email": "a@x"}, "leave": [{"full_name": "C"}]}
    assert runtime.strip_personal(data) == {"employee": {"employee_id": "E1"}, "leave": [{}]}


# ====================================================================== provider adapters
CONVERSATION = [
    UserMessage("hello"),
    AssistantMessage(text="checking", tool_calls=[ToolCall("t1", "get_leave_balance", {"employee": "self"}),
                                                   ToolCall("t2", "consult_agent", {"agent": "policy"})]),
    ToolResultMessage("t1", "get_leave_balance", '{"balance": 10}'),
    ToolResultMessage("t2", "consult_agent", '{"reply": "ok"}', corpus=True),
]


def test_anthropic_messages_group_tool_results_and_replay_raw_only_for_same_model():
    msgs = _anthropic_messages(CONVERSATION, "m1")
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    assert [b["type"] for b in msgs[1]["content"]] == ["text", "tool_use", "tool_use"]
    assert [b["tool_use_id"] for b in msgs[2]["content"]] == ["t1", "t2"]
    raw = [{"type": "thinking", "thinking": "...", "signature": "sig"}, {"type": "tool_use", "id": "t1",
                                                                        "name": "x", "input": {}}]
    replay = [AssistantMessage(tool_calls=[ToolCall("t1", "x", {})], raw=raw, raw_model="m1")]
    assert _anthropic_messages(replay, "m1")[0]["content"] == raw
    assert _anthropic_messages(replay, "m2")[0]["content"][0]["type"] == "tool_use"


def test_anthropic_provider_chat_parses_tool_use():
    blocks = [SimpleNamespace(type="text", text="Let me check."),
              SimpleNamespace(type="tool_use", id="tu1", name="get_leave_balance", input={"employee": "self"})]
    sent = {}

    class Messages:
        def create(self, **kw):
            sent.update(kw)
            return SimpleNamespace(stop_reason="tool_use", content=blocks)

    p = AnthropicProvider.__new__(AnthropicProvider)
    p._client = SimpleNamespace(with_options=lambda **_: SimpleNamespace(messages=Messages()))
    p._effort, p._fallback = "low", False
    reply = p.chat(system="s", messages=[UserMessage("hi")], tools=[SPEC], tool_choice="auto", model="m",
                   max_tokens=100, timeout=5)
    assert reply.text == "Let me check." and reply.tool_calls[0].args == {"employee": "self"}
    assert sent["tools"][0]["input_schema"] == SPEC.parameters and sent["tool_choice"] == {"type": "auto"}
    assert reply.raw[1]["type"] == "tool_use" and reply.raw_model == "m"


def test_openai_provider_chat_round_trip():
    sent = {}
    tool_call = SimpleNamespace(id="oc1", function=SimpleNamespace(name="get_leave_balance",
                                                                   arguments='{"employee": "E201"}'))

    class Completions:
        def create(self, **kw):
            sent.update(kw)
            msg = SimpleNamespace(content=None, tool_calls=[tool_call])
            return SimpleNamespace(choices=[SimpleNamespace(finish_reason="tool_calls", message=msg)])

    p = OpenAIProvider.__new__(OpenAIProvider)
    p._client = SimpleNamespace(with_options=lambda **_: SimpleNamespace(chat=SimpleNamespace(
        completions=Completions())))
    reply = p.chat(system="s", messages=CONVERSATION, tools=[SPEC], tool_choice="none", model="m", max_tokens=100,
                   timeout=5)
    assert reply.tool_calls == [ToolCall("oc1", "get_leave_balance", {"employee": "E201"})]
    roles = [m["role"] for m in sent["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "tool"]
    assert sent["messages"][2]["tool_calls"][1]["function"]["name"] == "consult_agent"
    assert sent["tool_choice"] == "none" and sent["tools"][0]["function"]["parameters"] == SPEC.parameters


def test_gemini_contents_and_reply():
    from google.genai import types

    contents = _gemini_contents(types, CONVERSATION, "gemini-3-flash-preview")
    assert [c.role for c in contents] == ["user", "model", "user"]
    calls_ = [p.function_call for p in contents[1].parts if p.function_call]
    assert [c.name for c in calls_] == ["get_leave_balance", "consult_agent"]
    assert all(p.thought_signature == llm_client._SKIP_SIGNATURE for p in contents[1].parts if p.function_call)
    responses = [p.function_response for p in contents[2].parts]
    assert [r.id for r in responses] == ["t1", "t2"] and responses[0].response == {"balance": 10}

    model_content = types.Content(role="model", parts=[
        types.Part(text="thinking...", thought=True),
        types.Part(function_call=types.FunctionCall(id="g1", name="search_policy", args={"query": "q"}),
                   thought_signature=b"real"),
    ])
    response = SimpleNamespace(candidates=[SimpleNamespace(content=model_content, finish_reason="STOP")])
    reply = _gemini_reply(response, "gemini-3-flash-preview")
    assert reply.text == "" and reply.tool_calls == [ToolCall("g1", "search_policy", {"query": "q"})]
    # replayed verbatim (with the real signature) for the same model
    again = _gemini_contents(types, [UserMessage("x"), reply], "gemini-3-flash-preview")
    assert again[1] is model_content


def test_gemini_reply_errors():
    from google.genai import types

    content = types.Content(role="model", parts=[types.Part(text="x")])
    with pytest.raises(llm_client.LLMError):
        _gemini_reply(SimpleNamespace(candidates=[SimpleNamespace(content=content, finish_reason="MAX_TOKENS")]), "m")
    with pytest.raises(llm_client.LLMError):
        _gemini_reply(SimpleNamespace(candidates=[]), "m")


@pytest.mark.parametrize("text,expected", [
    ('ok [{"name": "transfer_to_agent", "arguments": {"agent": "leave", "note": "x"}}]', ["transfer_to_agent"]),
    ('transfer_to_agent({"agent": "ticket", "note": "n"})', ["transfer_to_agent"]),
    ('The rule is {"name": "x"} here', []),          # not a tool the agent has: stays text
    ("plain answer", []),
    ('rm_rf({"path": "/"})', []),
])
def test_tool_calls_written_as_text_are_recovered_only_for_known_tools(text, expected):
    calls_, _ = llm_client._text_tool_calls(text, {"transfer_to_agent", "consult_agent"})
    assert [c.name for c in calls_] == expected
