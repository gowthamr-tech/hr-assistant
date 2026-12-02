"""Never more than MAX_CORPUS_TOKENS (3,000) tokens of corpus text per LLM call, in the LLM's tokens."""
from datetime import date

import pytest

from app.ingestion.models import Chunk, DocMeta
from app.ingestion.pipeline import IngestionReport, KnowledgeBase
from app.llm.client import CorpusBudgetExceeded, corpus_token_count
from app.llm.tokens import count_chunk_tokens, count_prompt_tokens
from app.orchestration.rag import RagEngine
from app.retrieval.retriever import Retriever, index_docs
from tests.conftest import employee
from tests.fake_search import FakeSearchBackend
from app.llm.messages import AssistantMessage, ToolCall, ToolResultMessage, UserMessage
from tests.fakes import ScriptedAgents, make_client, policy
from tests.integration.conftest import chat_factory  # noqa: F401  (fixture)


def test_client_refuses_over_budget():
    client, provider = make_client(ScriptedAgents({}))
    blocks = ["leave " * 3100]
    with pytest.raises(CorpusBudgetExceeded):
        client.complete_json(purpose="t", system="s", user="u", schema={}, corpus_blocks=blocks)
    assert provider.calls == []  # nothing was sent


def test_agent_call_refused_when_corpus_tool_results_exceed_budget():
    client, provider = make_client(ScriptedAgents({}))
    messages = [UserMessage("q"), AssistantMessage(tool_calls=[ToolCall("c1", "search_policy", {})]),
                ToolResultMessage("c1", "search_policy", "leave " * 3100, corpus=True)]
    with pytest.raises(CorpusBudgetExceeded):
        client.chat(purpose="t", system="s", messages=messages, tools=[])
    assert provider.calls == []
    # the same text, not corpus-derived, is not counted
    messages[-1] = ToolResultMessage("c1", "get_leave_balance", "leave " * 3100)
    client.chat(purpose="t", system="You are the triage agent", messages=messages, tools=[])


def test_budget_is_counted_with_the_prompt_tokenizer(monkeypatch):
    """The client must count with the LLM's tokenizer, not the chunk one."""
    from app.llm import tokens

    class Doubling:
        spec = "test:double"

        def count(self, text):
            return 2 * tokens.load_counter(tokens.DEFAULT_SPEC).count(text)

    monkeypatch.setattr(tokens, "_prompt", Doubling())
    blocks = ["leave " * 1600]  # ~1,600 real tokens: within 3,000, but 3,200 as this LLM counts them
    assert count_prompt_tokens(blocks[0]) > 3000 >= count_chunk_tokens(blocks[0])
    client, provider = make_client(ScriptedAgents({}))
    with pytest.raises(CorpusBudgetExceeded):
        client.complete_json(purpose="t", system="s", user="u", schema={}, corpus_blocks=blocks)
    assert provider.calls == []


def test_selection_stays_within_budget_on_large_corpus(conn):
    """Many relevant chunks: retrieval must stop adding sources before the budget."""
    docs, chunks = {}, []
    for i in range(80):
        meta = DocMeta(f"D{i}", f"d{i}.md", f"Doc {i}", "policy", ("GLOBAL",), date(2025, 1, 1), "all")
        docs[meta.doc_id] = meta
        text = "## Sick leave\n" + ("Employees receive 12 days of paid sick leave each year. " * 12)
        chunks.append(Chunk(f"D{i}#0", meta.doc_id, "Sick leave", "Sick leave", text, None, count_chunk_tokens(text)))
    titles = {d: m.title for d, m in docs.items()}
    backend = FakeSearchBackend()
    backend.sync(index_docs(chunks, titles))
    kb = KnowledgeBase(docs=docs, chunks=chunks, retriever=Retriever(chunks, titles, backend),
                       holidays_by_doc={}, report=IngestionReport())
    engine = RagEngine(kb, None, 3000)
    sources = engine.select_sources(employee(conn, "E201"), ["sick leave days"], date(2026, 10, 16), True)
    assert sources
    assert corpus_token_count([s.render() for s in sources]) <= 3000


def test_every_call_in_a_chat_is_logged_and_within_budget(chat_factory, caplog):
    chat = chat_factory({"volunteer": policy("How many volunteer days do I get?")})
    caplog.set_level("INFO")
    chat.send("E201", "How many volunteer days do I get?")
    llm_logs = [r for r in caplog.records if getattr(r, "event", "") == "llm_call"]
    assert [r.purpose for r in llm_logs] == ["agent:triage", "agent:policy", "extract_claims", "agent:policy"]
    assert all(r.corpus_tokens <= 3000 for r in llm_logs)
    assert llm_logs[2].corpus_tokens > 0 and llm_logs[3].corpus_tokens > 0  # facts count as corpus
