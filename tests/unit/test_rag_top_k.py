"""RagEngine top-k: the rank cut keeps the reranker's best k chunks, applied before the diversity reorder."""
from datetime import date

import pytest

from app.ingestion.models import Chunk, DocMeta
from app.ingestion.pipeline import IngestionReport, KnowledgeBase
from app.orchestration.rag import RagEngine
from app.retrieval.retriever import ScoredChunk
from tests.conftest import employee

DOCS = {d: DocMeta(d, f"{d}.md", f"Doc {d}", "policy", ("GLOBAL",), date(2025, 1, 1), "all") for d in "ABC"}
# Reranked order: three chunks of A first, then the best chunk of B and C.
ORDER = ["A#0", "A#1", "A#2", "B#0", "C#0"]


class RankedRetriever:
    """Returns ORDER as the reranked list, whatever the query."""

    def __init__(self, chunks: dict[str, Chunk]) -> None:
        self.chunks = chunks

    def search(self, queries, allowed, limit=40, question=None):
        return [ScoredChunk(self.chunks[cid], 1.0 - i / 10, 0.0, 0.0, rerank=1.0 - i / 10)
                for i, cid in enumerate(ORDER) if self.chunks[cid].doc_id in allowed]


@pytest.fixture
def kb():
    chunks = {cid: Chunk(cid, cid[0], "Leave", "Leave", f"Passage {cid} about leave.", None, 6) for cid in ORDER}
    return KnowledgeBase(docs=DOCS, chunks=list(chunks.values()), retriever=RankedRetriever(chunks),
                         holidays_by_doc={}, report=IngestionReport())


def _sent(kb, conn, top_k):
    sources = RagEngine(kb, None, 3000, top_k=top_k).select_sources(
        employee(conn, "E201"), ["leave"], date(2026, 10, 16), True)
    return {s.chunk.chunk_id for s in sources}


def test_no_cut_sends_every_ranked_chunk(kb, conn):
    assert _sent(kb, conn, 0) == set(ORDER)


def test_cut_keeps_the_best_k_by_rank(kb, conn):
    # Cut before diversity: the top 3 are all from A. Cutting after the diversity reorder would
    # have sent A#0, B#0 and C#0 (one per document), i.e. two weaker chunks.
    assert _sent(kb, conn, 3) == {"A#0", "A#1", "A#2"}
    assert _sent(kb, conn, 4) == {"A#0", "A#1", "A#2", "B#0"}


def test_k_larger_than_the_list_changes_nothing(kb, conn):
    assert _sent(kb, conn, 50) == set(ORDER)


def test_negative_k_is_refused(kb):
    with pytest.raises(ValueError):
        RagEngine(kb, None, 3000, top_k=-1)


def test_setting_is_read_from_env(monkeypatch):
    from app.config import load_settings
    monkeypatch.delenv("APP_ENV", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("RETRIEVAL_TOP_K", "5")
    assert load_settings().retrieval_top_k == 5
    monkeypatch.setenv("RETRIEVAL_TOP_K", "-1")
    with pytest.raises(ValueError):
        load_settings()
    monkeypatch.delenv("RETRIEVAL_TOP_K")
    assert load_settings().retrieval_top_k == 0
