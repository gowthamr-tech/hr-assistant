"""Retriever: fusion of keyword + semantic hits, access control, reranking, graceful degradation."""
from app.ingestion.models import Chunk
from app.retrieval.retriever import Retriever, index_docs, index_text
from tests.fake_search import FakeSearchBackend

TEXTS = {"A": "sick leave sick leave paid", "B": "parental leave weeks", "C": "travel expense claims",
         "R": "sick leave executive secret"}


def _setup(**backend_kw):
    chunks = [Chunk(f"{d}#0", d, "H", "H", t, None, 5, section_path="Policy > H") for d, t in TEXTS.items()]
    titles = {d: f"Doc {d}" for d in TEXTS}
    backend = FakeSearchBackend(**backend_kw)
    backend.sync(index_docs(chunks, titles))
    return Retriever(chunks, titles, backend), backend


def test_index_text_carries_title_and_path():
    c = Chunk("X#0", "X", "H", "H", "## H\nbody", None, 3, section_path="Top > H")
    assert index_text(c, "Title") == "Title | Top > H\n## H\nbody"
    assert index_text(Chunk("Y#0", "Y", None, "Y", "body", None, 1), "Title") == "Title\nbody"


def test_keyword_search_ranks_and_filters():
    r, backend = _setup()
    hits = r.search(["sick leave"], {"A", "B", "C"})
    assert hits[0].chunk.doc_id == "A"
    assert all(h.chunk.doc_id != "R" for h in hits)
    assert {c[0] for c in backend.calls} == {"text", "semantic"}
    assert all(c[2] == frozenset({"A", "B", "C"}) for c in backend.calls)


def test_semantic_hits_fused_and_restricted_ones_dropped():
    # the fake semantic search ignores the filter and returns the restricted chunk first
    r, _ = _setup(semantic={"time off when ill": [("R#0", 0.91), ("A#0", 0.88), ("GONE#9", 0.87)]})
    hits = r.search(["time off when ill"], {"A", "B", "C"})
    assert [h.chunk.chunk_id for h in hits] == ["A#0"]
    assert hits[0].dense == 0.88 and hits[0].lexical == 0.0


def test_rerank_reorders_and_applies_floor():
    r, backend = _setup(rerank_scores={"parental": 0.9, "sick": 0.4})
    r.rerank_min_score = 0.1
    hits = r.search(["leave"], {"A", "B", "C"}, question="How long is parental leave?")
    assert [h.chunk.doc_id for h in hits] == ["B", "A"]
    assert hits[0].rerank == 0.9
    assert ("rerank", "How long is parental leave?", 2) in backend.calls


def test_failures_degrade_instead_of_raising():
    r, backend = _setup(rerank_scores={})

    def boom(*a, **k):
        raise ConnectionError("pinecone down")

    backend.search_semantic = boom
    backend.rerank = boom
    hits = r.search(["travel expense"], {"A", "B", "C"})
    assert hits[0].chunk.doc_id == "C"


def test_no_backend_or_no_access_returns_nothing():
    r, _ = _setup()
    assert r.search(["sick"], set()) == []
    assert Retriever(r.chunks, {}, None).search(["sick"], {"A"}) == []
