"""PineconeDocumentStore against a fake Pinecone client (no network)."""
from types import SimpleNamespace

import pytest

from app.retrieval.pinecone_store import TEXT_FIELD, IndexDoc, PineconeDocumentStore


class FakeDocuments:
    def __init__(self, existing):
        self.store = dict(existing)  # id -> content_hash
        self.upserts, self.deletes, self.searches = [], [], []

    def list(self, *, namespace):
        return [SimpleNamespace(id=i) for i in sorted(self.store)]

    def fetch(self, *, namespace, ids, include_fields):
        return SimpleNamespace(documents={i: {"content_hash": self.store[i]} for i in ids if i in self.store})

    def batch_upsert(self, *, namespace, documents, **_):
        self.upserts.append((namespace, documents))
        self.store.update({d["_id"]: d["content_hash"] for d in documents})
        return SimpleNamespace(has_errors=False)

    def delete(self, *, namespace, ids):
        self.deletes.append((namespace, list(ids)))
        for i in ids:
            self.store.pop(i, None)

    def search(self, **kw):
        self.searches.append(kw)
        return SimpleNamespace(matches=[SimpleNamespace(id="A#0", score=1.5)])


class FakeClient:
    def __init__(self, exists=True, fields=(TEXT_FIELD,), existing=None):
        self.exists = exists
        self.fields = {f: {} for f in fields}
        self.docs = FakeDocuments(existing or {})
        self.created = None
        self.reranked = None
        self.indexes = SimpleNamespace(create=self._create)
        self.inference = SimpleNamespace(rerank=self._rerank)

    def _create(self, **kw):
        self.created = kw
        self.exists = True

    def _rerank(self, **kw):
        self.reranked = kw
        return SimpleNamespace(data=[SimpleNamespace(index=1, score=0.8), SimpleNamespace(index=0, score=0.2)])

    def has_index(self, name):
        return self.exists

    def describe_index(self, name):
        return SimpleNamespace(host="h.pinecone.io", schema=SimpleNamespace(fields=self.fields))

    def Index(self, host):  # noqa: N802 (SDK name)
        return SimpleNamespace(documents=self.docs)


def _store(client, **kw):
    return PineconeDocumentStore(api_key="k", index_name="idx", namespace="hr", client=client, **kw)


def _docs(*specs):
    return [IndexDoc(i, i.split("#")[0], f"text {i}", h) for i, h in specs]


def test_creates_documents_index_with_embed_and_full_text():
    client = FakeClient(exists=False)
    _store(client, embed_model="multilingual-e5-large", region="eu-west-1").sync(_docs(("A#0", "h1")))
    field = client.created["schema"]["fields"][TEXT_FIELD]
    assert field["embed"] == {"model": "multilingual-e5-large"}
    assert field["full_text_search"]["stemming"] is True
    assert client.created["deployment"]["region"] == "eu-west-1"


def test_refuses_index_without_our_text_field():
    with pytest.raises(ValueError, match="no 'chunk_text' text field"):
        _store(FakeClient(fields=("values",))).sync(_docs(("A#0", "h1")))


def test_sync_is_incremental():
    client = FakeClient(existing={"A#0": "same", "B#0": "old", "STALE#1": "x"})
    stats = _store(client).sync(_docs(("A#0", "same"), ("B#0", "new"), ("C#0", "c")))
    ns, sent = client.docs.upserts[0]
    assert ns == "hr" and [d["_id"] for d in sent] == ["B#0", "C#0"]   # unchanged A#0 not re-embedded
    assert sent[0] == {"_id": "B#0", TEXT_FIELD: "text B#0", "doc_id": "B", "content_hash": "new"}
    assert client.docs.deletes == [("hr", ["STALE#1"])]
    assert stats == {"documents": 3, "upserted": 2, "deleted": 1}


def test_unchanged_corpus_sends_nothing():
    client = FakeClient(existing={"A#0": "h"})
    _store(client).sync(_docs(("A#0", "h")))
    assert client.docs.upserts == [] and client.docs.deletes == []


def test_searches_filter_on_allowed_documents():
    client = FakeClient()
    store = _store(client)
    assert store.search_text("sick leave", {"B", "A"}, 7) == [("A#0", 1.5)]
    store.search_semantic("time off when ill", {"A"}, 5)
    text_q, sem_q = client.docs.searches
    assert text_q["filter"] == {"doc_id": {"$in": ["A", "B"]}} and text_q["top_k"] == 7
    assert text_q["namespace"] == "hr" and text_q["score_by"][0].fields == [TEXT_FIELD]
    assert sem_q["score_by"][0].field == TEXT_FIELD
    assert store.search_text("x", set(), 5) == []


def test_rerank_and_disabled_rerank():
    client = FakeClient()
    assert _store(client).rerank("q", ["a", "b"], 5) == [(1, 0.8), (0, 0.2)]
    assert client.reranked["model"] == "bge-reranker-v2-m3" and client.reranked["top_n"] == 2
    assert _store(FakeClient(), rerank_model="").rerank("q", ["a"], 5) is None


def test_empty_namespace_refused():
    with pytest.raises(ValueError):
        PineconeDocumentStore(api_key="k", index_name="i", namespace="", client=FakeClient())
