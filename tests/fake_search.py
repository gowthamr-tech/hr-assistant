"""In-process stand-in for the Pinecone documents index, so tests need no network or API key.

It records what was synced and emulates the server's keyword search with BM25 (stemmed, stop
words removed) over the indexed text, honouring the doc_id filter like Pinecone does. Semantic
search returns nothing by default and reranking is off, so ranking is deterministic.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Optional

from app.retrieval.pinecone_store import IndexDoc

_STOP = set("""a an the and or of to in on for is are was were be been do does did i me my we our you your
it its this that these those what which who whom how when where why can could should would will shall may might
must with by from at as about into than then there here have has had get gets got am any some""".split())


def _stem(tok: str) -> str:
    for suf in ("ings", "ing", "ied", "ies", "ed", "es", "s"):
        if tok.endswith(suf) and len(tok) - len(suf) >= 3:
            base = tok[: -len(suf)]
            return base + "y" if suf in ("ied", "ies") else base
    return tok


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in re.findall(r"[a-z0-9]+", (text or "").lower()) if t not in _STOP]


class FakeSearchBackend:
    name = "fake"
    K1, B = 1.4, 0.75

    def __init__(self, semantic: Optional[dict[str, list[tuple[str, float]]]] = None,
                 rerank_scores: Optional[dict[str, float]] = None) -> None:
        self.docs: dict[str, IndexDoc] = {}
        self.semantic = semantic or {}            # query -> canned (id, score) hits
        self.rerank_scores = rerank_scores        # chunk text substring -> score; None = reranking off
        self.calls: list[tuple] = []

    def sync(self, docs: list[IndexDoc]) -> dict[str, int]:
        self.docs = {d.id: d for d in docs}
        self._tf = {d.id: Counter(tokenize(d.text)) for d in docs}
        return {"documents": len(docs), "upserted": len(docs), "deleted": 0}

    def search_text(self, query: str, allowed_doc_ids: set[str], top_k: int) -> list[tuple[str, float]]:
        self.calls.append(("text", query, frozenset(allowed_doc_ids)))
        ids = [i for i, d in self.docs.items() if d.doc_id in allowed_doc_ids]
        if not ids:
            return []
        df: Counter = Counter()
        for i in ids:
            df.update(self._tf[i].keys())
        n = len(ids)
        avg = sum(sum(self._tf[i].values()) for i in ids) / n or 1.0
        qt = tokenize(query)
        scored = []
        for i in ids:
            tf, dl = self._tf[i], sum(self._tf[i].values())
            s = 0.0
            for t in qt:
                f = tf.get(t, 0)
                if f:
                    idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                    s += idf * f * (self.K1 + 1) / (f + self.K1 * (1 - self.B + self.B * dl / avg))
            if s > 0:
                scored.append((i, s))
        scored.sort(key=lambda x: (-x[1], x[0]))
        return scored[:top_k]

    def search_semantic(self, query: str, allowed_doc_ids: set[str], top_k: int) -> list[tuple[str, float]]:
        self.calls.append(("semantic", query, frozenset(allowed_doc_ids)))
        # Deliberately ignores the filter, so tests can check the retriever's own access check.
        return self.semantic.get(query, [])[:top_k]

    def rerank(self, query: str, texts: list[str], top_n: int) -> Optional[list[tuple[int, float]]]:
        if self.rerank_scores is None:
            return None
        self.calls.append(("rerank", query, len(texts)))
        scored = [(i, next((v for k, v in self.rerank_scores.items() if k in t), 0.0)) for i, t in enumerate(texts)]
        scored.sort(key=lambda x: -x[1])
        return scored[:top_n]
