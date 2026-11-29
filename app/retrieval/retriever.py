"""Retrieval over the search backend (Pinecone in production).

For every query phrasing, run a keyword (BM25) search and a semantic search, both filtered
to the requester's allowed documents. Fuse all ranked lists with reciprocal rank fusion,
drop weak matches, then let a cross-encoder reranker order the survivors against the
user's question.

Access control happens before scoring (the backend filters on doc_id) and again here:
a result whose document is not in `allowed_doc_ids` is discarded whatever the backend says.
"""
from __future__ import annotations

import hashlib
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Iterable, Optional, Protocol

from app.ingestion.models import Chunk
from app.retrieval.pinecone_store import IndexDoc

log = logging.getLogger(__name__)


class SearchBackend(Protocol):
    name: str

    def sync(self, docs: list[IndexDoc]) -> dict[str, int]: ...

    def search_text(self, query: str, allowed_doc_ids: set[str], top_k: int) -> list[tuple[str, float]]: ...

    def search_semantic(self, query: str, allowed_doc_ids: set[str], top_k: int) -> list[tuple[str, float]]: ...

    def rerank(self, query: str, texts: list[str], top_n: int) -> Optional[list[tuple[int, float]]]: ...


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float
    lexical: float
    dense: float
    rerank: Optional[float] = None


def index_text(chunk: Chunk, title: str) -> str:
    """What gets embedded and keyword-indexed: document title and heading path give a chunk
    the context its body alone may lack."""
    context = f"{title} | {chunk.section_path}" if chunk.section_path else title
    return f"{context}\n{chunk.text}"


def index_docs(chunks: list[Chunk], titles: dict[str, str]) -> list[IndexDoc]:
    docs = []
    for c in chunks:
        text = index_text(c, titles.get(c.doc_id, ""))
        docs.append(IndexDoc(c.chunk_id, c.doc_id, text, hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]))
    return docs


class Retriever:
    CANDIDATES = 40          # per search call
    RRF_K = 60
    LEXICAL_RATIO = 0.3      # keep keyword hits scoring at least this share of the best one
    DENSE_MARGIN = 0.12      # keep semantic hits within this of the best similarity
    RERANK_CANDIDATES = 30
    MAX_WORKERS = 8

    def __init__(self, chunks: list[Chunk], titles: dict[str, str], backend: Optional[SearchBackend],
                 rerank_min_score: float = 0.0) -> None:
        self.chunks = chunks
        self.backend = backend
        self.rerank_min_score = rerank_min_score
        self._by_id = {c.chunk_id: c for c in chunks}
        self._text = {d.id: d.text for d in index_docs(chunks, titles)}

    @property
    def enabled(self) -> bool:
        return self.backend is not None

    def search(self, queries: Iterable[str], allowed_doc_ids: set[str], limit: int = 40,
               question: Optional[str] = None) -> list[ScoredChunk]:
        queries = list(dict.fromkeys(q.strip() for q in queries if q and q.strip()))
        if self.backend is None or not queries or not allowed_doc_ids:
            if self.backend is None:
                log.warning("retrieval skipped: no search backend configured (set PINECONE_API_KEY)")
            return []

        calls = [(kind, q) for q in queries for kind in ("text", "semantic")]
        with ThreadPoolExecutor(max_workers=min(self.MAX_WORKERS, len(calls))) as pool:
            results = list(pool.map(lambda call: self._run(call[0], call[1], allowed_doc_ids), calls))

        lexical: dict[str, float] = {}
        dense: dict[str, float] = {}
        fused: dict[str, float] = {}
        print("calls ===>> ",calls," results ===>> ",results)
        for (kind, _), hits in zip(calls, results, strict=True):
            best = lexical if kind == "text" else dense
            for rank, (cid, score) in enumerate(hits):
                chunk = self._by_id.get(cid)
                if chunk is None or chunk.doc_id not in allowed_doc_ids:
                    continue  # stale id from another corpus version, or a filter the backend ignored
                best[cid] = max(best.get(cid, float("-inf")), score)
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (self.RRF_K + rank)

        # Relative cut-offs: keep chunks reasonably close to the best match on either signal, so
        # passages that only share generic words ("days", "year") are not sent to the LLM.
        top_lex = max(lexical.values(), default=0.0)
        top_dense = max(dense.values(), default=0.0)
        kept = [cid for cid in fused
                if (lexical.get(cid, 0.0) > 0 and lexical[cid] >= self.LEXICAL_RATIO * top_lex)
                or (cid in dense and dense[cid] >= top_dense - self.DENSE_MARGIN)]
        kept.sort(key=lambda cid: (-fused[cid], cid))
        scored = [ScoredChunk(self._by_id[cid], fused[cid], lexical.get(cid, 0.0), dense.get(cid, 0.0))
                  for cid in kept]
        log.info("scored ===>> here ",scored)
        return self._rerank(question or queries[0], scored)[:limit]

    def _run(self, kind: str, query: str, allowed: set[str]) -> list[tuple[str, float]]:
        try:
            if kind == "text":
                return self.backend.search_text(query, allowed, self.CANDIDATES)
            return self.backend.search_semantic(query, allowed, self.CANDIDATES)
        except Exception:
            log.warning("search call failed; continuing with the other signals",
                        extra={"kind": kind, "backend": self.backend.name}, exc_info=True)
            return []

    def _rerank(self, query: str, scored: list[ScoredChunk]) -> list[ScoredChunk]:
        """Reorder the best fused candidates by cross-encoder relevance. Only reranked chunks are
        returned (30 is well beyond what fits the 3,000-token budget), so the score floor holds."""
        head = scored[:self.RERANK_CANDIDATES]
        if not head:
            return scored
        try:
            ranked = self.backend.rerank(query, [self._text[s.chunk.chunk_id] for s in head], len(head))
        except Exception:
            log.warning("rerank failed; keeping fused order", extra={"backend": self.backend.name}, exc_info=True)
            return scored
        if ranked is None:
            return scored
        out = []
        for pos, score in ranked:
            if score >= self.rerank_min_score:
                head[pos].rerank = score
                out.append(head[pos])
        return out
