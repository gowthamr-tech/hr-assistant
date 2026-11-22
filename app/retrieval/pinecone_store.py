"""Pinecone documents index: storage, keyword search, semantic search and reranking.

One schema-based ("documents") index holds every chunk. Its single text field is declared
with both integrated embedding and full-text search, so Pinecone embeds the text itself
(no embedding model runs in this process) and also scores it with BM25.

Each document is   {_id: chunk_id, chunk_text: <title, section path, chunk>, doc_id, content_hash}
`doc_id` and `content_hash` are undeclared, so Pinecone indexes them as filterable metadata.
Access control is a `doc_id $in [...]` filter on every search: a chunk from a document the
requester may not read is never a candidate.

Only the configured namespace is ever written to or deleted from, so an index can be shared.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

log = logging.getLogger(__name__)

TEXT_FIELD = "chunk_text"


@dataclass(frozen=True)
class IndexDoc:
    id: str
    doc_id: str
    text: str
    content_hash: str


class PineconeDocumentStore:
    name = "pinecone"
    FETCH_BATCH = 100
    UPSERT_BATCH = 50
    DELETE_BATCH = 1000
    MAX_FILTER_IDS = 10_000  # Pinecone's cap on `$in` values

    def __init__(self, *, api_key: str, index_name: str, namespace: str, cloud: str = "aws",
                 region: str = "us-east-1", embed_model: str = "llama-text-embed-v2",
                 rerank_model: str = "bge-reranker-v2-m3", timeout_s: float = 10.0, client=None) -> None:
        if not namespace:
            raise ValueError("PINECONE_NAMESPACE must not be empty")
        if client is None:
            from pinecone import Pinecone

            client = Pinecone(api_key=api_key, timeout=timeout_s)
        self._pc = client
        self.index_name = index_name
        self.namespace = namespace
        self._cloud = cloud
        self._region = region
        self._embed_model = embed_model
        self.rerank_model = rerank_model
        self._timeout_s = timeout_s
        self._index = None

    # ------------------------------------------------------------------ index lifecycle
    def open(self):
        if self._index is not None:
            return self._index
        if not self._pc.has_index(self.index_name):
            from pinecone.schema_builder import SchemaBuilder

            schema = (SchemaBuilder()
                      .add_string_field(TEXT_FIELD, embed={"model": self._embed_model},
                                        full_text_search={"language": "en", "stemming": True, "stop_words": True})
                      .build())
            log.info("creating Pinecone documents index", extra={
                "index": self.index_name, "embed_model": self._embed_model, "cloud": self._cloud,
                "region": self._region})
            self._pc.indexes.create(name=self.index_name, schema=schema, timeout=300,
                                    deployment={"deployment_type": "managed", "cloud": self._cloud,
                                                "region": self._region})
        desc = self._pc.describe_index(self.index_name)
        fields = getattr(getattr(desc, "schema", None), "fields", None) or {}
        if TEXT_FIELD not in fields:
            raise ValueError(f"Pinecone index {self.index_name!r} exists but has no {TEXT_FIELD!r} text field, so "
                             "it was not created by this service. Set PINECONE_INDEX to a new name and it will be "
                             "created with the right schema")
        self._index = self._pc.Index(host=desc.host)
        return self._index

    # ------------------------------------------------------------------ write
    def sync(self, docs: list[IndexDoc]) -> dict[str, int]:
        """Make the namespace hold exactly `docs`. Unchanged documents (same content hash) are
        not re-sent, so a restart with an unchanged corpus costs no embedding."""
        ns, store = self.namespace, self.open().documents
        current = {d.id: d for d in docs}
        existing = [entry.id for entry in store.list(namespace=ns)]
        known = [i for i in existing if i in current]
        hashes: dict[str, Optional[str]] = {}
        for i in range(0, len(known), self.FETCH_BATCH):
            got = store.fetch(namespace=ns, ids=known[i:i + self.FETCH_BATCH], include_fields=["content_hash"])
            hashes.update({k: v.get("content_hash") for k, v in got.documents.items()})

        changed = [d for d in docs if hashes.get(d.id) != d.content_hash]
        if changed:
            result = store.batch_upsert(
                namespace=ns, batch_size=self.UPSERT_BATCH, show_progress=False,
                documents=[{"_id": d.id, TEXT_FIELD: d.text, "doc_id": d.doc_id, "content_hash": d.content_hash}
                           for d in changed])
            if result.has_errors:
                raise RuntimeError(f"Pinecone upsert failed for {result.failed_item_count} of {len(changed)} "
                                   f"documents: {result.errors[0]}")
        stale = [i for i in existing if i not in current]
        for i in range(0, len(stale), self.DELETE_BATCH):
            store.delete(namespace=ns, ids=stale[i:i + self.DELETE_BATCH])
        stats = {"documents": len(docs), "upserted": len(changed), "deleted": len(stale)}
        log.info("Pinecone namespace synced", extra={"index": self.index_name, "namespace": ns, **stats})
        return stats

    # ------------------------------------------------------------------ read
    def _search(self, clause, allowed_doc_ids: set[str], top_k: int) -> list[tuple[str, float]]:
        if not allowed_doc_ids:
            return []
        if len(allowed_doc_ids) > self.MAX_FILTER_IDS:
            raise ValueError(f"{len(allowed_doc_ids)} allowed documents exceeds Pinecone's $in filter limit")
        res = self.open().documents.search(namespace=self.namespace, score_by=[clause], top_k=top_k,
                                           filter={"doc_id": {"$in": sorted(allowed_doc_ids)}},
                                           timeout=self._timeout_s)
        return [(m.id, float(m.score)) for m in res.matches]

    def search_text(self, query: str, allowed_doc_ids: set[str], top_k: int) -> list[tuple[str, float]]:
        """BM25 keyword relevance (stemmed, stop words removed)."""
        from pinecone import TextQuery

        return self._search(TextQuery(query=query, fields=[TEXT_FIELD]), allowed_doc_ids, top_k)

    def search_semantic(self, query: str, allowed_doc_ids: set[str], top_k: int) -> list[tuple[str, float]]:
        """Dense similarity; Pinecone embeds the query with the index's model."""
        from pinecone import EmbedQuery

        return self._search(EmbedQuery(query=query, field=TEXT_FIELD), allowed_doc_ids, top_k)

    def rerank(self, query: str, texts: list[str], top_n: int) -> Optional[list[tuple[int, float]]]:
        """(position in `texts`, relevance) best first, or None when reranking is turned off."""
        if not self.rerank_model or not texts:
            return None
        res = self._pc.inference.rerank(model=self.rerank_model, query=query, documents=texts,
                                        top_n=min(top_n, len(texts)), return_documents=False)
        return [(d.index, float(d.score)) for d in res.data]
