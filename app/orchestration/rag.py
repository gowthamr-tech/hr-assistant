"""Document facts: retrieve -> extract claims (LLM) -> precedence (code).

The policy agent calls this through its search_policy tool and writes the answer itself.

Restricted documents are excluded before retrieval scoring, so their text can
never reach either LLM call. Each call's corpus text is kept under the budget
here, and the LLM client re-checks the count before sending.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date
from typing import Optional

from app.db.repositories import Employee
from app.ingestion.models import Chunk, DocMeta
from app.ingestion.pipeline import KnowledgeBase
from app.llm import prompts
from app.llm.client import LLMClient, LLMError, corpus_token_count
from app.policy.eligibility import eligible_docs, upcoming_docs
from app.policy.precedence import Claim, find_upcoming, resolve_all

log = logging.getLogger(__name__)

REGION_NAMES = {"IN": "India", "US": "United States", "DE": "Germany"}
MAX_CHUNKS = 24  # the 3,000-token budget is the real limit; this only caps noise
MAX_CHUNKS_PER_DOC = 3


@dataclass
class Source:
    label: str
    chunk: Chunk
    doc: DocMeta

    def render(self) -> str:
        return f"[{self.label}] {self.doc.title} | {self.chunk.locator}\n{self.chunk.text}"


@dataclass
class Fact:
    fact_id: str
    rule: str
    status: str  # "current" | "conflict" | "upcoming"
    claims: list[Claim]

    def to_prompt(self) -> dict:
        entries = [{"value": c.value, "statement": c.statement, "document": c.doc.title,
                    "effective_date": c.doc.effective_date.isoformat()} for c in self.claims]
        return {"id": self.fact_id, "rule": self.rule, "status": self.status, "sources": entries}

    def citations(self) -> list[tuple[str, str]]:
        return [(c.doc.doc_id, c.locator) for c in self.claims]


@dataclass
class FactSet:
    facts: list[Fact] = field(default_factory=list)
    unanswered: str = ""
    sources_used: int = 0
    corpus_tokens: int = 0

    @property
    def empty(self) -> bool:
        return not self.facts


class RagEngine:
    def __init__(self, kb: KnowledgeBase, llm: Optional[LLMClient], max_corpus_tokens: int,
                 top_k: int = 0) -> None:
        if top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {top_k}")
        self.kb = kb
        self.llm = llm
        self.max_corpus_tokens = max_corpus_tokens
        self.top_k = top_k  # 0: no rank cut, only the score floor and the budget limit the sources

    # ------------------------------------------------------------------ retrieval
    def select_sources(self, requester: Employee, queries: list[str], reference_date: date,
                       include_future: bool, question: Optional[str] = None) -> list[Source]:
        docs = list(self.kb.docs.values())
        allowed = {d.doc_id for d in eligible_docs(docs, requester, reference_date)}
        if include_future:
            allowed |= {d.doc_id for d in upcoming_docs(docs, requester, reference_date)}
        ranked = self.kb.retriever.search(queries, allowed, question=question)
        if self.top_k:
            # Cut by rank before the diversity reorder below: the reranker decides which chunks
            # are sent, diversity only their order. Cutting after it would send the best chunk of
            # k different documents, which with a low floor is mostly noise.
            ranked = ranked[:self.top_k]

        # Diversity first: the best chunk of each document, then further chunks by score.
        # Precedence only works if competing documents are all in front of the extractor.
        firsts, rest, seen = [], [], set()
        for sc in ranked:
            (rest if sc.chunk.doc_id in seen else firsts).append(sc)
            seen.add(sc.chunk.doc_id)
        ordered = firsts + rest

        chosen: list[Source] = []
        per_doc: dict[str, int] = {}
        for sc in ordered:
            if len(chosen) >= MAX_CHUNKS:
                break
            doc_id = sc.chunk.doc_id
            if doc_id not in allowed or per_doc.get(doc_id, 0) >= MAX_CHUNKS_PER_DOC:
                continue
            candidate = Source(label="", chunk=sc.chunk, doc=self.kb.docs[doc_id])
            trial = chosen + [candidate]
            self._relabel(trial)
            if corpus_token_count([s.render() for s in trial]) > self.max_corpus_tokens:
                continue  # skip this one, a smaller chunk further down may still fit
            chosen = trial
            per_doc[doc_id] = per_doc.get(doc_id, 0) + 1
        # Restore document order so related passages read naturally; labels follow.
        chosen.sort(key=lambda s: (s.doc.doc_id, s.chunk.chunk_id))
        self._relabel(chosen)
        return chosen

    @staticmethod
    def _relabel(sources: list[Source]) -> None:
        for i, s in enumerate(sources, start=1):
            s.label = f"S{i}"

    # ------------------------------------------------------------------ facts
    def gather_facts(self, *, question: str, queries: list[str], requester: Employee, reference_date: date,
                     today: date, deadline: Optional[float], request_id: str) -> FactSet:
        historical = reference_date < today
        sources = self.select_sources(requester, queries, reference_date, include_future=not historical,
                                      question=question)
        if not sources:
            return FactSet()
        blocks = [s.render() for s in sources]
        if self.llm is None:
            raise LLMError("no LLM configured")
        user = (
            f"EMPLOYEE REGION: {requester.region} ({REGION_NAMES.get(requester.region, requester.region)})\n"
            f"EMPLOYEE LEVEL: {requester.level}\n"
            f"QUESTION: {question}\n"
            "Excerpts are labelled [S1], [S2], ... below."
        )
        out = self.llm.complete_json(purpose="extract_claims", system=prompts.EXTRACT_SYSTEM, user=user,
                                     schema=prompts.EXTRACT_SCHEMA, corpus_blocks=blocks, deadline=deadline,
                                     request_id=request_id, max_tokens=8000)
        by_label = {s.label: s for s in sources}
        current, future = [], []
        for raw in out.get("claims") or []:
            src = by_label.get(str(raw.get("source", "")).strip().strip("[]"))
            rule = str(raw.get("rule", "")).strip().lower()
            value = str(raw.get("value", "")).strip()
            if src is None or not rule or not value:
                continue  # unknown label: never attribute a claim to a document we did not send
            claim = Claim(rule=rule, value=value, statement=str(raw.get("statement", "")).strip(),
                          doc=src.doc, locator=src.chunk.locator, source_label=src.label)
            (future if src.doc.effective_date > reference_date else current).append(claim)

        facts: list[Fact] = []
        for res in resolve_all(current):
            facts.append(Fact(fact_id="", rule=res.rule, status="conflict" if res.conflict else "current",
                              claims=_dedupe(res.winners)))
            log.info("precedence resolved", extra={
                "request_id": request_id, "rule": res.rule, "winners": sorted({c.doc.doc_id for c in res.winners}),
                "losers": sorted({c.doc.doc_id for c in res.losers}), "decided_by": res.decided_by,
                "conflict": res.conflict})
        if not historical:
            for up in find_upcoming(current, future):
                facts.append(Fact(fact_id="", rule=up.rule, status="upcoming", claims=[up.claim]))
        for i, f in enumerate(facts, start=1):
            f.fact_id = f"F{i}"
        return FactSet(facts=facts, unanswered=str(out.get("unanswered") or "").strip(),
                       sources_used=len(sources), corpus_tokens=corpus_token_count(blocks))


def _dedupe(claims: list[Claim]) -> list[Claim]:
    seen, out = set(), []
    for c in claims:
        key = (c.doc.doc_id, c.value.lower())
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def citations(facts: list[Fact]) -> list[dict]:
    seen, out = set(), []
    for f in facts:
        for doc_id, locator in f.citations():
            if (doc_id, locator) not in seen:
                seen.add((doc_id, locator))
                out.append({"doc_id": doc_id, "locator": locator})
    return out
