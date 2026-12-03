"""Deterministic scoring for the evaluation harness: no LLM, no network.

A golden case (eval/golden.jsonl) says what a correct turn looks like for one employee:
which documents retrieval should surface, which passages (evidence) prove the answer, which
the answer must and must not cite, which values the answer must contain, and which route it
should take. These checks are exact,
cheap and repeatable; eval/ragas_score.py adds the LLM-judged metrics on top.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from statistics import mean
from typing import Optional

ROUTES = {"rag", "hybrid", "tool", "refuse", "clarify", "no_answer"}
NOT_ANSWERED = {"refuse", "no_answer"}


@dataclass
class Case:
    id: str
    category: str
    employee: str
    question: str
    reference: str
    expect_route: list[str] = field(default_factory=list)        # empty: any route is fine
    relevant_docs: list[str] = field(default_factory=list)       # retrieval must surface all of these
    must_cite: list[list[str]] = field(default_factory=list)     # per group: cite at least one doc
    must_not_cite: list[str] = field(default_factory=list)       # superseded or outranked documents
    must_include: list[list[str]] = field(default_factory=list)  # per group: one regex must match
    must_not_include: list[str] = field(default_factory=list)    # regexes that must never match
    reference_date: str = ""                                     # YYYY-MM-DD: a question about the past
    notes: str = ""
    evidence: list[list[str]] = field(default_factory=list)      # per group: one regex must match a chunk
    reviewed: bool = True                                        # False: drafted, awaiting human review

    @property
    def answerable(self) -> bool:
        return not (self.expect_route and set(self.expect_route) <= NOT_ANSWERED)

    @classmethod
    def from_dict(cls, raw: dict) -> "Case":
        known = {f.name for f in fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"case {raw.get('id')!r}: unknown keys {sorted(unknown)}")
        case = cls(**raw)
        bad_routes = set(case.expect_route) - ROUTES
        if bad_routes:
            raise ValueError(f"case {case.id!r}: unknown routes {sorted(bad_routes)}")
        for group in case.must_cite + case.must_include + case.evidence:
            if not group:
                raise ValueError(f"case {case.id!r}: empty must_cite/must_include/evidence group")
        for pattern in [p for g in case.must_include + case.evidence for p in g] + case.must_not_include:
            re.compile(pattern)  # fail at load time, not halfway through a paid run
        return case


def load_cases(path: str | Path) -> list[Case]:
    cases, seen = [], set()
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("//"):
            continue
        try:
            case = Case.from_dict(json.loads(line))
        except (json.JSONDecodeError, TypeError, ValueError, re.error) as exc:
            raise ValueError(f"{path}:{n}: {exc}") from exc
        if case.id in seen:
            raise ValueError(f"{path}:{n}: duplicate id {case.id!r}")
        seen.add(case.id)
        cases.append(case)
    return cases


def _matches(pattern: str, text: str) -> bool:
    return re.search(pattern, text, flags=re.IGNORECASE) is not None


K_VALUES = (1, 3, 5, 10)


def recall_at_k(ranked_docs: list[str], relevant: set[str], k: int) -> float:
    return len(relevant & set(ranked_docs[:k])) / len(relevant)


def ndcg_at_k(ranked_docs: list[str], relevant: set[str], k: int = 10) -> float:
    """Binary-relevance nDCG over the de-duplicated document ranking."""
    dcg = sum(1.0 / math.log2(i + 1) for i, d in enumerate(ranked_docs[:k], start=1) if d in relevant)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


def _evidence_hits(groups: list[list[str]], text: str) -> list[bool]:
    return [any(_matches(p, text) for p in g) for g in groups]


def score_retrieval(case: Case, ranked_doc_ids: list[str], selected_doc_ids: list[str],
                    forbidden_doc_ids: set[str], ranked_texts: Optional[list[str]] = None,
                    selected_texts: Optional[list[str]] = None) -> dict:
    """ranked_doc_ids: the retriever's output order (one entry per chunk); selected_doc_ids: the
    documents of the chunks actually sent to the LLM; forbidden_doc_ids: documents this employee
    may not read or that are not for their region (any hit is an access leak).
    ranked_texts / selected_texts: the same chunks' text, for the passage-level (evidence) metrics.

    Document metrics say whether the right document came back; evidence metrics say whether the
    passage that proves the answer did, which is what chunking changes move."""
    relevant = set(case.relevant_docs)
    selected = set(selected_doc_ids)
    ranked_docs = list(dict.fromkeys(ranked_doc_ids))
    first = next((i for i, d in enumerate(ranked_docs, start=1) if d in relevant), None)
    leaked = sorted((set(ranked_docs) | selected) & forbidden_doc_ids)
    out = {
        "recall": len(relevant & selected) / len(relevant) if relevant else None,
        "missing_docs": sorted(relevant - selected),
        "mrr": (1.0 / first if first else 0.0) if relevant else None,
        "recall_at": {str(k): recall_at_k(ranked_docs, relevant, k) for k in K_VALUES} if relevant else None,
        "ndcg_10": ndcg_at_k(ranked_docs, relevant) if relevant else None,
        "sources_selected": len(selected_doc_ids),
        # share of the chunks sent that come from a relevant document; None when there is nothing
        # to judge (no relevant docs, or nothing sent: recall already counts that as a miss)
        "context_precision": (sum(1 for d in selected_doc_ids if d in relevant) / len(selected_doc_ids)
                              if relevant and selected_doc_ids else None),
        "leaked_docs": leaked,
        "evidence_recall": None, "evidence_mrr": None, "missing_evidence": [],
    }
    if case.evidence and ranked_texts is not None and selected_texts is not None:
        found = [False] * len(case.evidence)
        for text in selected_texts:
            found = [f or h for f, h in zip(found, _evidence_hits(case.evidence, text), strict=True)]
        out["evidence_recall"] = sum(found) / len(found)
        out["missing_evidence"] = [g for g, f in zip(case.evidence, found, strict=True) if not f]
        rank = next((i for i, t in enumerate(ranked_texts, start=1) if any(_evidence_hits(case.evidence, t))), None)
        out["evidence_mrr"] = 1.0 / rank if rank else 0.0
    out["passed"] = not leaked and (out["recall"] is None or out["recall"] == 1.0)
    return out


def score_answer(case: Case, answer: str, route: str, cited_doc_ids: list[str]) -> dict:
    cited = set(cited_doc_ids)
    missing_values = [g for g in case.must_include if not any(_matches(p, answer) for p in g)]
    forbidden_values = [p for p in case.must_not_include if _matches(p, answer)]
    missing_cites = [g for g in case.must_cite if not cited & set(g)]
    bad_cites = sorted(cited & set(case.must_not_cite))
    out = {
        "route_ok": route in case.expect_route if case.expect_route else None,
        "missing_values": missing_values,
        "forbidden_values": forbidden_values,
        "missing_cites": missing_cites,
        "bad_cites": bad_cites,
    }
    out["passed"] = (out["route_ok"] is not False and not missing_values and not forbidden_values
                     and not missing_cites and not bad_cites)
    return out


def _avg(values: list[Optional[float]]) -> Optional[float]:
    vals = [v for v in values if v is not None]
    return round(mean(vals), 3) if vals else None


def _percentile(values: list[float], q: float) -> Optional[float]:
    """Nearest-rank percentile (q in 0-100)."""
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return None
    return vals[max(0, math.ceil(q / 100 * len(vals)) - 1)]


def _rate(flags: list[Optional[bool]]) -> Optional[float]:
    vals = [bool(f) for f in flags if f is not None]
    return round(sum(vals) / len(vals), 3) if vals else None


def summarise(records: list[dict]) -> dict:
    """records: one dict per case with keys case, retrieval, answer (None in retrieval mode), error."""
    ret = [r["retrieval"] for r in records if r.get("retrieval")]
    ans = [r["answer_score"] for r in records if r.get("answer_score")]
    summary = {
        "cases": len(records),
        "errors": sum(1 for r in records if r.get("error")),
        "passed": sum(1 for r in records if r.get("passed")),
        "pass_rate": _rate([r.get("passed") for r in records]),
        "retrieval": {
            "recall": _avg([r["recall"] for r in ret]),
            "mrr": _avg([r["mrr"] for r in ret]),
            "full_recall_rate": _rate([None if r["recall"] is None else r["recall"] == 1.0 for r in ret]),
            "recall_at": {str(k): _avg([(r.get("recall_at") or {}).get(str(k)) for r in ret]) for k in K_VALUES},
            "ndcg_10": _avg([r.get("ndcg_10") for r in ret]),
            "evidence_recall": _avg([r.get("evidence_recall") for r in ret]),
            "evidence_mrr": _avg([r.get("evidence_mrr") for r in ret]),
            "evidence_cases": sum(1 for r in ret if r.get("evidence_recall") is not None),
            "context_precision": _avg([r.get("context_precision") for r in ret]),
            "access_leaks": sum(1 for r in ret if r["leaked_docs"]),
        },
        "unreviewed_cases": sum(1 for r in records if not r["case"].get("reviewed", True)),
    }
    sent = [r["tokens_sent"] for r in records if r.get("tokens_sent") is not None]
    if sent:
        summary["tokens_sent"] = {"mean": round(mean(sent)), "p95": _percentile(sent, 95), "max": max(sent)}
    # Cases with no relevant document (no_answer, access refusals, injections): everything sent is noise
    # that invites the LLM to answer anyway. Ideally 0.
    noise = [r["tokens_sent"] for r in records
             if not r["case"].get("relevant_docs") and r.get("tokens_sent") is not None]
    if noise:
        summary["noise_tokens"] = {"cases": len(noise), "mean": round(mean(noise)), "max": max(noise),
                                   "cases_with_noise": sum(1 for n in noise if n)}
    latencies = [r["latency_s"] for r in records if r.get("latency_s") is not None]
    if latencies:
        summary["latency_s"] = {"mean": _avg(latencies), "p50": _percentile(latencies, 50),
                                "p95": _percentile(latencies, 95), "max": max(latencies)}
    if ans:
        summary["answer"] = {
            "route_accuracy": _rate([a["route_ok"] for a in ans]),
            "value_accuracy": _rate([not a["missing_values"] for a in ans]),
            "citation_accuracy": _rate([not a["missing_cites"] for a in ans]),
            "stale_citation_cases": sum(1 for a in ans if a["bad_cites"]),
            "forbidden_content_cases": sum(1 for a in ans if a["forbidden_values"]),
        }
    by_cat: dict[str, list[dict]] = {}
    for r in records:
        by_cat.setdefault(r["case"]["category"], []).append(r)
    summary["by_category"] = {c: {"cases": len(rs), "pass_rate": _rate([r.get("passed") for r in rs])}
                              for c, rs in sorted(by_cat.items())}
    return summary


def case_dict(case: Case) -> dict:
    return asdict(case)
