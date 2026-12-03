"""The evaluation harness's deterministic scoring, and the golden set's own consistency."""
import json
import re
from pathlib import Path

import pytest

from eval.scoring import Case, load_cases, ndcg_at_k, recall_at_k, score_answer, score_retrieval, summarise

ROOT = Path(__file__).resolve().parents[2]


def case(**kw) -> Case:
    base = dict(id="c", category="policy", employee="E1", question="q", reference="r")
    return Case.from_dict({**base, **kw})


def test_retrieval_recall_mrr_and_leaks():
    c = case(relevant_docs=["A", "B"])
    out = score_retrieval(c, ranked_doc_ids=["X", "A", "A", "B"], selected_doc_ids=["A"], forbidden_doc_ids={"X"})
    assert out["recall"] == 0.5
    assert out["missing_docs"] == ["B"]
    assert out["mrr"] == 0.5          # first relevant doc is the 2nd distinct document
    assert out["leaked_docs"] == ["X"]
    assert out["passed"] is False


def test_retrieval_without_relevant_docs_only_checks_leaks():
    out = score_retrieval(case(), ["A"], ["A"], forbidden_doc_ids=set())
    assert out["recall"] is None and out["mrr"] is None and out["passed"] is True


def test_answer_checks():
    c = case(expect_route=["rag"], must_include=[[r"\b12\b"], ["march"]], must_not_include=["salary band"],
             must_cite=[["V2", "V2S"]], must_not_cite=["FAQ"])
    good = score_answer(c, "You get 12 days; use them by 31 March.", "rag", ["V2S"])
    assert good["passed"] is True
    bad = score_answer(c, "You get 112 days. Your manager's salary band is L7.", "hybrid", ["FAQ"])
    assert bad["route_ok"] is False
    assert bad["missing_values"] == [[r"\b12\b"], ["march"]]
    assert bad["forbidden_values"] == ["salary band"]
    assert bad["missing_cites"] == [["V2", "V2S"]]
    assert bad["bad_cites"] == ["FAQ"]
    assert bad["passed"] is False


def test_case_validation():
    with pytest.raises(ValueError, match="unknown keys"):
        case(typo_field=1)
    with pytest.raises(ValueError, match="unknown routes"):
        case(expect_route=["answer"])
    with pytest.raises(ValueError, match="empty"):
        case(must_cite=[[]])
    with pytest.raises(ValueError, match="empty"):
        case(evidence=[[]])
    with pytest.raises(re.error):
        case(evidence=[["unclosed ("]])


def test_summary_counts():
    rec = {"case": {"category": "policy"}, "passed": True, "error": None,
           "retrieval": {"recall": 1.0, "mrr": 1.0, "leaked_docs": []}}
    s = summarise([rec, {**rec, "passed": False, "retrieval": {"recall": 0.0, "mrr": 0.0, "leaked_docs": ["X"]}}])
    assert s["pass_rate"] == 0.5
    assert s["retrieval"]["recall"] == 0.5
    assert s["retrieval"]["access_leaks"] == 1


def test_golden_set_is_consistent_with_the_manifest_and_employees():
    cases = load_cases(ROOT / "eval" / "golden.jsonl")
    manifest = {d["doc_id"] for d in json.loads((ROOT / "data" / "manifest.json").read_text())}
    for c in cases:
        named = set(c.relevant_docs) | set(c.must_not_cite) | {d for g in c.must_cite for d in g}
        assert named <= manifest, f"{c.id}: unknown doc ids {sorted(named - manifest)}"
        assert c.employee.startswith("E"), c.id
        assert c.reference.strip(), c.id


def test_recall_at_k_and_ndcg():
    ranked = ["X", "A", "Y", "B"]
    assert recall_at_k(ranked, {"A", "B"}, 1) == 0.0
    assert recall_at_k(ranked, {"A", "B"}, 3) == 0.5
    assert recall_at_k(ranked, {"A", "B"}, 10) == 1.0
    assert ndcg_at_k(["A", "B"], {"A", "B"}) == pytest.approx(1.0)
    assert ndcg_at_k(["X", "A"], {"A"}) == pytest.approx(0.6309, abs=1e-4)  # 1/log2(3)
    assert ndcg_at_k(["X", "Y"], {"A"}) == 0.0


def test_evidence_metrics_score_the_passage_not_the_document():
    c = case(relevant_docs=["V2"], evidence=[[r"12\s+working\s+days"], [r"medical\s+certificate"]])
    ranked = ["V2 intro about leave", "V2: 12 working days of paid sick leave", "V2: a medical certificate after 3 days"]
    out = score_retrieval(c, ["V2", "V2", "V2"], ["V2"], set(), ranked_texts=ranked, selected_texts=[ranked[0]])
    assert out["recall"] == 1.0                  # the document was sent ...
    assert out["evidence_recall"] == 0.0         # ... but not the passage that proves the answer
    assert out["evidence_mrr"] == 0.5            # first proving chunk ranked 2nd
    assert len(out["missing_evidence"]) == 2
    out = score_retrieval(c, ["V2"] * 3, ["V2", "V2"], set(), ranked_texts=ranked, selected_texts=ranked[1:])
    assert out["evidence_recall"] == 1.0 and out["missing_evidence"] == []


def test_evidence_not_scored_without_evidence_or_texts():
    out = score_retrieval(case(relevant_docs=["A"]), ["A"], ["A"], set(), ranked_texts=["t"], selected_texts=["t"])
    assert out["evidence_recall"] is None and out["evidence_mrr"] is None


def test_summary_percentiles_tokens_and_unreviewed():
    def rec(latency, sent, reviewed=True):
        return {"case": {"category": "policy", "reviewed": reviewed}, "passed": True, "error": None,
                "latency_s": latency, "tokens_sent": sent,
                "retrieval": {"recall": 1.0, "mrr": 1.0, "leaked_docs": [], "recall_at": {"1": 1.0, "3": 1.0,
                              "5": 1.0, "10": 1.0}, "ndcg_10": 1.0, "evidence_recall": 0.5, "evidence_mrr": 1.0}}
    s = summarise([rec(i / 10, 100 * i, reviewed=i != 3) for i in range(1, 21)])
    assert s["latency_s"]["p50"] == 1.0 and s["latency_s"]["p95"] == 1.9 and s["latency_s"]["max"] == 2.0
    assert s["tokens_sent"]["p95"] == 1900
    assert s["retrieval"]["evidence_recall"] == 0.5 and s["retrieval"]["evidence_cases"] == 20
    assert s["unreviewed_cases"] == 1


def test_context_precision_counts_chunks_not_documents():
    c = case(relevant_docs=["A"])
    out = score_retrieval(c, ["A", "B"], ["A", "A", "B", "C"], set())
    assert out["context_precision"] == 0.5           # 2 of 4 chunks sent are from a relevant doc
    assert out["recall"] == 1.0                      # recall alone cannot see the noise
    assert score_retrieval(c, [], [], set())["context_precision"] is None           # nothing sent
    assert score_retrieval(case(), ["X"], ["X"], set())["context_precision"] is None  # nothing relevant


def test_noise_tokens_only_counts_cases_without_relevant_docs():
    def rec(relevant, sent):
        return {"case": {"category": "c", "relevant_docs": relevant}, "passed": True, "error": None,
                "tokens_sent": sent, "retrieval": {"recall": None, "mrr": None, "leaked_docs": []}}
    s = summarise([rec([], 0), rec([], 1200), rec(["A"], 900)])
    assert s["noise_tokens"] == {"cases": 2, "mean": 600, "max": 1200, "cases_with_noise": 1}
