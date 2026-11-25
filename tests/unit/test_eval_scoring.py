"""The evaluation harness's deterministic scoring, and the golden set's own consistency."""
import json
from pathlib import Path

import pytest

from eval.scoring import Case, load_cases, score_answer, score_retrieval, summarise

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
