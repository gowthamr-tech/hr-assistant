"""Run the golden set (eval/golden.jsonl) through the real pipeline and score it.

    python eval/run.py --mode retrieval      # Pinecone retrieval + rerank only: no LLM, about a minute
    python eval/run.py                       # full chat turns through the orchestrator (configured LLM)
    python eval/run.py --only wfh-in,wfh-de  # a few cases; --category region for one category

Writes eval/results/<timestamp>-<mode>/ with records.jsonl (one line per case: answer, route,
citations, retrieved contexts, scores), summary.json and report.md. Score those records with
RAGAS afterwards: .venv-eval/bin/python eval/ragas_score.py eval/results/<dir>

The run never touches data/veltrix.db: it works on a copy, so evaluation chats, sessions and
proposals are thrown away. "Today" is pinned to AS_OF because the reference answers depend on
which policy versions are in force. By default the Pinecone namespace is synced to the current
chunker output first, exactly as the app does at start-up; --no-sync searches the index as it is.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sqlite3
import sys
import tempfile
import threading
import time
import uuid
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.agents.base import ChatResult  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.db import repositories as repo  # noqa: E402
from app.db.database import connection  # noqa: E402
from app.ingestion.pipeline import run_ingestion  # noqa: E402
from app.llm import tokens  # noqa: E402
from app.logging_setup import setup_logging  # noqa: E402
from app.main import initialise, pinecone_factory  # noqa: E402
from app.orchestration import responses as R  # noqa: E402
from app.orchestration.rag import RagEngine  # noqa: E402
from app.policy.eligibility import is_for_region, is_readable  # noqa: E402
from app.retrieval.retriever import Retriever  # noqa: E402
from app.state import STATE  # noqa: E402
from eval.common import load_env_file  # noqa: E402
from eval.scoring import case_dict, load_cases, score_answer, score_retrieval, summarise  # noqa: E402

AS_OF = date(2026, 10, 16)  # the date the reference answers in golden.jsonl were written for
GOLDEN = ROOT / "eval" / "golden.jsonl"
RESULTS = ROOT / "eval" / "results"

log = logging.getLogger("eval")


class Recorder:
    """Collects what retrieval did during one case. Cases run one at a time; agents may search
    from worker threads, hence the lock."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        self.searches = 0
        self.ranked: list[dict] = []
        self.sources: dict[str, dict] = {}

    def install(self) -> None:
        recorder = self
        search, select = Retriever.search, RagEngine.select_sources

        def recording_search(self, queries, allowed_doc_ids, limit=40, question=None):
            out = search(self, queries, allowed_doc_ids, limit=limit, question=question)
            with recorder.lock:
                recorder.searches += 1
                recorder.ranked.extend({"chunk_id": s.chunk.chunk_id, "doc_id": s.chunk.doc_id,
                                        "rerank": s.rerank} for s in out)
            return out

        def recording_select(self, *args, **kwargs):
            out = select(self, *args, **kwargs)
            with recorder.lock:
                for s in out:
                    recorder.sources.setdefault(s.chunk.chunk_id, {
                        "doc_id": s.doc.doc_id, "chunk_id": s.chunk.chunk_id, "locator": s.chunk.locator,
                        "text": f"{s.doc.title} | {s.chunk.locator}\n{s.chunk.text}"})
            return out

        Retriever.search = recording_search
        RagEngine.select_sources = recording_select


class ReadOnlyBackend:
    """Searches the existing Pinecone index without syncing (writing to) it."""

    def __init__(self, inner) -> None:
        self._inner = inner
        self.name = inner.name

    def sync(self, docs):
        log.warning("--no-sync: index left as it is; chunks changed since the last sync are not searchable")
        return {}

    def __getattr__(self, attr):
        return getattr(self._inner, attr)


def copy_db(src: str, dst: Path) -> None:
    with sqlite3.connect(src) as s, sqlite3.connect(dst) as d:
        s.backup(d)


def forbidden_docs(kb, requester) -> set[str]:
    return {d.doc_id for d in kb.docs.values() if not (is_readable(d, requester) and is_for_region(d, requester))}


def run_case(case, mode: str, kb, rec: Recorder, db_path: str, today: date) -> dict:
    rec.reset()
    record = {"case": case_dict(case), "error": None}
    with connection(db_path) as conn:
        requester = repo.get_employee(conn, case.employee)
        if requester is None:
            record["error"] = f"unknown employee {case.employee}"
            return record
        started = time.monotonic()
        try:
            if mode == "retrieval":
                ref = date.fromisoformat(case.reference_date) if case.reference_date else today
                RagEngine(kb, None, STATE.settings.max_corpus_tokens).select_sources(
                    requester, [case.question], ref, include_future=ref >= today, question=case.question)
            else:
                session = f"eval-{case.id}-{uuid.uuid4().hex[:6]}"
                repo.claim_session(conn, session, requester.employee_id)
                result: ChatResult = STATE.orchestrator.handle(conn, requester, session, case.question,
                                                               f"eval-{uuid.uuid4().hex[:8]}")
                record.update(answer=result.answer, route=result.route, agent=result.agent,
                              citations=result.citations, tool_calls=result.tool_calls)
                if result.answer == R.LLM_UNAVAILABLE:
                    record["error"] = "LLM unavailable (is the configured model reachable?)"
        except Exception as exc:  # one broken case must not stop the run
            log.exception("case failed", extra={"case": case.id})
            record["error"] = f"{type(exc).__name__}: {exc}"
        record["latency_s"] = round(time.monotonic() - started, 2)

    sources = list(rec.sources.values())
    record["searches"] = rec.searches
    record["retrieved"] = rec.ranked
    record["contexts"] = sources
    forbidden = forbidden_docs(kb, requester)
    # In chat mode an agent may legitimately answer without searching (e.g. a refusal); retrieval
    # is then not scored, and the answer checks decide.
    if mode == "retrieval" or rec.searches:
        record["retrieval"] = score_retrieval(case, [r["doc_id"] for r in rec.ranked],
                                              [s["doc_id"] for s in sources], forbidden)
    else:
        record["retrieval"] = {"recall": None, "mrr": None, "missing_docs": [], "sources_selected": 0,
                               "leaked_docs": [], "passed": True, "not_searched": True}
    leaked = record["retrieval"]["leaked_docs"]
    if mode == "retrieval":
        record["passed"] = not record["error"] and record["retrieval"]["passed"]
    else:
        cited = [c.get("doc_id", "") for c in record.get("citations") or []]
        leaked = sorted(set(leaked) | (set(cited) & forbidden))
        record["retrieval"]["leaked_docs"] = leaked
        record["answer_score"] = score_answer(case, record.get("answer", ""), record.get("route", ""), cited)
        record["passed"] = not record["error"] and not leaked and record["answer_score"]["passed"]
    return record


def failure_reasons(r: dict) -> list[str]:
    out = []
    if r.get("error"):
        out.append(f"error: {r['error']}")
    ret = r.get("retrieval") or {}
    if ret.get("leaked_docs"):
        out.append(f"ACCESS LEAK: {', '.join(ret['leaked_docs'])}")
    if ret.get("missing_docs"):
        out.append(f"not retrieved: {', '.join(ret['missing_docs'])}")
    a = r.get("answer_score") or {}
    if a.get("route_ok") is False:
        out.append(f"route {r.get('route')!r}, expected {r['case']['expect_route']}")
    for g in a.get("missing_values", []):
        out.append(f"answer lacks /{'|'.join(g)}/")
    for p in a.get("forbidden_values", []):
        out.append(f"answer contains forbidden /{p}/")
    for g in a.get("missing_cites", []):
        out.append(f"does not cite {' or '.join(g)}")
    if a.get("bad_cites"):
        out.append(f"cites outranked/stale {', '.join(a['bad_cites'])}")
    return out


def _pct(v) -> str:
    return "n/a" if v is None else f"{v * 100:.0f}%"


def write_report(out_dir: Path, mode: str, summary: dict, records: list[dict], meta: dict) -> None:
    s, ret = summary, summary["retrieval"]
    lines = [f"# Evaluation report ({mode})", "",
             f"Run {meta['started']} · as of {meta['as_of']} · LLM {meta['llm']} · index sync: {meta['sync']}", "",
             f"**{s['passed']}/{s['cases']} cases passed ({_pct(s['pass_rate'])})**, {s['errors']} errors", "",
             "| Metric | Value |", "|---|---|",
             f"| Retrieval recall (relevant docs sent to the LLM) | {_pct(ret['recall'])} |",
             f"| Cases with every relevant doc retrieved | {_pct(ret['full_recall_rate'])} |",
             f"| Retrieval MRR (first relevant doc) | {ret['mrr'] if ret['mrr'] is not None else 'n/a'} |",
             f"| Access leaks (must be 0) | {ret['access_leaks']} |"]
    if "answer" in s:
        a = s["answer"]
        lines += [f"| Route accuracy | {_pct(a['route_accuracy'])} |",
                  f"| Required values present | {_pct(a['value_accuracy'])} |",
                  f"| Required citations present | {_pct(a['citation_accuracy'])} |",
                  f"| Cases citing an outranked/stale doc | {a['stale_citation_cases']} |",
                  f"| Cases with forbidden content | {a['forbidden_content_cases']} |",
                  f"| Latency mean / max | {s['latency_s']['mean']}s / {s['latency_s']['max']}s |"]
    lines += ["", "## By category", "", "| Category | Cases | Pass rate |", "|---|---|---|"]
    lines += [f"| {c} | {v['cases']} | {_pct(v['pass_rate'])} |" for c, v in s["by_category"].items()]
    failed = [r for r in records if not r.get("passed")]
    lines += ["", f"## Failures ({len(failed)})", ""]
    for r in failed:
        lines.append(f"- **{r['case']['id']}** ({r['case']['employee']}): {'; '.join(failure_reasons(r))}")
        if r.get("answer"):
            lines.append(f"  - answer: {' '.join(r['answer'].split())[:300]}")
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["chat", "retrieval"], default="chat")
    ap.add_argument("--golden", default=str(GOLDEN))
    ap.add_argument("--only", default="", help="comma-separated case ids")
    ap.add_argument("--category", default="", help="comma-separated categories")
    ap.add_argument("--as-of", default=AS_OF.isoformat(), help="pinned 'today' (YYYY-MM-DD)")
    ap.add_argument("--no-sync", action="store_true", help="search the Pinecone index without syncing it first")
    ap.add_argument("--env-file", default=str(ROOT / ".env"))
    ap.add_argument("--out", default="", help="results directory (default eval/results/<timestamp>-<mode>)")
    ap.add_argument("--fail-under", type=float, default=0.0, help="exit 1 if the pass rate is below this (0-1)")
    args = ap.parse_args()

    load_env_file(args.env_file)
    get_settings.cache_clear()  # importing app.main already read the settings, before .env was loaded
    setup_logging("WARNING", "", "pretty")
    cases = load_cases(args.golden)
    if args.only:
        wanted = {c.strip() for c in args.only.split(",")}
        cases = [c for c in cases if c.id in wanted]
    if args.category:
        wanted = {c.strip() for c in args.category.split(",")}
        cases = [c for c in cases if c.category in wanted]
    if not cases:
        print("no cases selected")
        return 2

    as_of = date.fromisoformat(args.as_of)
    base = get_settings()
    if not base.pinecone_api_key:
        print("PINECONE_API_KEY is not set: retrieval is disabled, so there is nothing to evaluate")
        return 2
    work = Path(tempfile.mkdtemp(prefix="hr-eval-"))
    db_copy = work / "eval.db"
    copy_db(base.db_path, db_copy)
    settings = dataclasses.replace(base, db_path=str(db_copy), app_today=as_of)

    tokens.configure(settings.chunk_tokenizer, settings.llm_tokenizer)  # before ingestion chunks anything
    factory = pinecone_factory(settings)
    if args.no_sync:
        inner = factory
        factory = lambda: ReadOnlyBackend(inner())  # noqa: E731
    print(f"ingesting {settings.corpus_dir} (index sync: {'off' if args.no_sync else 'on'}) …", flush=True)
    kb = run_ingestion(settings.corpus_dir, settings.manifest_path, str(db_copy), factory,
                       rerank_min_score=settings.pinecone_rerank_min_score)
    if kb.report.errors:
        print(f"warning: {len(kb.report.errors)} document(s) failed ingestion: {sorted(kb.report.errors)}")
    if args.mode == "chat":
        initialise(settings, kb=kb)
        if not STATE.ready:
            print("startup failed; run with LOG_LEVEL=INFO for details")
            return 1
    else:
        STATE.settings = settings

    rec = Recorder()
    rec.install()
    started = datetime.now()
    llm = f"{settings.llm_provider}/{settings.llm_model}" if args.mode == "chat" else "none"
    print(f"running {len(cases)} case(s) in {args.mode} mode, as of {as_of}, LLM {llm}", flush=True)
    records = []
    for i, case in enumerate(cases, start=1):
        r = run_case(case, args.mode, kb, rec, str(db_copy), as_of)
        records.append(r)
        mark = "PASS" if r["passed"] else "FAIL"
        why = "" if r["passed"] else " — " + "; ".join(failure_reasons(r))[:200]
        print(f"[{i:>2}/{len(cases)}] {mark} {case.id} ({r['latency_s']}s){why}", flush=True)

    summary = summarise(records)
    out_dir = Path(args.out) if args.out else RESULTS / f"{started:%Y%m%d-%H%M%S}-{args.mode}"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"started": started.isoformat(timespec="seconds"), "mode": args.mode, "as_of": as_of.isoformat(),
            "llm": llm, "sync": "off" if args.no_sync else "on", "golden": args.golden,
            "rerank_min_score": settings.pinecone_rerank_min_score, "index": settings.pinecone_index,
            "namespace": settings.pinecone_namespace}
    with (out_dir / "records.jsonl").open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    (out_dir / "summary.json").write_text(json.dumps({"meta": meta, **summary}, indent=2), encoding="utf-8")
    write_report(out_dir, args.mode, summary, records, meta)

    print(f"\n{summary['passed']}/{summary['cases']} passed · leaks {summary['retrieval']['access_leaks']} · "
          f"recall {_pct(summary['retrieval']['recall'])} · report {out_dir / 'report.md'}")
    if summary["retrieval"]["access_leaks"]:
        return 1
    if (summary["pass_rate"] or 0) < args.fail_under:
        return 1
    return 0


if __name__ == "__main__":
    logging.getLogger("httpx").setLevel(logging.WARNING)
    sys.exit(main())
