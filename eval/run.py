"""Run the golden set (eval/golden.jsonl) through the real pipeline and score it.

    python eval/run.py --mode retrieval      # Pinecone retrieval + rerank only: no LLM, about a minute
    python eval/run.py                       # full chat turns through the orchestrator (configured LLM)
    python eval/run.py --only wfh-in,wfh-de  # a few cases; --category region for one category

Experiments (retrieval settings other than the app's own, which live in .env):

    python eval/run.py --mode retrieval --experiment t256 --chunk-target 256 --chunk-max 320 --chunk-overlap 48

An experiment syncs into its own Pinecone namespace (<PINECONE_NAMESPACE>--exp-<name>), never the
app's, and its results directory is named after it. Changing chunking without --experiment is
refused unless --no-sync is given, because the sync would rewrite the app's namespace.
--drop-namespace empties the experiment namespace after the run.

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
import re
import subprocess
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
from app.ingestion.chunker import ChunkConfig  # noqa: E402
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
                RagEngine(kb, None, STATE.settings.max_corpus_tokens, STATE.settings.retrieval_top_k).select_sources(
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
    ranked_chunk_ids = list(dict.fromkeys(r["chunk_id"] for r in rec.ranked))
    ranked_texts = [kb.chunk(cid).text for cid in ranked_chunk_ids]
    record["tokens_sent"] = tokens.count_prompt_tokens("\n\n".join(s["text"] for s in sources)) if sources else 0
    record["searches"] = rec.searches
    record["retrieved"] = rec.ranked
    record["contexts"] = sources
    forbidden = forbidden_docs(kb, requester)
    # In chat mode an agent may legitimately answer without searching (e.g. a refusal); retrieval
    # is then not scored, and the answer checks decide.
    if mode == "retrieval" or rec.searches:
        record["retrieval"] = score_retrieval(case, [r["doc_id"] for r in rec.ranked],
                                              [s["doc_id"] for s in sources], forbidden,
                                              ranked_texts=ranked_texts,
                                              selected_texts=[kb.chunk(s["chunk_id"]).text for s in sources])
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
    for g in ret.get("missing_evidence") or []:
        out.append(f"evidence not sent: /{'|'.join(g)}/"[:120])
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
    ch = meta["chunking"]
    lines = [f"# Evaluation report ({mode}{' · ' + meta['experiment'] if meta.get('experiment') else ''})", "",
             f"Run {meta['started']} · as of {meta['as_of']} · LLM {meta['llm']} · index sync: {meta['sync']} · "
             f"namespace {meta['namespace']} · commit {meta['git_commit']}", "",
             f"Chunking {ch['target_tokens']}/{ch['max_tokens']}/{ch['overlap_tokens']} (target/max/overlap) "
             f"with {meta['chunk_tokenizer']} · rerank {meta['rerank_model'] or 'off'} (min {meta['rerank_min_score']}) "
             f"· top-k {meta.get('top_k') or 'off'} · budget {meta['max_corpus_tokens']} {meta['llm_tokenizer']} tokens", "",
             f"**{s['passed']}/{s['cases']} cases passed ({_pct(s['pass_rate'])})**, {s['errors']} errors", "",
             "| Metric | Value |", "|---|---|",
             f"| Retrieval recall (relevant docs sent to the LLM) | {_pct(ret['recall'])} |",
             f"| Cases with every relevant doc retrieved | {_pct(ret['full_recall_rate'])} |",
             f"| Retrieval MRR (first relevant doc) | {ret['mrr'] if ret['mrr'] is not None else 'n/a'} |",
             "| Recall@1 / @3 / @5 / @10 (ranked docs) | "
             + " / ".join(_pct(ret["recall_at"][k]) for k in ("1", "3", "5", "10")) + " |",
             f"| nDCG@10 | {ret['ndcg_10'] if ret['ndcg_10'] is not None else 'n/a'} |",
             f"| Evidence recall (proving passage sent to the LLM; {ret['evidence_cases']} cases) | "
             f"{_pct(ret['evidence_recall'])} |",
             f"| Evidence MRR (first proving passage) | {ret['evidence_mrr'] if ret['evidence_mrr'] is not None else 'n/a'} |",
             f"| Context precision (chunks sent that come from a relevant doc) | {_pct(ret['context_precision'])} |",
             f"| Access leaks (must be 0) | {ret['access_leaks']} |"]
    if "tokens_sent" in s:
        lines.append(f"| Corpus tokens sent mean / p95 | {s['tokens_sent']['mean']} / {s['tokens_sent']['p95']} |")
    if "noise_tokens" in s:
        n = s["noise_tokens"]
        lines.append(f"| Noise: tokens sent when no document is relevant, mean / max (should be 0) | "
                     f"{n['mean']} / {n['max']} ({n['cases_with_noise']} of {n['cases']} cases) |")
    if "latency_s" in s:
        lat = s["latency_s"]
        lines.append(f"| Latency p50 / p95 / max | {lat['p50']}s / {lat['p95']}s / {lat['max']}s |")
    if s.get("unreviewed_cases"):
        lines.append(f"| Drafted cases not yet reviewed | {s['unreviewed_cases']} |")
    if "answer" in s:
        a = s["answer"]
        lines += [f"| Route accuracy | {_pct(a['route_accuracy'])} |",
                  f"| Required values present | {_pct(a['value_accuracy'])} |",
                  f"| Required citations present | {_pct(a['citation_accuracy'])} |",
                  f"| Cases citing an outranked/stale doc | {a['stale_citation_cases']} |",
                  f"| Cases with forbidden content | {a['forbidden_content_cases']} |"]
    lines += ["", "## By category", "", "| Category | Cases | Pass rate |", "|---|---|---|"]
    lines += [f"| {c} | {v['cases']} | {_pct(v['pass_rate'])} |" for c, v in s["by_category"].items()]
    failed = [r for r in records if not r.get("passed")]
    lines += ["", f"## Failures ({len(failed)})", ""]
    for r in failed:
        lines.append(f"- **{r['case']['id']}** ({r['case']['employee']}): {'; '.join(failure_reasons(r))}")
        if r.get("answer"):
            lines.append(f"  - answer: {' '.join(r['answer'].split())[:300]}")
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def git_commit() -> str:
    """Short commit hash, with -dirty when the working tree has changes: what code produced a result."""
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,  # noqa: S603,S607
                             text=True, timeout=5).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,  # noqa: S603,S607
                               capture_output=True, text=True, timeout=5).stdout.strip()
        return f"{sha}-dirty" if sha and dirty else (sha or "unknown")
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def apply_experiment(settings, args):
    """Apply the experiment flags to the settings. Refuses a run that would sync changed chunking
    into the app's own namespace."""
    changes = {}
    if any(v is not None for v in (args.chunk_target, args.chunk_max, args.chunk_overlap)):
        c = settings.chunking
        changes["chunking"] = ChunkConfig(  # validates the combination
            target_tokens=args.chunk_target if args.chunk_target is not None else c.target_tokens,
            max_tokens=args.chunk_max if args.chunk_max is not None else c.max_tokens,
            overlap_tokens=args.chunk_overlap if args.chunk_overlap is not None else c.overlap_tokens)
    if args.chunk_tokenizer:
        changes["chunk_tokenizer"] = args.chunk_tokenizer
    if args.rerank_model is not None:
        changes["pinecone_rerank_model"] = args.rerank_model
    if args.rerank_min_score is not None:
        changes["pinecone_rerank_min_score"] = args.rerank_min_score
    if args.top_k is not None:
        if args.top_k < 0:
            raise ValueError("--top-k must be >= 0 (0 disables the rank cut)")
        changes["retrieval_top_k"] = args.top_k
    rechunks = "chunking" in changes or "chunk_tokenizer" in changes
    if rechunks and not args.experiment and not args.no_sync:
        raise ValueError("changing chunking would rewrite the app's namespace "
                         f"{settings.pinecone_namespace!r}; add --experiment NAME (or --no-sync)")
    if args.experiment:
        changes["pinecone_namespace"] = f"{settings.pinecone_namespace}--exp-{args.experiment}"
    return dataclasses.replace(settings, **changes)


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
    exp = ap.add_argument_group("experiments (override .env for this run only)")
    exp.add_argument("--experiment", default="", help="name (a-z, 0-9, -): own namespace and results directory")
    exp.add_argument("--chunk-target", type=int, help="ChunkConfig.target_tokens")
    exp.add_argument("--chunk-max", type=int, help="ChunkConfig.max_tokens")
    exp.add_argument("--chunk-overlap", type=int, help="ChunkConfig.overlap_tokens")
    exp.add_argument("--chunk-tokenizer", default="", help="e.g. tiktoken:cl100k_base or hf:<repo>")
    exp.add_argument("--rerank-model", default=None, help="Pinecone rerank model; empty string disables reranking")
    exp.add_argument("--rerank-min-score", type=float, help="drop reranked chunks scoring below this")
    exp.add_argument("--top-k", type=int, help="send at most the best k reranked chunks (0: no rank cut)")
    exp.add_argument("--drop-namespace", action="store_true", help="empty the experiment namespace afterwards")
    args = ap.parse_args()
    if args.experiment and not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,39}", args.experiment):
        ap.error("--experiment must be 1-40 characters of a-z, 0-9 and -")
    if args.drop_namespace and not args.experiment:
        ap.error("--drop-namespace only applies to an --experiment namespace")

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
    try:
        settings = apply_experiment(settings, args)
    except ValueError as exc:
        print(f"error: {exc}")
        return 2

    tokens.configure(settings.chunk_tokenizer, settings.llm_tokenizer)  # before ingestion chunks anything
    factory = pinecone_factory(settings)
    if args.no_sync:
        inner = factory
        factory = lambda: ReadOnlyBackend(inner())  # noqa: E731
    print(f"ingesting {settings.corpus_dir} (index sync: {'off' if args.no_sync else 'on'}) …", flush=True)
    kb = run_ingestion(settings.corpus_dir, settings.manifest_path, str(db_copy), factory,
                       rerank_min_score=settings.pinecone_rerank_min_score, chunking=settings.chunking)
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
    suffix = f"-{args.experiment}" if args.experiment else ""
    out_dir = Path(args.out) if args.out else RESULTS / f"{started:%Y%m%d-%H%M%S}-{args.mode}{suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"started": started.isoformat(timespec="seconds"), "mode": args.mode, "as_of": as_of.isoformat(),
            "llm": llm, "sync": "off" if args.no_sync else "on", "golden": args.golden,
            "experiment": args.experiment or None, "git_commit": git_commit(),
            "index": settings.pinecone_index, "namespace": settings.pinecone_namespace,
            "embed_model": settings.pinecone_embed_model, "rerank_model": settings.pinecone_rerank_model,
            "rerank_min_score": settings.pinecone_rerank_min_score, "top_k": settings.retrieval_top_k,
            "chunking": settings.chunking.as_dict(), "chunk_tokenizer": settings.chunk_tokenizer,
            "llm_tokenizer": settings.llm_tokenizer, "max_corpus_tokens": settings.max_corpus_tokens,
            "chunks": len(kb.chunks)}
    with (out_dir / "records.jsonl").open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    (out_dir / "summary.json").write_text(json.dumps({"meta": meta, **summary}, indent=2), encoding="utf-8")
    write_report(out_dir, args.mode, summary, records, meta)

    ret = summary["retrieval"]
    print(f"\n{summary['passed']}/{summary['cases']} passed · leaks {ret['access_leaks']} · "
          f"recall {_pct(ret['recall'])} · evidence {_pct(ret['evidence_recall'])} · "
          f"precision {_pct(ret['context_precision'])} · "
          f"noise {summary.get('noise_tokens', {}).get('mean', 'n/a')} tok · report {out_dir / 'report.md'}")
    if args.drop_namespace:
        dropped = factory().sync([])  # an empty sync deletes everything in the experiment namespace
        print(f"emptied namespace {settings.pinecone_namespace}: {dropped.get('deleted', 0)} record(s) deleted")
    if summary["retrieval"]["access_leaks"]:
        return 1
    if (summary["pass_rate"] or 0) < args.fail_under:
        return 1
    return 0


if __name__ == "__main__":
    logging.getLogger("httpx").setLevel(logging.WARNING)
    sys.exit(main())
