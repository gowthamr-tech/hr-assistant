"""Score a chat-mode run of eval/run.py with RAGAS metrics (LLM-as-judge).

Runs in its own virtualenv, because ragas pins openai 1.x and the app needs openai 3.x:

    python3.11 -m venv .venv-eval && .venv-eval/bin/pip install -r eval/requirements-ragas.txt
    .venv-eval/bin/python eval/ragas_score.py eval/results/<run-dir>
    .venv-eval/bin/python eval/ragas_score.py eval/results/<run-dir> --provider anthropic --model claude-sonnet-5-5

Metrics (per answerable case; refusals and no-answer cases are skipped):
  faithfulness       - share of the answer's claims supported by the retrieved chunks (hallucination)
  answer_accuracy    - agreement of the answer with the golden reference (0, 0.5 or 1, judged twice)
  context_recall     - share of the reference's claims found in the retrieved chunks
  context_precision  - whether the retrieved chunks that matter are ranked first

The judge is configured with --provider/--model/--base-url or EVAL_JUDGE_PROVIDER, EVAL_JUDGE_MODEL,
EVAL_JUDGE_BASE_URL (read from .env too). Use a stronger model than the one being evaluated;
a small local model gives noisy scores and frequent parse failures.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.common import load_env_file  # noqa: E402

METRICS = ("faithfulness", "answer_accuracy", "context_recall", "context_precision")
DEFAULT_MODELS = {"anthropic": "claude-sonnet-5-5", "openai": "gpt-4.1-mini"}
NOT_ANSWERED = {"refuse", "no_answer", "clarify"}


def build_judge(provider: str, model: str, base_url: str):
    from ragas.llms import llm_factory

    if provider == "anthropic":
        from anthropic import AsyncAnthropic
        return llm_factory(model, provider="anthropic", client=AsyncAnthropic(), max_tokens=4096)
    from openai import AsyncOpenAI
    if provider == "openai":
        return llm_factory(model, provider="openai", client=AsyncOpenAI(), max_tokens=4096)
    if provider == "ollama":  # any OpenAI-compatible server
        client = AsyncOpenAI(base_url=base_url, api_key=os.environ.get("EVAL_JUDGE_API_KEY", "ollama"))
        return llm_factory(model, provider="openai", client=client, max_tokens=4096)
    raise SystemExit(f"unknown judge provider {provider!r}: use anthropic, openai or ollama")


def build_metrics(llm, names):
    from ragas.metrics.collections import (AnswerAccuracy, ContextPrecisionWithReference, ContextRecall,
                                           Faithfulness)
    available = {
        "faithfulness": lambda: Faithfulness(llm=llm),
        "answer_accuracy": lambda: AnswerAccuracy(llm=llm),
        "context_recall": lambda: ContextRecall(llm=llm),
        "context_precision": lambda: ContextPrecisionWithReference(llm=llm),
    }
    return {n: available[n]() for n in names}


async def score_metric(name, metric, rec: dict):
    question, reference = rec["case"]["question"], rec["case"]["reference"]
    answer, contexts = rec.get("answer", ""), [c["text"] for c in rec.get("contexts") or []]
    if name == "faithfulness":
        if not contexts:
            return None
        return await metric.ascore(user_input=question, response=answer, retrieved_contexts=contexts)
    if name == "answer_accuracy":
        return await metric.ascore(user_input=question, response=answer, reference=reference)
    if not contexts:
        return 0.0  # nothing retrieved: no reference claim is covered, nothing relevant is ranked
    if name == "context_recall":
        return await metric.ascore(user_input=question, retrieved_contexts=contexts, reference=reference)
    return await metric.ascore(user_input=question, reference=reference, retrieved_contexts=contexts)


async def score_record(rec: dict, metrics: dict, sem: asyncio.Semaphore) -> dict:
    case = rec["case"]
    out = {"id": case["id"], "category": case["category"], "scores": {}, "errors": {}}
    expected = set(case.get("expect_route") or [])
    if rec.get("error") or not rec.get("answer"):
        out["skipped"] = "no answer recorded"
        return out
    if expected and expected <= NOT_ANSWERED:
        out["skipped"] = "case expects a refusal or no answer"
        return out
    if rec.get("route") in NOT_ANSWERED:
        # The system declined a question it should have answered: correctness is 0, groundedness n/a.
        out["scores"] = {n: (0.0 if n in ("answer_accuracy", "context_recall") else None) for n in metrics}
        out["declined"] = True
        return out
    for name, metric in metrics.items():
        async with sem:
            try:
                result = await score_metric(name, metric, rec)
                value = None if result is None else float(getattr(result, "value", result))
                if value is not None and math.isnan(value):  # some metrics return NaN instead of raising
                    out["errors"][name] = "judge returned NaN (call or parse failed)"
                    value = None
                out["scores"][name] = None if value is None else round(value, 3)
            except Exception as exc:  # a judge parse failure must not sink the run
                out["scores"][name] = None
                out["errors"][name] = f"{type(exc).__name__}: {str(exc)[:200]}"
    return out


def summarise(rows: list[dict], names) -> dict:
    summary = {"scored": sum(1 for r in rows if r["scores"]), "skipped": sum(1 for r in rows if r.get("skipped")),
               "judge_errors": sum(len(r["errors"]) for r in rows), "metrics": {}, "by_category": {}}
    for n in names:
        vals = [r["scores"][n] for r in rows if r["scores"].get(n) is not None]
        summary["metrics"][n] = round(mean(vals), 3) if vals else None
    cats: dict[str, list[dict]] = {}
    for r in rows:
        if r["scores"]:
            cats.setdefault(r["category"], []).append(r)
    for c, rs in sorted(cats.items()):
        summary["by_category"][c] = {n: (round(mean(v), 3) if (v := [r["scores"][n] for r in rs
                                                                   if r["scores"].get(n) is not None]) else None)
                                     for n in names}
    return summary


def append_report(run_dir: Path, summary: dict, rows: list[dict], names, judge: str) -> None:
    report = run_dir / "report.md"
    text = report.read_text(encoding="utf-8") if report.exists() else ""
    text = text.split("\n## RAGAS", 1)[0].rstrip() + "\n"

    def fmt(v):
        return "n/a" if v is None else f"{v:.2f}"
    lines = ["", f"## RAGAS (judge: {judge})", "",
             f"{summary['scored']} cases scored, {summary['skipped']} skipped, {summary['judge_errors']} judge errors",
             "", "| Metric | Mean |", "|---|---|"]
    lines += [f"| {n} | {fmt(summary['metrics'][n])} |" for n in names]
    lines += ["", "| Category | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    lines += [f"| {c} | " + " | ".join(fmt(v[n]) for n in names) + " |" for c, v in summary["by_category"].items()]
    low = [r for r in rows if any(v is not None and v < 0.5 for v in r["scores"].values())]
    lines += ["", f"### Low scores (< 0.5): {len(low)}", ""]
    lines += [f"- **{r['id']}**: " + ", ".join(f"{n} {fmt(v)}" for n, v in r["scores"].items()) for r in low]
    report.write_text(text + "\n".join(lines) + "\n", encoding="utf-8")


async def main_async(args) -> int:
    run_dir = Path(args.run_dir)
    records = [json.loads(line) for line in (run_dir / "records.jsonl").read_text(encoding="utf-8").splitlines()
               if line.strip()]
    if not any("answer" in r for r in records):
        print("this run has no answers (retrieval mode?): run eval/run.py in chat mode first")
        return 2
    names = [m.strip() for m in args.metrics.split(",") if m.strip()]
    unknown = set(names) - set(METRICS)
    if unknown:
        print(f"unknown metrics {sorted(unknown)}; choose from {', '.join(METRICS)}")
        return 2
    llm = build_judge(args.provider, args.model, args.base_url)
    metrics = build_metrics(llm, names)
    sem = asyncio.Semaphore(args.concurrency)
    print(f"scoring {len(records)} records with {', '.join(names)} (judge {args.provider}/{args.model}) …")
    rows = await asyncio.gather(*(score_record(r, metrics, sem) for r in records))
    summary = summarise(rows, names)
    judge = f"{args.provider}/{args.model}"
    with (run_dir / "ragas.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    (run_dir / "ragas_summary.json").write_text(json.dumps({"judge": judge, **summary}, indent=2), encoding="utf-8")
    append_report(run_dir, summary, rows, names, judge)
    for n in names:
        v = summary["metrics"][n]
        print(f"  {n:<18} {'n/a' if v is None else f'{v:.3f}'}")
    print(f"{summary['judge_errors']} judge errors · report {run_dir / 'report.md'}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", help="an eval/results/<dir> written by eval/run.py in chat mode")
    ap.add_argument("--env-file", default=str(ROOT / ".env"))
    ap.add_argument("--provider", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--base-url", default="")
    ap.add_argument("--metrics", default=",".join(METRICS))
    ap.add_argument("--concurrency", type=int, default=4)
    args = ap.parse_args()
    load_env_file(args.env_file)
    args.provider = (args.provider or os.environ.get("EVAL_JUDGE_PROVIDER") or "anthropic").lower()
    args.model = (args.model or os.environ.get("EVAL_JUDGE_MODEL") or DEFAULT_MODELS.get(args.provider)
                  or os.environ.get("LLM_MODEL", ""))
    args.base_url = (args.base_url or os.environ.get("EVAL_JUDGE_BASE_URL")
                     or os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1"))
    if not args.model:
        print("set --model or EVAL_JUDGE_MODEL")
        return 2
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    sys.exit(main())
