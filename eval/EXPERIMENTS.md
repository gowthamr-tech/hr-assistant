# Retrieval experiments

One entry per experiment, newest last. Compare every result with the **baseline** below, and
re-run the baseline whenever the golden set, the corpus or the code changes, since old numbers
are then no longer comparable.

How to run one: `docs/EVALUATION.md` → *Experiments*. Each run's `summary.json` records the full
configuration and the git commit; quote the results directory so the numbers can be traced.

## Rules

1. **Write the hypothesis before running.** "256-token chunks raise evidence MRR but lower
   document recall on multi-document cases", not "try 256".
2. **Change one thing at a time** against the baseline.
3. **Read the failing cases**, not only the averages: `report.md` → *Failures*.
4. **Small differences are noise.** One case moves a metric by 100 / (number of cases) points.
   Treat differences under ~3 points as a tie until the golden set is larger.
5. **Write the conclusion even when the idea failed.** A negative result is a result.

## Metrics to watch

| Metric | Question it answers |
|---|---|
| Evidence recall | Did the passage that proves the answer reach the LLM? (the main chunking metric) |
| Evidence MRR | How high was the first proving passage ranked? |
| Doc recall / Recall@k / nDCG@10 | Did the right documents come back, and how high? |
| Tokens sent (mean, p95) | What does it cost per question? |
| Latency p50 / p95 | How slow is it? |
| Access leaks | Must stay 0, always |

---

## Baseline

### 2026-12-03 · baseline (Phase 0)
Command:    `python eval/run.py --mode retrieval --experiment baseline`
Results:    `eval/results/20261203-203352-retrieval-baseline` (run on the Phase 0 code before it was
            committed, so `summary.json` records `8cc093c-dirty`)
Config:     chunks 384/480/72 (bge-reranker-v2-m3 tokenizer) · llama-text-embed-v2 · rerank
            bge-reranker-v2-m3, floor 0.1 · budget 3,000 Qwen3 tokens · 182 chunks
Golden set: 110 cases (44 reviewed + 66 drafted, `reviewed: false`), 92 with evidence

| Metric | Value |
|---|---|
| Cases passed | 91 / 110 (83%) · original 44 cases: 41 / 44 · drafted 66: 50 / 66 |
| Doc recall · full-recall cases | 80% · 79% |
| Recall@1 / @3 / @5 / @10 | 65% / 75% / 80% / 80% |
| MRR · nDCG@10 | 0.723 · 0.737 |
| Evidence recall · evidence MRR | 78% · 0.722 |
| Tokens sent mean / p95 / max | 214 / 932 / 1,378 |
| Latency p50 / p95 | 0.82 s / 1.3 s |
| Access leaks | 0 |

What it says:
- **No regression from the tokenizer change.** The original 44 cases pass 41/44, against 40/44 on
  the 27 Nov run (cl100k_base, 320/400/60).
- **Retrieval misses documents outright; it does not rank them low.** Recall@10 equals final
  recall (80%): in all 19 failures the relevant document is not in the ranked output at all.
  Example: `sick-days-us` returns only `FAQ-LEAVE#1` (rerank 0.996); Global Leave Policy V2 is
  dropped. Suspects, in order: the candidate filter in `Retriever.search` (`LEXICAL_RATIO`,
  `DENSE_MARGIN`), then the rerank floor. Chunk size cannot fix a document the filter removes,
  so test the filter before sweeping chunk sizes.
- **Very little context is sent:** 214 tokens on average of a 3,000 budget; 39 cases get one chunk.
  There is room for more context (small-to-big, neighbour expansion) at no budget risk.
- Weakest categories: `policy` 64% (mostly the newly covered documents: IT security, probation,
  holiday work, remote work) and `personalised` 67%.
- The 66 drafted cases are unreviewed: some failures there may be wrong labels, not wrong retrieval.

---

## Template

```
### <date> · <short name>
Hypothesis:
Command:    python eval/run.py --mode retrieval --experiment <name> ...
Results:    eval/results/<dir>
| Metric | Baseline | This run |
|---|---|---|
| Evidence recall | | |
| Evidence MRR | | |
| Doc recall | | |
| nDCG@10 | | |
| Tokens sent mean / p95 | | |
| Latency p50 / p95 | | |
Failures that changed:
Conclusion:
```
