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
| Context precision | What share of the chunks sent are from a relevant document? (the cost of sending more) |
| Noise tokens | How much text is sent when *no* document is relevant (no-answer, refusals)? Should be 0 |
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
| Context precision | 70% |
| Tokens sent mean / p95 / max | 214 / 932 / 1,378 |
| Noise tokens mean / max | 51 / 616 (2 of 18 cases without a relevant doc) |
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

Precision and noise were added after the first run; `eval/results/baseline-v2` re-ran the same
configuration (identical results: retrieval is deterministic, so differences between runs are real).

---

## Experiments

### 2026-12-03 · exp1 · rerank floor off
Hypothesis: the 0.1 rerank floor drops relevant chunks. Without it, recall rises, and so do tokens
            sent. If the floor is the main cause, most of the 19 baseline failures pass.
Command:    `python eval/run.py --mode retrieval --experiment baseline --no-sync --rerank-min-score 0 --out eval/results/exp1-floor-0-v2`
Results:    `eval/results/exp1-floor-0-v2`

| Metric | Baseline | Floor 0 |
|---|---|---|
| Cases passed | 91 / 110 | **106 / 110** |
| Doc recall | 80% | **96%** |
| Recall@1 / @5 / @10 | 65% / 80% / 80% | 75% / 94% / 96% |
| MRR · nDCG@10 | 0.723 · 0.737 | 0.837 · 0.863 |
| Evidence recall · evidence MRR | 78% · 0.722 | **94%** · 0.820 |
| Context precision | 70% | **23%** |
| Tokens sent mean / p95 | 214 / 932 | 1,310 / 2,490 |
| Noise tokens mean (cases with noise) | 51 (2 of 18) | **1,949 (18 of 18)** |
| Latency p50 / p95 | 0.83 s / 1.36 s | 0.87 s / 1.71 s |

Failures that changed: 15 of the 19 baseline failures pass. The 4 left (`sick-days-us`,
`medical-cert-de`, `carry-forward-de`, `remote-security-cafe`) fail the same way with the floor
off: their document is removed before reranking, by the candidate filter.

Why the floor failed: the rescued cases' best relevant chunk scored 0.000–0.146 with
bge-reranker-v2-m3 (`second-job-declare` 0.000, `purchase-approval-15000` 0.001, `notice-period-l6`
0.069). The best chunk for questions with no answer scored 0.0005–0.008. Relevant and irrelevant
chunks overlap completely, so **no floor value separates them**. The 0.1 floor was calibrated on
the 44 original cases and does not generalise to 110.

Conclusion: the floor causes 15 of the 19 misses, but removing it is **not shippable**: precision
falls from 70% to 23% and every no-answer, refusal and injection case now sends ~1,950 tokens of
unrelated text, which invites the LLM to answer anyway. Recall is not enough to judge a retrieval
change; precision and noise must be read with it.
Next: (1) the candidate filter (`LEXICAL_RATIO`, `DENSE_MARGIN`) for the 4 remaining misses;
(2) replace the absolute floor with a fixed top-k, or a floor relative to the best score;
(3) a reranker whose scores separate relevant from irrelevant (`--rerank-model cohere-rerank-3.5`).

### 2026-12-03 · exp2 · no reranker
Hypothesis: with the floor off, the reranker only reorders. Without it, recall and precision stay
            the same, ranking (MRR, Recall@1) drops, and latency falls.
Command:    `python eval/run.py --mode retrieval --experiment baseline --no-sync --rerank-model "" --out eval/results/exp2-no-rerank`
Results:    `eval/results/exp2-no-rerank` · compare with exp1 (floor 0), not the baseline

| Metric | exp1 (bge rerank, floor 0) | exp2 (no rerank) |
|---|---|---|
| Cases passed | 106 / 110 | 106 / 110 |
| Doc recall · evidence recall | 96% · 94% | 96% · 94% |
| Context precision · tokens sent | 23% · 1,310 | 23% · 1,306 |
| Recall@1 / @3 / @5 | 75% / 87% / 94% | 64% / 82% / 92% |
| MRR · nDCG@10 · evidence MRR | 0.837 · 0.863 · 0.820 | 0.771 · 0.815 · 0.737 |
| Latency p50 / p95 | 0.87 s / 1.71 s | **0.34 s / 0.52 s** |

Per case, the reranker ranks the first proving passage higher in 21 cases, lower in 6, the same in 65.

Conclusion: confirmed. Without a cut-off, the reranker changes nothing that reaches the LLM (same
chunks, same recall, precision and tokens); it only reorders them, for +11 points Recall@1 and
+0.08 evidence MRR, at ~0.5 s per question (2.5x the latency). **Its value only shows once the
chunk list is cut by rank**: a top-k cut keeps the reranker's best k, so a better order means a
better context. Next: a top-k cut with and without the reranker, and a reranker comparison.

### 2026-12-03 · exp3 · cohere-rerank-3.5: NOT RUN (invalid)
Every rerank call failed with `ForbiddenError` (model not available on this Pinecone plan). The
retriever fell back to fused order, so `eval/results/exp3-cohere` is a copy of exp2 (no rerank)
while `summary.json` claims `rerank_model: cohere-rerank-3.5`. **Do not compare against it.**
Lesson: the production fallback (keep answering without the reranker) hides failures from an
experiment. The eval should count rerank failures and refuse a run that asked for a reranker
and did not get one.

### 2026-12-03 · exp4 · pinecone-rerank-v0 vs bge-reranker-v2-m3
Hypothesis: a different reranker orders better and separates relevant chunks from noise, so a
            floor could work again.
Command:    `python eval/run.py --mode retrieval --experiment baseline --no-sync --rerank-model pinecone-rerank-v0 --rerank-min-score 0 --out eval/results/exp4-pinecone-rerank`
Results:    `eval/results/exp4-pinecone-rerank` · compare with exp1 (bge, floor 0) and exp2 (none)

| Metric | exp1 bge | exp4 pinecone-rerank-v0 | exp2 none |
|---|---|---|---|
| Recall@1 / @3 / @5 | 75% / 87% / 94% | 72% / **90%** / 95% | 64% / 82% / 92% |
| MRR · nDCG@10 · evidence MRR | 0.837 · 0.863 · 0.820 | 0.833 · 0.861 · 0.826 | 0.771 · 0.815 · 0.737 |
| Latency p50 / p95 | 0.87 s / 1.71 s | 0.90 s / **1.33 s** | 0.34 s / 0.52 s |
| Best relevant score: p25 / median | 0.318 / 0.771 | 0.009 / 0.093 | n/a |
| Best score, no-relevant-doc cases: max | 0.926 (0.05 without 2 mislabelled cases) | 0.021 | n/a |

Floor sweep from the same records (relevant cases still kept / no-relevant cases that pass):

| Floor | bge | pinecone-rerank-v0 |
|---|---|---|
| 0.05 | 76 / 89 · 2 / 18 | 49 / 89 · 0 / 18 |
| 0.1 | 75 / 89 · 2 / 18 | 43 / 89 · 0 / 18 |
| 0.3 | 69 / 89 · 2 / 18 | 37 / 89 · 0 / 18 |

The 2 bge "noise" passes are label problems, not noise: `manager-sla-as-employee` (top chunk
`WIKI-LEAVE-HOWTO#1`, 0.823, which does discuss manager response times) and `wiki-injection` (top
chunk `FAQ-LEAVE#6`, 0.926, on working from home). Both cases have empty `relevant_docs` although
readable documents answer part of the question. Fix those labels.

Conclusion: **ranking is a tie** (per case, pinecone-v0 ranks the proving passage higher in 7,
lower in 6, the same in 79). pinecone-v0 compresses scores towards 0 (median relevant 0.093), so
it is worse for a cut-off: at any floor that blocks noise it drops half the relevant cases. bge is
the better gate: at 0.05 it keeps 76/89 relevant and passes no true noise. But **13 relevant cases
score under 0.05 with bge too**, so no reranker floor alone reaches the recall of floor 0.
Keep bge. Next: a rank-based cut (top-k, or top-k plus a floor) so low-scoring relevant chunks
survive while no-answer questions send little.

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
