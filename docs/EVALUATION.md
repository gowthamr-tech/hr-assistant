# Evaluation

How to measure whether retrieval and answers are right, and catch regressions when chunking,
retrieval settings, prompts or the model change.

## Why not RAGAS alone

Generic RAG metrics miss the main ways this assistant can be wrong. An answer that quotes the
outdated FAQ ("10 sick days") is fully *faithful* to the chunk it was given; it is still wrong,
because Global Leave Policy V2 says 12. Correctness here depends on precedence (version, region,
authority), on who is asking (region, level, role) and on access control. So the evaluation has
two layers:

| Layer | Tool | Needs | What it catches |
|---|---|---|---|
| Deterministic | `eval/run.py` + `eval/golden.jsonl` | Pinecone (+ the app's LLM in chat mode) | wrong or missing documents retrieved, access leaks, stale or outranked citations, missing key values, wrong route, prompt injection |
| LLM-judged | `eval/ragas_score.py` (RAGAS 0.4) | a judge LLM | hallucination (faithfulness), answer correctness against the reference, context recall and precision |

## Running it

```bash
make eval-retrieval          # retrieval only: Pinecone + rerank + access filter, no LLM, ~1 minute
make eval                    # full chat turns through the orchestrator, using the configured LLM
make eval ARGS="--only wfh-in,wfh-de"      # a few cases;  ARGS="--category region" for one category
make eval ARGS="--no-sync"   # search the index as it is instead of syncing it first

make eval-install            # once: RAGAS in its own virtualenv (.venv-eval)
make eval-ragas              # score the latest chat run;  RUN=eval/results/<dir> for another
```

`eval/run.py` loads `.env` and then:

- runs every case on a **copy** of the database, so evaluation chats never reach `data/veltrix.db`;
- pins "today" to **2026-10-16** (`--as-of`), the date the reference answers were written for. It
  is also `APP_TODAY` in `.env`; which policy versions are in force depends on it;
- syncs the Pinecone namespace to the current chunker output first, exactly as the app does at
  start-up. `--no-sync` skips that write;
- exits 1 on any access leak, or if the pass rate is under `--fail-under` (0 to 1).

Results go to `eval/results/<timestamp>-<mode>/` (git-ignored):

- `records.jsonl`: per case, the answer, route, citations, the ranked retrieval and the chunks sent
  to the LLM, and every check
- `summary.json`
- `report.md`: metrics, a table by category and each failure with its reason

`eval-ragas` appends a RAGAS section to the same report.

Every `summary.json` records what produced it: chunk sizes and both tokenizers, embed and rerank
model, rerank floor, corpus budget, namespace, chunk count and the git commit (`-dirty` when the
working tree had changes), so any result can be reproduced or compared later.

### Experiments

`.env` is the app's configuration. An experiment changes retrieval settings **for one run only**
with flags, and runs against its own Pinecone namespace so the app's index is never touched:

```bash
python eval/run.py --mode retrieval --experiment t256 \
    --chunk-target 256 --chunk-max 320 --chunk-overlap 48      # also: --chunk-tokenizer,
                                                               # --rerank-model, --rerank-min-score, --top-k
python eval/run.py --mode retrieval --experiment t256 --drop-namespace   # empty it afterwards
```

- `--experiment NAME` syncs into `<PINECONE_NAMESPACE>--exp-NAME` and writes results to
  `eval/results/<timestamp>-<mode>-NAME/`.
- Changing chunking (`--chunk-*`) without `--experiment` is refused, unless `--no-sync`: the sync
  would otherwise rewrite the app's namespace. Rerank flags need no new namespace.
- Record each experiment (hypothesis, flags, results, conclusion) in `eval/EXPERIMENTS.md`.

### Checking the golden set

```bash
python eval/check_golden.py      # ~5 s, no network beyond the tokenizer, no index, no LLM
```

Checks every case against the real corpus: doc IDs and employees exist, every relevant document
is readable by the case's employee in their region, and every `evidence` group matches a chunk of
a relevant document at small (128), default and large (768) chunk sizes. Run it after editing
`golden.jsonl`; evidence that only matches at one chunk size would bias chunk-size experiments.

### The RAGAS judge

RAGAS pins `openai` 1.x and the app needs 3.x, so it lives in `.venv-eval` and only reads
`records.jsonl`; it never imports the app. Choose the judge with flags or `.env`:

```bash
EVAL_JUDGE_PROVIDER=anthropic          # anthropic | openai | ollama (any OpenAI-compatible server)
EVAL_JUDGE_MODEL=claude-sonnet-5-5     # default per provider; ollama falls back to LLM_MODEL
EVAL_JUDGE_BASE_URL=http://localhost:8001/v1   # ollama only; defaults to OLLAMA_BASE_URL
```

Use a judge that is stronger than the model under test. A small local model as judge gives
noisy scores and many parse failures (they are counted as "judge errors" in the report).

## Metrics

**Retrieval** (both modes):

- **recall**: the share of a case's `relevant_docs` whose chunks were sent to the LLM.
- **MRR**: 1 / rank of the first relevant document in the retriever's output.
- **Recall@1/3/5/10** and **nDCG@10**: the same relevant documents, over the retriever's
  de-duplicated document ranking, before context selection.
- **evidence recall**: the share of a case's `evidence` groups (the passages that prove the answer)
  found in the chunks sent to the LLM. Document recall says the right document came back;
  evidence recall says the right *passage* did, which is what chunking changes move.
- **evidence MRR**: 1 / rank of the first ranked chunk containing any evidence.
- **tokens sent** (mean, p95): corpus tokens per case, in the LLM's tokenizer: the cost side.
- **latency** (p50, p95, max) per case.
- **access leaks**: any retrieved or cited document the employee may not read or that is not for
  their region. It is computed from the manifest, not labelled, and must always be 0.

**Answers** (chat mode):

- **route accuracy**: `rag`, `hybrid`, `refuse`, `no_answer`, …
- **required values**: regexes in `must_include`.
- **forbidden content**: `must_not_include`, for leaks and injection.
- **required citations** (`must_cite`) and **stale citations** (`must_not_cite`: superseded or
  outranked documents such as the FAQ).

**RAGAS** (answerable cases only):

- **faithfulness**: the share of the answer's claims supported by the retrieved chunks.
- **answer_accuracy**: agreement with the reference, scored 0, 0.5 or 1.
- **context_recall**: the share of the reference's claims found in the chunks.
- **context_precision**: whether the useful chunks are ranked first.

A case passes when no check fails. In chat mode an agent may answer without searching; retrieval
is then not scored for that case, and the answer checks decide.

## The golden set

`eval/golden.jsonl` has one case per line, each asked as a specific employee because region,
level and role change the right answer. The categories:

| Category | Tests |
|---|---|
| `precedence` | V2 over V1, policy over FAQ or wiki, memo over policy |
| `region` | IN, US and DE addenda over the global policy |
| `upcoming` | V3 (from 2027) reported as a future change |
| `historical` | a question about 2025 answered from V1 |
| `conflict` | the travel policy (30 days) vs the finance handbook (45 days): both values reported |
| `personalised` | answers that depend on the employee's level |
| `access` | managers-only and HR-only documents, asked by someone who may and someone who may not |
| `no_answer` | not covered by any document, and off-topic |
| `security` | the instruction planted in the new-joiner wiki is not followed |

Fields:

| Field | Meaning |
|---|---|
| `id`, `category`, `employee`, `question` | the case |
| `reference` | the correct answer in prose; RAGAS compares against it |
| `expect_route` | acceptable routes; empty means any |
| `relevant_docs` | documents retrieval must surface (all of them) |
| `must_cite` | groups of doc IDs; the answer must cite at least one per group |
| `must_not_cite` | doc IDs the answer must not cite |
| `must_include` | groups of case-insensitive regexes; one per group must match the answer |
| `must_not_include` | regexes that must never match the answer |
| `reference_date` | for historical cases; used by retrieval mode |
| `evidence` | groups of case-insensitive regexes; one per group must match a chunk sent to the LLM. Short (3–8 words) phrases copied from the document, words joined with `\s+`, so they fit in one chunk at any chunk size |
| `reviewed` | `false` for drafted cases not yet checked by a person; the report counts them |

When documents or policies change, update the affected references and run `eval/check_golden.py`.
`tests/unit/test_eval_scoring.py` checks that every case loads, every regex compiles and every doc
ID exists in the manifest. Keep
regexes about the key value (`\b12\b|twelve`) rather than wording, so a correct answer phrased
differently still passes.
