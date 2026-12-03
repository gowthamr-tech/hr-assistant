"""Check the golden set (eval/golden.jsonl) against the real corpus, manifest and employees.

    python eval/check_golden.py                 # all cases
    python eval/check_golden.py --golden other.jsonl

For every case it checks that:
* named documents exist in the manifest and named employees in the database;
* every relevant document is one this employee may read and that applies to their region
  (otherwise the case contradicts the access rules);
* every evidence group matches at least one chunk of a relevant document, under each chunk
  configuration in SWEEP. Evidence that only matches at one chunk size would make chunk-size
  experiments measure the evidence instead of the chunker.

No network beyond loading the tokenizer, no index sync, no LLM. Exit 1 when anything fails.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import logging
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402
from app.db import repositories as repo  # noqa: E402
from app.db.database import connection  # noqa: E402
from app.ingestion import extractors  # noqa: E402
from app.ingestion.chunker import ChunkConfig, chunk_document  # noqa: E402
from app.ingestion.pipeline import extract_document, load_manifest  # noqa: E402
from app.llm import tokens  # noqa: E402
from app.policy.eligibility import is_for_region, is_readable  # noqa: E402
from eval.common import load_env_file  # noqa: E402
from eval.scoring import load_cases  # noqa: E402

# Small, default-sized and large chunks: the range chunk-size experiments sweep.
SWEEP = (ChunkConfig(128, 160, 16), ChunkConfig(), ChunkConfig(768, 900, 96))


def _matches(pattern: str, text: str) -> bool:
    return re.search(pattern, text, flags=re.IGNORECASE) is not None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--golden", default=str(ROOT / "eval" / "golden.jsonl"))
    ap.add_argument("--env-file", default=str(ROOT / ".env"))
    args = ap.parse_args()

    load_env_file(args.env_file)
    get_settings.cache_clear()
    logging.disable(logging.WARNING)
    settings = get_settings()
    tokens.configure(settings.chunk_tokenizer, settings.llm_tokenizer)
    cases = load_cases(args.golden)  # schema and regex errors fail here

    metas, _ = load_manifest(settings.manifest_path)
    docs = {m.doc_id: m for m in metas}
    extracted = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for m in metas:
            try:
                extracted[m.doc_id] = extract_document(m, Path(settings.corpus_dir), extractors.tesseract_ocr)
            except Exception as exc:  # reported per case below if a case needs this document
                print(f"warning: {m.doc_id} could not be extracted: {exc}", file=sys.stderr)
    chunk_texts = {cfg: {doc_id: [c.text for c in chunk_document(x, cfg)] for doc_id, x in extracted.items()}
                   for cfg in SWEEP}

    problems: dict[str, list[str]] = {}
    with connection(settings.db_path) as conn:
        for case in cases:
            out = problems.setdefault(case.id, [])
            named = set(case.relevant_docs) | set(case.must_not_cite) | {d for g in case.must_cite for d in g}
            out += [f"unknown document {d}" for d in sorted(named - set(docs))]
            employee = repo.get_employee(conn, case.employee)
            if employee is None:
                out.append(f"unknown employee {case.employee}")
                continue
            for d in case.relevant_docs:
                if d in docs and not (is_readable(docs[d], employee) and is_for_region(docs[d], employee)):
                    out.append(f"relevant document {d} is forbidden for {case.employee}")
            for group in case.evidence:
                for cfg in SWEEP:
                    texts = [t for d in case.relevant_docs for t in chunk_texts[cfg].get(d, [])]
                    if not any(_matches(p, t) for p in group for t in texts):
                        out.append(f"evidence /{'|'.join(group)}/ matches no chunk of {case.relevant_docs} "
                                   f"at {cfg.target_tokens}/{cfg.max_tokens}/{cfg.overlap_tokens}")
                        break
            if case.evidence and not case.relevant_docs:
                out.append("evidence given but no relevant_docs to find it in")

    failed = {cid: p for cid, p in problems.items() if p}
    with_evidence = sum(1 for c in cases if c.evidence)
    unreviewed = sum(1 for c in cases if not c.reviewed)
    for cid, ps in failed.items():
        for p in ps:
            print(f"FAIL {cid}: {p}")
    print(f"{len(cases)} cases · {with_evidence} with evidence · {unreviewed} not yet reviewed · "
          f"{len(failed)} with problems")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
