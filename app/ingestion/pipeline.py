"""Ingestion: manifest + corpus -> extracted blocks -> chunks -> Pinecone index + holiday table.

Extraction and chunking run from scratch on every start, so a replaced ./data folder is always
picked up. The Pinecone namespace is then synced to the new chunks: changed chunks are
re-embedded, unchanged ones are left alone, and chunks no longer in the corpus are deleted.

Every document gets a DocTrace (app/ingestion/trace.py): the step-by-step log, extracted blocks,
sections and chunks, shown by the documents page (/ui/documents). add_document / remove_document
apply one upload or removal to a running knowledge base without re-ingesting the whole corpus.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Callable, Optional

from app.db import repositories as repo
from app.db.database import connection
from app.ingestion import extractors
from app.ingestion.chunker import DEFAULT_CHUNKING, ChunkConfig, chunk_document
from app.ingestion.holidays import extract_holidays
from app.ingestion.models import Chunk, DocMeta, ExtractedDoc
from app.ingestion.trace import DocTrace, EventLog, SectionInfo, capture_logs, chunk_overlaps
from app.llm.tokens import count_chunk_tokens
from app.retrieval.retriever import Retriever, SearchBackend, index_docs

log = logging.getLogger(__name__)

VALID_DOC_TYPES = {"policy", "addendum", "memo", "handbook", "calendar", "faq", "wiki"}
VALID_ACCESS = {"all", "managers", "hr"}
FORMATS = {".pdf": "PDF", ".docx": "Word", ".html": "HTML", ".htm": "HTML", ".md": "Markdown",
           ".markdown": "Markdown", ".txt": "Plain text"}


@dataclass
class IngestionReport:
    documents: int = 0
    chunks: int = 0
    ocr_documents: list[str] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)
    skipped_manifest_entries: int = 0
    holidays: dict[str, int] = field(default_factory=dict)
    seconds: float = 0.0
    search_backend: str = "none"
    index_synced: bool = False
    index_sync: dict[str, int] = field(default_factory=dict)


@dataclass
class KnowledgeBase:
    docs: dict[str, DocMeta]
    chunks: list[Chunk]
    retriever: Retriever
    holidays_by_doc: dict[str, list[date]]
    report: IngestionReport
    holiday_names: dict[tuple[str, date], str] = field(default_factory=dict)
    traces: dict[str, DocTrace] = field(default_factory=dict)   # doc_id -> how it was processed
    run_log: EventLog = field(default_factory=EventLog)          # the start-up ingestion run

    def chunk(self, chunk_id: str) -> Chunk:
        return self._by_id[chunk_id]

    def __post_init__(self) -> None:
        self._by_id = {c.chunk_id: c for c in self.chunks}


def parse_manifest_entry(entry: dict) -> DocMeta:
    """One manifest entry -> DocMeta. Raises KeyError / ValueError / TypeError when malformed."""
    if not isinstance(entry, dict):
        raise TypeError("manifest entry must be an object")
    regions = entry["regions"]
    if isinstance(regions, str):
        regions = [regions]
    meta = DocMeta(
        doc_id=str(entry["doc_id"]).strip(),
        file=str(entry["file"]).strip(),
        title=str(entry.get("title") or entry["doc_id"]).strip(),
        doc_type=str(entry["doc_type"]).strip().lower(),
        regions=tuple(str(r).strip().upper() for r in regions),
        effective_date=date.fromisoformat(str(entry["effective_date"]).strip()),
        access_level=str(entry["access_level"]).strip().lower(),
    )
    if not meta.doc_id:
        raise ValueError("missing doc_id")
    if not meta.regions or not all(meta.regions):
        raise ValueError("regions must not be empty")
    if meta.access_level not in VALID_ACCESS:
        raise ValueError(f"unknown access_level {meta.access_level!r}")
    if meta.doc_type not in VALID_DOC_TYPES:
        log.warning("manifest entry has unknown doc_type; treated as low authority",
                    extra={"doc_id": meta.doc_id, "doc_type": meta.doc_type})
    return meta


def manifest_entry(meta: DocMeta) -> dict:
    return {"doc_id": meta.doc_id, "file": meta.file, "title": meta.title, "doc_type": meta.doc_type,
            "regions": list(meta.regions), "effective_date": meta.effective_date.isoformat(),
            "access_level": meta.access_level}


def load_manifest(path: str) -> tuple[list[DocMeta], int]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("manifest.json must be a JSON array")
    docs, skipped, seen = [], 0, set()
    for i, entry in enumerate(raw):
        try:
            meta = parse_manifest_entry(entry)
            if meta.doc_id in seen:
                raise ValueError("duplicate doc_id")
            seen.add(meta.doc_id)
            docs.append(meta)
        except (KeyError, ValueError, TypeError) as exc:
            skipped += 1
            log.error("skipping malformed manifest entry", extra={"index": i, "error": type(exc).__name__,
                                                                   "detail": str(exc)[:200]})
    return docs, skipped


def extract_document(meta: DocMeta, corpus_dir: Path, ocr: Optional[extractors.OcrFn]) -> ExtractedDoc:
    path = (corpus_dir / meta.file).resolve()
    if corpus_dir.resolve() not in path.parents:
        raise ValueError("file path escapes CORPUS_DIR")
    if not path.is_file():
        raise FileNotFoundError(meta.file)
    suffix = path.suffix.lower()
    used_ocr, paginated = False, False
    if suffix == ".pdf":
        blocks, used_ocr = extractors.extract_pdf(path, ocr)
        paginated = True
    elif suffix == ".docx":
        blocks = extractors.extract_docx(path)
    elif suffix in (".html", ".htm"):
        blocks = extractors.extract_html(path)
    elif suffix in (".md", ".markdown"):
        blocks = extractors.extract_markdown(path)
    elif suffix == ".txt":
        blocks = extractors.extract_plain_text(path)
    else:
        raise ValueError(f"unsupported file type {suffix}")
    has_headings = any(b.kind == "heading" for b in blocks)
    if not any(b.kind != "heading" for b in blocks):
        raise ValueError("no text extracted")
    return ExtractedDoc(meta=meta, blocks=blocks, paginated=paginated, used_ocr=used_ocr, has_headings=has_headings)


def _size(n: int) -> str:
    return f"{n / 1024 / 1024:.1f} MB" if n >= 1024 * 1024 else f"{n / 1024:.1f} KB"


@dataclass
class ProcessedDoc:
    meta: DocMeta
    extracted: Optional[ExtractedDoc]
    chunks: list[Chunk]                       # after removing duplicates
    holidays: list[tuple[date, str]]
    trace: DocTrace


def process_document(meta: DocMeta, corpus: Path, ocr: Optional[extractors.OcrFn],
                     trace: Optional[DocTrace] = None, finish: bool = True,
                     chunking: ChunkConfig = DEFAULT_CHUNKING) -> ProcessedDoc:
    """Extract, section, chunk and dedupe one document, recording every step in its trace.
    An extraction failure is recorded as trace.status == "failed" with no chunks. On success the
    trace is marked "ok" unless `finish` is False (the caller still has steps to log)."""
    trace = trace or DocTrace(meta.doc_id, meta.file, meta.title)
    trace.title = trace.title or meta.title
    trace.status = "processing"
    out = ProcessedDoc(meta, None, [], [], trace)
    with capture_logs(trace):
        try:
            path = corpus / meta.file
            suffix = path.suffix.lower()
            trace.format = FORMATS.get(suffix, suffix or "unknown")
            if path.is_file():
                trace.file_bytes = path.stat().st_size
            trace.log("read", f"Reading {trace.file} ({trace.format}, {_size(trace.file_bytes or 0)})",
                      file=trace.file, bytes=trace.file_bytes)
            extracted = extract_document(meta, corpus, ocr)
        except Exception as exc:
            error = f"{type(exc).__name__}: {str(exc)[:200]}"
            trace.log("extract", f"Extraction failed: {error}", level="error")
            trace.finish("failed", error)
            return out
        out.extracted = extracted
        trace.blocks, trace.paginated, trace.used_ocr = extracted.blocks, extracted.paginated, extracted.used_ocr
        kinds = {k: sum(1 for b in extracted.blocks if b.kind == k) for k in ("heading", "text", "table")}
        pages = len({b.page for b in extracted.blocks if b.page is not None})
        where = f" across {pages} page(s)" if extracted.paginated else ""
        trace.log("extract", f"Extracted {len(extracted.blocks)} blocks{where}: {kinds['heading']} headings, "
                             f"{kinds['text']} text, {kinds['table']} tables", pages=pages, **kinds)
        if extracted.used_ocr:
            trace.log("extract", "Some pages had no text layer; their text was recognised with OCR (Tesseract)",
                      level="warning")
        if not extracted.has_headings:
            trace.log("sections", "No headings found: the document is one section"
                      + (", and chunks never cross a page boundary" if extracted.paginated else ""), level="warning")

        sections: list[dict] = []
        all_chunks = chunk_document(extracted, chunking, sections_out=sections)
        trace.sections = [SectionInfo(index=i, **s) for i, s in enumerate(sections)]
        trace.chunks = all_chunks
        trace.log("sections", f"Grouped into {len(sections)} section(s) by heading hierarchy",
                  sections=len(sections))
        overlaps = chunk_overlaps(all_chunks, trace.sections)
        for sec in trace.sections:
            name = sec.path or sec.heading or "(before the first heading)"
            trace.log("chunk", f"Section \u201c{name}\u201d: {sec.tokens} tokens in {sec.units} sentence/table "
                               f"unit(s) \u2192 {sec.chunk_count} chunk(s)", level="debug", section=sec.index)
            for c in all_chunks[sec.first_chunk:sec.first_chunk + sec.chunk_count]:
                ov = overlaps.get(c.chunk_id, "")
                extra = f", repeats {count_chunk_tokens(ov)} tokens of the previous chunk" if ov else ""
                trace.log("chunk", f"{c.chunk_id}: {c.token_count} tokens, cited as \u201c{c.locator}\u201d{extra}",
                          level="debug", chunk_id=c.chunk_id)
        tokens = [c.token_count for c in all_chunks]
        if tokens:
            trace.log("chunk", f"Split into {len(all_chunks)} chunk(s): {min(tokens)}\u2013{max(tokens)} tokens, "
                               f"avg {round(sum(tokens) / len(tokens))} (target {chunking.target_tokens}, "
                               f"max {chunking.max_tokens}, overlap {chunking.overlap_tokens})",
                      chunks=len(all_chunks))

        # identical repeated passages inside one document add nothing for retrieval
        first_with_text: dict[str, str] = {}
        for c in all_chunks:
            if c.text in first_with_text:
                trace.duplicates[c.chunk_id] = first_with_text[c.text]
            else:
                first_with_text[c.text] = c.chunk_id
                out.chunks.append(c)
        if trace.duplicates:
            trace.log("dedupe", f"Dropped {len(trace.duplicates)} chunk(s) whose text repeats an earlier chunk",
                      level="warning", dropped=sorted(trace.duplicates))

        if meta.doc_type == "calendar":
            out.holidays = extract_holidays(extracted)
            trace.holidays = [(d.isoformat(), n) for d, n in sorted(out.holidays)]
            if out.holidays:
                trace.log("holidays", f"Found {len(out.holidays)} holiday date(s) for the holiday table")
            else:
                trace.log("holidays", "Calendar document yielded no holiday dates", level="warning")
    trace.log("done", f"Ready: {len(out.chunks)} chunk(s) to index")
    if finish:
        trace.finish("ok")
    return out


def _holiday_rows(holidays_by_doc: dict[str, list[date]],
                  holiday_names: dict[tuple[str, date], str]) -> list[tuple[str, str, str]]:
    return [(doc_id, d.isoformat(), holiday_names.get((doc_id, d), ""))
            for doc_id, days in holidays_by_doc.items() for d in days]


def _sync_index(backend: Optional[SearchBackend], chunks: list[Chunk], titles: dict[str, str],
                report: IngestionReport, events: EventLog) -> None:
    if backend is None:
        events.log("index", "No search backend configured (PINECONE_API_KEY); chunks are not indexed",
                   level="warning")
        return
    events.log("index", f"Syncing {len(chunks)} chunk(s) to the {backend.name} index")
    try:
        report.index_sync = backend.sync(index_docs(chunks, titles))
        report.index_synced = True
        s = report.index_sync
        events.log("index", f"Index synced: {s.get('upserted', 0)} embedded/updated, "
                            f"{s.get('documents', 0) - s.get('upserted', 0)} unchanged, {s.get('deleted', 0)} deleted",
                   **s)
    except Exception as exc:
        report.index_synced = False
        # Searches still run against whatever the index already holds; the next start retries.
        log.error("search index sync failed", extra={"backend": report.search_backend}, exc_info=True)
        events.log("index", f"Index sync failed: {type(exc).__name__}: {str(exc)[:200]}", level="error")


def run_ingestion(
    corpus_dir: str,
    manifest_path: str,
    db_path: Optional[str],
    backend_factory: Optional[Callable[[], SearchBackend]] = None,
    ocr: Optional[extractors.OcrFn] = extractors.tesseract_ocr,
    rerank_min_score: float = 0.0,
    chunking: ChunkConfig = DEFAULT_CHUNKING,
) -> KnowledgeBase:
    started = time.monotonic()
    report = IngestionReport()
    run_log = EventLog()
    with capture_logs(run_log):
        metas, report.skipped_manifest_entries = load_manifest(manifest_path)
    run_log.log("upload", f"Ingestion started: {len(metas)} document(s) in the manifest"
                + (f", {report.skipped_manifest_entries} malformed entr(y/ies) skipped"
                   if report.skipped_manifest_entries else ""))
    corpus = Path(corpus_dir)

    docs: dict[str, DocMeta] = {}
    chunks: list[Chunk] = []
    holidays_by_doc: dict[str, list[date]] = {}
    holiday_names: dict[tuple[str, date], str] = {}
    traces: dict[str, DocTrace] = {}
    for meta in metas:
        done = process_document(meta, corpus, ocr, chunking=chunking)
        traces[meta.doc_id] = done.trace
        if done.extracted is None:
            report.errors[meta.doc_id] = done.trace.error or "failed"
            log.error("document ingestion failed", extra={"doc_id": meta.doc_id, "error": done.trace.error})
            continue
        docs[meta.doc_id] = meta
        if done.extracted.used_ocr:
            report.ocr_documents.append(meta.doc_id)
        chunks.extend(done.chunks)
        if meta.doc_type == "calendar":
            holidays_by_doc[meta.doc_id] = sorted({d for d, _ in done.holidays})
            for d, n in done.holidays:
                holiday_names.setdefault((meta.doc_id, d), n)
            report.holidays[meta.doc_id] = len(done.holidays)
            if not done.holidays:
                log.warning("calendar document yielded no holiday dates", extra={"doc_id": meta.doc_id})

    if db_path:
        with connection(db_path) as conn:
            repo.replace_holidays(conn, _holiday_rows(holidays_by_doc, holiday_names))

    titles = {d.doc_id: d.title for d in docs.values()}
    backend = None
    if backend_factory is None:
        log.warning("no search backend configured; retrieval is disabled (set PINECONE_API_KEY)")
    else:
        try:
            backend = backend_factory()
            report.search_backend = backend.name
        except Exception:
            log.error("search backend could not be created", exc_info=True)
            run_log.log("index", "Search backend could not be created; see the server log", level="error")
    if backend is not None or backend_factory is None:
        _sync_index(backend, chunks, titles, report, run_log)
    retriever = Retriever(chunks, titles, backend, rerank_min_score=rerank_min_score)

    report.documents = len(docs)
    report.chunks = len(chunks)
    report.seconds = round(time.monotonic() - started, 2)
    run_log.log("done", f"Ingestion finished in {report.seconds}s: {report.documents} document(s), "
                        f"{report.chunks} chunk(s)" + (f", {len(report.errors)} failed" if report.errors else ""),
                level="warning" if report.errors else "info")
    log.info("ingestion finished", extra={
        "documents": report.documents, "chunks": report.chunks, "ocr_documents": report.ocr_documents,
        "failed_documents": sorted(report.errors), "holidays": report.holidays,
        "search_backend": report.search_backend, "index_synced": report.index_synced,
        "index_sync": report.index_sync, "seconds": report.seconds,
    })
    return KnowledgeBase(docs=docs, chunks=chunks, retriever=retriever, holidays_by_doc=holidays_by_doc, report=report,
                         holiday_names=holiday_names, traces=traces, run_log=run_log)


def _rebuild(kb: KnowledgeBase, doc_id: str, processed: Optional[ProcessedDoc], db_path: Optional[str],
             events: EventLog) -> KnowledgeBase:
    """A new knowledge base equal to `kb` with `doc_id` replaced by `processed` (or removed if None)."""
    started = time.monotonic()
    docs = {k: v for k, v in kb.docs.items() if k != doc_id}
    chunks = [c for c in kb.chunks if c.doc_id != doc_id]
    holidays_by_doc = {k: v for k, v in kb.holidays_by_doc.items() if k != doc_id}
    holiday_names = {k: v for k, v in kb.holiday_names.items() if k[0] != doc_id}
    traces = {k: v for k, v in kb.traces.items() if k != doc_id}
    report = IngestionReport(ocr_documents=[d for d in kb.report.ocr_documents if d != doc_id],
                             errors={k: v for k, v in kb.report.errors.items() if k != doc_id},
                             skipped_manifest_entries=kb.report.skipped_manifest_entries,
                             holidays={k: v for k, v in kb.report.holidays.items() if k != doc_id},
                             search_backend=kb.report.search_backend)
    if processed is not None:
        meta = processed.meta
        traces[doc_id] = processed.trace
        docs[doc_id] = meta
        chunks.extend(processed.chunks)
        if processed.extracted is not None and processed.extracted.used_ocr:
            report.ocr_documents.append(doc_id)
        if meta.doc_type == "calendar":
            holidays_by_doc[doc_id] = sorted({d for d, _ in processed.holidays})
            for d, n in processed.holidays:
                holiday_names.setdefault((doc_id, d), n)
            report.holidays[doc_id] = len(processed.holidays)

    if db_path:
        with connection(db_path) as conn:
            repo.replace_holidays(conn, _holiday_rows(holidays_by_doc, holiday_names))
    titles = {d.doc_id: d.title for d in docs.values()}
    backend = kb.retriever.backend
    _sync_index(backend, chunks, titles, report, events)
    retriever = Retriever(chunks, titles, backend, rerank_min_score=kb.retriever.rerank_min_score)
    report.documents, report.chunks = len(docs), len(chunks)
    report.seconds = round(time.monotonic() - started, 2)
    return KnowledgeBase(docs=docs, chunks=chunks, retriever=retriever, holidays_by_doc=holidays_by_doc,
                         report=report, holiday_names=holiday_names, traces=traces, run_log=kb.run_log)


def add_document(kb: KnowledgeBase, processed: ProcessedDoc, db_path: Optional[str]) -> KnowledgeBase:
    """Apply one successfully processed (new or replaced) document to a running knowledge base."""
    if processed.extracted is None:
        raise ValueError("document was not processed successfully")
    new_kb = _rebuild(kb, processed.meta.doc_id, processed, db_path, processed.trace)
    processed.trace.index_sync = new_kb.report.index_sync
    return new_kb


def remove_document(kb: KnowledgeBase, doc_id: str, db_path: Optional[str], events: EventLog) -> KnowledgeBase:
    return _rebuild(kb, doc_id, None, db_path, events)
