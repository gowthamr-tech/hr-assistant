"""Document ingestion admin: upload documents and inspect how each one was converted and split.

    GET    /ui/documents                    the documents page (app/static/documents.html)
    GET    /admin/documents                 every document with its processing summary
    POST   /admin/documents?doc_id=..&...   upload: the request body is the raw file (202, processed in background)
    GET    /admin/documents/{doc_id}        full trace: event log, extracted blocks, sections, chunks
    DELETE /admin/documents/{doc_id}        remove from the manifest, the corpus folder and the index
    GET    /admin/activity?since=N          recent ingestion events across all documents

HR role only, with the same authentication and rate limit as /chat. Off when
DOCUMENTS_ADMIN_ENABLED=false (the default in production). An upload is written to a staging
file, extracted and chunked; only if that succeeds is it moved into the corpus folder, added to
the manifest and synced to the search index, and the running service switched to it.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Callable, Optional

from fastapi import APIRouter, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, JSONResponse, Response

from app import metrics
from app.api.middleware import request_id_from
from app.config import get_settings
from app.db import repositories as repo
from app.db.database import connection
from app.ingestion import extractors
from app.ingestion import uploads as up
from app.ingestion.models import DocMeta
from app.ingestion.pipeline import (VALID_ACCESS, VALID_DOC_TYPES, KnowledgeBase, add_document,
                                    parse_manifest_entry, process_document, remove_document)
from app.ingestion.trace import ACTIVITY, DocTrace, EventLog
from app.security.auth import UNAUTHENTICATED, authenticate
from app.state import STATE

log = logging.getLogger(__name__)
router = APIRouter()

_PAGE = Path(__file__).resolve().parent.parent / "static" / "documents.html"
OCR: Optional[extractors.OcrFn] = extractors.tesseract_ocr  # replaced in tests

# One knowledge-base change at a time; uploads queue behind each other.
_KB_LOCK = threading.Lock()
# Uploads not (yet) part of the knowledge base: queued, processing, or failed. doc_id -> trace
_JOBS: dict[str, DocTrace] = {}
_JOBS_LOCK = threading.Lock()


def _error(status: int, detail: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"detail": detail})


def _settings():
    return STATE.settings or get_settings()


def _enabled() -> bool:
    return bool(_settings().documents_admin_enabled)


@router.get("/ui/documents", include_in_schema=False)
def documents_page() -> Response:
    settings = _settings()
    if not (settings.ui_enabled and settings.documents_admin_enabled):
        return _error(404, "not found")
    return HTMLResponse(_PAGE.read_text(encoding="utf-8"))


async def _as_hr(request: Request, work: Callable[[], JSONResponse]) -> JSONResponse:
    """Authenticate, rate-limit and require the HR role, then run `work` in a worker thread."""
    if not _enabled():
        return _error(404, "not found")
    request_id = request_id_from(request.scope)
    if not STATE.ready:
        return _error(503, "service is starting")
    settings = STATE.settings
    auth = authenticate(request.headers, settings)
    employee_id = auth.employee_id
    if employee_id is None:
        if settings.auth_mode != "header":
            metrics.AUTH_FAILURES.inc()
            log.warning("authentication failed", extra={"request_id": request_id, "reason": auth.reason})
            return _error(401, UNAUTHENTICATED)
        return _error(401, "missing or unknown X-Employee-Id")
    if STATE.limiter is not None:
        retry_after = STATE.limiter.check(employee_id)
        if retry_after:
            metrics.RATE_LIMITED.inc()
            response = _error(429, "too many requests")
            response.headers["Retry-After"] = str(int(retry_after) + 1)
            return response

    def _handle() -> JSONResponse:
        with connection(settings.db_path) as conn:
            requester = repo.get_employee(conn, employee_id)
        if requester is None:
            return _error(401, UNAUTHENTICATED if settings.auth_mode != "header" else "missing or unknown X-Employee-Id")
        if requester.role != "hr":
            return _error(403, "only the HR team can manage documents")
        response = work()
        log.info("documents api", extra={"request_id": request_id, "employee_id": requester.employee_id,
                                         "method": request.method, "status": response.status_code})
        return response

    try:
        return await run_in_threadpool(_handle)
    except Exception:
        log.exception("documents api failed", extra={"request_id": request_id})
        return _error(500, "internal error")


# ---------------------------------------------------------------------------- read
def _meta_dict(meta: Optional[DocMeta]) -> dict:
    if meta is None:
        return {}
    return {"doc_type": meta.doc_type, "regions": list(meta.regions),
            "effective_date": meta.effective_date.isoformat(), "access_level": meta.access_level}


def _manifest_metas(settings) -> dict[str, DocMeta]:
    out = {}
    try:
        for e in up.read_manifest(settings.manifest_path):
            try:
                m = parse_manifest_entry(e)
                out.setdefault(m.doc_id, m)
            except (KeyError, ValueError, TypeError):
                continue
    except Exception:
        log.warning("could not read the manifest for the documents page", exc_info=True)
    return out


def _find_trace(doc_id: str) -> Optional[DocTrace]:
    with _JOBS_LOCK:
        job = _JOBS.get(doc_id)
    if job is not None:
        return job
    kb = STATE.kb
    return kb.traces.get(doc_id) if kb else None


@router.get("/admin/documents")
async def list_documents(request: Request) -> JSONResponse:
    def work() -> JSONResponse:
        kb: KnowledgeBase = STATE.kb
        metas = _manifest_metas(STATE.settings)
        rows: dict[str, dict] = {}
        for doc_id, trace in kb.traces.items():
            rows[doc_id] = {**trace.summary(), **_meta_dict(kb.docs.get(doc_id) or metas.get(doc_id)),
                            "live": doc_id in kb.docs}
        with _JOBS_LOCK:
            jobs = list(_JOBS.items())
        for doc_id, trace in jobs:  # an upload in progress (or failed) shadows the live version
            live = doc_id in kb.docs
            rows[doc_id] = {**trace.summary(), **_meta_dict(metas.get(doc_id) or kb.docs.get(doc_id)), "live": live}
        r = kb.report
        return JSONResponse({
            "documents": sorted(rows.values(), key=lambda d: (d.get("title") or d["doc_id"]).lower()),
            "totals": {"documents": len(kb.docs), "chunks": len(kb.chunks), "failed": len(r.errors),
                       "search_backend": r.search_backend, "index_synced": r.index_synced,
                       "index_sync": r.index_sync},
            "options": {"doc_types": sorted(VALID_DOC_TYPES), "access_levels": sorted(VALID_ACCESS),
                        "max_upload_bytes": up.MAX_UPLOAD_BYTES,
                        "chunking": {**STATE.settings.chunking.as_dict(),
                                     "tokenizer": STATE.settings.chunk_tokenizer}},
        })
    return await _as_hr(request, work)


@router.get("/admin/documents/{doc_id}")
async def get_document(request: Request, doc_id: str) -> JSONResponse:
    def work() -> JSONResponse:
        trace = _find_trace(doc_id)
        if trace is None:
            return _error(404, "no such document")
        kb = STATE.kb
        meta = kb.docs.get(doc_id) or _manifest_metas(STATE.settings).get(doc_id)
        return JSONResponse({**trace.to_dict(), **_meta_dict(meta), "live": doc_id in kb.docs})
    return await _as_hr(request, work)


@router.get("/admin/activity")
async def activity(request: Request) -> JSONResponse:
    raw = request.query_params.get("since", "0")
    since = int(raw) if raw.isdigit() else 0

    def work() -> JSONResponse:
        events = ACTIVITY.since(since)
        last = events[-1]["data"]["seq"] if events else since
        return JSONResponse({"events": events, "last": last})
    return await _as_hr(request, work)


# ---------------------------------------------------------------------------- upload
async def _read_upload(request: Request) -> Optional[bytes]:
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > up.MAX_UPLOAD_BYTES:
        return None
    parts, size = [], 0
    async for part in request.stream():
        size += len(part)
        if size > up.MAX_UPLOAD_BYTES:
            return None
        parts.append(part)
    return b"".join(parts)


def _meta_from_query(q, file_name: str) -> DocMeta:
    doc_id = (q.get("doc_id") or "").strip()
    if not up.DOC_ID_RE.match(doc_id):
        raise ValueError("doc_id must be 1-80 letters, digits, '.', '_' or '-'")
    regions = [r.strip() for r in (q.get("regions") or "").split(",") if r.strip()]
    if not regions:
        raise ValueError("choose at least one region (GLOBAL for every region)")
    doc_type = (q.get("doc_type") or "").strip().lower()
    if doc_type not in VALID_DOC_TYPES:
        raise ValueError(f"doc_type must be one of {', '.join(sorted(VALID_DOC_TYPES))}")
    effective = (q.get("effective_date") or date.today().isoformat()).strip()
    return parse_manifest_entry({
        "doc_id": doc_id, "file": file_name, "title": (q.get("title") or "").strip()[:200] or doc_id,
        "doc_type": doc_type, "regions": regions, "effective_date": effective,
        "access_level": (q.get("access_level") or "all").strip(),
    })


def _swap(kb: KnowledgeBase) -> None:
    """Point the running service at a new knowledge base. In-flight chats finish on the old one."""
    from app.orchestration.orchestrator import Orchestrator

    STATE.kb = kb
    if STATE.orchestrator is not None:
        STATE.orchestrator = Orchestrator(kb, STATE.orchestrator.llm, STATE.settings)


def _ingest_upload(meta: DocMeta, staged: str, trace: DocTrace) -> None:
    settings = STATE.settings
    corpus = Path(settings.corpus_dir)
    with _KB_LOCK:
        trace.status = "processing"
        try:
            processed = process_document(replace(meta, file=staged), corpus, OCR, trace, finish=False,
                                         chunking=settings.chunking)
            if processed.extracted is None:
                trace.log("upload", "Upload discarded: the corpus, manifest and index are unchanged", level="error")
                return
            entries = up.read_manifest(settings.manifest_path)
            previous = up.find_entry(entries, meta.doc_id)
            (corpus / staged).replace(corpus / meta.file)
            staged = ""
            trace.file = meta.file
            trace.log("upload", f"Saved as {meta.file} in the corpus folder")
            up.upsert_entry(settings.manifest_path, meta)
            trace.log("upload", "Manifest updated" + (" (replaced the previous entry)" if previous else ""))
            processed.meta = meta
            new_kb = add_document(STATE.kb, processed, settings.db_path)
            _swap(new_kb)
            old_file = str(previous.get("file", "")).strip() if isinstance(previous, dict) else ""
            if old_file and old_file != meta.file and up.file_owner(up.read_manifest(settings.manifest_path),
                                                                    old_file) is None:
                if up.delete_corpus_file(settings.corpus_dir, old_file):
                    trace.log("upload", f"Removed the replaced file {old_file}")
            trace.log("done", f"Live: the assistant now uses the {len(processed.chunks)} chunk(s) of this document")
            trace.finish("ok")
            with _JOBS_LOCK:
                if _JOBS.get(meta.doc_id) is trace:
                    del _JOBS[meta.doc_id]
        except Exception as exc:
            log.exception("document upload failed", extra={"doc_id": meta.doc_id})
            trace.log("upload", f"Upload failed: {type(exc).__name__}: {str(exc)[:200]}", level="error")
            trace.finish("failed", f"{type(exc).__name__}: {str(exc)[:200]}")
        finally:
            if staged:
                (corpus / staged).unlink(missing_ok=True)
            if trace.status == "processing":
                trace.finish("failed", trace.error or "processing stopped")


@router.post("/admin/documents")
async def upload_document(request: Request) -> JSONResponse:
    q = request.query_params
    try:
        file_name = up.safe_filename(q.get("filename") or "")
        meta = _meta_from_query(q, file_name)
    except (KeyError, ValueError, TypeError) as exc:
        return _error(400, str(exc) or "invalid document details")
    replacing_ok = q.get("replace") in ("1", "true", "yes")
    data = await _read_upload(request)
    if data is None:
        return _error(413, f"file is larger than {up.MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
    if not data:
        return _error(400, "the request body must be the file's contents")

    def work() -> JSONResponse:
        settings = STATE.settings
        with _JOBS_LOCK:
            job = _JOBS.get(meta.doc_id)
            if job is not None and job.status in ("queued", "processing"):
                return _error(409, f"{meta.doc_id} is already being processed")
        entries = up.read_manifest(settings.manifest_path)
        existing = up.find_entry(entries, meta.doc_id)
        if existing is not None and not replacing_ok:
            return _error(409, f"{meta.doc_id} already exists; upload again with replace=true to replace it")
        owner = up.file_owner(entries, file_name)
        if owner is not None and owner != meta.doc_id:
            return _error(409, f"{file_name} is already used by {owner}; rename the file")
        if owner is None and (Path(settings.corpus_dir) / file_name).exists():
            return _error(409, f"{file_name} already exists in the corpus folder; rename the file")

        staged = up.staging_name(file_name)
        up.write_staged(settings.corpus_dir, staged, data)
        trace = DocTrace(meta.doc_id, file_name, meta.title, source="upload")
        trace.status = "queued"
        trace.log("upload", f"Received {file_name} ({len(data):,} bytes)"
                  + (", replacing the current version" if existing else ""), bytes=len(data))
        with _JOBS_LOCK:
            _JOBS[meta.doc_id] = trace
        threading.Thread(target=_ingest_upload, args=(meta, staged, trace), daemon=True,
                         name=f"upload-{meta.doc_id}").start()
        return JSONResponse(status_code=202, content={"doc_id": meta.doc_id, "status": trace.status})
    return await _as_hr(request, work)


@router.delete("/admin/documents/{doc_id}")
async def delete_document(request: Request, doc_id: str) -> JSONResponse:
    def work() -> JSONResponse:
        settings = STATE.settings
        with _JOBS_LOCK:
            job = _JOBS.get(doc_id)
            if job is not None and job.status in ("queued", "processing"):
                return _error(409, f"{doc_id} is being processed; try again when it finishes")
        with _KB_LOCK:
            removed = up.remove_entry(settings.manifest_path, doc_id)
            kb = STATE.kb
            if removed is None and doc_id not in kb.traces and job is None:
                return _error(404, "no such document")
            events = EventLog(doc_id)
            events.log("delete", f"Removing {doc_id}")
            file_name = str(removed.get("file", "")).strip() if isinstance(removed, dict) else ""
            if file_name and up.file_owner(up.read_manifest(settings.manifest_path), file_name) is None:
                if up.delete_corpus_file(settings.corpus_dir, file_name):
                    events.log("delete", f"Deleted {file_name} from the corpus folder")
            _swap(remove_document(kb, doc_id, settings.db_path, events))
            with _JOBS_LOCK:
                _JOBS.pop(doc_id, None)
            events.log("done", f"{doc_id} removed")
            return JSONResponse({"doc_id": doc_id, "events": events.snapshot()})
    return await _as_hr(request, work)
