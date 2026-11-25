"""Processing traces: a readable record of how each document was converted and split.

Every document ingested (at start-up or uploaded later) gets a DocTrace holding

* a step-by-step event log (read -> extract -> sections -> windows -> dedupe -> index),
  including any warnings the extractors logged while it was being processed;
* the extracted blocks (headings, text, tables) in reading order;
* the sections built from the heading hierarchy, with their token counts and chunk range;
* every chunk, with its tokens, locator, the text it shares with the previous chunk
  (overlap) and whether it was dropped as a duplicate.

The service-wide ACTIVITY log keeps the most recent events across all documents and runs.
Traces live in memory only; they are rebuilt on every start.
"""
from __future__ import annotations

import logging
import threading
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterator, Optional

from app.ingestion.models import Block, Chunk

MAX_ACTIVITY_EVENTS = 3000
_PREVIEW_CHARS = 280


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@dataclass
class TraceEvent:
    at: str
    elapsed_ms: int
    level: str        # info | warning | error | debug
    stage: str        # upload | read | extract | sections | chunk | dedupe | holidays | index | done | log
    message: str
    doc_id: Optional[str] = None
    data: dict[str, Any] = field(default_factory=dict)


class ActivityLog:
    """Bounded, thread-safe ring of recent events from every document and run."""

    def __init__(self, maxlen: int = MAX_ACTIVITY_EVENTS) -> None:
        self._events: deque[TraceEvent] = deque(maxlen=maxlen)
        self._lock = threading.Lock()
        self._seq = 0

    def add(self, event: TraceEvent) -> None:
        with self._lock:
            self._seq += 1
            event.data = {**event.data, "seq": self._seq}
            self._events.append(event)

    def since(self, seq: int = 0, limit: int = 500) -> list[dict]:
        with self._lock:
            items = [e for e in self._events if e.data.get("seq", 0) > seq]
        return [asdict(e) for e in items[-limit:]]

    def clear(self) -> None:
        with self._lock:
            self._events.clear()


ACTIVITY = ActivityLog()


class EventLog:
    """Events for one unit of work (a document, or a whole ingestion run)."""

    def __init__(self, doc_id: Optional[str] = None) -> None:
        self.doc_id = doc_id
        self.events: list[TraceEvent] = []
        self._started = time.monotonic()
        self._lock = threading.Lock()

    def log(self, stage: str, message: str, level: str = "info", **data: Any) -> None:
        event = TraceEvent(at=_now(), elapsed_ms=int((time.monotonic() - self._started) * 1000), level=level,
                           stage=stage, message=message, doc_id=self.doc_id, data=data)
        with self._lock:
            self.events.append(event)
        if level != "debug":
            ACTIVITY.add(TraceEvent(**{**asdict(event), "data": dict(data)}))

    def snapshot(self) -> list[dict]:
        with self._lock:
            return [asdict(e) for e in self.events]


@dataclass
class SectionInfo:
    index: int
    heading: Optional[str]
    path: str
    blocks: int
    tables: int
    units: int           # sentences + table pieces the windows were packed from
    tokens: int          # tokens in the section body before windowing
    first_chunk: int     # position in the document's chunk list (before dedupe)
    chunk_count: int


class DocTrace(EventLog):
    """Everything about how one document became chunks."""

    def __init__(self, doc_id: str, file: str, title: str = "", source: str = "startup") -> None:
        super().__init__(doc_id)
        self.file = file
        self.title = title
        self.source = source            # startup | upload | delete
        self.status = "processing"      # queued | processing | ok | failed
        self.error: Optional[str] = None
        self.started_at = _now()
        self.finished_at: Optional[str] = None
        self.file_bytes: Optional[int] = None
        self.format: Optional[str] = None
        self.paginated = False
        self.used_ocr = False
        self.blocks: list[Block] = []
        self.sections: list[SectionInfo] = []
        self.chunks: list[Chunk] = []
        self.duplicates: dict[str, str] = {}   # dropped chunk_id -> chunk_id it duplicates
        self.holidays: list[tuple[str, str]] = []
        self.index_sync: dict[str, int] = {}

    def finish(self, status: str, error: Optional[str] = None) -> None:
        self.status, self.error, self.finished_at = status, error, _now()

    # ------------------------------------------------------------------ serialisation
    def summary(self) -> dict:
        kept = [c for c in self.chunks if c.chunk_id not in self.duplicates]
        tokens = [c.token_count for c in kept]
        kinds = {"heading": 0, "text": 0, "table": 0}
        for b in self.blocks:
            kinds[b.kind] = kinds.get(b.kind, 0) + 1
        pages = sorted({b.page for b in self.blocks if b.page is not None})
        return {
            "doc_id": self.doc_id, "file": self.file, "title": self.title, "source": self.source,
            "status": self.status, "error": self.error, "started_at": self.started_at,
            "finished_at": self.finished_at, "file_bytes": self.file_bytes, "format": self.format,
            "paginated": self.paginated, "used_ocr": self.used_ocr, "pages": len(pages),
            "blocks": len(self.blocks), "block_kinds": kinds, "sections": len(self.sections),
            "chunks": len(kept), "duplicates_dropped": len(self.duplicates),
            "tokens_total": sum(tokens), "tokens_min": min(tokens) if tokens else 0,
            "tokens_max": max(tokens) if tokens else 0,
            "tokens_avg": round(sum(tokens) / len(tokens)) if tokens else 0,
            "holidays": len(self.holidays), "index_sync": self.index_sync,
        }

    def to_dict(self) -> dict:
        overlaps = chunk_overlaps(self.chunks, self.sections)
        return {
            **self.summary(),
            "events": self.snapshot(),
            "blocks_detail": [{
                "index": i, "kind": b.kind, "page": b.page, "level": b.level,
                "text": b.text if b.kind != "table" else "",
                "rows": b.rows if b.kind == "table" else [],
            } for i, b in enumerate(self.blocks)],
            "sections_detail": [asdict(s) for s in self.sections],
            "chunks_detail": [{
                "position": i, "chunk_id": c.chunk_id, "heading": c.heading, "section_path": c.section_path,
                "locator": c.locator, "page": c.page, "token_count": c.token_count, "text": c.text,
                "overlap_text": overlaps.get(c.chunk_id, ""),
                "duplicate_of": self.duplicates.get(c.chunk_id),
            } for i, c in enumerate(self.chunks)],
            "holidays_detail": [{"date": d, "name": n} for d, n in self.holidays],
        }


def _body(chunk: Chunk) -> str:
    prefix = f"## {chunk.heading}\n" if chunk.heading else ""
    return chunk.text[len(prefix):] if prefix and chunk.text.startswith(prefix) else chunk.text


def chunk_overlaps(chunks: list[Chunk], sections: list[SectionInfo]) -> dict[str, str]:
    """For each chunk, the leading text it repeats from the previous chunk of the same section."""
    out: dict[str, str] = {}
    for s in sections:
        run = chunks[s.first_chunk:s.first_chunk + s.chunk_count]
        for prev, cur in zip(run, run[1:], strict=False):
            a, b = _body(prev), _body(cur)
            for pos in range(len(a)):
                if a[pos] in " \n" or (pos and a[pos - 1] not in " \n"):
                    continue  # overlap always starts at a sentence/line boundary
                tail = a[pos:]
                if b.startswith(tail):
                    out[cur.chunk_id] = tail
                    break
    return out


def preview(text: str, n: int = _PREVIEW_CHARS) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[: n - 1] + "…"


class _CaptureHandler(logging.Handler):
    """Copies log records from one thread into a trace while a document is processed."""

    def __init__(self, trace: EventLog, thread_id: int) -> None:
        super().__init__(level=logging.INFO)
        self._trace, self._thread = trace, thread_id

    def emit(self, record: logging.LogRecord) -> None:
        if record.thread != self._thread or getattr(record, "_from_trace", False):
            return
        try:
            level = "error" if record.levelno >= logging.ERROR else "warning" if record.levelno >= logging.WARNING \
                else "info"
            self._trace.log("log", f"{record.name}: {record.getMessage()}", level=level)
        except Exception:  # a trace must never break ingestion
            self.handleError(record)


@contextmanager
def capture_logs(trace: EventLog, logger_name: str = "app") -> Iterator[None]:
    handler = _CaptureHandler(trace, threading.get_ident())
    logger = logging.getLogger(logger_name)
    logger.addHandler(handler)
    try:
        yield
    finally:
        logger.removeHandler(handler)
