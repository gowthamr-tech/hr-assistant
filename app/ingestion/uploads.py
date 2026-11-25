"""File-system side of document uploads: safe names, staging files and manifest edits.

The manifest is rewritten atomically (temp file + rename), and entries this module does not
touch, malformed ones included, are kept exactly as they were.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import uuid
from pathlib import Path
from typing import Optional

from app.ingestion.models import DocMeta
from app.ingestion.pipeline import FORMATS, manifest_entry

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
DOC_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
STAGING_PREFIX = ".upload-"


def safe_filename(name: str) -> str:
    """A plain file name for the corpus folder, or ValueError. Keeps the extension."""
    base = os.path.basename((name or "").replace("\\", "/")).strip()
    stem, dot, ext = base.rpartition(".")
    if not dot or not stem:
        raise ValueError("file name must have an extension")
    ext = "." + ext.lower()
    if ext not in FORMATS:
        raise ValueError(f"unsupported file type {ext}; use one of {', '.join(sorted(set(FORMATS)))}")
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")[:100]
    if not stem:
        raise ValueError("file name has no usable characters")
    return stem + ext


def staging_name(final_name: str) -> str:
    return f"{STAGING_PREFIX}{uuid.uuid4().hex[:12]}-{final_name}"


def write_staged(corpus_dir: str, name: str, data: bytes) -> Path:
    path = Path(corpus_dir) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def read_manifest(path: str) -> list:
    p = Path(path)
    if not p.exists():
        return []
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("manifest.json must be a JSON array")
    return raw


def _write_manifest(path: str, entries: list) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".manifest-", suffix=".json", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(entries, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _entry_id(entry) -> Optional[str]:
    return str(entry.get("doc_id", "")).strip() if isinstance(entry, dict) else None


def find_entry(entries: list, doc_id: str) -> Optional[dict]:
    return next((e for e in entries if _entry_id(e) == doc_id), None)


def file_owner(entries: list, file_name: str) -> Optional[str]:
    """doc_id of the manifest entry that uses `file_name`, if any."""
    for e in entries:
        if isinstance(e, dict) and str(e.get("file", "")).strip() == file_name:
            return _entry_id(e)
    return None


def upsert_entry(manifest_path: str, meta: DocMeta) -> Optional[dict]:
    """Add or replace the entry for meta.doc_id. Returns the entry it replaced, if any."""
    entries = read_manifest(manifest_path)
    new = manifest_entry(meta)
    for i, e in enumerate(entries):
        if _entry_id(e) == meta.doc_id:
            entries[i] = new
            _write_manifest(manifest_path, entries)
            return e
    entries.append(new)
    _write_manifest(manifest_path, entries)
    return None


def remove_entry(manifest_path: str, doc_id: str) -> Optional[dict]:
    entries = read_manifest(manifest_path)
    removed = find_entry(entries, doc_id)
    if removed is not None:
        _write_manifest(manifest_path, [e for e in entries if _entry_id(e) != doc_id])
    return removed


def delete_corpus_file(corpus_dir: str, file_name: str) -> bool:
    """Delete a corpus file by its manifest name; never anything outside the corpus folder."""
    corpus = Path(corpus_dir).resolve()
    path = (corpus / file_name).resolve()
    if corpus not in path.parents or not path.is_file():
        return False
    path.unlink()
    return True
