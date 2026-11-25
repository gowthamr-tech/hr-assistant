"""Documents admin: upload, processing traces, replacement, removal and access control."""
from __future__ import annotations

import json
import shutil
import time

import pytest
from fastapi.testclient import TestClient

from app.api import documents as docs_api
from app.ingestion.pipeline import run_ingestion
from app.main import app, initialise
from app.state import STATE
from tests.conftest import make_settings
from tests.fake_search import FakeSearchBackend
from tests.fakes import ScriptedAgents, make_client

HR, EMPLOYEE = {"X-Employee-Id": "E100"}, {"X-Employee-Id": "E201"}

POLICY_MD = """# Sabbatical Policy

## 1. Eligibility

Employees with five years of continuous service may take a sabbatical. Requests need manager approval.

## 2. Length

A sabbatical lasts between one and three months. It is unpaid.

| Service | Maximum length |
| --- | --- |
| 5-9 years | 1 month |
| 10+ years | 3 months |
"""


@pytest.fixture
def client(corpus_root, db_path, tmp_path, monkeypatch):
    """A running service over a private copy of the corpus and manifest (uploads write to both)."""
    root = tmp_path / "data"
    shutil.copytree(corpus_root / "corpus", root / "corpus")
    shutil.copy(corpus_root / "manifest.json", root / "manifest.json")
    settings = make_settings(root, db_path)
    backend = FakeSearchBackend()
    kb = run_ingestion(settings.corpus_dir, settings.manifest_path, str(db_path), lambda: backend)
    monkeypatch.setattr(docs_api, "OCR", None)
    llm, _ = make_client(ScriptedAgents({}))
    initialise(settings, llm=llm, kb=kb)
    assert STATE.ready
    c = TestClient(app)
    c.root, c.backend = root, backend
    yield c
    docs_api._JOBS.clear()
    STATE.ready = False


def _upload(client, body: bytes, replace: bool = False, **params):
    q = {"filename": "sabbatical.md", "doc_id": "POL-SABBATICAL", "title": "Sabbatical Policy",
         "doc_type": "policy", "regions": "GLOBAL", "effective_date": "2026-01-01", "access_level": "all", **params}
    if replace:
        q["replace"] = "true"
    return client.post("/admin/documents", params=q, content=body, headers=HR)


def _wait(client, doc_id: str) -> dict:
    for _ in range(200):
        r = client.get(f"/admin/documents/{doc_id}", headers=HR)
        assert r.status_code == 200, r.text
        body = r.json()
        if body["status"] not in ("queued", "processing"):
            return body
        time.sleep(0.02)
    raise AssertionError("upload did not finish")


def test_startup_documents_have_traces(client):
    r = client.get("/admin/documents", headers=HR)
    assert r.status_code == 200
    data = r.json()
    assert data["totals"]["documents"] == len(STATE.kb.docs)
    assert {d["doc_id"] for d in data["documents"]} >= set(STATE.kb.docs)
    doc_id = next(iter(STATE.kb.docs))
    detail = client.get(f"/admin/documents/{doc_id}", headers=HR).json()
    assert detail["status"] == "ok" and detail["live"]
    stages = [e["stage"] for e in detail["events"]]
    assert stages[0] == "read" and "extract" in stages and stages[-1] == "done"
    kept = [c for c in detail["chunks_detail"] if not c["duplicate_of"]]
    assert {c["chunk_id"] for c in kept} == {c.chunk_id for c in STATE.kb.chunks if c.doc_id == doc_id}
    assert sum(s["chunk_count"] for s in detail["sections_detail"]) == len(detail["chunks_detail"])


def test_upload_processes_indexes_and_goes_live(client):
    r = _upload(client, POLICY_MD.encode())
    assert r.status_code == 202, r.text
    body = _wait(client, "POL-SABBATICAL")
    assert body["status"] == "ok", body["events"]
    assert body["live"] and body["source"] == "upload" and body["file"] == "sabbatical.md"
    assert body["block_kinds"]["table"] == 1 and body["sections"] >= 2
    assert any(c["text"].startswith("## 2. Length") for c in body["chunks_detail"])
    stages = [e["stage"] for e in body["events"]]
    assert {"upload", "read", "extract", "sections", "chunk", "index", "done"} <= set(stages)

    # The running service, the corpus folder, the manifest and the index all have it.
    assert "POL-SABBATICAL" in STATE.kb.docs and STATE.orchestrator.kb is STATE.kb
    assert (client.root / "corpus" / "sabbatical.md").is_file()
    assert not list((client.root / "corpus").glob(".upload-*"))
    manifest = json.loads((client.root / "manifest.json").read_text())
    assert any(e["doc_id"] == "POL-SABBATICAL" and e["file"] == "sabbatical.md" for e in manifest)
    assert any(d.doc_id == "POL-SABBATICAL" for d in client.backend.docs.values())
    hits = STATE.kb.retriever.search(["sabbatical eligibility"], {"POL-SABBATICAL"})
    assert hits and hits[0].chunk.doc_id == "POL-SABBATICAL"

    listed = client.get("/admin/documents", headers=HR).json()["documents"]
    assert any(d["doc_id"] == "POL-SABBATICAL" and d["status"] == "ok" for d in listed)
    activity = client.get("/admin/activity", headers=HR).json()
    assert any(e["doc_id"] == "POL-SABBATICAL" for e in activity["events"])


def test_existing_doc_needs_replace_then_replaces(client):
    assert _upload(client, POLICY_MD.encode()).status_code == 202
    _wait(client, "POL-SABBATICAL")
    assert _upload(client, b"# Sabbatical\n\nNew text.\n").status_code == 409

    r = _upload(client, b"# Sabbatical\n\n## Rules\n\nSabbaticals are now six months.\n", replace=True,
                filename="sabbatical_v2.md")
    assert r.status_code == 202
    body = _wait(client, "POL-SABBATICAL")
    assert body["status"] == "ok"
    texts = [c.text for c in STATE.kb.chunks if c.doc_id == "POL-SABBATICAL"]
    assert texts and all("six months" in t for t in texts)
    assert not (client.root / "corpus" / "sabbatical.md").exists()  # replaced file is removed
    manifest = json.loads((client.root / "manifest.json").read_text())
    assert [e["file"] for e in manifest if e["doc_id"] == "POL-SABBATICAL"] == ["sabbatical_v2.md"]


def test_failed_extraction_leaves_everything_unchanged(client):
    before_manifest = (client.root / "manifest.json").read_text()
    before_chunks = len(STATE.kb.chunks)
    r = _upload(client, b"   \n\n  ", filename="empty.txt", doc_id="EMPTY-DOC")
    assert r.status_code == 202
    body = _wait(client, "EMPTY-DOC")
    assert body["status"] == "failed" and "no text extracted" in body["error"]
    assert any(e["level"] == "error" for e in body["events"])
    assert (client.root / "manifest.json").read_text() == before_manifest
    assert len(STATE.kb.chunks) == before_chunks and "EMPTY-DOC" not in STATE.kb.docs
    assert not (client.root / "corpus" / "empty.txt").exists()
    assert not list((client.root / "corpus").glob(".upload-*"))


def test_delete_removes_document(client):
    assert _upload(client, POLICY_MD.encode()).status_code == 202
    _wait(client, "POL-SABBATICAL")
    r = client.delete("/admin/documents/POL-SABBATICAL", headers=HR)
    assert r.status_code == 200, r.text
    assert "POL-SABBATICAL" not in STATE.kb.docs
    assert not any(c.doc_id == "POL-SABBATICAL" for c in STATE.kb.chunks)
    assert not any(d.doc_id == "POL-SABBATICAL" for d in client.backend.docs.values())
    assert not (client.root / "corpus" / "sabbatical.md").exists()
    assert client.get("/admin/documents/POL-SABBATICAL", headers=HR).status_code == 404
    assert client.delete("/admin/documents/POL-SABBATICAL", headers=HR).status_code == 404


@pytest.mark.parametrize("params, fragment", [
    ({"filename": "evil.exe"}, "unsupported file type"),
    ({"filename": "noext"}, "extension"),
    ({"doc_id": "../etc"}, "doc_id"),
    ({"regions": ""}, "region"),
    ({"doc_type": "novel"}, "doc_type"),
    ({"access_level": "everyone"}, "access_level"),
    ({"effective_date": "tomorrow"}, "isoformat"),
])
def test_upload_validation(client, params, fragment):
    r = _upload(client, b"# T\n\ntext\n", **params)
    assert r.status_code == 400 and fragment in r.json()["detail"]


def test_upload_rejects_a_file_name_used_by_another_document(client):
    other = json.loads((client.root / "manifest.json").read_text())[0]
    r = _upload(client, b"# T\n\ntext\n", filename=other["file"], doc_id="NEW-DOC")
    assert r.status_code == 409


def test_path_traversal_file_name_is_flattened(client):
    r = _upload(client, b"# T\n\ntext here\n", filename="../../outside.md", doc_id="TRAVERSAL")
    assert r.status_code == 202
    assert _wait(client, "TRAVERSAL")["file"] == "outside.md"
    assert (client.root / "corpus" / "outside.md").is_file()
    assert not (client.root / "outside.md").exists()


def test_hr_only_and_switch(client, monkeypatch):
    assert client.get("/admin/documents", headers=EMPLOYEE).status_code == 403
    assert _upload(client, b"# x\n\ny\n").status_code == 202  # HR
    _wait(client, "POL-SABBATICAL")
    assert client.post("/admin/documents", params={"filename": "a.md", "doc_id": "A", "doc_type": "policy",
                                                   "regions": "GLOBAL"}, content=b"# a\n\nb\n",
                       headers=EMPLOYEE).status_code == 403
    assert client.delete("/admin/documents/POL-SABBATICAL", headers=EMPLOYEE).status_code == 403
    assert client.get("/admin/documents").status_code == 401
    assert client.get("/ui/documents").status_code == 200

    from dataclasses import replace
    monkeypatch.setattr(STATE, "settings", replace(STATE.settings, documents_admin_enabled=False))
    assert client.get("/admin/documents", headers=HR).status_code == 404
    assert client.get("/ui/documents").status_code == 404


def test_upload_size_limit(client, monkeypatch):
    monkeypatch.setattr(docs_api.up, "MAX_UPLOAD_BYTES", 10)
    assert _upload(client, b"x" * 11).status_code == 413
