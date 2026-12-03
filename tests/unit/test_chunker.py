"""Chunker: heading paths, sentence windows with overlap, page boundaries, size limits."""
import re
from datetime import date

import pytest

from app.ingestion.chunker import ChunkConfig, chunk_document
from app.ingestion.models import Block, DocMeta, ExtractedDoc

META = DocMeta("D", "d.md", "Leave policy", "policy", ("GLOBAL",), date(2026, 1, 1), "all")


def _doc(blocks, paginated=False):
    return ExtractedDoc(META, blocks, paginated)


def _sentences(n, word="leave"):
    return " ".join(f"Rule {i} says employees get {i} days of {word} each year." for i in range(n))


def test_heading_path_follows_levels():
    chunks = chunk_document(_doc([
        Block("heading", "3. Annual leave", level=1), Block("text", "Base rule."),
        Block("heading", "3.1 Carry-over", level=2), Block("text", "Carry five days."),
        Block("heading", "4. Sick leave", level=1), Block("text", "Ten days."),
    ]))
    assert [c.section_path for c in chunks] == ["3. Annual leave", "3. Annual leave > 3.1 Carry-over", "4. Sick leave"]
    assert [c.locator for c in chunks] == ["3. Annual leave", "3.1 Carry-over", "4. Sick leave"]
    assert chunks[1].text == "## 3.1 Carry-over\nCarry five days."


def test_long_section_split_with_overlap_and_limits():
    chunks = chunk_document(_doc([Block("heading", "Rules"), Block("text", _sentences(60))]),
                            ChunkConfig(target_tokens=120, max_tokens=160, overlap_tokens=60))
    assert len(chunks) > 3
    assert all(c.token_count <= 160 and c.text.startswith("## Rules\n") for c in chunks)
    for a, b in zip(chunks, chunks[1:]):
        last_sentence = a.text.rsplit(". ", 1)[-1].rstrip(".")
        assert last_sentence in b.text  # trailing sentence carried into the next chunk
    every = " ".join(c.text for c in chunks)
    assert all(f"Rule {i} says" in every for i in range(60))  # nothing lost


def test_no_chunk_is_only_overlap():
    chunks = chunk_document(_doc([Block("heading", "R"), Block("text", _sentences(30))]),
                            ChunkConfig(target_tokens=100, max_tokens=140, overlap_tokens=60))
    texts = [c.text for c in chunks]
    assert len(texts) == len(set(texts))


def test_pages_not_straddled_without_headings():
    chunks = chunk_document(_doc([Block("text", "Page one text.", page=1), Block("text", "Page two text.", page=2)],
                                 paginated=True))
    assert [(c.locator, c.page) for c in chunks] == [("p. 1", 1), ("p. 2", 2)]


def test_tables_are_not_overlapped():
    rows = [["Item", "Value"]] + [[f"Item {i}", str(i)] for i in range(80)]
    chunks = chunk_document(_doc([Block("heading", "T"), Block("text", _sentences(3)), Block("table", rows=rows)]),
                            ChunkConfig(target_tokens=150, max_tokens=200))
    table_chunks = [c for c in chunks if "| Item | Value |" in c.text]
    assert len(table_chunks) > 1
    assert all(c.token_count <= 200 for c in chunks)
    first_rows = [c.text.split("\n")[3] for c in table_chunks]  # first data row after heading+header+rule
    assert len(first_rows) == len(set(first_rows))


def test_overlong_sentence_is_hard_split():
    chunks = chunk_document(_doc([Block("heading", "H"), Block("text", "word " * 900)]),
                            ChunkConfig(target_tokens=100, max_tokens=120, overlap_tokens=20))
    assert len(chunks) > 1 and all(c.token_count <= 120 for c in chunks)


def test_list_lines_keep_their_breaks():
    chunks = chunk_document(_doc([Block("heading", "H"), Block("text", "- first item.\n- second item.")]))
    assert chunks[0].text == "## H\n- first item.\n- second item."


def _overlap_sentences(a: str, b: str) -> int:
    """How many sentences ("Rule N says ...") appear in both chunks."""
    return len(set(re.findall(r"Rule (\d+) says", a)) & set(re.findall(r"Rule (\d+) says", b)))


def test_overlap_follows_the_config():
    doc = _doc([Block("heading", "Rules"), Block("text", _sentences(60))])
    none = chunk_document(doc, ChunkConfig(target_tokens=120, max_tokens=160, overlap_tokens=0))
    wide = chunk_document(doc, ChunkConfig(target_tokens=120, max_tokens=160, overlap_tokens=80))
    assert all(_overlap_sentences(a.text, b.text) == 0 for a, b in zip(none, none[1:]))
    assert all(_overlap_sentences(a.text, b.text) >= 2 for a, b in zip(wide, wide[1:]))
    assert len(wide) > len(none)  # repeated text needs more chunks


def test_target_follows_the_config():
    doc = _doc([Block("heading", "Rules"), Block("text", _sentences(80))])
    small = chunk_document(doc, ChunkConfig(target_tokens=64, max_tokens=96, overlap_tokens=0))
    large = chunk_document(doc, ChunkConfig(target_tokens=256, max_tokens=320, overlap_tokens=0))
    assert len(small) > 2 * len(large)
    assert all(c.token_count <= 96 for c in small)


@pytest.mark.parametrize("kwargs", [
    {"target_tokens": 500, "max_tokens": 400},                       # target above max
    {"target_tokens": 100, "max_tokens": 200, "overlap_tokens": 100},  # overlap not below target
    {"target_tokens": 100, "max_tokens": 200, "overlap_tokens": -1},
    {"target_tokens": 8, "max_tokens": 200},
    {"target_tokens": 16, "max_tokens": 16},                         # max below 32
])
def test_invalid_config_is_refused(kwargs):
    with pytest.raises(ValueError):
        ChunkConfig(**kwargs)

