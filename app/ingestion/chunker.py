"""Chunking: heading-hierarchy sections, sentence-bounded windows with overlap, atomic tables.

1. Sections. Blocks are grouped under their nearest heading. Heading levels build a path
   ("Leave policy > 3. Annual leave > 3.2 Carry-over") that is indexed with every chunk, so
   a chunk that never repeats its topic words is still found by them. A chunk never mixes
   two sections, so its locator (nearest heading, or page) is exact for citations.
2. Windows. Section text is split into lines and sentences and packed into windows of about
   `ChunkConfig.target_tokens` (never more than `max_tokens`). Consecutive windows share up to
   `overlap_tokens` of trailing sentences, so a rule that straddles a boundary is whole in at
   least one chunk.
3. Tables. Rendered as Markdown with their header row; a long table is split by rows with
   the header repeated in every piece. Tables are never overlapped or merged mid-row.
4. Pages. In a paginated document without headings, a chunk never straddles two pages, so
   its "p. N" locator is right.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from app.ingestion.models import Block, Chunk, ExtractedDoc
from app.llm.tokens import count_chunk_tokens


@dataclass(frozen=True)
class ChunkConfig:
    """Chunk sizes, counted with the chunk tokenizer (app/llm/tokens.py; by default bge-reranker-v2-m3's,
    which reads ~1.2x the tokens cl100k_base does on this corpus). The reranker scores query + indexed
    text (title | heading path + chunk) and accepts 1,024 tokens per pair, so the defaults leave ample room.

    Part of the index's identity: changing any value re-chunks every document, and the next sync
    re-embeds them. Set from CHUNK_TARGET_TOKENS / CHUNK_MAX_TOKENS / CHUNK_OVERLAP_TOKENS."""
    target_tokens: int = 384
    max_tokens: int = 480
    overlap_tokens: int = 72

    def __post_init__(self) -> None:
        if self.max_tokens < 32:
            raise ValueError(f"chunk max_tokens must be >= 32, got {self.max_tokens}")
        if not 16 <= self.target_tokens <= self.max_tokens:
            raise ValueError(f"chunk target_tokens must be between 16 and max_tokens ({self.max_tokens}), "
                             f"got {self.target_tokens}")
        if not 0 <= self.overlap_tokens < self.target_tokens:
            raise ValueError(f"chunk overlap_tokens must be >= 0 and below target_tokens ({self.target_tokens}), "
                             f"got {self.overlap_tokens}")

    def as_dict(self) -> dict:
        return {"target_tokens": self.target_tokens, "max_tokens": self.max_tokens,
                "overlap_tokens": self.overlap_tokens}


DEFAULT_CHUNKING = ChunkConfig()

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


def render_table(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    padded = [r + [""] * (width - len(r)) for r in rows]
    lines = ["| " + " | ".join(padded[0]) + " |", "| " + " | ".join(["---"] * width) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in padded[1:]]
    return "\n".join(lines)


def split_table(rows: list[list[str]], budget: int) -> list[str]:
    """Markdown pieces of at most `budget` tokens, each repeating the header row."""
    whole = render_table(rows)
    if count_chunk_tokens(whole) <= budget or len(rows) <= 2:
        return [whole]
    header, pieces, current = rows[0], [], []
    for row in rows[1:]:
        if current and count_chunk_tokens(render_table([header] + current + [row])) > budget:
            pieces.append(render_table([header] + current))
            current = []
        current.append(row)
    if current:
        pieces.append(render_table([header] + current))
    return pieces


@dataclass
class _Unit:
    """Smallest piece a window is built from: a sentence, or a whole table piece."""
    text: str
    tokens: int
    page: Optional[int]
    line: int          # units on the same line are joined with a space, others with a newline
    table: bool = False


@dataclass
class _Section:
    heading: Optional[str]
    path: str
    blocks: list[Block]


def _sections(doc: ExtractedDoc) -> list[_Section]:
    sections: list[_Section] = []
    stack: list[tuple[int, str]] = []
    heading: Optional[str] = None
    current: list[Block] = []

    def path() -> str:
        return " > ".join(text for _, text in stack)

    for block in doc.blocks:
        if block.kind == "heading":
            if current:
                sections.append(_Section(heading, path(), current))
            level = block.level or 1
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, block.text))
            heading, current = block.text, []
        else:
            current.append(block)
    if current:
        sections.append(_Section(heading, path(), current))
    return sections


def _hard_split(text: str, budget: int) -> list[str]:
    """Last resort for a single sentence longer than the budget: split on words."""
    pieces, current = [], ""
    for word in text.split():
        candidate = f"{current} {word}".strip()
        if current and count_chunk_tokens(candidate) > budget:
            pieces.append(current)
            current = word
        else:
            current = candidate
    if current:
        pieces.append(current)
    return pieces


def _units(blocks: list[Block], budget: int) -> list[_Unit]:
    units: list[_Unit] = []
    line_no = 0
    for b in blocks:
        if b.kind == "table":
            for piece in split_table(b.rows, budget):
                line_no += 1
                units.append(_Unit(piece, count_chunk_tokens(piece), b.page, line_no, table=True))
            continue
        for line in (b.text or "").splitlines():
            line = line.strip()
            if not line:
                continue
            line_no += 1
            for sentence in _SENTENCE_END.split(line):
                for piece in ([sentence] if count_chunk_tokens(sentence) <= budget else _hard_split(sentence, budget)):
                    units.append(_Unit(piece, count_chunk_tokens(piece), b.page, line_no))
    return units


def _join(units: list[_Unit]) -> str:
    out = ""
    for i, u in enumerate(units):
        if i:
            out += " " if u.line == units[i - 1].line else "\n"
        out += u.text
    return out


def _size(units: list[_Unit]) -> int:
    return sum(u.tokens + 1 for u in units)


def _overlap_tail(window: list[_Unit], overlap_tokens: int) -> list[_Unit]:
    """Trailing sentences (never tables) worth at most `overlap_tokens`, to start the next window."""
    tail: list[_Unit] = []
    for u in reversed(window):
        if u.table or _size(tail) + u.tokens + 1 > overlap_tokens:
            break
        tail.insert(0, u)
    return tail


def _locator(doc: ExtractedDoc, heading: Optional[str], page: Optional[int]) -> str:
    if heading:
        return heading
    if doc.paginated and page:
        return f"p. {page}"
    return doc.meta.title


def chunk_document(doc: ExtractedDoc, config: ChunkConfig = DEFAULT_CHUNKING,
                   sections_out: Optional[list[dict]] = None) -> list[Chunk]:
    """Split a document into chunks. If `sections_out` is given, one dict per section is appended
    to it (heading, path, block/table/unit/token counts, first chunk position, chunk count)."""
    chunks: list[Chunk] = []

    def emit(section: _Section, window: list[_Unit], prefix: str) -> None:
        text = prefix + _join(window)
        page = next((u.page for u in window if u.page is not None), None)
        chunks.append(Chunk(
            chunk_id=f"{doc.meta.doc_id}#{len(chunks)}",
            doc_id=doc.meta.doc_id,
            heading=section.heading,
            locator=_locator(doc, section.heading, page),
            text=text,
            page=page,
            token_count=count_chunk_tokens(text),
            section_path=section.path,
        ))

    for section in _sections(doc):
        prefix = f"## {section.heading}\n" if section.heading else ""
        budget = config.max_tokens - count_chunk_tokens(prefix) - 2
        target = min(config.target_tokens, budget)
        window: list[_Unit] = []
        fresh = 0  # units in the window that are not overlap carried from the previous chunk
        units = _units(section.blocks, budget)
        first_chunk = len(chunks)

        for unit in units:
            page_break = (section.heading is None and window and unit.page is not None
                          and window[-1].page is not None and unit.page != window[-1].page)
            if window and (page_break or _size(window) + unit.tokens + 1 > target):
                if fresh:
                    emit(section, window, prefix)
                carry = [] if page_break or unit.table else _overlap_tail(window, config.overlap_tokens)
                while carry and _size(carry) + unit.tokens + 1 > budget:
                    carry.pop(0)
                window, fresh = carry, 0
            window.append(unit)
            fresh += 1
        if fresh:
            emit(section, window, prefix)
        if sections_out is not None:
            sections_out.append({
                "heading": section.heading, "path": section.path, "blocks": len(section.blocks),
                "tables": sum(1 for b in section.blocks if b.kind == "table"), "units": len(units),
                "tokens": sum(u.tokens for u in units), "first_chunk": first_chunk,
                "chunk_count": len(chunks) - first_chunk,
            })
    return chunks
