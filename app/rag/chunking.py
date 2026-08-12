"""Markdown-heading-aware chunking with a recursive character split fallback.

Splitting on `##` headings first (instead of blindly slicing every N
characters) keeps each chunk topically coherent, which is what actually
matters for retrieval quality: a chunk that mixes "Refund Timeline" with
half of "Exchanges" makes both harder for the embedding model to match
against a focused query.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_HEADING_RE = re.compile(r"^##\s+(.*)$", re.MULTILINE)


@dataclass(frozen=True)
class Chunk:
    text: str
    source_file: str
    section_heading: str
    chunk_index: int


def _split_into_sections(markdown_text: str) -> list[tuple[str, str]]:
    """Split a markdown document into (heading, body) sections on `##` headings.

    Content before the first `##` heading (e.g. a `#` title line) is kept
    under a generic "Overview" heading rather than dropped.
    """
    matches = list(_HEADING_RE.finditer(markdown_text))
    if not matches:
        return [("Overview", markdown_text.strip())]

    sections: list[tuple[str, str]] = []

    preamble = markdown_text[: matches[0].start()].strip()
    preamble = re.sub(r"^#\s+.*$", "", preamble, flags=re.MULTILINE).strip()
    if preamble:
        sections.append(("Overview", preamble))

    for i, match in enumerate(matches):
        heading = match.group(1).strip()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(markdown_text)
        body = markdown_text[start:end].strip()
        if body:
            sections.append((heading, body))

    return sections


def _recursive_char_split(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Fall back to fixed-size splitting for sections longer than chunk_size.

    Prefers breaking on paragraph/sentence boundaries over an arbitrary
    character cutoff, and keeps `overlap` characters of trailing context on
    each successive piece so a fact split across a chunk boundary is still
    findable from either side.
    """
    if len(text) <= chunk_size:
        return [text]

    separators = ["\n\n", ". ", "\n", " "]

    def split(piece: str) -> list[str]:
        if len(piece) <= chunk_size:
            return [piece]
        for sep in separators:
            if sep in piece:
                parts = piece.split(sep)
                break
        else:
            parts = list(piece)

        chunks: list[str] = []
        current = ""
        for part in parts:
            candidate = current + (sep if current else "") + part
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                current = part
        if current:
            chunks.append(current)

        # A single oversized part (no separator found) still needs recursing.
        result: list[str] = []
        for c in chunks:
            result.extend(split(c) if len(c) > chunk_size else [c])
        return result

    pieces = split(text)

    if overlap <= 0 or len(pieces) <= 1:
        return pieces

    overlapped: list[str] = []
    for i, piece in enumerate(pieces):
        if i == 0:
            overlapped.append(piece)
            continue
        tail = pieces[i - 1][-overlap:]
        overlapped.append(f"{tail} {piece}")
    return overlapped


def chunk_markdown(
    markdown_text: str,
    source_file: str,
    chunk_size: int = 1800,
    overlap: int = 300,
) -> list[Chunk]:
    """Chunk a single markdown document into retrieval-ready `Chunk`s."""
    chunks: list[Chunk] = []
    chunk_index = 0
    for heading, body in _split_into_sections(markdown_text):
        for piece in _recursive_char_split(body, chunk_size, overlap):
            piece = piece.strip()
            if not piece:
                continue
            # Prefix with the heading so the embedded text carries its own
            # context even after being split out of the source document.
            text_with_context = f"{heading}\n\n{piece}" if heading != "Overview" else piece
            chunks.append(
                Chunk(
                    text=text_with_context,
                    source_file=source_file,
                    section_heading=heading,
                    chunk_index=chunk_index,
                )
            )
            chunk_index += 1
    return chunks
