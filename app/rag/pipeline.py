"""Retrieve-then-generate pipeline, using Claude's native citations feature.

Each retrieved chunk is passed as its own `document` content block with
`citations: {"enabled": True}` instead of concatenating chunks into one
prompt string and asking the model to cite them itself. Claude then returns
the answer as interleaved text/citation blocks with exact
source-and-character-range attribution, which is more reliable than a
hand-rolled "please cite your sources as [1], [2]" instruction and needs no
custom output parsing beyond walking the response's citation blocks.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.config import settings
from app.llm.client import get_client
from app.llm.prompts import SYSTEM_PROMPT
from app.rag.retriever import retrieve
from app.rag.vectorstore import RetrievedChunk, VectorStore


@dataclass(frozen=True)
class Citation:
    source_file: str
    section_heading: str
    cited_text: str


@dataclass(frozen=True)
class AnswerResult:
    answer: str
    citations: list[Citation] = field(default_factory=list)


def _build_document_blocks(chunks: list[RetrievedChunk]) -> list[dict]:
    blocks = []
    for chunk in chunks:
        blocks.append(
            {
                "type": "document",
                "source": {
                    "type": "text",
                    "media_type": "text/plain",
                    "data": chunk.text,
                },
                "title": f"{chunk.source_file} — {chunk.section_heading}",
                "citations": {"enabled": True},
            }
        )
    return blocks


def _parse_response(response, chunks: list[RetrievedChunk]) -> AnswerResult:
    answer_parts: list[str] = []
    citations: list[Citation] = []

    for block in response.content:
        if getattr(block, "type", None) != "text":
            continue
        answer_parts.append(block.text)

        for raw_citation in getattr(block, "citations", None) or []:
            doc_index = getattr(raw_citation, "document_index", None)
            if doc_index is None or not (0 <= doc_index < len(chunks)):
                continue
            source_chunk = chunks[doc_index]
            citations.append(
                Citation(
                    source_file=source_chunk.source_file,
                    section_heading=source_chunk.section_heading,
                    cited_text=getattr(raw_citation, "cited_text", ""),
                )
            )

    return AnswerResult(answer="".join(answer_parts), citations=citations)


def answer_question(
    query: str,
    store: VectorStore | None = None,
    top_k: int | None = None,
) -> AnswerResult:
    store = store or VectorStore()
    chunks = retrieve(query, store, top_k=top_k)

    if not chunks:
        return AnswerResult(
            answer=(
                "I don't have any information to answer that yet — the "
                "knowledge base hasn't been indexed. Please contact human support."
            )
        )

    content = _build_document_blocks(chunks) + [{"type": "text", "text": query}]

    client = get_client()
    response = client.messages.create(
        model=settings.claude_model,
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": content}],
    )

    return _parse_response(response, chunks)
