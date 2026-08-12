"""Build (or rebuild) the vector index from the markdown knowledge base."""

from __future__ import annotations

from pathlib import Path

from app.config import settings
from app.rag.chunking import chunk_markdown
from app.rag.embeddings import embed_texts
from app.rag.vectorstore import VectorStore


def load_knowledge_base(kb_dir: Path) -> list[tuple[str, str]]:
    """Return (filename, text) pairs for every markdown file in kb_dir."""
    docs = []
    for path in sorted(kb_dir.glob("*.md")):
        docs.append((path.name, path.read_text(encoding="utf-8")))
    return docs


def build_index(store: VectorStore | None = None, reset: bool = True) -> int:
    """Chunk + embed + upsert the whole knowledge base. Returns chunk count."""
    store = store or VectorStore()
    if reset:
        store.reset()

    docs = load_knowledge_base(settings.knowledge_base_dir)
    if not docs:
        raise FileNotFoundError(
            f"No markdown files found in {settings.knowledge_base_dir}"
        )

    all_chunks = []
    for filename, text in docs:
        all_chunks.extend(
            chunk_markdown(
                text,
                source_file=filename,
                chunk_size=settings.chunk_size_chars,
                overlap=settings.chunk_overlap_chars,
            )
        )

    ids = [f"{c.source_file}::{c.chunk_index}" for c in all_chunks]
    texts = [c.text for c in all_chunks]
    metadatas = [
        {"source_file": c.source_file, "section_heading": c.section_heading}
        for c in all_chunks
    ]
    embeddings = embed_texts(texts)

    store.add(ids=ids, texts=texts, embeddings=embeddings, metadatas=metadatas)
    return len(all_chunks)
