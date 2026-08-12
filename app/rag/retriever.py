"""Query-time retrieval: embed the question, fetch the nearest chunks."""

from __future__ import annotations

from app.config import settings
from app.rag.embeddings import embed_query
from app.rag.vectorstore import RetrievedChunk, VectorStore


def retrieve(query: str, store: VectorStore, top_k: int | None = None) -> list[RetrievedChunk]:
    query_embedding = embed_query(query)
    return store.query(query_embedding, top_k=top_k or settings.retrieval_top_k)
