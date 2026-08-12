"""Thin wrapper around a persistent, embedded Chroma collection.

Chroma runs in-process and persists to a local directory, so there is no
separate database server to stand up or operate for a demo — the tradeoff
(no horizontal scaling, single-writer) is irrelevant at portfolio scale and
explicitly noted in the README as a "next step" for a real deployment.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.config import settings


@dataclass(frozen=True)
class RetrievedChunk:
    text: str
    source_file: str
    section_heading: str
    distance: float


class VectorStore:
    def __init__(self) -> None:
        import chromadb

        self._client = chromadb.PersistentClient(path=str(settings.chroma_persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=settings.chroma_collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def reset(self) -> None:
        self._client.delete_collection(settings.chroma_collection_name)
        self._collection = self._client.get_or_create_collection(
            name=settings.chroma_collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add(
        self,
        ids: list[str],
        texts: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict],
    ) -> None:
        if not ids:
            return
        self._collection.add(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)

    def count(self) -> int:
        return self._collection.count()

    def query(self, query_embedding: list[float], top_k: int) -> list[RetrievedChunk]:
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
        )
        chunks: list[RetrievedChunk] = []
        documents = results.get("documents") or [[]]
        metadatas = results.get("metadatas") or [[]]
        distances = results.get("distances") or [[]]
        for text, meta, distance in zip(documents[0], metadatas[0], distances[0]):
            chunks.append(
                RetrievedChunk(
                    text=text,
                    source_file=meta.get("source_file", "unknown"),
                    section_heading=meta.get("section_heading", "unknown"),
                    distance=distance,
                )
            )
        return chunks
