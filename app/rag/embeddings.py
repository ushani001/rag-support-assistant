"""Local embedding model wrapper.

Uses a local sentence-transformers model instead of a hosted embeddings API
so the whole project runs for anyone who clones it with only an
ANTHROPIC_API_KEY set — no second paid API key required just to index the
knowledge base.
"""

from __future__ import annotations

from functools import lru_cache

from app.config import settings


@lru_cache(maxsize=1)
def _get_model():
    # Imported lazily: sentence-transformers/torch are heavy to import and
    # this keeps startup fast for code paths that never need embeddings
    # (e.g. simple API schema tests).
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(settings.embedding_model)


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    model = _get_model()
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return vectors.tolist()


def embed_query(text: str) -> list[float]:
    return embed_texts([text])[0]
