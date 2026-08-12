from fastapi import APIRouter

from app.rag.vectorstore import VectorStore

router = APIRouter()


@router.get("/health")
def health() -> dict:
    store = VectorStore()
    return {"status": "ok", "indexed_chunks": store.count()}
