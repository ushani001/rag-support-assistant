from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    anthropic_api_key: str = ""
    claude_model: str = "claude-sonnet-5"

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    knowledge_base_dir: Path = BASE_DIR / "data" / "knowledge_base"
    chroma_persist_dir: Path = BASE_DIR / "chroma_db"
    chroma_collection_name: str = "orbitly_support_kb"

    chunk_size_chars: int = 1800
    chunk_overlap_chars: int = 300
    retrieval_top_k: int = 4


settings = Settings()
