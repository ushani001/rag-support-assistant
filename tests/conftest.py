import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings  # noqa: E402


@pytest.fixture()
def temp_chroma_dir(tmp_path, monkeypatch):
    """Point Chroma at a throwaway directory so tests never touch the real index."""
    monkeypatch.setattr(settings, "chroma_persist_dir", tmp_path / "chroma_db")
    yield tmp_path
    shutil.rmtree(tmp_path, ignore_errors=True)


def make_fake_citation(document_index: int, cited_text: str):
    return SimpleNamespace(document_index=document_index, cited_text=cited_text)


def make_fake_text_block(text: str, citations=None):
    return SimpleNamespace(type="text", text=text, citations=citations or [])


def make_fake_response(blocks):
    return SimpleNamespace(content=blocks)
