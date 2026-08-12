import importlib
import sys

from fastapi.testclient import TestClient

from app.rag.pipeline import AnswerResult, Citation


def _fresh_app_client(monkeypatch, temp_chroma_dir):
    # app.api.routes_chat builds a module-level VectorStore() at import time,
    # so force a clean re-import after the temp Chroma dir is patched in,
    # rather than reusing whatever was cached from another test module.
    for mod in ["app.main", "app.api.routes_chat", "app.api.routes_health"]:
        sys.modules.pop(mod, None)

    main = importlib.import_module("app.main")
    return main, TestClient(main.app)


def test_chat_endpoint_returns_answer_and_citations(monkeypatch, temp_chroma_dir):
    main, client = _fresh_app_client(monkeypatch, temp_chroma_dir)

    fake_result = AnswerResult(
        answer="You have 30 days to return an item.",
        citations=[
            Citation(
                source_file="returns_and_refunds.md",
                section_heading="Return Window",
                cited_text="within 30 days of delivery",
            )
        ],
    )
    monkeypatch.setattr(
        "app.api.routes_chat.answer_question", lambda message, store=None: fake_result
    )

    response = client.post("/chat", json={"message": "How long do I have to return something?"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "You have 30 days to return an item."
    assert body["citations"] == [
        {
            "source_file": "returns_and_refunds.md",
            "section_heading": "Return Window",
            "cited_text": "within 30 days of delivery",
        }
    ]


def test_chat_endpoint_rejects_empty_message(monkeypatch, temp_chroma_dir):
    _main, client = _fresh_app_client(monkeypatch, temp_chroma_dir)
    response = client.post("/chat", json={"message": ""})
    assert response.status_code == 422


def test_health_endpoint(monkeypatch, temp_chroma_dir):
    _main, client = _fresh_app_client(monkeypatch, temp_chroma_dir)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
