from app.rag import pipeline as pipeline_module
from app.rag.vectorstore import VectorStore
from tests.conftest import make_fake_citation, make_fake_response, make_fake_text_block


def _seeded_store():
    store = VectorStore()
    store.add(
        ids=["returns::0"],
        texts=["Return Window\n\nItems can be returned within 30 days of delivery."],
        embeddings=[[1.0, 0.0]],
        metadatas=[{"source_file": "returns_and_refunds.md", "section_heading": "Return Window"}],
    )
    return store


def test_answer_question_parses_text_and_citations(monkeypatch, temp_chroma_dir):
    store = _seeded_store()
    monkeypatch.setattr(pipeline_module, "retrieve", lambda query, s, top_k=None: s.query([1.0, 0.0], top_k=1))

    fake_response = make_fake_response(
        [
            make_fake_text_block(
                "You have 30 days to return an item.",
                citations=[make_fake_citation(document_index=0, cited_text="within 30 days of delivery")],
            )
        ]
    )
    fake_client = type("FakeClient", (), {"messages": type("M", (), {"create": staticmethod(lambda **kw: fake_response)})()})()
    monkeypatch.setattr(pipeline_module, "get_client", lambda: fake_client)

    result = pipeline_module.answer_question("How long do I have to return something?", store=store)

    assert result.answer == "You have 30 days to return an item."
    assert len(result.citations) == 1
    assert result.citations[0].source_file == "returns_and_refunds.md"
    assert result.citations[0].section_heading == "Return Window"
    assert result.citations[0].cited_text == "within 30 days of delivery"


def test_answer_question_with_no_retrieved_chunks_skips_llm_call(monkeypatch, temp_chroma_dir):
    store = VectorStore()  # empty index
    monkeypatch.setattr(pipeline_module, "retrieve", lambda query, s, top_k=None: [])

    def fail_if_called(**kwargs):
        raise AssertionError("Claude should not be called when there are no retrieved chunks")

    fake_client = type("FakeClient", (), {"messages": type("M", (), {"create": staticmethod(fail_if_called)})()})()
    monkeypatch.setattr(pipeline_module, "get_client", lambda: fake_client)

    result = pipeline_module.answer_question("anything", store=store)

    assert "contact human support" in result.answer
    assert result.citations == []


def test_out_of_range_document_index_is_ignored(monkeypatch, temp_chroma_dir):
    store = _seeded_store()
    monkeypatch.setattr(pipeline_module, "retrieve", lambda query, s, top_k=None: s.query([1.0, 0.0], top_k=1))

    fake_response = make_fake_response(
        [
            make_fake_text_block(
                "Some answer.",
                citations=[make_fake_citation(document_index=5, cited_text="out of range")],
            )
        ]
    )
    fake_client = type("FakeClient", (), {"messages": type("M", (), {"create": staticmethod(lambda **kw: fake_response)})()})()
    monkeypatch.setattr(pipeline_module, "get_client", lambda: fake_client)

    result = pipeline_module.answer_question("q", store=store)

    assert result.answer == "Some answer."
    assert result.citations == []
