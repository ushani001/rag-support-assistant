from app.rag.vectorstore import VectorStore


def test_add_and_query_returns_nearest_chunk(temp_chroma_dir):
    store = VectorStore()
    store.add(
        ids=["a", "b"],
        texts=["about returns", "about shipping"],
        embeddings=[[1.0, 0.0], [0.0, 1.0]],
        metadatas=[
            {"source_file": "returns.md", "section_heading": "Returns"},
            {"source_file": "shipping.md", "section_heading": "Shipping"},
        ],
    )

    assert store.count() == 2

    results = store.query([1.0, 0.0], top_k=1)
    assert len(results) == 1
    assert results[0].source_file == "returns.md"
    assert results[0].section_heading == "Returns"


def test_reset_clears_collection(temp_chroma_dir):
    store = VectorStore()
    store.add(
        ids=["a"],
        texts=["something"],
        embeddings=[[1.0, 0.0]],
        metadatas=[{"source_file": "x.md", "section_heading": "X"}],
    )
    assert store.count() == 1

    store.reset()
    assert store.count() == 0
