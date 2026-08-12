from app.rag.chunking import chunk_markdown

SAMPLE = """# Title

## First Section

Some short body text.

## Second Section

Another short body text.
"""


def test_splits_on_headings():
    chunks = chunk_markdown(SAMPLE, source_file="sample.md")
    headings = {c.section_heading for c in chunks}
    assert headings == {"First Section", "Second Section"}


def test_preserves_source_file_metadata():
    chunks = chunk_markdown(SAMPLE, source_file="sample.md")
    assert all(c.source_file == "sample.md" for c in chunks)


def test_long_section_is_split_with_overlap():
    long_body = "Sentence about returns. " * 200  # forces a split
    text = f"## Long Section\n\n{long_body}"
    chunks = chunk_markdown(text, source_file="long.md", chunk_size=500, overlap=100)

    assert len(chunks) > 1
    # consecutive pieces should share overlapping content
    assert chunks[0].text[-50:] in chunks[1].text or chunks[1].text[:50] in chunks[0].text


def test_preamble_before_first_heading_is_kept():
    text = "# Doc Title\n\nIntro line before any heading.\n\n## A Heading\n\nBody."
    chunks = chunk_markdown(text, source_file="doc.md")
    overview = [c for c in chunks if c.section_heading == "Overview"]
    assert overview
    assert "Intro line" in overview[0].text


def test_empty_sections_are_skipped():
    text = "## Empty\n\n## NotEmpty\n\nHas content."
    chunks = chunk_markdown(text, source_file="doc.md")
    assert len(chunks) == 1
    assert chunks[0].section_heading == "NotEmpty"
