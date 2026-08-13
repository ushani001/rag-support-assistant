# Orbitly Support Assistant

A retrieval-augmented generation (RAG) chatbot that answers customer support
questions — shipping, returns, billing, account management, product policy —
grounded in a company knowledge base, with every claim traceable back to its
source document.

Built as a portfolio project to demonstrate production LLM-application
engineering: a real RAG pipeline (not a LangChain tutorial copy-paste), a
FastAPI service, Docker deployment, and tests that don't require a live API
key to run in CI.

## Why this exists

Support teams field the same handful of policy questions constantly. Instead
of a human re-explaining the 30-day return window for the thousandth time,
this assistant answers directly from the actual policy docs and shows exactly
which document and section it pulled the answer from — so the answer is
checkable, not just plausible.

## Architecture

```
                 ┌─────────────────────┐
 markdown docs → │  ingest.py          │
 (data/kb/*.md)  │  chunk → embed →    │
                 │  upsert to Chroma   │
                 └─────────┬───────────┘
                            │ (offline, run once / on KB change)
                            ▼
                 ┌─────────────────────┐
                 │  Chroma vector store │  (embedded, persistent, local)
                 └─────────┬───────────┘
                            │ top-k similarity search
 user question  ┌──────────▼───────────┐        ┌────────────────────┐
 (FastAPI /chat)│  retriever.py        │───────▶│ Claude (Anthropic) │
                 │  pipeline.py:        │  docs   │ citations: enabled │
                 │  retrieved chunks →  │◀────────│ text + citations   │
                 │  Claude document     │  answer └────────────────────┘
                 │  blocks + question   │
                 └──────────┬───────────┘
                            ▼
                 answer + source citations
                 (JSON API / chat frontend)
```

## Tech stack

- **LLM**: Anthropic Claude API (`claude-sonnet-5`), via the official `anthropic` Python SDK, using the native **citations** feature for source attribution.
- **Embeddings**: local `sentence-transformers/all-MiniLM-L6-v2` — no second paid API key required.
- **Vector store**: [Chroma](https://www.trychroma.com/), embedded/persistent mode — no separate database server.
- **API**: FastAPI + Pydantic.
- **Frontend**: plain HTML/CSS/JS chat widget served as static files by FastAPI.
- **Tests**: pytest, with the Anthropic client mocked so the suite runs deterministically with no API key and no network calls.
- **Deployment**: Docker + docker-compose.
- **CI**: GitHub Actions.

## Setup

Requires Python 3.11+ and an [Anthropic API key](https://console.anthropic.com/).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# edit .env and set ANTHROPIC_API_KEY

python scripts/build_index.py          # chunk + embed + index the knowledge base
uvicorn app.main:app --reload          # http://localhost:8000
```

Or with Docker:

```bash
cp .env.example .env   # set ANTHROPIC_API_KEY
docker compose up --build              # http://localhost:8000
```

## Demo

Open `http://localhost:8000` for the chat UI, or call the API directly:

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "How long do I have to return an item?"}'
```

```json
{
  "answer": "You have 30 days from delivery to return an item for a full refund...",
  "citations": [
    {
      "source_file": "returns_and_refunds.md",
      "section_heading": "Return Window",
      "cited_text": "Items purchased from Orbitly can be returned within 30 days of delivery..."
    }
  ]
}
```

Try a question outside the knowledge base (e.g. "What's the capital of
France?") and the assistant declines rather than guessing — it's instructed
to answer only from the retrieved documents.

You can also test the pipeline directly from the CLI without starting the
server:

```bash
python scripts/build_index.py --ask "Do you offer free shipping?"
```

## Testing

```bash
pytest
```

All unit tests mock the Anthropic client and use in-memory/temp-dir vector
stores — no API key or model download needed, so they run the same in CI as
locally. A live end-to-end check (real API, real embeddings) is done
manually via `scripts/build_index.py --ask "..."`.

## New to Gen AI?

[`docs/CONCEPTS.md`](docs/CONCEPTS.md) explains every concept and piece of theory this project touches — LLMs, RAG, embeddings, vector search, citations, and the surrounding engineering (FastAPI, Docker, testing) — in plain language, ordered for someone learning under time pressure.

## Design decisions

- **Chunking is heading-aware, not fixed-window.** Markdown docs are split on `##` headings first, then long sections are recursively split with overlap. This keeps each chunk topically coherent — a policy fact rarely spans two headings — which matters more for retrieval quality than raw chunk-size tuning.
- **Citations use Claude's native `citations` API**, not a hand-rolled "cite your sources as [1]" prompt instruction. Each retrieved chunk is passed as a separate `document` content block; Claude returns citation blocks with exact source attribution, which is more reliable and needs no custom parsing of free-text citation markers.
- **Embeddings are local**, not a hosted embeddings API, so the whole project runs for anyone who clones it with just an `ANTHROPIC_API_KEY` — no second paid service required just to index the knowledge base.
- **Chroma runs embedded**, not as a separate server — appropriate for this scale and keeps the deployment to a single container. A production system with a larger, frequently-updated corpus would move to a managed vector DB (Pinecone/Qdrant/pgvector).
- **The knowledge base is synthetic** (a fictional company, "Orbitly") so the project is fully self-contained and shareable without any real customer or business data.

## Limitations / what I'd do next

- No re-ranking step after initial retrieval — fine at this corpus size (a few dozen chunks), would matter more at scale.
- No conversation memory — each `/chat` call is stateless; a real deployment would thread conversation history into the prompt.
- No auth/rate-limiting on the API — out of scope for a portfolio demo, required before any real deployment.
- No hybrid (keyword + vector) search — pure semantic search occasionally misses exact-term matches (e.g. product SKUs); BM25 + vector hybrid would help.
- Next milestone: an agentic support-ops assistant (Claude tool-use) that acts on tickets rather than just answering questions, wired into this same knowledge base.

## License

MIT
