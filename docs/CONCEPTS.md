# Understanding This Project: Concepts, Simply Explained

This document exists because you're new to Gen AI and short on time. It explains **every concept and piece of theory this project touches**, in plain language, in the order you'll actually need it — not in the order a textbook would.

## How to use this doc

Read top to bottom once, slowly. Each section is short on purpose. Code references (`like_this.py`) point at the real file — open it side by side if you want to see the concept in action.

If you only have 20 minutes, read **Part 1** and **Part 3** — that covers the core "what is RAG and how does it work" story, which is 90% of what an interviewer will probe on. Parts 2, 4, and 5 fill in the rest when you have more time.

---

## Part 1 — The big picture

### What is an LLM

An LLM (large language model) is a program trained on huge amounts of text that predicts, one piece at a time, what text should come next. Ask it a question, and it generates an answer word-by-word based on patterns it learned during training. Claude (Anthropic's LLM, used in this project) and ChatGPT (OpenAI's) are both LLMs.

### What is a "prompt"

The prompt is just the text you send the LLM — your question, plus any instructions. In this project, the prompt is built out of three parts: a **system prompt** (standing instructions, like "only answer from these documents"), the **retrieved documents** (explained in Part 3), and the **user's question**.

### What is a "token"

LLMs don't read text character-by-character or word-by-word — they break it into chunks called tokens (roughly 3/4 of a word each, on average). This matters for two practical reasons: you're billed by the token, and every model has a maximum number of tokens it can read/write in one go (a "context window"). It's why this project doesn't just dump the entire knowledge base into every prompt — see Part 3.

### What is an "LLM API"

An API (application programming interface) is how one piece of software asks another piece of software to do something, over the internet, using a defined format. An **LLM API** is how your code asks a hosted LLM to generate a response — you send a request (your prompt, as structured JSON) to Anthropic's servers, and get a response back (the model's answer, also as JSON). This project talks to Claude through the official `anthropic` Python package — see `app/llm/client.py`.

You need an **API key** (`ANTHROPIC_API_KEY`) to use it — a secret string that identifies your account so Anthropic knows who to bill and authenticate. Never commit this to a public repo; this project keeps it in a local `.env` file which is excluded from git via `.gitignore`.

---

## Part 2 — The problem RAG solves

### Hallucination

LLMs sometimes generate answers that sound confident and plausible but are factually wrong — this is called **hallucination**. It happens because the model is predicting "what text sounds right," not looking anything up. For a support chatbot, a hallucinated policy (e.g. inventing a wrong return window) is a real business problem — a customer could act on it.

### Knowledge cutoff

An LLM only knows what was in its training data, up to some date. It has never seen your company's internal shipping policy, your specific refund rules, or your product catalog — because that data doesn't exist anywhere public for it to have trained on.

### What RAG is, and why it fixes both problems

**RAG** = **Retrieval-Augmented Generation**. Instead of asking the LLM to answer from memory, you:
1. **Retrieve** the specific documents relevant to the question from your own knowledge base.
2. **Augment** the prompt by including those documents.
3. Ask the LLM to **generate** an answer using only what was retrieved.

This solves both problems at once: the model isn't guessing from stale training data (it's reading your actual, current policy), and if it's instructed to only use what's retrieved, it has much less room to hallucinate — and can say "I don't know" when the documents don't cover the question, which this project's assistant does correctly.

---

## Part 3 — The RAG pipeline itself

This is the core of the project. Five ideas, in the order data actually flows through them.

### 1. Chunking

**The idea:** break documents into small, focused pieces ("chunks") ahead of time, instead of using whole documents. A chunk is usually a paragraph to a few paragraphs long.

**Why:** an LLM's context window is limited and costs money per token, so you can't hand it your whole knowledge base on every question. You also get *better* answers from a few precisely relevant chunks than from one huge, noisy block of text — less chance for the model to blend or get distracted by unrelated content.

**How this project does it:** splits markdown files on `##` headings first (so each chunk stays about one topic, like "Return Window" or "Billing FAQ"), and only falls back to a raw character-count split for unusually long sections — with a bit of overlap between pieces so a fact near a chunk boundary doesn't get cut in half.

**File:** `app/rag/chunking.py`

### 2. Embeddings

**The idea:** an **embedding model** reads a piece of text and converts it into a list of numbers (a "vector") — 384 numbers, in this project. Texts with similar *meaning* produce similar number-lists, even if the wording is completely different.

**Why it's useful:** it lets you search by meaning instead of exact keyword matching. "How do I get my money back?" and "Refund Timeline" share almost no words in common, but their embeddings land close together — so this technique can match them, whereas a plain keyword search (like Ctrl+F) couldn't.

**Analogy:** imagine plotting every sentence as a dot on a map, positioned so that sentences with similar meaning are close together geographically. An embedding model is what decides each dot's coordinates.

**How this project does it:** uses a small, free, open-source model called `all-MiniLM-L6-v2` (via the `sentence-transformers` library) that runs locally on your machine — no extra paid API needed just for this step.

**File:** `app/rag/embeddings.py`

### 3. Vector similarity search

**The idea:** once every chunk has a coordinate (its embedding), "find the most relevant chunks for this question" becomes "find the chunks whose coordinates are closest to the question's coordinate." This is called a **nearest-neighbor search**, and the most common way to measure "closeness" between two embeddings is **cosine similarity** — essentially, the angle between the two vectors. Smaller angle = more similar meaning.

**File:** the similarity search itself happens inside Chroma (see next section); the config that tells it *how* to measure distance is in `app/rag/vectorstore.py`.

### 4. Vector database

**The idea:** a specialized storage system built to hold thousands (or millions) of these embeddings and answer "which ones are closest to this new vector?" quickly, without scanning every single one individually.

**How this project does it:** uses **Chroma**, running in "embedded" mode — meaning it's just a Python library saving to a local folder on disk, not a separate database server you have to install and run. That's a reasonable choice at this project's scale (a few dozen chunks); a much larger, constantly-updated knowledge base would eventually move to a dedicated hosted vector database instead.

Alongside each embedding, the database also stores the original chunk text and *where it came from* (filename, section heading) — this metadata is what later lets the assistant tell the user exactly which document it got an answer from.

**File:** `app/rag/vectorstore.py`

### 5. Retrieval

**The idea:** the step that ties the previous three together — take the user's raw question, embed it (same model as before), and ask the vector database for the **top-k** closest chunks (k = 4, by default, in this project — meaning "give me the 4 best matches").

**File:** `app/rag/retriever.py`

### 6. Prompting the LLM with retrieved context

**The idea:** now that you have the 4 most relevant chunks, you build a prompt that includes them and instructs the model to answer only from them. This project uses a **system prompt** — standing instructions sent with every request — that says, in effect: "You are Orbitly support. Answer only using the provided documents. If they don't cover the question, say so."

**File:** `app/llm/prompts.py`

### 7. Citations (grounding the answer in proof)

**The idea:** it's not enough for the model to *say* it used the documents — you want proof of exactly which document and which sentence backs each claim, so the answer is checkable, not just plausible-sounding.

**The naive approach** most tutorials use: paste all the retrieved text into one big prompt and ask the model to write citations like `[1]`, `[2]` itself. This is fragile — the model has to follow a text convention correctly, and you have to parse it back out.

**How this project does it instead:** Claude's API has a native **citations** feature. Each retrieved chunk is sent as its own separate, labeled "document" block (not glued into one big string), with citations turned on. Claude then returns its answer as a mix of plain text and structured citation objects, each one saying exactly which document and which exact span of text a claim came from. No guessing, no text parsing — it's returned as structured data.

**File:** `app/rag/pipeline.py` (this is the file that ties chunking → embeddings → vector store → retrieval → citations all together — the heart of the whole project)

---

## Part 4 — The engineering around the AI

These aren't Gen-AI-specific, but they're what turns "a script that answers one question" into "a real, deployable application" — and they're exactly what the job description means by "production systems, not just notebooks."

### API / FastAPI

An API endpoint is a URL that accepts a request and returns a response — the same idea as the LLM API from Part 1, except now *your* code is the one being called (by a browser, or another program). **FastAPI** is a Python framework for building these. This project exposes two endpoints: `POST /chat` (ask a question, get an answer back) and `GET /health` (a simple "is this running?" check).

**File:** `app/main.py`, `app/api/routes_chat.py`

### Request/response as JSON

Data sent to and from an API is usually formatted as **JSON** — a simple text format for structured data (`{"message": "how do returns work?"}`). **Pydantic** (used throughout this project's `app/models/schemas.py`) is a library that validates incoming JSON matches the shape you expect, and automatically converts your Python objects to JSON for the response.

### Docker & containers

Code that runs on your machine doesn't always run the same way on someone else's — different Python versions, missing dependencies, different operating systems. **Docker** solves this by packaging your application, its exact dependencies, and a minimal operating system environment into one portable unit called a **container** (built from a recipe file called a `Dockerfile`). "It works on my machine" becomes "it works in this container, which is identical everywhere."

`docker-compose.yml` is a small config file for running one or more containers together with a single command (`docker compose up`).

**Files:** `Dockerfile`, `docker-compose.yml`

### Environment variables & secrets

Configuration that changes between environments (your API key, which AI model to use) shouldn't be hard-coded into your source code — especially secrets, which should never end up in a public GitHub repo. Instead, they're read from **environment variables** at runtime. This project keeps them in a local `.env` file (git-ignored) for development, and reads them via `pydantic-settings`.

**File:** `app/config.py`, `.env.example` (a template showing what variables are needed, without the real secret values)

### Testing & mocking

**Tests** are small pieces of code that check your code behaves correctly, automatically, so you find bugs before a user does. A tricky question for this project: how do you test code that calls a paid, network-dependent LLM API, without spending money or needing internet on every test run? The answer is **mocking** — you temporarily swap the real Anthropic client for a fake one that returns a scripted, fixed response, so you're testing *your* logic (does the code correctly parse Claude's response into citations?) without actually calling Claude.

**Files:** `tests/` — see `tests/test_pipeline.py` for the mocking pattern

### CI (Continuous Integration)

A CI pipeline automatically runs your tests every time you push code (here, via **GitHub Actions**), so you catch a broken change immediately instead of discovering it later. The green checkmark on a GitHub repo's commits is this running successfully.

**File:** `.github/workflows/ci.yml`

---

## Part 5 — Quick-reference glossary

| Term | One-line meaning |
|---|---|
| LLM | A model that generates text by predicting the next token, trained on huge text datasets. |
| Token | A chunk of text (roughly 3/4 of a word) — the unit LLMs read, write, and are billed in. |
| Prompt | The text (instructions + context + question) sent to an LLM. |
| System prompt | Standing instructions sent with every request, defining the model's role and rules. |
| Hallucination | An LLM confidently generating incorrect information. |
| RAG | Retrieval-Augmented Generation — fetch relevant documents first, then generate an answer from them. |
| Chunking | Splitting documents into small, focused pieces before indexing them. |
| Embedding | A list of numbers representing a piece of text's meaning, produced by an embedding model. |
| Vector | Another word for that list of numbers. |
| Cosine similarity | A way to measure how close two vectors are — smaller angle between them means more similar meaning. |
| Vector database | Storage built to quickly find the vectors closest to a given query vector. |
| Retrieval | Embedding a question, then fetching the closest-matching chunks from the vector database. |
| top-k | "Give me the k best matches" — this project uses k = 4. |
| Citations | Structured proof of exactly which source text backed a specific claim in the answer. |
| API | A defined way for one program to request something from another, usually over the internet. |
| API key | A secret string identifying you to an API provider, for billing and authentication. |
| Endpoint | A specific URL an API exposes for a specific action (e.g. `POST /chat`). |
| JSON | A simple text format for structured data, used in most API requests/responses. |
| FastAPI | The Python framework this project uses to build its API. |
| Pydantic | A library for validating and structuring data — used for request/response shapes and config. |
| Docker / container | A way to package an app with everything it needs so it runs identically anywhere. |
| Environment variable | Configuration read at runtime instead of hard-coded — used here for secrets like API keys. |
| Mocking (in tests) | Swapping a real, costly, or network-dependent dependency for a fake one during tests. |
| CI (Continuous Integration) | Automatically running tests on every code push. |

---

## Part 6 — The one-paragraph version

If someone asks "how does this project work?" in an interview, here's the condensed answer:

> "It's a RAG chatbot. Support documents are split into small chunks and converted into embeddings — number-vectors that represent meaning — which get stored in a vector database. When a user asks a question, I embed the question the same way and retrieve the four closest-matching chunks. Those chunks get sent to Claude as separate, labeled documents with citations enabled, along with a system prompt telling it to answer only from what's provided. Claude's response comes back with structured citations pointing at the exact source text for each claim, which the frontend shows as a sources list — so every answer is grounded and checkable, not just plausible. It's wrapped in a FastAPI backend, containerized with Docker, and has a test suite that mocks the Claude API so it runs without needing a live key in CI."

That's the whole project, in six sentences. Everything above this section is what backs each of those sentences up.
