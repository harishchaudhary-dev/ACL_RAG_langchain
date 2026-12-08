# Agentic RAG Document Assistant

![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-RAG-1C3C3C)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)
![OpenAI](https://img.shields.io/badge/OpenAI-Embeddings%20%2B%20LLM-412991)
![uv](https://img.shields.io/badge/uv-package%20manager-DE5FE9)
![License](https://img.shields.io/badge/License-MIT-green)

A compact reference implementation of **agentic retrieval-augmented generation**. Users upload PDF, Markdown, or text files; the app builds an ephemeral semantic index, exposes retrieval as an agent *tool*, fans retrieved evidence out to specialist subagents, and synthesizes a grounded answer.

The codebase is intentionally small so the full path from ingestion to response can be read end to end in one sitting. It is a learning and prototyping artifact, not a production service. See [Limitations](#limitations) and [Production Hardening](#production-hardening-checklist).

![Document Q&A Streamlit application](screenshots/app.png)

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Repository Layout](#repository-layout)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
- [Design Decisions and Trade-offs](#design-decisions-and-trade-offs)
- [Agent Orchestration](#agent-orchestration)
- [Security Model](#security-model)
- [Limitations](#limitations)
- [Production Hardening Checklist](#production-hardening-checklist)
- [Roadmap](#roadmap)
- [Testing Strategy](#testing-strategy)
- [Contributing](#contributing)
- [License](#license)

---

## Overview

Two entry points share the same core ideas:

| Entry point | Purpose |
|---|---|
| `main.py` | Streamlit app. Upload files, index them for the session, chat with the resulting knowledge base. |
| `agent.py` | Fixed-corpus example over the sample PDFs in `pdfs/`. Shows the pipeline decomposed into separate modules. |

**Core properties**

- Multi-file upload: `.pdf`, `.txt`, `.md`
- PDF extraction via `pypdf`; text/Markdown decoded as UTF-8
- `RecursiveCharacterTextSplitter` with 1,000-character chunks and 200-character overlap
- OpenAI `text-embedding-3-large` embeddings stored in LangChain's `InMemoryVectorStore`
- Retrieval exposed as a `search_documentation` tool (top-4 chunks per call)
- Retrieved chunks persisted to the Deep Agents virtual filesystem under `/retrieved/`
- Parallel `chunk-analyst` subagents (concurrency of 3) extract evidence per chunk
- Content-hash detection of changed file sets to prevent stale answers and redundant re-embedding

---

## Architecture

### Ingestion pipeline

```mermaid
flowchart LR
    A[Upload: PDF / TXT / MD] --> B[Text extraction]
    B --> C[Recursive splitter<br/>1000 chars / 200 overlap]
    C --> D[OpenAI embeddings<br/>text-embedding-3-large]
    D --> E[(InMemoryVectorStore)]
```

### Query pipeline

```mermaid
flowchart TD
    Q[User question] --> C[Coordinator agent]
    C -->|search_documentation| R[Top-4 semantic retrieval]
    R --> F["/retrieved/.../chunk_N.md<br/>(virtual filesystem)"]
    F --> S1[chunk-analyst 1]
    F --> S2[chunk-analyst 2]
    F --> S3[chunk-analyst 3]
    S1 --> Y[Coordinator synthesis]
    S2 --> Y
    S3 --> Y
    Y --> Z[Grounded answer]
    C -. may refine query and re-search .-> R
```

### Why this shape

Retrieval is a **tool the agent chooses to call**, not a fixed pre-step in application code. The coordinator can inspect results, decide they are insufficient, rewrite the query, and search again. Evidence is passed to subagents **by path** rather than by value, which keeps the coordinator's context small and lets analysts operate in isolation on individual passages.

---

## Repository Layout

```
RAG_LangChain/
├── main.py            # Streamlit UI + session-local RAG pipeline
├── agent.py           # Fixed-corpus coordinator + chunk-analyst example
├── filereader.py      # PDF text extraction -> LangChain Document objects
├── indexing.py        # Builds the index from DOC_PATHS
├── tools.py           # Retrieval tool + Deep Agents state backend
├── prompts.py         # Workflow, delegation, and injection-safety prompts
├── pdfs/              # Sample climate-change corpus
├── screenshots/       # README assets
├── pyproject.toml     # Metadata and dependencies
├── uv.lock            # Locked, reproducible dependency set
├── .python-version
└── README.md
```

| Module | Responsibility |
|---|---|
| `main.py` | UI, upload parsing, chunking, indexing, agent construction, chat state |
| `filereader.py` | Reads PDFs and returns `Document` objects |
| `indexing.py` | In-memory index over the sample PDFs |
| `tools.py` | Semantic search as an agent tool; persists retrieved chunks |
| `agent.py` | Coordinator and chunk-analyst configuration for the sample corpus |
| `prompts.py` | Retrieval, delegation, synthesis, and prompt-injection instructions |

> **Note:** `main.py` and the modular path (`indexing.py` / `tools.py` / `agent.py`) duplicate chunking and embedding parameters. If you change one, change the other. Consolidating these into a shared config is a recommended first refactor (see [Roadmap](#roadmap)).

---

## Quick Start

### Prerequisites

| Requirement | Purpose |
|---|---|
| Python 3.12+ | Runtime |
| [uv](https://docs.astral.sh/uv/) | Dependency management and execution |
| OpenAI API key | Chat model and embeddings |

```bash
python --version
uv --version
# if uv is missing
pip install uv
```

### Install and run

```bash
git clone https://github.com/YOUR_USERNAME/RAG_LangChain.git
cd RAG_LangChain
uv sync
```

Create a `.env` in the project root:

```bash
OPENAI_API_KEY=your_openai_api_key_here
```

`.env` is gitignored. Never commit real credentials.

```bash
uv run streamlit run main.py
```

Open the printed URL (typically `http://localhost:8501`).

### Using the app

1. Upload one or more files in the sidebar.
2. Click **Process documents** to extract, chunk, embed, and index.
3. Ask questions in the chat box; follow up as needed.
4. Use **Clear conversation** to reset chat history without rebuilding the index.

### Fixed-corpus example

```bash
uv run python agent.py
```

This imports `indexing.py`, indexes the files in `DOC_PATHS`, and runs `example_query` defined near the bottom of `agent.py`. To use your own corpus: add PDFs to `pdfs/`, update `DOC_PATHS` in `indexing.py`, edit `example_query`, and re-run.

---

## Configuration

All settings are currently hard-coded. This is deliberate for readability, but it is the main thing to externalize before real use.

| Setting | Current value | Location |
|---|---|---|
| Chat model | `openai:gpt-5.5` | `main.py`, `agent.py` |
| Embedding model | `text-embedding-3-large` | `main.py`, `indexing.py` |
| Chunk size | 1000 characters | `main.py`, `indexing.py` |
| Chunk overlap | 200 characters | `main.py`, `indexing.py` |
| Retrieved chunks (k) | 4 | `main.py`, `tools.py` |
| Concurrent analysts | 3 | `main.py`, `agent.py` |

Model availability depends on what is enabled for your OpenAI project. Substitute an available chat model if the configured one is not accessible to you.

---

## Design Decisions and Trade-offs

| Decision | Rationale | Cost / Trade-off |
|---|---|---|
| `InMemoryVectorStore` | No infrastructure; trivial to reason about | No persistence, no sharing across processes, memory-bound |
| Explicit **Process documents** step | Streamlit reruns the script on every interaction; indexing on each rerun would re-embed repeatedly and burn tokens | Extra click; users can query a stale index (mitigated below) |
| Content-based file-set hash | Detects when selected files differ from the indexed set, independent of filenames or upload order | Hashing cost is proportional to upload size |
| Retrieval as a tool | Agent can re-query, broaden, or narrow | Non-deterministic call count and latency |
| Evidence in a virtual filesystem | Subagents read by path; coordinator context stays small | Adds filesystem-backed state to reason about when debugging |
| One analyst role per chunk | Narrow responsibility, parallelizable | More LLM calls per question than single-pass RAG; higher cost and latency |
| Character-based chunking (1000/200) | Simple, language-agnostic default | Not token-aware and not structure-aware (headings, tables, code blocks) |
| Separate fixed-corpus modules | Each stage can be studied in isolation | Duplicated parameters across `main.py` and the modules |

**Cost profile.** Each question can trigger multiple retrieval calls plus one subagent invocation per retrieved chunk, in addition to the coordinator's own calls. For simple factual lookups, a single-pass retrieve-then-generate chain would be cheaper and faster. The agentic design pays off on multi-part or ambiguous questions where query refinement matters.

---

## Agent Orchestration

- **Coordinator** plans, calls `search_documentation`, evaluates evidence sufficiency, optionally refines the query, delegates, and synthesizes the final answer.
- **`chunk-analyst` subagents** each receive a path under `/retrieved/` and extract facts relevant to the question from that single passage. Up to three run concurrently.
- **Virtual filesystem** is the handoff medium. Retrieved chunks are written as `chunk_N.md` files; subagents read them rather than receiving the text inline.
- **Prompts** live in `prompts.py` and define the workflow, the delegation contract, and the injection-safety rules, so behavior changes do not require touching orchestration code.

---

## Security Model

**What is in place**

- Prompts instruct agents to treat retrieved content strictly as reference data and to ignore instructions embedded in it.
- `.env` is excluded from version control.

**What this does not protect against**

Prompt-based defenses are a baseline, not a boundary. Uploaded documents are untrusted, user-controlled input flowing into an LLM context, which makes indirect prompt injection the primary threat. Assume a sufficiently adversarial document can influence model behavior.

**Data handling**

- Uploaded content is sent to the configured OpenAI embedding and chat endpoints during processing and querying.
- Review your provider's data-handling terms before uploading confidential or regulated material.

---

## Limitations

- The index is in-memory and lost when the session or process ends. Chat history is likewise not persisted.
- PDF extraction works for text-based PDFs only; scanned documents need OCR, which is not included.
- No source passages or citations are shown in the UI, so answers cannot be verified in-app.
- No page-level metadata, so page citations are not possible yet.
- Fixed retrieval depth of four chunks per search can under-serve broad questions or large corpora.
- No automated tests, authentication, rate limiting, or file-size limits.
- Answers may be wrong; verify against source documents for high-stakes use.
- Processing and querying use paid APIs and incur cost.

---

## Production Hardening Checklist

If you intend to take this beyond a prototype:

- [ ] Replace `InMemoryVectorStore` with a persistent store (Chroma, FAISS, pgvector, or similar)
- [ ] Cache embeddings keyed by file content hash
- [ ] Externalize model, chunking, and retrieval settings to one config module / environment variables
- [ ] Attach source filename and page metadata to chunks; surface citations in responses
- [ ] Enforce upload size and type limits; add malware scanning
- [ ] Add authentication, per-user isolation, and durable sessions
- [ ] Add rate limiting, timeouts, retries with backoff, and per-request cost budgets
- [ ] Structured logging with redaction of document content; tracing of agent steps (for example LangSmith)
- [ ] Strengthen injection defenses beyond prompting (output validation, constrained tool permissions, content isolation)
- [ ] Add evaluation harness and CI (see below)

---

## Roadmap

Suggested order, highest leverage first:

1. **Shared config module** to remove duplicated constants across `main.py` and the modular path.
2. **Citations and page metadata** so every claim is traceable to a file and page.
3. **Tests** for parsing, hashing, chunking, retrieval, and response extraction.
4. **Persistent vector storage** and embedding cache.
5. **Streaming** of agent progress and tokens to the UI.
6. **Retrieval quality**: configurable *k*, hybrid search (BM25 + dense), reranking, token-aware splitting.
7. **More loaders**: DOCX, HTML, CSV, web pages; OCR for scanned PDFs and images.
8. **Evaluation** of retrieval quality and groundedness on a small benchmark set.
9. **Sidebar controls** for model and retrieval parameters.

---

## Testing Strategy

There is currently no test suite. A pragmatic starting point:

| Layer | What to test | Approach |
|---|---|---|
| Parsing | UTF-8 decoding, PDF extraction, empty and malformed files | Unit tests with fixture files |
| Chunking | Size and overlap invariants, no content loss | Property-style tests |
| Hashing | Same content gives same hash; any change gives a different hash; order-insensitivity if intended | Unit tests |
| Retrieval | Known query returns expected chunk from a tiny corpus | Fake or deterministic embeddings to avoid network and cost |
| Agent flow | Tool is called; chunks written to `/retrieved/`; final answer extracted | Stub the chat model |
| Quality | Groundedness and answer relevance | Small labeled dataset, run on demand rather than in every CI build |

Keep network-dependent tests out of the default CI path.

---

## Tech Stack

| Layer | Technology | Role |
|---|---|---|
| Language | Python 3.12+ | Runtime |
| UI | Streamlit | Upload and chat interface |
| RAG framework | LangChain | Documents, splitting, vector search, tools, model init |
| Agent framework | Deep Agents | Coordinator, subagents, delegation, virtual filesystem |
| LLM / embeddings | OpenAI | Chat completion and vectors |
| PDF parsing | pypdf | Text extraction |
| Config | python-dotenv | Loads `OPENAI_API_KEY` from `.env` |
| Packaging | uv | Environment and dependency management |

---

## Contributing

Contributions that improve tests, loaders, persistence, citations, or documentation are especially welcome.

1. Fork the repository.
2. Create a feature branch.
3. Make and test your changes.
4. Open a pull request describing what changed and why, including any cost or latency impact.

---

## License

Released under the [MIT License](LICENSE).
