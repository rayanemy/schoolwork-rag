# schoolwork-rag

Local, privacy-preserving RAG service for querying school documents with FastAPI, LangGraph, Ollama, ChromaDB, and FAISS.

[![CI](https://github.com/rayanemy/schoolwork-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/rayanemy/schoolwork-rag/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![License](https://img.shields.io/badge/License-MIT-yellow)
[![Ruff](https://img.shields.io/badge/code%20style-ruff-46a758.svg)](https://github.com/astral-sh/ruff)

## Demo

Demo screenshot / GIF placeholder: add `docs/screenshots/demo.gif` after recording a local ingest -> ask flow. The backend is implemented; the Streamlit demo client is intentionally deferred for a later phase.

## What It Does

`schoolwork-rag` ingests local PDFs, text files, and markdown notes, chunks them with LangChain, embeds them through a local Ollama model, and stores them in either ChromaDB or FAISS. Questions are answered through a LangGraph retrieval flow that shows routing, retrieval, grading, and answer synthesis steps. The service returns grounded answers with chunk-level citations back to the original documents.

## Why I Built It

I wanted a way to search lecture notes, slides, and revision material without having to upload personal notes or copyrighted course content to a cloud service. Running everything locally with Ollama keeps the system privacy-first while still being practical for exam prep and document-heavy coursework.

## Architecture

```mermaid
flowchart TD
    client[Client / curl] --> api[FastAPI API]
    api --> agent[LangGraph Agent]

    agent --> router[Router]
    router --> retrieve[Retrieve]
    retrieve --> grade[Grade]
    grade --> answer[Answer]
    grade -. retry .-> retrieve

    agent --> ollama[Ollama Chat + Embedding Models]
    agent --> store[Vector Store Abstraction]
    agent --> loaders[LangChain Loaders + Recursive Splitter]

    store --> chroma[ChromaDB]
    store --> faiss[FAISS]
```

More detail: [docs/architecture.md](docs/architecture.md)

## Tech Stack

| Layer | Choice |
|---|---|
| Language | Python 3.11 |
| API | FastAPI |
| Orchestration | LangChain + LangGraph |
| Local models | Ollama |
| Vector stores | ChromaDB, FAISS |
| Validation | Pydantic v2 |
| Logging | structlog |
| Tooling | pytest, httpx, ruff, mypy |
| Containers | Docker, Docker Compose |
| CI | GitHub Actions |

## Quickstart

```bash
docker compose up --build
curl -X POST http://localhost:8000/ingest -F "file=@data/sample/markov_chains_intro.txt"
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" -d "{\"question\":\"What is a Markov chain?\",\"k\":4}"
```

## API Reference

FastAPI exposes interactive docs at `http://localhost:8000/docs`.

Example ingest:

```bash
curl -X POST http://localhost:8000/ingest \
  -F "file=@data/sample/markov_chains_intro.txt"
```

Example ask:

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d "{\"question\":\"What did the notes say about transition probabilities?\",\"k\":4}"
```

Representative response:

```json
{
  "answer": "Based on [Source 1] ...",
  "sources": [
    {
      "document": "markov_chains_intro.txt",
      "chunk_id": "markov_chains_intro.txt::chunk_0",
      "page": 1,
      "text": "A Markov chain is a stochastic process...",
      "relevance_score": 0.9
    }
  ],
  "retrieval_steps": [
    {"step": "router", "decision": "factual_query"},
    {"step": "retrieve", "candidates_found": 1},
    {"step": "grade", "relevant": 1, "rejected": 0},
    {"step": "answer", "tokens_used": 42}
  ],
  "elapsed_ms": 25
}
```

## Design Decisions

- Local Ollama keeps school documents on-device and avoids cloud API keys.
- The vector store abstraction makes ChromaDB and FAISS swappable behind one interface.
- LangGraph makes the retrieval loop explicit instead of hiding it inside a one-shot chain.
- Re-ingesting a document replaces its existing chunks, which keeps the index clean during demos.
- The Streamlit client is intentionally deferred so the backend remains the primary deliverable.

More detail: [docs/design_decisions.md](docs/design_decisions.md)

## Project Structure

```text
.
|-- src/schoolwork_rag/       # Backend package
|-- tests/                    # Unit and integration tests
|-- data/sample/              # Small local demo documents
|-- docs/                     # Architecture and design notes
|-- streamlit_app/            # Deferred UI placeholder
|-- docker-compose.yml
`-- README.md
```

## Development

```bash
make install
make lint
make typecheck
make test
```

## Roadmap / Known Limitations

- Streamlit demo UI is intentionally deferred.
- No authentication or multi-user isolation.
- No streaming token responses yet.
- No reranker or hybrid retrieval yet.
- Sample data currently focuses on text and markdown for lightweight local testing.

## License

MIT. See [LICENSE](LICENSE).
