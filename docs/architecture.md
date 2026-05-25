# Architecture

## Overview

`schoolwork-rag` is organized as a local-first document question answering service:

1. FastAPI receives ingest and query requests.
2. The ingestion pipeline loads supported documents with LangChain loaders.
3. The splitter turns raw documents into retrieval chunks with stable metadata.
4. Embeddings are generated through a local Ollama instance.
5. The vector store abstraction persists chunks in either ChromaDB or FAISS.
6. The LangGraph retrieval agent routes, retrieves, grades, retries once if needed, and answers with citations.

## Components

### API layer

- `src/schoolwork_rag/api/main.py`
- `src/schoolwork_rag/api/routes.py`
- `src/schoolwork_rag/api/schemas.py`

The API is the single backend entrypoint. It owns validation, HTTP status mapping, request logging, and OpenAPI documentation.

### Ingestion layer

- `src/schoolwork_rag/ingestion/loaders.py`
- `src/schoolwork_rag/ingestion/splitter.py`
- `src/schoolwork_rag/ingestion/pipeline.py`

This layer handles file loading, recursive chunking, metadata normalization, and idempotent document replacement.

### Retrieval layer

- `src/schoolwork_rag/retrieval/vector_store.py`
- `src/schoolwork_rag/retrieval/chroma_store.py`
- `src/schoolwork_rag/retrieval/faiss_store.py`
- `src/schoolwork_rag/retrieval/factory.py`

Both backends satisfy the same store interface so the rest of the application does not care which persistence strategy is active.

### Agent layer

- `src/schoolwork_rag/agent/prompts.py`
- `src/schoolwork_rag/agent/nodes.py`
- `src/schoolwork_rag/agent/graph.py`

The retrieval graph records its work in `retrieval_steps`, which is what makes the answer flow inspectable in the API.

## Request Flows

### Ingest

1. Upload or batch path reaches FastAPI.
2. Supported documents are loaded into LangChain `Document` objects.
3. Documents are split with `RecursiveCharacterTextSplitter`.
4. Existing chunks for the same document ID are deleted.
5. New chunks are embedded and written into the configured vector store.

### Ask

1. Router classifies the question.
2. Retriever fetches top-k candidate chunks.
3. Grader filters candidates by relevance.
4. If too few survive, the query is rewritten once and retrieval repeats.
5. The answer node synthesizes the response using only graded chunks.
