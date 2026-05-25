# Design Decisions

## 1. Local Ollama Instead of a Cloud LLM

The main product constraint is privacy. School notes can include personal annotations, unpublished exercises, or copyrighted lecture material, so the system is designed to run fully offline against a local Ollama server.

## 2. ChromaDB and FAISS Behind One Interface

Supporting both backends demonstrates the strategy pattern and keeps the rest of the code independent from storage details.

- ChromaDB is persistent and convenient for local collections.
- FAISS is lightweight and fast for local similarity search experiments.

## 3. LangGraph Instead of a One-Shot Chain

The project is meant to be defendable as “agentic retrieval,” not just standard RAG. LangGraph makes the router, grade step, retry edge, and final answer node visible and testable.

## 4. Idempotent Ingestion

Re-ingesting the same filename replaces old chunks rather than duplicating them. This keeps repeated demos clean and avoids index drift during development.

## 5. API-First Scope

The FastAPI service is the primary deliverable. The `streamlit_app/` folder is intentionally left as a placeholder so the backend remains production-like, testable, and independently demoable before any UI work is added.
