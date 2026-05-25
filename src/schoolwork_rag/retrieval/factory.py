"""Factory for selecting a vector store backend."""

from __future__ import annotations

from schoolwork_rag.config import Settings
from schoolwork_rag.llm.ollama_client import LLMClient
from schoolwork_rag.retrieval.vector_store import VectorStore


def create_vector_store(settings: Settings, llm_client: LLMClient) -> VectorStore:
    """Create the configured vector store backend."""
    backend = settings.vector_backend.lower()
    if backend == "chroma":
        from schoolwork_rag.retrieval.chroma_store import ChromaVectorStore

        return ChromaVectorStore(settings=settings, llm_client=llm_client)
    if backend == "faiss":
        from schoolwork_rag.retrieval.faiss_store import FAISSVectorStore

        return FAISSVectorStore(settings=settings, llm_client=llm_client)
    raise ValueError(f"Unsupported VECTOR_BACKEND '{settings.vector_backend}'.")
