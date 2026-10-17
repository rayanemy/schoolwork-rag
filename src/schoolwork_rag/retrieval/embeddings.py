"""Multilingual sentence embeddings computed locally, bge-m3 by default.

The model runs through sentence-transformers rather than Ollama so that the same weights can be
fine-tuned on the course material and swapped in without changing anything else.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any


def load_offline_first(load: Callable[..., Any], model_name: str, **options: Any) -> Any:
    """Load a model from the local cache, and only reach the hugging face hub to download it the
    first time: once downloaded, nothing about the courses or the user leaves the machine."""
    try:
        return load(model_name, local_files_only=True, **options)
    except OSError:
        return load(model_name, **options)


class Embedder:
    def __init__(self, model_name: str = "BAAI/bge-m3", max_length: int = 512) -> None:
        import torch
        from sentence_transformers import SentenceTransformer

        on_gpu = torch.cuda.is_available()
        self.model_name = model_name
        self._model = load_offline_first(
            SentenceTransformer,
            model_name,
            device="cuda" if on_gpu else "cpu",
            model_kwargs={"torch_dtype": torch.float16} if on_gpu else {},
        )
        self._model.max_seq_length = max_length

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self._model.encode(
            list(texts), batch_size=16, normalize_embeddings=True, show_progress_bar=False
        )
        return [[float(value) for value in vector] for vector in vectors]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]
