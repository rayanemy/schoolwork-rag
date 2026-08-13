"""Multilingual sentence embeddings computed locally, bge-m3 by default.

The model runs through sentence-transformers rather than Ollama so that the same weights can be
fine-tuned on the course material and swapped in without changing anything else.
"""

from __future__ import annotations

from collections.abc import Sequence


class Embedder:
    def __init__(self, model_name: str = "BAAI/bge-m3", max_length: int = 512) -> None:
        import torch
        from sentence_transformers import SentenceTransformer

        on_gpu = torch.cuda.is_available()
        self.model_name = model_name
        self._model = SentenceTransformer(
            model_name,
            device="cuda" if on_gpu else "cpu",
            model_kwargs={"torch_dtype": torch.float16} if on_gpu else {},
        )
        self._model.max_seq_length = max_length

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self._model.encode(list(texts), batch_size=16, normalize_embeddings=True)
        return [[float(value) for value in vector] for vector in vectors]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]
