"""Hybrid search over course pages: keyword and meaning results merged, then reranked.

Keyword search (BM25) finds exact terms such as "PL/SQL" or "msp430"; embeddings find paraphrases
and other languages. Their rankings are merged with reciprocal rank fusion, then a cross-encoder
rereads the question with each candidate to order the final results.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter

from schoolwork_rag.ingestion.documents import Page
from schoolwork_rag.retrieval.keyword import KeywordIndex

# reciprocal rank fusion constant: 60 is the value from the original paper (Cormack et al., 2009)
RRF_K = 60


@dataclass(slots=True)
class Chunk:
    id: str
    doc: str
    page: int | None
    text: str
    metadata: dict[str, str]

    def searchable(self) -> str:
        """What gets embedded and keyword-indexed: a header naming the source, then the passage."""
        name = self.doc.rsplit("/", 1)[-1].rsplit(".", 1)[0]
        where = f" · p.{self.page}" if self.page else ""
        return (
            f"{self.metadata['course']} · {self.metadata['doc_type']} · {name}{where}\n{self.text}"
        )


def make_chunks(pages: Sequence[Page], max_chars: int = 1500, overlap: int = 200) -> list[Chunk]:
    """One chunk per page, split only when the page is long (code files, dense datasheet pages)."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=max_chars, chunk_overlap=overlap)
    chunks = []
    for page in pages:
        pieces = [page.text] if len(page.text) <= max_chars else splitter.split_text(page.text)
        for number, piece in enumerate(pieces):
            chunk_id = f"{page.doc}#p{page.page or 0}#{number}"
            metadata = {**page.metadata, "source": page.source}
            chunks.append(
                Chunk(id=chunk_id, doc=page.doc, page=page.page, text=piece, metadata=metadata)
            )
    return chunks


class Reranker:
    """Cross-encoder scoring how well a passage answers a question, reading both together."""

    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3", max_length: int = 512) -> None:
        import torch
        from sentence_transformers import CrossEncoder

        on_gpu = torch.cuda.is_available()
        self._model = CrossEncoder(
            model_name,
            device="cuda" if on_gpu else "cpu",
            max_length=max_length,
            model_kwargs={"torch_dtype": torch.float16} if on_gpu else {},
        )

    def scores(self, query: str, texts: Sequence[str]) -> list[float]:
        return [
            float(s) for s in self._model.predict([(query, text) for text in texts], batch_size=16)
        ]


class HybridIndex:
    def __init__(
        self,
        chunks: list[Chunk],
        embeddings: np.ndarray,
        embed_query: Callable[[str], list[float]],
        reranker: Reranker | None = None,
    ) -> None:
        self.chunks = chunks
        self._embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
        self._embed_query = embed_query
        self._keywords = KeywordIndex([chunk.searchable() for chunk in chunks])
        self.reranker = reranker

    @classmethod
    def build(
        cls,
        chunks: list[Chunk],
        embed_texts: Callable[[list[str]], list[list[float]]],
        embed_query: Callable[[str], list[float]],
        batch_size: int = 32,
    ) -> HybridIndex:
        vectors: list[list[float]] = []
        for start in range(0, len(chunks), batch_size):
            vectors += embed_texts([c.searchable() for c in chunks[start : start + batch_size]])
        return cls(chunks, np.asarray(vectors, dtype=np.float32), embed_query)

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        lines = "".join(json.dumps(asdict(c), ensure_ascii=False) + "\n" for c in self.chunks)
        (folder / "chunks.jsonl").write_text(lines, encoding="utf-8")
        np.save(folder / "embeddings.npy", self._embeddings)

    @classmethod
    def load(cls, folder: Path, embed_query: Callable[[str], list[float]]) -> HybridIndex:
        chunks = [
            Chunk(**json.loads(line)) for line in (folder / "chunks.jsonl").open(encoding="utf-8")
        ]
        return cls(chunks, np.load(folder / "embeddings.npy"), embed_query)

    def search(
        self,
        query: str,
        k: int,
        mode: str = "hybrid",
        rerank: bool = True,
        candidates: int = 40,
        keep: Callable[[Chunk], bool] = lambda chunk: True,
    ) -> list[tuple[Chunk, float]]:
        """The k best chunks for the query, among those that keep() accepts.

        mode is "dense", "keyword" or "hybrid"; rerank applies the cross-encoder to the candidates.
        """
        allowed = [i for i, chunk in enumerate(self.chunks) if keep(chunk)]
        rankings = []
        if mode in {"dense", "hybrid"}:
            similarity = self._embeddings[allowed] @ np.asarray(
                self._embed_query(query), dtype=np.float32
            )
            rankings.append([allowed[i] for i in np.argsort(-similarity)[:candidates]])
        if mode in {"keyword", "hybrid"}:
            skip = set(range(len(self.chunks))) - set(allowed)
            rankings.append([i for i, _ in self._keywords.search(query, candidates, skip)])
        fused: dict[int, float] = {}
        for ranking in rankings:
            for rank, index in enumerate(ranking):
                fused[index] = fused.get(index, 0.0) + 1 / (RRF_K + rank + 1)
        ordered = sorted(fused, key=fused.__getitem__, reverse=True)[:candidates]
        if rerank and self.reranker is not None and ordered:
            texts = [self.chunks[i].searchable() for i in ordered]
            scored = sorted(
                zip(ordered, self.reranker.scores(query, texts), strict=True), key=lambda x: -x[1]
            )
            return [(self.chunks[i], score) for i, score in scored[:k]]
        return [(self.chunks[i], fused[i]) for i in ordered[:k]]
