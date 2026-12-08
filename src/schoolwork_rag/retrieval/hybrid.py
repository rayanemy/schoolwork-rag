"""Hybrid search over course pages: keyword and meaning results merged, then reranked.

Keyword search (BM25) finds exact terms such as "PL/SQL" or "msp430"; embeddings find paraphrases
and other languages. Their rankings are merged with reciprocal rank fusion, then a cross-encoder
rereads the question with each candidate to order the final results.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import chromadb
import numpy as np
from chromadb.api import ClientAPI
from chromadb.api.collection_configuration import CreateHNSWConfiguration
from chromadb.api.models.Collection import Collection
from chromadb.config import Settings
from chromadb.types import Where
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openinference.semconv.trace import RerankerAttributes
from opentelemetry.util.types import AttributeValue

from schoolwork_rag.ingestion.documents import Page
from schoolwork_rag.retrieval.embeddings import load_offline_first
from schoolwork_rag.retrieval.keyword import KeywordIndex
from schoolwork_rag.tracing import SpanKind, kind, record_pages, tracer

# reciprocal rank fusion constant: 60 is the value from the original paper (Cormack et al., 2009)
RRF_K = 60
# with this search beam, chroma's approximate (hnsw) search returned the exact 40 nearest chunks
# on every benchmark question, in 2 ms (eval/check_store.py)
HNSW: CreateHNSWConfiguration = {
    "space": "cosine",
    "ef_construction": 200,
    "ef_search": 800,
    "max_neighbors": 32,
}
UPSERT_BATCH = 1000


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
        self.model_name = model_name
        self._model = load_offline_first(
            CrossEncoder,
            model_name,
            device="cuda" if on_gpu else "cpu",
            max_length=max_length,
            model_kwargs={"torch_dtype": torch.float16} if on_gpu else {},
        )

    def scores(self, query: str, texts: Sequence[str]) -> list[float]:
        return [
            float(score)
            for score in self._model.predict(
                [(query, text) for text in texts], batch_size=16, show_progress_bar=False
            )
        ]


class HybridIndex:
    """Chunks, their metadata and vectors live in a Chroma collection; BM25 runs in memory."""

    def __init__(
        self,
        chunks: list[Chunk],
        collection: Collection,
        embed_query: Callable[[str], list[float]],
        reranker: Reranker | None = None,
    ) -> None:
        self.chunks = chunks
        self._position = {chunk.id: i for i, chunk in enumerate(chunks)}
        self.collection = collection
        self._embed_query = embed_query
        self._keywords = KeywordIndex([chunk.searchable() for chunk in chunks])
        self._vectors: np.ndarray | None = None
        self.reranker = reranker
        self.newly_embedded = 0

    @classmethod
    def build(
        cls,
        chunks: list[Chunk],
        embed_texts: Callable[[list[str]], list[list[float]]],
        embed_query: Callable[[str], list[float]],
        folder: Path | None = None,
        batch_size: int = 32,
        embedder: str = "",
    ) -> HybridIndex:
        """Store the chunks in the collection in folder, in memory without one. A chunk already
        stored with the same text keeps its vector, so re-indexing only embeds new chunks, unless
        another embedding model made the stored vectors: then every chunk is embedded again."""
        collection = open_collection(folder)
        same_model = (collection.metadata or {}).get("embedder", "") == embedder
        known: dict[str, np.ndarray] = {}
        if same_model:
            stored = collection.get(include=["documents", "embeddings", "metadatas"])
            known = {
                to_chunk(id_, text, metadata).searchable(): vector
                for id_, text, metadata, vector in zip(
                    stored["ids"],
                    stored["documents"] or [],
                    stored["metadatas"] or [],
                    stored["embeddings"] if stored["embeddings"] is not None else [],
                    strict=True,
                )
            }
        missing = list(dict.fromkeys(c.searchable() for c in chunks if c.searchable() not in known))
        for start in range(0, len(missing), batch_size):
            batch = missing[start : start + batch_size]
            known.update(zip(batch, np.asarray(embed_texts(batch), dtype=np.float32), strict=True))
        vectors = np.asarray([known[c.searchable()] for c in chunks], dtype=np.float32)
        index = cls.from_vectors(chunks, vectors, embed_query, collection)
        # recorded once every vector is stored, so a build stopped halfway is redone in full
        if not same_model:
            collection.modify(metadata={"embedder": embedder})
        index.newly_embedded = len(missing)
        return index

    @classmethod
    def from_vectors(
        cls,
        chunks: list[Chunk],
        vectors: np.ndarray,
        embed_query: Callable[[str], list[float]],
        collection: Collection | None = None,
    ) -> HybridIndex:
        """Replace the collection's content with these chunks and vectors."""
        collection = collection or open_collection(None)
        current = {chunk.id for chunk in chunks}
        gone = [id_ for id_ in collection.get(include=[])["ids"] if id_ not in current]
        if gone:
            collection.delete(ids=gone)
        for start in range(0, len(chunks), UPSERT_BATCH):
            batch = chunks[start : start + UPSERT_BATCH]
            collection.upsert(
                ids=[chunk.id for chunk in batch],
                embeddings=vectors[start : start + UPSERT_BATCH],
                documents=[chunk.text for chunk in batch],
                metadatas=[stored_metadata(chunk) for chunk in batch],
            )
        return cls(chunks, collection, embed_query)

    @classmethod
    def load(cls, folder: Path, embed_query: Callable[[str], list[float]]) -> HybridIndex:
        collection = open_collection(folder)
        return cls(read_chunks(collection), collection, embed_query)

    def vectors(self) -> np.ndarray:
        """Every chunk's vector, in the order of self.chunks, read from the collection once."""
        if self._vectors is None:
            stored = collection_vectors(self.collection)
            self._vectors = np.asarray([stored[chunk.id] for chunk in self.chunks])
        return self._vectors

    def similarity(self, rows: list[int], columns: list[int]) -> np.ndarray:
        """Cosine similarity between two groups of chunks, given by their positions."""
        vectors = self.vectors()
        vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        result: np.ndarray = vectors[rows] @ vectors[columns].T
        return result

    def search(
        self,
        query: str,
        k: int,
        mode: str = "hybrid",
        rerank: bool = True,
        candidates: int = 40,
        where: dict[str, str] | None = None,
        pool: str = "union",
    ) -> list[tuple[Chunk, float]]:
        """The k best chunks for the query, among those whose metadata matches where.

        mode is "dense", "keyword" or "hybrid"; rerank applies the cross-encoder to the candidates.
        pool "union" reranks every candidate either search found; "fused" only the fused top.
        """
        where = where or {}
        allowed = [
            i
            for i, chunk in enumerate(self.chunks)
            if all(chunk.metadata.get(key) == value for key, value in where.items())
        ]
        if not allowed:
            return []
        rankings = []
        if mode in {"dense", "hybrid"}:
            with tracer.start_as_current_span("dense search", attributes=kind(SpanKind.RETRIEVER)):
                found = self.collection.query(
                    query_embeddings=np.asarray([self._embed_query(query)], dtype=np.float32),
                    n_results=min(candidates, len(allowed)),
                    where=chroma_filter(where),
                    include=[],
                )
            rankings.append([self._position[id_] for id_ in found["ids"][0]])
        if mode in {"keyword", "hybrid"}:
            with tracer.start_as_current_span(
                "keyword search", attributes=kind(SpanKind.RETRIEVER)
            ):
                skip = set(range(len(self.chunks))) - set(allowed)
                rankings.append([i for i, _ in self._keywords.search(query, candidates, skip)])
        fused: dict[int, float] = {}
        for ranking in rankings:
            for rank, index in enumerate(ranking):
                fused[index] = fused.get(index, 0.0) + 1 / (RRF_K + rank + 1)
        ordered = sorted(fused, key=fused.__getitem__, reverse=True)
        reranker = self.reranker if rerank and ordered else None
        # fusion alone can push good embedding results out of the top: the reranker reads them all
        if reranker is None or pool != "union":
            ordered = ordered[:candidates]
        if reranker is not None:
            attributes: dict[str, AttributeValue] = {
                **kind(SpanKind.RERANKER),
                RerankerAttributes.RERANKER_MODEL_NAME: reranker.model_name,
                RerankerAttributes.RERANKER_QUERY: query,
                RerankerAttributes.RERANKER_TOP_K: k,
                "reranker.candidates": len(ordered),
            }
            with tracer.start_as_current_span("rerank", attributes=attributes) as span:
                texts = [self.chunks[i].searchable() for i in ordered]
                scored = sorted(
                    zip(ordered, reranker.scores(query, texts), strict=True), key=lambda x: -x[1]
                )
                best = [(self.chunks[i], score) for i, score in scored[:k]]
                record_pages(span, RerankerAttributes.RERANKER_OUTPUT_DOCUMENTS, best)
            return best
        return [(self.chunks[i], fused[i]) for i in ordered[:k]]


def open_collection(folder: Path | None) -> Collection:
    """The chunk collection stored in folder, or a new one in memory when folder is None."""
    # chroma would otherwise send anonymous usage statistics
    settings = Settings(anonymized_telemetry=False)
    if folder is None:
        client: ClientAPI = chromadb.EphemeralClient(settings=settings)
        # in-memory clients share one store per process, so each index gets its own name
        name = f"chunks-{uuid4().hex}"
    else:
        client = chromadb.PersistentClient(path=str(folder / "chroma"), settings=settings)
        name = "chunks"
    collection = client.get_or_create_collection(
        name, configuration={"hnsw": HNSW}, embedding_function=None
    )
    # an existing collection keeps the settings it was created with: update its search beam
    stored = (collection.configuration_json.get("hnsw") or {}).get("ef_search")
    if stored != HNSW["ef_search"]:
        collection.modify(configuration={"hnsw": {"ef_search": HNSW["ef_search"]}})
    return collection


def stored_metadata(chunk: Chunk) -> dict[str, str | int]:
    # chroma has no null values: page 0 stands for files without pages
    return {**chunk.metadata, "doc": chunk.doc, "page": chunk.page or 0}


def to_chunk(id_: str, text: str, stored: Mapping[str, object]) -> Chunk:
    metadata = {key: str(value) for key, value in stored.items() if key not in {"doc", "page"}}
    page = int(str(stored["page"]))
    return Chunk(id=id_, doc=str(stored["doc"]), page=page or None, text=text, metadata=metadata)


def read_chunks(collection: Collection) -> list[Chunk]:
    stored = collection.get(include=["documents", "metadatas"])
    chunks = [
        to_chunk(id_, text, metadata)
        for id_, text, metadata in zip(
            stored["ids"], stored["documents"] or [], stored["metadatas"] or [], strict=True
        )
    ]
    # the order chroma returns is not guaranteed: sort by document, page and piece
    return sorted(chunks, key=lambda c: (c.doc, c.page or 0, int(c.id.rsplit("#", 1)[1])))


def collection_vectors(collection: Collection) -> dict[str, np.ndarray]:
    stored = collection.get(include=["embeddings"])
    vectors = stored["embeddings"] if stored["embeddings"] is not None else []
    return {id_: np.asarray(vector) for id_, vector in zip(stored["ids"], vectors, strict=True)}


def chroma_filter(where: dict[str, str]) -> Where | None:
    clauses: list[Where] = [{key: value} for key, value in where.items()]
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}
