"""Measure a version of the assistant on the benchmark: retrieval, answers, refusals and latency.

    python eval/run.py --corpus "C:/Users/me/Desktop/Exams" --system baseline
    python eval/run.py --corpus "C:/Users/me/Desktop/Exams" --system baseline --retrieval-only

Per-question details go to eval/data/runs/ (they quote the course), aggregate scores to results/.
Each answer and verdict is saved at once, so an interrupted run resumes where it stopped.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections.abc import Callable
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))


from schoolwork_rag.agent.graph import RetrievalAgent  # noqa: E402
from schoolwork_rag.config import Settings  # noqa: E402
from schoolwork_rag.ingestion.loaders import discover_supported_files  # noqa: E402
from schoolwork_rag.ingestion.pipeline import IngestionPipeline  # noqa: E402
from schoolwork_rag.ingestion.splitter import DocumentSplitter  # noqa: E402
from schoolwork_rag.llm.ollama_client import OllamaClient  # noqa: E402
from schoolwork_rag.retrieval.factory import create_vector_store  # noqa: E402
from schoolwork_rag.utils import corpus_name  # noqa: E402

BENCHMARK = HERE / "data" / "benchmark.jsonl"
RUNS = HERE / "data" / "runs"
INDEXES = HERE / "data" / "indexes"
RESULTS = HERE.parent / "results"
K = 5

PageRef = tuple[str, int | None]


class Baseline:
    """The project as it was before the overhaul, measured without changing its code."""

    index_name = "baseline"

    def __init__(self, corpus: Path) -> None:
        self.corpus = corpus
        self.settings = Settings(
            chat_model="llama3.2",
            embed_model="nomic-embed-text",
            vector_backend="chroma",
            vector_collection="baseline",
            chroma_persist_dir=INDEXES / "baseline",
            ollama_timeout_seconds=600,
        )
        llm = OllamaClient(self.settings)
        self.store = create_vector_store(self.settings, llm)
        self.pipeline = IngestionPipeline(self.store, DocumentSplitter(self.settings))
        self.agent = RetrievalAgent(self.settings, self.store, llm)

    def index(self, held_out: set[str]) -> dict:
        files = [
            path
            for path in discover_supported_files(self.corpus)
            if corpus_name(path, self.corpus) not in held_out
        ]
        failures = []
        started = time.perf_counter()
        for path in files:
            try:
                self.pipeline.ingest_file(path)
            except Exception as error:  # a file the old pipeline cannot read is part of its result
                failures.append(
                    {"doc": corpus_name(path, self.corpus), "error": type(error).__name__}
                )
        return {
            "files": len(files),
            "failed": failures,
            "chunks": self.store.count(),
            "minutes": (time.perf_counter() - started) / 60,
        }

    def is_indexed(self) -> bool:
        return self.store.count() > 0

    def retrieve(self, question: str, k: int) -> list[PageRef]:
        chunks = self.store.similarity_search(query=question, k=k)
        return [
            (corpus_name(Path(c.metadata["source"]), self.corpus), c.metadata.get("page_number"))
            for c in chunks
        ]

    def answer(self, question: str) -> dict:
        outcome = self.agent.run(question=question, k=self.settings.default_top_k)
        cited = [
            (
                corpus_name(Path(doc.metadata["source"]), self.corpus),
                doc.metadata.get("page_number"),
            )
            for doc in outcome.sources
        ]
        return {"answer": outcome.answer, "cited": cited, "steps": outcome.retrieval_steps}


SYSTEMS: dict[str, Callable[[Path], Baseline]] = {
    "baseline": Baseline,
}


def load_benchmark() -> list[dict]:
    items = [json.loads(line) for line in BENCHMARK.open(encoding="utf-8")]
    # questions still being spot-checked count too, so every version is measured on the same set
    return [item for item in items if item["status"] != "dropped"]


def held_out_documents(items: list[dict]) -> set[str]:
    """Past exams the benchmark takes questions from: no version may index them."""
    return {doc for item in items for doc in item["exclude_docs"]}


def first_hit(retrieved: list[PageRef], gold: list[dict]) -> int | None:
    """Rank (from 1) of the first retrieved chunk that comes from a reference page."""
    gold_pages = {(g["doc"], g["page"]) for g in gold}
    for rank, page in enumerate(retrieved, 1):
        if page in gold_pages:
            return rank
    return None


def load_runs(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    return {record["id"]: record for record in map(json.loads, path.open(encoding="utf-8"))}


def save_runs(path: Path, records: dict[str, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records.values())
    temporary = path.with_suffix(".tmp")
    temporary.write_text(text, encoding="utf-8")
    for _ in range(20):
        try:
            temporary.replace(path)
            return
        # on windows, a process reading the file at that moment blocks the replace
        except PermissionError:
            time.sleep(0.25)
    temporary.replace(path)


def percentile(values: list[float], share: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(share * (len(ordered) - 1)))]






