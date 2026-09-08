"""Measure a version of the assistant on the benchmark: retrieval, answers, refusals and latency.

    python eval/run.py --corpus "C:/Users/me/Desktop/Exams" --system baseline
    python eval/run.py --corpus "C:/Users/me/Desktop/Exams" --system v2-rerank --retrieval-only

Per-question details go to eval/data/runs/ (they quote the course), aggregate scores to results/.
Each answer and verdict is saved at once, so an interrupted run resumes where it stopped.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from collections.abc import Callable, Iterable
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from judge import Judge  # noqa: E402

from schoolwork_rag.agent.graph import RetrievalAgent  # noqa: E402
from schoolwork_rag.agent.grounded import GroundedAgent  # noqa: E402
from schoolwork_rag.config import Settings  # noqa: E402
from schoolwork_rag.ingestion.documents import read_corpus  # noqa: E402
from schoolwork_rag.ingestion.loaders import discover_supported_files  # noqa: E402
from schoolwork_rag.ingestion.pipeline import IngestionPipeline  # noqa: E402
from schoolwork_rag.ingestion.splitter import DocumentSplitter  # noqa: E402
from schoolwork_rag.ingestion.vision import VisionReader  # noqa: E402
from schoolwork_rag.llm.ollama_client import OllamaClient  # noqa: E402
from schoolwork_rag.retrieval.embeddings import Embedder  # noqa: E402
from schoolwork_rag.retrieval.factory import create_vector_store  # noqa: E402
from schoolwork_rag.retrieval.hybrid import HybridIndex, Reranker, make_chunks  # noqa: E402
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


class Hybrid:
    """The new search: pages read with PyMuPDF and a vision model, then hybrid search over them.

    Variants sharing an embedding model share one index; mode, rerank and use_vision only change
    how it is searched.
    """

    def __init__(
        self,
        corpus: Path,
        mode: str,
        rerank: bool,
        use_vision: bool = True,
        embedder: str = "BAAI/bge-m3",
        index_name: str = "v2",
        chat_model: str = "qwen3:8b",
    ) -> None:
        self.corpus = corpus
        self.mode = mode
        self.rerank = rerank
        self.use_vision = use_vision
        self.embedder_name = embedder
        self.index_name = index_name
        self.folder = INDEXES / index_name
        self.settings = Settings(chat_model=chat_model, ollama_timeout_seconds=600)
        self._embedder: Embedder | None = None
        self._index: HybridIndex | None = None
        self._agent: GroundedAgent | None = None

    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = Embedder(self.embedder_name)
        return self._embedder

    def is_indexed(self) -> bool:
        return (self.folder / "chunks.jsonl").exists()

    def index(self, held_out: set[str]) -> dict:
        started = time.perf_counter()
        reader = VisionReader("gemma4:e4b", self.settings.ollama_base_url, INDEXES / "vision.jsonl")
        pages, copies = read_corpus(self.corpus, read_image=reader, skip=held_out.__contains__)
        read_minutes = (time.perf_counter() - started) / 60
        chunks = make_chunks(pages)
        embedder = self.embedder()
        index = HybridIndex.build(chunks, embedder.embed_texts, embedder.embed_query)
        index.save(self.folder)
        return {
            "files": len({p.doc for p in pages}),
            "duplicates dropped": sum(len(c) for c in copies.values()),
            "pages": len(pages),
            "pages read by the vision model": sum(p.source == "vision" for p in pages),
            "chunks": len(chunks),
            "embedder": self.embedder_name,
            "failed": [],
            "reading minutes": read_minutes,
            "minutes": (time.perf_counter() - started) / 60,
        }

    def loaded(self) -> HybridIndex:
        if self._index is None:
            self._index = HybridIndex.load(self.folder, self.embedder().embed_query)
            if self.rerank:
                self._index.reranker = Reranker()
        return self._index

    def retrieve(self, question: str, k: int) -> list[PageRef]:
        found = self.loaded().search(
            question,
            k,
            mode=self.mode,
            rerank=self.rerank,
            keep=lambda chunk: self.use_vision or chunk.metadata["source"] != "vision",
        )
        return [(chunk.doc, chunk.page) for chunk, _ in found]

    def answer(self, question: str) -> dict:
        if self._agent is None:
            self._agent = GroundedAgent(self.loaded(), OllamaClient(self.settings), k=K)
        result = self._agent.run(question)
        return {
            "answer": result.answer,
            "declined": result.declined,
            "shown": [(chunk.doc, chunk.page) for chunk, _ in result.sources],
            "cited": [(chunk.doc, chunk.page) for chunk, _ in result.cited_sources()],
            "claims": [
                {"sentence": sentence, "page": result.sources[number - 1][0].text}
                for sentence, number in claims(result.answer)
            ],
            "timings": result.timings,
        }


def claims(answer: str) -> list[tuple[str, int]]:
    """Each sentence of an answer paired with each source it cites."""
    sentences = re.split(r"(?<=[.!?])\s+|\n+", answer)
    return [
        (re.sub(r"\s?\[\d+\]", "", sentence).strip(), int(number))
        for sentence in sentences
        for number in dict.fromkeys(re.findall(r"\[(\d+)\]", sentence))
    ]


SYSTEMS: dict[str, Callable[[Path], Baseline | Hybrid]] = {
    "baseline": Baseline,
    "v2-keyword": lambda corpus: Hybrid(corpus, "keyword", rerank=False),
    "v2-dense": lambda corpus: Hybrid(corpus, "dense", rerank=False),
    "v2-dense-no-vision": lambda corpus: Hybrid(corpus, "dense", rerank=False, use_vision=False),
    "v2-hybrid": lambda corpus: Hybrid(corpus, "hybrid", rerank=False),
    "v2-rerank": lambda corpus: Hybrid(corpus, "hybrid", rerank=True),
    # the full assistant, with three local chat models that fit an 8 GB gpu
    "v2-qwen3": lambda corpus: Hybrid(corpus, "hybrid", rerank=True, chat_model="qwen3:8b"),
    "v2-gemma4": lambda corpus: Hybrid(corpus, "hybrid", rerank=True, chat_model="gemma4:e4b"),
    "v2-llama3.2": lambda corpus: Hybrid(corpus, "hybrid", rerank=True, chat_model="llama3.2"),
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


def citation_support(records: Iterable[dict]) -> dict[str, float]:
    """Share of (sentence, cited page) pairs where the judge finds the page backs the sentence."""
    labels = [label for record in records for label in record.get("support", [])]
    if not labels:
        return {}
    return {
        "citations checked": len(labels),
        "citations supported": labels.count("supported") / len(labels),
    }


def percentile(values: list[float], share: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(share * (len(ordered) - 1)))]


def summarize(
    system: str, items: list[dict], records: dict[str, dict], index_report: dict, with_answers: bool
) -> dict:
    answerable = [i for i in items if i["kind"] != "unanswerable"]
    unanswerable = [i for i in items if i["kind"] == "unanswerable"]

    def recall(group: list[dict], k: int) -> float:
        hits = [records[i["id"]]["first_hit"] for i in group]
        return sum(1 for h in hits if h is not None and h <= k) / len(group)

    def accuracy(group: list[dict]) -> float:
        return sum(records[i["id"]]["verdict"] == "correct" for i in group) / len(group)

    def cites_reference(item: dict) -> bool:
        gold = {(g["doc"], g["page"]) for g in item["gold_pages"]}
        return any(tuple(page) in gold for page in records[item["id"]].get("cited", []))

    groups = {
        "past exams": [i for i in answerable if i["kind"] == "past_exam"],
        "course, text pages": [
            i for i in answerable if i["kind"] == "course" and i["modality"] == "text"
        ],
        "course, scanned pages": [i for i in answerable if i["modality"] == "scan"],
    }
    mrr = statistics.mean(
        1 / records[i["id"]]["first_hit"] if records[i["id"]]["first_hit"] else 0
        for i in answerable
    )
    summary = {
        "system": system,
        "date": date.today().isoformat(),
        "questions": {"answerable": len(answerable), "unanswerable": len(unanswerable)},
        "index": index_report,
        "retrieval": {
            "recall@1": recall(answerable, 1),
            f"recall@{K}": recall(answerable, K),
            f"mrr@{K}": mrr,
            f"recall@{K} by group": {name: recall(group, K) for name, group in groups.items()},
        },
    }
    if not with_answers:
        return summary
    seconds = [records[i["id"]]["seconds"] for i in items]
    return {
        **summary,
        "answers": {
            "accuracy": accuracy(answerable),
            "accuracy by group": {name: accuracy(group) for name, group in groups.items()},
            # a lower bound: an answer can also cite a page the benchmark didn't list
            "cites a reference page": sum(map(cites_reference, answerable)) / len(answerable),
            **citation_support(records.values()),
            "declined when not covered": sum(
                records[i["id"]]["verdict"] == "declined" for i in unanswerable
            )
            / len(unanswerable),
        },
        "latency": {
            "median_seconds": statistics.median(seconds),
            "p95_seconds": percentile(seconds, 0.95),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--corpus", type=Path, required=True, help="Folder with the course material."
    )
    parser.add_argument("--system", choices=sorted(SYSTEMS), required=True)
    parser.add_argument("--judge-model", default="qwen3:8b")
    parser.add_argument("--retrieval-only", action="store_true", help="Skip answers and judging.")
    args = parser.parse_args()

    items = load_benchmark()
    system = SYSTEMS[args.system](args.corpus)
    runs_path = RUNS / f"{args.system}.jsonl"
    report_path = RUNS / f"{system.index_name}-index.json"
    records = load_runs(runs_path)

    if not system.is_indexed():
        print(f"building the {system.index_name} index...", flush=True)
        report = system.index(held_out_documents(items))
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    index_report = json.loads(report_path.read_text(encoding="utf-8"))
    print(
        f"index: {index_report['chunks']} chunks, {len(index_report['failed'])} files failed",
        flush=True,
    )

    for item in items:
        record = records.setdefault(item["id"], {"id": item["id"]})
        if item["kind"] != "unanswerable" and "first_hit" not in record:
            record["retrieved"] = system.retrieve(item["question"], K)
            record["first_hit"] = first_hit(record["retrieved"], item["gold_pages"])
        if not args.retrieval_only and "answer" not in record:
            started = time.perf_counter()
            try:
                record.update(system.answer(item["question"]))
            # a crash on one question counts as a wrong answer, not a stop
            except Exception as error:
                record.update({"answer": "", "error": f"{type(error).__name__}: {error}"})
            record["seconds"] = time.perf_counter() - started
            save_runs(runs_path, records)
            print(f"{item['id']}: {record['seconds']:.1f} s", flush=True)

    save_runs(runs_path, records)
    judge = Judge(model=args.judge_model)
    for item in [] if args.retrieval_only else items:
        record = records[item["id"]]
        if "verdict" not in record:
            verdict = judge.grade(item, record["answer"])
            record.update({"verdict": verdict.label, "verdict_reason": verdict.reason})
            save_runs(runs_path, records)
        if "claims" in record and "support" not in record:
            record["support"] = [
                judge.supports(claim["sentence"], claim["page"]).label for claim in record["claims"]
            ]
            save_runs(runs_path, records)

    summary = summarize(args.system, items, records, index_report, not args.retrieval_only)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{args.system}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
