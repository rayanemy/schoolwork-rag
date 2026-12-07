"""Measure a version of the assistant on the benchmark: retrieval, answers, refusals and latency.

    python eval/run.py --corpus "C:/Users/me/Desktop/Exams" --system v2-qwen3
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
from dataclasses import asdict
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from judge import Judge  # noqa: E402

from schoolwork_rag.agent.grounded import GroundedAgent  # noqa: E402
from schoolwork_rag.config import Settings  # noqa: E402
from schoolwork_rag.library import build_index  # noqa: E402
from schoolwork_rag.llm.ollama_client import OllamaClient  # noqa: E402
from schoolwork_rag.retrieval.embeddings import Embedder  # noqa: E402
from schoolwork_rag.retrieval.hybrid import HybridIndex, Reranker  # noqa: E402

BENCHMARK = HERE / "data" / "benchmark.jsonl"
RUNS = HERE / "data" / "runs"
INDEXES = HERE / "data" / "indexes"
RESULTS = HERE.parent / "results"
K = 5
MODELS = HERE.parent / "models"
FINETUNED = str(MODELS / "bge-m3-courses")
FINETUNED_HARD_NEGATIVES = str(MODELS / "bge-m3-courses-hn")
# trained on generic and exam-style questions about every course, or about every course but AO
EXAM_EMBEDDER, EXAM_RERANKER = str(MODELS / "bge-m3-exam"), str(MODELS / "reranker-exam")
NO_AO_EMBEDDER, NO_AO_RERANKER = str(MODELS / "bge-m3-no-ao"), str(MODELS / "reranker-no-ao")
BASE_RERANKER = "BAAI/bge-reranker-v2-m3"

PageRef = tuple[str, int | None]


class Hybrid:
    """The new search: pages read with PyMuPDF and a vision model, then hybrid search over them.

    Variants sharing an embedding model share one index; mode, rerank, use_vision and the
    reranker only change how it is searched, and reasoning how the answer is written.
    """

    def __init__(
        self,
        corpus: Path,
        mode: str,
        rerank: bool,
        use_vision: bool = True,
        pool: str = "union",
        embedder: str = "BAAI/bge-m3",
        index_name: str = "v2",
        chat_model: str = "qwen3:8b",
        reranker: str = BASE_RERANKER,
        reasoning: bool = False,
    ) -> None:
        self.corpus = corpus
        self.mode = mode
        self.rerank = rerank
        self.use_vision = use_vision
        self.pool = pool
        self.index_name = index_name
        self.folder = INDEXES / index_name
        self.reranker = reranker
        self.reasoning = reasoning
        self.settings = Settings(
            corpus_dir=corpus,
            index_dir=INDEXES,
            embedding_model=embedder,
            chat_model=chat_model,
            ollama_timeout_seconds=600,
        )
        self._embedder: Embedder | None = None
        self._index: HybridIndex | None = None
        self._agent: GroundedAgent | None = None

    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = Embedder(self.settings.embedding_model)
        return self._embedder

    def is_indexed(self) -> bool:
        return (self.folder / "chroma").exists()

    def index(self, held_out: set[str]) -> dict:
        return asdict(build_index(self.settings, self.folder, skip=held_out.__contains__))

    def loaded(self) -> HybridIndex:
        if self._index is None:
            self._index = HybridIndex.load(self.folder, self.embedder().embed_query)
            if self.rerank:
                self._index.reranker = Reranker(self.reranker)
        return self._index

    def retrieve(self, question: str, k: int) -> list[PageRef]:
        found = self.loaded().search(
            question,
            k,
            mode=self.mode,
            rerank=self.rerank,
            where=None if self.use_vision else {"source": "text"},
            pool=self.pool,
        )
        return [(chunk.doc, chunk.page) for chunk, _ in found]

    def answer(self, question: str) -> dict:
        if self._agent is None:
            self._agent = GroundedAgent(self.loaded(), OllamaClient(self.settings), k=K)
        result = self._agent.run(question, reasoning=self.reasoning)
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


# the original pipeline (chroma, nomic-embed-text, llama3.2 grading each chunk) was measured as
# "baseline" with this script before it was replaced; its scores stay in results/baseline.json
SYSTEMS: dict[str, Callable[[Path], Hybrid]] = {
    "v2-keyword": lambda corpus: Hybrid(corpus, "keyword", rerank=False),
    "v2-dense": lambda corpus: Hybrid(corpus, "dense", rerank=False),
    "v2-dense-no-vision": lambda corpus: Hybrid(corpus, "dense", rerank=False, use_vision=False),
    "v2-hybrid": lambda corpus: Hybrid(corpus, "hybrid", rerank=False),
    "v2-dense-rerank": lambda corpus: Hybrid(corpus, "dense", rerank=True),
    "v2-rerank-fused": lambda corpus: Hybrid(corpus, "hybrid", rerank=True, pool="fused"),
    "v2-rerank": lambda corpus: Hybrid(corpus, "hybrid", rerank=True),
    # the embedder fine-tuned on the course with training/finetune.py, in its own index
    "v2-finetuned-dense": lambda corpus: Hybrid(
        corpus, "dense", rerank=False, embedder=FINETUNED, index_name="v2-finetuned"
    ),
    "v2-finetuned": lambda corpus: Hybrid(
        corpus, "hybrid", rerank=True, embedder=FINETUNED, index_name="v2-finetuned"
    ),
    # the same, trained with hard negatives (training/finetune.py --hard-negatives)
    "v2-finetuned-hn-dense": lambda corpus: Hybrid(
        corpus, "dense", rerank=False, embedder=FINETUNED_HARD_NEGATIVES, index_name="v2-ft-hn"
    ),
    "v2-finetuned-hn": lambda corpus: Hybrid(
        corpus, "hybrid", rerank=True, embedder=FINETUNED_HARD_NEGATIVES, index_name="v2-ft-hn"
    ),
    # both models fine-tuned on exam-style questions too (training/prepare_pairs.py), each on
    # its own and together; the no-ao pair never saw AO, to test the gain on an unseen course
    "v2-exam-ft-dense": lambda corpus: Hybrid(
        corpus, "dense", rerank=False, embedder=EXAM_EMBEDDER, index_name="v2-exam-ft"
    ),
    "v2-exam-ft-embedder": lambda corpus: Hybrid(
        corpus, "hybrid", rerank=True, embedder=EXAM_EMBEDDER, index_name="v2-exam-ft"
    ),
    "v2-exam-ft-reranker": lambda corpus: Hybrid(
        corpus, "hybrid", rerank=True, reranker=EXAM_RERANKER
    ),
    "v2-exam-ft": lambda corpus: Hybrid(
        corpus,
        "hybrid",
        rerank=True,
        embedder=EXAM_EMBEDDER,
        index_name="v2-exam-ft",
        reranker=EXAM_RERANKER,
    ),
    "v2-no-ao-ft-dense": lambda corpus: Hybrid(
        corpus, "dense", rerank=False, embedder=NO_AO_EMBEDDER, index_name="v2-no-ao-ft"
    ),
    "v2-no-ao-ft": lambda corpus: Hybrid(
        corpus,
        "hybrid",
        rerank=True,
        embedder=NO_AO_EMBEDDER,
        index_name="v2-no-ao-ft",
        reranker=NO_AO_RERANKER,
    ),
    # the full assistant, with three local chat models that fit an 8 GB gpu
    "v2-qwen3": lambda corpus: Hybrid(corpus, "hybrid", rerank=True, chat_model="qwen3:8b"),
    "v2-gemma4": lambda corpus: Hybrid(corpus, "hybrid", rerank=True, chat_model="gemma4:e4b"),
    "v2-llama3.2": lambda corpus: Hybrid(corpus, "hybrid", rerank=True, chat_model="llama3.2"),
    # the fine-tuned search, with qwen3 thinking before it answers, as the app offers for exams
    "v2-exam-ft-reasoning": lambda corpus: Hybrid(
        corpus,
        "hybrid",
        rerank=True,
        embedder=EXAM_EMBEDDER,
        index_name="v2-exam-ft",
        reranker=EXAM_RERANKER,
        reasoning=True,
    ),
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

    every_group = {
        "past exams": [i for i in answerable if i["kind"] == "past_exam"],
        "course, text pages": [
            i for i in answerable if i["kind"] == "course" and i["modality"] == "text"
        ],
        "course, scanned pages": [i for i in answerable if i["modality"] == "scan"],
    }
    # a run limited to one kind of question (--kind) leaves the other groups empty
    groups = {name: group for name, group in every_group.items() if group}
    courses = sorted({i["cls"] for i in answerable})
    by_course = {course: [i for i in answerable if i["cls"] == course] for course in courses}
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
            f"recall@{K} by course": {name: recall(group, K) for name, group in by_course.items()},
            "recall@1 by course": {name: recall(group, 1) for name, group in by_course.items()},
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
            "accuracy by course": {name: accuracy(group) for name, group in by_course.items()},
            # a lower bound: an answer can also cite a page the benchmark didn't list
            "cites a reference page": sum(map(cites_reference, answerable)) / len(answerable),
            **citation_support(records.values()),
            **(
                {
                    "declined when not covered": sum(
                        records[i["id"]]["verdict"] == "declined" for i in unanswerable
                    )
                    / len(unanswerable)
                }
                if unanswerable
                else {}
            ),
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
    parser.add_argument(
        "--kind",
        choices=["past_exam", "course"],
        help="Measure one kind of question only, for slow versions such as the reasoning mode.",
    )
    # answers vary a little between runs even at temperature 0, so a system is measured repeatedly
    parser.add_argument("--repeat", default="", help="Name of a repeated run, such as run2.")
    args = parser.parse_args()

    benchmark = load_benchmark()
    items = [item for item in benchmark if args.kind in (None, item["kind"])]
    system = SYSTEMS[args.system](args.corpus)
    name = f"{args.system}-{args.repeat}" if args.repeat else args.system
    runs_path = RUNS / f"{name}.jsonl"
    report_path = RUNS / f"{system.index_name}-index.json"
    records = load_runs(runs_path)

    if not system.is_indexed():
        print(f"building the {system.index_name} index...", flush=True)
        report = system.index(held_out_documents(benchmark))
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

    summary = summarize(name, items, records, index_report, not args.retrieval_only)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
