"""Merge the generic and exam-style training pairs, clean them, and set aside a validation split.

    python training/prepare_pairs.py

Three filters, each counted in results/training_data.json:
- questions that point at "this page" or "the figure above", which nobody searching their
  courses would type;
- repeated questions;
- questions too close to a benchmark question (bge-m3 similarity of at least 0.80, which still
  catches a benchmark question asked again in the other language), so the benchmark keeps
  measuring questions the models never trained on.
Validation is chosen by page: every question about a validation page is held out, so a model
can't pass validation by recognising a page it trained on.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from schoolwork_rag.retrieval.embeddings import Embedder  # noqa: E402
from schoolwork_rag.retrieval.hybrid import open_collection, read_chunks  # noqa: E402

DATA = ROOT / "eval" / "data"
INDEX = DATA / "indexes" / "v2"
GENERIC = DATA / "training_pairs.jsonl"
EXAM = DATA / "exam_pairs.jsonl"
BENCHMARK = DATA / "benchmark.jsonl"
PAIRS = DATA / "pairs.jsonl"
REPORT = ROOT / "results" / "training_data.json"

POINTS_AT_PAGE = re.compile(
    r"\b(cette|la) (page|diapositive|slide|figure)\b|\bci-(dessus|dessous)\b"
    r"|\bce (document|texte|passage)\b|\b(this|the) (page|slide|figure|document|passage)\b",
    re.IGNORECASE,
)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def closest_benchmark_question(
    questions: list[str], benchmark: list[str], embedder: Embedder
) -> np.ndarray:
    """For each training question, its similarity to the closest benchmark question."""
    train = np.asarray(embedder.embed_texts(questions))
    test = np.asarray(embedder.embed_texts(benchmark))
    result: np.ndarray = (train @ test.T).max(axis=1)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--too-close", type=float, default=0.8)
    parser.add_argument("--validation-share", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    course_of = {
        chunk.id: chunk.metadata["course"] for chunk in read_chunks(open_collection(INDEX))
    }
    pairs = [
        {**p, "kind": "generic", "course": course_of[p["chunk_id"]]} for p in read_jsonl(GENERIC)
    ]
    pairs += [{**p, "kind": "exam"} for p in read_jsonl(EXAM)]
    dropped: Counter[str] = Counter()

    kept, seen = [], set()
    for pair in pairs:
        question = pair["question"].strip()
        key = re.sub(r"\W+", " ", question.lower()).strip()
        if len(question) < 15 or POINTS_AT_PAGE.search(question):
            dropped["points at the page, or too short"] += 1
        elif key in seen:
            dropped["repeated"] += 1
        else:
            seen.add(key)
            kept.append({**pair, "question": question})

    benchmark = [item["question"] for item in read_jsonl(BENCHMARK)]
    similarity = closest_benchmark_question(
        [pair["question"] for pair in kept], benchmark, Embedder("BAAI/bge-m3")
    )
    clean = []
    for pair, score in zip(kept, similarity, strict=True):
        if score >= args.too_close:
            dropped["too close to a benchmark question"] += 1
        else:
            clean.append({**pair, "closest_benchmark": round(float(score), 3)})

    pages = sorted({pair["chunk_id"] for pair in clean})
    rng = random.Random(args.seed)
    validation = set(rng.sample(pages, round(args.validation_share * len(pages))))
    for pair in clean:
        pair["split"] = "validation" if pair["chunk_id"] in validation else "train"

    with PAIRS.open("w", encoding="utf-8", newline="\n") as out:
        for pair in clean:
            out.write(json.dumps(pair, ensure_ascii=False) + "\n")
    report = {
        "generated": len(pairs),
        "dropped": dict(dropped),
        "kept": len(clean),
        "by kind": dict(Counter(pair["kind"] for pair in clean)),
        "by course": dict(sorted(Counter(pair["course"] for pair in clean).items())),
        "validation pairs": sum(pair["split"] == "validation" for pair in clean),
        "too close threshold": args.too_close,
    }
    REPORT.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
