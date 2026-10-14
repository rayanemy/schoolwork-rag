"""Check that Chroma's approximate search returns the exact nearest chunks, and how fast.

    python eval/check_store.py

For every benchmark question, compares Chroma's 40 nearest chunks with an exact search over all
vectors, and times both. Writes results/vector_store.json.
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from schoolwork_rag.retrieval.embeddings import Embedder  # noqa: E402
from schoolwork_rag.retrieval.hybrid import HybridIndex  # noqa: E402

INDEX = HERE / "data" / "indexes" / "v2"
CANDIDATES = 40


def main() -> None:
    benchmark = (HERE / "data" / "benchmark.jsonl").open(encoding="utf-8")
    questions = [json.loads(line)["question"] for line in benchmark]
    embedder = Embedder()
    index = HybridIndex.load(INDEX, embedder.embed_query)
    vectors = index.vectors() / np.linalg.norm(index.vectors(), axis=1, keepdims=True)

    overlaps, chroma_ms, exact_ms = [], [], []
    for question in questions:
        query = np.asarray(embedder.embed_query(question), dtype=np.float32)
        started = time.perf_counter()
        found = index.collection.query(
            query_embeddings=query[None], n_results=CANDIDATES, include=[]
        )
        chroma_ms.append(1000 * (time.perf_counter() - started))
        started = time.perf_counter()
        exact = np.argsort(-(vectors @ query))[:CANDIDATES]
        exact_ms.append(1000 * (time.perf_counter() - started))
        exact_ids = {index.chunks[i].id for i in exact}
        overlaps.append(len(exact_ids & set(found["ids"][0])) / CANDIDATES)

    report = {
        "chunks": len(index.chunks),
        "questions": len(questions),
        "share of the exact 40 nearest found": statistics.mean(overlaps),
        "questions with all 40 found": sum(o == 1 for o in overlaps),
        "median query ms, chroma": statistics.median(chroma_ms),
        "median query ms, exact numpy": statistics.median(exact_ms),
    }
    (HERE.parent / "results" / "vector_store.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
