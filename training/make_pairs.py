"""Write one revision question per course chunk with a local model, as training pairs for the
embedder: (question, chunk) pairs teach it how students ask about their own courses.

    python training/make_pairs.py --limit 4000

The benchmark's reference pages and held-out exams are left out, so the fine-tuned model is
scored on pages it never trained on. Pairs go to eval/data/ (they quote the course).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from schoolwork_rag.agent.grounded import looks_french  # noqa: E402
from schoolwork_rag.retrieval.hybrid import Chunk  # noqa: E402

CHUNKS = ROOT / "eval" / "data" / "indexes" / "v2" / "chunks.jsonl"
BENCHMARK = ROOT / "eval" / "data" / "benchmark.jsonl"
PAIRS = ROOT / "eval" / "data" / "training_pairs.jsonl"
SKIPPED_TYPES = {"exam", "correction", "quiz"}

PROMPT = """Here is a page from a student's course material:

{text}

Write one question that a student revising for the exam could ask and that this page answers.
Write it in {language}, as a student would type it, without quoting the page. Reply with the
question only."""


def eligible(chunk: Chunk, reserved_pages: set[tuple[str, int]], held_out: set[str]) -> bool:
    return (
        len(chunk.text) >= 200
        and chunk.metadata["doc_type"] not in SKIPPED_TYPES
        and (chunk.doc, chunk.page) not in reserved_pages
        and chunk.doc not in held_out
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, default=4000)
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    items = [json.loads(line) for line in BENCHMARK.open(encoding="utf-8")]
    reserved_pages = {(g["doc"], g["page"]) for item in items for g in item["gold_pages"]}
    held_out = {doc for item in items for doc in item["exclude_docs"]}
    chunks = [Chunk(**json.loads(line)) for line in CHUNKS.open(encoding="utf-8")]
    candidates = [chunk for chunk in chunks if eligible(chunk, reserved_pages, held_out)]
    random.Random(args.seed).shuffle(candidates)

    done = set()
    if PAIRS.exists():
        done = {json.loads(line)["chunk_id"] for line in PAIRS.open(encoding="utf-8")}
    client = httpx.Client(base_url="http://localhost:11434", timeout=300)
    language_rng = random.Random(args.seed + 1)
    with PAIRS.open("a", encoding="utf-8") as out:
        for n, chunk in enumerate(candidates[: args.limit], 1):
            if chunk.id in done:
                continue
            # most questions in french, as the student asks them, whatever the page's language
            language = "French" if language_rng.random() < 0.75 else "English"
            reply = client.post(
                "/api/chat",
                json={
                    "model": args.model,
                    "messages": [
                        {
                            "role": "user",
                            "content": PROMPT.format(text=chunk.text[:2000], language=language),
                        }
                    ],
                    "stream": False,
                    "think": False,
                    "options": {"temperature": 0.7},
                },
            ).json()
            question = reply["message"]["content"].strip().strip('"')
            pair = {
                "chunk_id": chunk.id,
                "question": question,
                "passage": chunk.searchable(),
                "language": "fr" if looks_french(question) else "en",
            }
            out.write(json.dumps(pair, ensure_ascii=False) + "\n")
            out.flush()
            if n % 100 == 0:
                print(f"{n} of {min(args.limit, len(candidates))}: {question}", flush=True)


if __name__ == "__main__":
    main()
