"""Write exam-style questions about the course pages with a local model, as training pairs for
the embedder and the reranker.

    python training/make_exam_questions.py --pages 1300

Students search their courses the way exams ask: computations, "why" questions, true or false to
justify. The generic pairs from make_pairs.py are phrased like quick revision questions, so these
pairs show the models the other half. Each prompt shows a few real exam questions as a style
guide, taken from eval/data/exam_style.jsonl: only exams the benchmark doesn't ask about, and no
exam from AO, the course left out to test that the gain carries to a course never trained on.

Pages are sampled per course (the square root of its size), so the 1,500 AO lab pages don't
crowd out the smaller courses. Pairs go to eval/data/ (they quote the course).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from schoolwork_rag.retrieval.hybrid import Chunk, open_collection, read_chunks  # noqa: E402

INDEX = ROOT / "eval" / "data" / "indexes" / "v2"
BENCHMARK = ROOT / "eval" / "data" / "benchmark.jsonl"
STYLE = ROOT / "eval" / "data" / "exam_style.jsonl"
GENERIC_PAIRS = ROOT / "eval" / "data" / "training_pairs.jsonl"
PAIRS = ROOT / "eval" / "data" / "exam_pairs.jsonl"
SKIPPED_TYPES = {"exam", "correction", "quiz"}
QUESTIONS_PER_PAGE = 2

PROMPT = """Voici une page du cours d'un étudiant :

{text}

Voici des questions tirées de vrais sujets d'examen d'autres cours, pour le style seulement :
{examples}

Écris {count} questions d'examen auxquelles cette page permet de répondre, de types différents
parmi : définition, explication (pourquoi, comment), application ou calcul, comparaison, vrai ou
faux à justifier. Comme dans un vrai sujet, une question peut donner un petit contexte (une
valeur, un exemple, une situation), mais elle doit se comprendre sans voir la page et sans la
citer. Écris les questions en {language}."""

SCHEMA = {
    "type": "object",
    "properties": {
        "questions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"type": {"type": "string"}, "question": {"type": "string"}},
                "required": ["type", "question"],
            },
        }
    },
    "required": ["questions"],
}


def sample_pages(chunks: list[Chunk], total: int, covered: set[str], seed: int) -> list[Chunk]:
    """About total pages, shared between courses by the square root of their size. Within a
    course, pages the generic pairs don't cover yet come first."""
    by_course: dict[str, list[Chunk]] = defaultdict(list)
    for chunk in chunks:
        by_course[chunk.metadata["course"]].append(chunk)
    weights = {course: math.sqrt(len(pages)) for course, pages in by_course.items()}
    rng = random.Random(seed)
    picked = []
    for course, pages in sorted(by_course.items()):
        rng.shuffle(pages)
        pages.sort(key=lambda chunk: chunk.id in covered)
        quota = round(total * weights[course] / sum(weights.values()))
        picked.extend(pages[:quota])
    rng.shuffle(picked)
    return picked


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pages", type=int, default=1300)
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    items = [json.loads(line) for line in BENCHMARK.open(encoding="utf-8")]
    held_out = {doc for item in items for doc in item["exclude_docs"]}
    style = [json.loads(line)["question"] for line in STYLE.open(encoding="utf-8")]
    covered = {json.loads(line)["chunk_id"] for line in GENERIC_PAIRS.open(encoding="utf-8")}
    chunks = [
        chunk
        for chunk in read_chunks(open_collection(INDEX))
        if len(chunk.text) >= 200
        and chunk.metadata["doc_type"] not in SKIPPED_TYPES
        and chunk.doc not in held_out
    ]
    pages = sample_pages(chunks, args.pages, covered, args.seed)

    done = set()
    if PAIRS.exists():
        done = {json.loads(line)["chunk_id"] for line in PAIRS.open(encoding="utf-8")}
    client = httpx.Client(base_url="http://localhost:11434", timeout=300)
    rng = random.Random(args.seed + 1)
    with PAIRS.open("a", encoding="utf-8") as out:
        for n, chunk in enumerate(pages, 1):
            # drawn before the skip, so a resumed run makes the same choices as an unbroken one
            language = "français" if rng.random() < 0.75 else "anglais"
            examples = "\n".join(f"- {question}" for question in rng.sample(style, 4))
            if chunk.id in done:
                continue
            prompt = PROMPT.format(
                text=chunk.text[:2000],
                examples=examples,
                count=QUESTIONS_PER_PAGE,
                language=language,
            )
            reply = client.post(
                "/api/chat",
                json={
                    "model": args.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                    "think": False,
                    "format": SCHEMA,
                    "options": {"temperature": 0.7, "num_predict": 400},
                },
            ).json()
            try:
                questions = json.loads(reply["message"]["content"])["questions"]
            # a reply cut short is skipped, not fatal
            except (json.JSONDecodeError, KeyError):
                continue
            for question in questions[:QUESTIONS_PER_PAGE]:
                pair = {
                    "chunk_id": chunk.id,
                    "course": chunk.metadata["course"],
                    "type": question["type"],
                    "question": question["question"].strip(),
                    "passage": chunk.searchable(),
                    "language": "fr" if language == "français" else "en",
                }
                out.write(json.dumps(pair, ensure_ascii=False) + "\n")
            out.flush()
            if n % 50 == 0:
                print(f"{n} of {len(pages)}: {questions[0]['question']}", flush=True)


if __name__ == "__main__":
    main()
