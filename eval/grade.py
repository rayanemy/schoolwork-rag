"""Grade a sample of answers by hand, blind, to measure how often the LLM judge agrees.

    python eval/grade.py --sample baseline v2-qwen3 --size 40
    python eval/grade.py --agreement

The page shows the question, the reference answer and one answer, without saying which version
wrote it or what the judge decided. Grades go to eval/data/human_grades.jsonl as they are given.
"""

from __future__ import annotations

import argparse
import json
import random
import threading
import webbrowser
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

HERE = Path(__file__).resolve().parent
BENCHMARK = HERE / "data" / "benchmark.jsonl"
RUNS = HERE / "data" / "runs"
SAMPLE = HERE / "data" / "grading_sample.jsonl"
GRADES = HERE / "data" / "human_grades.jsonl"


class Grade(BaseModel):
    label: str


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8")] if path.exists() else []


def draw_sample(systems: list[str], size: int) -> None:
    """The same number of answers from each version, in proportion to the judge's verdicts."""
    items = {item["id"]: item for item in read_jsonl(BENCHMARK)}
    rng = random.Random(2026)
    sample = []
    for system in systems:
        records = [r for r in read_jsonl(RUNS / f"{system}.jsonl") if "verdict" in r]
        by_verdict: dict[str, list[dict]] = {}
        for record in records:
            by_verdict.setdefault(record["verdict"], []).append(record)
        share = size // len(systems)
        for verdict in sorted(by_verdict):
            group = by_verdict[verdict]
            count = round(share * len(group) / len(records))
            for record in rng.sample(group, min(count, len(group))):
                item = items[record["id"]]
                sample.append(
                    {
                        "key": f"{system}:{record['id']}",
                        "kind": item["kind"],
                        "question": item["question"],
                        "reference_answer": item["reference_answer"],
                        "answer": record["answer"],
                        "judge": record["verdict"],
                    }
                )
    rng.shuffle(sample)
    SAMPLE.write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in sample), "utf-8")
    print(f"{len(sample)} answers to grade")


def agreement() -> None:
    sample = {s["key"]: s for s in read_jsonl(SAMPLE)}
    grades = {g["key"]: g["label"] for g in read_jsonl(GRADES)}
    pairs = [(sample[key]["judge"], label) for key, label in grades.items() if key in sample]
    agreed = sum(judge == human for judge, human in pairs)
    labels = {label for pair in pairs for label in pair}
    # cohen's kappa: agreement beyond what two graders guessing at their own rates would reach
    observed = agreed / len(pairs)
    expected = sum(
        (sum(j == label for j, _ in pairs) / len(pairs))
        * (sum(h == label for _, h in pairs) / len(pairs))
        for label in labels
    )
    kappa = (observed - expected) / (1 - expected) if expected < 1 else 1.0
    print(f"judge agrees with the human grade on {agreed} of {len(pairs)} answers ({observed:.0%})")
    print(f"cohen's kappa: {kappa:.2f}")
    for judge, human in pairs:
        if judge != human:
            print(f"  judge said {judge}, human said {human}")


def serve(port: int) -> None:
    sample = read_jsonl(SAMPLE)
    app = FastAPI()

    @app.get("/")
    def page() -> FileResponse:
        return FileResponse(HERE / "grade.html")

    @app.get("/items")
    def items() -> list[dict]:
        grades = {g["key"]: g["label"] for g in read_jsonl(GRADES)}
        # the judge's verdict stays on the server, so the grading is blind
        return [
            {key: s[key] for key in ("key", "kind", "question", "reference_answer", "answer")}
            | {"grade": grades.get(s["key"])}
            for s in sample
        ]

    @app.post("/items/{key}")
    def grade(key: str, payload: Grade) -> dict:
        grades = {g["key"]: g for g in read_jsonl(GRADES)}
        grades[key] = {"key": key, "label": payload.label}
        GRADES.write_text("".join(json.dumps(g) + "\n" for g in grades.values()), "utf-8")
        return {"graded": len(grades)}

    threading.Timer(1.5, webbrowser.open, [f"http://127.0.0.1:{port}"]).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sample", nargs="+", metavar="SYSTEM", help="Draw a new sample.")
    parser.add_argument("--size", type=int, default=40)
    parser.add_argument("--agreement", action="store_true", help="Compare grades with the judge.")
    parser.add_argument("--port", type=int, default=8792)
    args = parser.parse_args()
    if args.sample:
        draw_sample(args.sample, args.size)
    elif args.agreement:
        agreement()
    else:
        serve(args.port)


if __name__ == "__main__":
    main()
