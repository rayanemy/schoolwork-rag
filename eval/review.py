"""Review the benchmark in a browser: fix each reference answer, tick the pages that support it.

    python eval/review.py --corpus "C:/Users/me/Desktop/Exams"

Each decision is written to eval/data/benchmark.jsonl at once, so the review can stop and resume.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import webbrowser
from functools import lru_cache
from pathlib import Path

import pymupdf
import uvicorn
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from schoolwork_rag.retrieval.keyword import KeywordIndex  # noqa: E402
from schoolwork_rag.utils import canonical_name, corpus_name  # noqa: E402

BENCHMARK = HERE / "data" / "benchmark.jsonl"
PAGE_CACHE = HERE / "data" / "pages.jsonl"
SUGGESTIONS = 6
# past exams and quizzes are questions, not teaching material: never suggested as supporting pages
NOT_TEACHING = re.compile(r"exam|Sujet20|DS_TSI|QCM", re.IGNORECASE)


class PageRef(BaseModel):
    doc: str
    page: int


class Review(BaseModel):
    status: str
    question: str
    reference_answer: str
    gold_pages: list[PageRef]
    note: str = ""


def extract_pages(files: dict[str, Path]) -> list[dict]:
    """Text of every PDF page of the corpus, cached next to the benchmark after the first run."""
    if PAGE_CACHE.exists():
        return [json.loads(line) for line in PAGE_CACHE.open(encoding="utf-8")]
    pymupdf.TOOLS.mupdf_display_errors(False)
    pages = []
    for name, path in sorted(files.items()):
        with pymupdf.open(path) as document:
            for number, page in enumerate(document, 1):
                pages.append(
                    {
                        "doc": name,
                        "page": number,
                        "text": page.get_text(),
                    }
                )
    PAGE_CACHE.write_text(
        "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pages), encoding="utf-8"
    )
    return pages


def build_app(corpus: Path) -> FastAPI:
    items = [json.loads(line) for line in BENCHMARK.open(encoding="utf-8")]
    # canonical name -> file on disk, whatever the accent encoding of its real name
    files = {corpus_name(path, corpus): path for path in corpus.rglob("*.pdf")}
    pages = extract_pages(files)
    index = KeywordIndex([page["text"] for page in pages])
    lock = threading.Lock()
    # pymupdf is not thread-safe, and fastapi renders pages in parallel threads
    render_lock = threading.Lock()
    app = FastAPI()

    def save() -> None:
        temporary = BENCHMARK.with_suffix(".tmp")
        temporary.write_text(
            "".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), encoding="utf-8"
        )
        temporary.replace(BENCHMARK)

    def search(query: str, item: dict, k: int) -> list[dict]:
        """Teaching pages matching the query, leaving out the pages already shown for this item."""
        listed = {(p["doc"], p["page"]) for p in item["gold_pages"]}
        if item["source"]:
            listed.add((item["source"]["doc"], item["source"]["page"]))
        skip = [
            i
            for i, p in enumerate(pages)
            if p["doc"] in item["exclude_docs"]
            or (p["doc"], p["page"]) in listed
            or NOT_TEACHING.search(p["doc"])
        ]
        found = index.search(query, k, skip)
        return [{"doc": pages[i]["doc"], "page": pages[i]["page"]} for i, _ in found]

    def suggestions(item: dict) -> list[dict]:
        """Keyword-search pages: to tick as support, or to rule out for unanswerable questions."""
        if item["kind"] == "unanswerable":
            return search(item["question"], item, SUGGESTIONS)
        return search(f"{item['question']} {item['reference_answer']}", item, SUGGESTIONS)

    @app.get("/")
    def home() -> FileResponse:
        return FileResponse(HERE / "review.html")

    @app.get("/items")
    def list_items() -> list[dict]:
        return [{"id": i["id"], "status": i["status"]} for i in items]

    @app.get("/items/{position}")
    def get_item(position: int) -> dict:
        if not 0 <= position < len(items):
            raise HTTPException(404)
        return {**items[position], "suggestions": suggestions(items[position])}

    @app.get("/items/{position}/search")
    def search_pages(position: int, q: str) -> list[dict]:
        if not 0 <= position < len(items):
            raise HTTPException(404)
        return search(q, items[position], 8)

    @app.post("/items/{position}")
    def review_item(position: int, review: Review) -> dict:
        if not 0 <= position < len(items) or review.status not in {"approved", "dropped", "draft"}:
            raise HTTPException(400)
        with lock:
            items[position].update(review.model_dump())
            save()
        return {"saved": True}

    @lru_cache(maxsize=256)
    def render(doc: str, page: int, width: int) -> bytes:
        path = files.get(canonical_name(doc))
        if path is None:
            raise HTTPException(404)
        with render_lock, pymupdf.open(path) as document:
            pdf_page = document[page - 1]
            zoom = width / pdf_page.rect.width
            return pdf_page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom)).tobytes(
                "jpeg", jpg_quality=82
            )

    @app.get("/page")
    def page_image(doc: str, page: int, width: int = 520) -> Response:
        return Response(render(doc, page, min(width, 1400)), media_type="image/jpeg")

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--corpus", type=Path, required=True, help="Folder with the course material."
    )
    parser.add_argument("--port", type=int, default=8790)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    app = build_app(args.corpus)
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, [f"http://127.0.0.1:{args.port}"]).start()
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
