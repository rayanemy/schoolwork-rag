"""MCP server that lets Claude, or any MCP client, search the student's indexed courses.

    claude mcp add schoolwork -- python -m schoolwork_rag.mcp_server

Everything runs locally: the client only receives the pages a tool returns.
"""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer

from schoolwork_rag.config import get_settings
from schoolwork_rag.library import Library
from schoolwork_rag.tracing import setup_tracing

INSTRUCTIONS = (
    "These tools search the student's own course material (slides, labs, exercise sheets, past "
    "exams, notes), mostly in French. Search before answering a question about their courses, "
    "and cite each fact as document p.N. Queries work in any language."
)

server = MCPServer("schoolwork", instructions=INSTRUCTIONS)
library = Library(get_settings())


@server.tool()
def list_courses() -> list[dict[str, object]]:
    """List the indexed courses: course code, number of documents, and whether the exam is past."""
    return library.courses()


@server.tool()
def search_courses(query: str, course: str | None = None, k: int = 5) -> list[dict[str, object]]:
    """Find the course pages that best match a query, best first.

    course limits the search to one course code from list_courses, such as "AO" or "SGBD".
    """
    return [
        {
            "document": chunk.doc,
            "page": chunk.page,
            "course": chunk.metadata["course"],
            "type": chunk.metadata["doc_type"],
            "relevance": round(score, 3),
            "text": chunk.text,
        }
        for chunk, score in library.search(query, course, min(max(k, 1), 20))
    ]


@server.tool()
def read_page(document: str, page: int | None = None) -> str:
    """Return the full text of one page, as named in search results; files without pages (notes,
    code) need no page."""
    chunks = library.page(document, page)
    if not chunks:
        return f"No page {page} in {document}." if page else f"No document named {document}."
    return "\n".join(chunk.text for chunk in chunks)


@server.tool()
def ask_courses(
    question: str, course: str | None = None, reasoning: bool = False
) -> dict[str, object]:
    """Answer with the local model from the course pages only, citing them, or decline.

    Use it to check what the course itself says; search_courses gives the raw pages. Set
    reasoning for exam questions that need a computation or several steps: slower, more careful.
    """
    result = library.ask(question, course, reasoning)
    return {
        "answer": result.answer,
        "declined": result.declined,
        "citations": [
            {"number": n, "document": chunk.doc, "page": chunk.page}
            for n, (chunk, _) in zip(result.cited, result.cited_sources(), strict=True)
        ],
    }


def main() -> None:
    setup_tracing(get_settings().tracing_endpoint, service="schoolwork-rag-mcp")
    server.run()


if __name__ == "__main__":
    main()
