# Schoolwork RAG

> Answers questions about your own course PDFs, in French or English, and cites the page it got the answer from. Everything runs on your laptop.

[![CI](https://github.com/rayanemy/schoolwork-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/rayanemy/schoolwork-rag/actions/workflows/ci.yml)
[![LangGraph](https://img.shields.io/badge/LangGraph-1C3C3C?logo=langchain&logoColor=white)](https://www.langchain.com/langgraph)
[![Ollama](https://img.shields.io/badge/Ollama-000000?logo=ollama&logoColor=white)](https://ollama.com/)
[![React](https://img.shields.io/badge/React%20%2B%20TypeScript-20232A?logo=react&logoColor=61DAFB)](app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

On 102 questions about my courses, it finds the right page in its top 5 for 90% of them (17% for the first version of this project) and answers 82% correctly (20% before), 3 times faster. When the courses don't cover a question, it says so 95% of the time instead of making up an answer.

![The app answering a question about PL/SQL cursors: the answer is written word by word, the cited slide opens on the right, and clicking the second citation shows the other page](docs/demo.gif)

| What past exams draw on most | Each answer, traced step by step |
|---|---|
| ![The exam radar: course pages ranked by how many past exam pages match them](docs/radar.png) | ![The trace of one answer in Arize Phoenix: the searches, the reranking, the model call and the citation check, with their timings](docs/trace.png) |

## Model credits

All models run locally, through [Ollama](https://ollama.com/) or [sentence-transformers](https://sbert.net/):

| Used for | Model | By |
|---|---|---|
| Reading scanned pages | [Gemma 4 E4B](https://ollama.com/library/gemma4) | Google |
| Embeddings, fine-tuned on my courses | [bge-m3](https://huggingface.co/BAAI/bge-m3) | BAAI |
| Reranking, fine-tuned on my courses | [bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) | BAAI |
| Answers and judging | [Qwen3 8B](https://ollama.com/library/qwen3) | Qwen team, Alibaba |

## How It Works

![Indexing reads each page, with a vision model for scans, and stores chunks in Chroma; a question is searched by keywords and meaning, reranked, then answered with citations](docs/architecture.png)

| Step | How | Why |
|---|---|---|
| Reading | PyMuPDF for each PDF page; gemma4 for pages with almost no text | 494 pages are scans or image-only slides, Russian lessons included |
| Searching | BM25 and bge-m3 rankings, merged by reciprocal rank fusion | keywords catch `PL/SQL` or `msp430`, embeddings catch paraphrases and other languages |
| Reranking | a cross-encoder rereads the question with every candidate from both searches | keeps the 5 pages that really answer it |
| Answering | qwen3 cites the pages as `[1]`, `[2]`, or says the courses don't cover it | one model call, streamed word by word; it can think first on exam questions |
| Storing | chunks, metadata and vectors in a Chroma collection | adding a PDF only embeds its new pages |
| Tracing | an OpenTelemetry span for each step, viewed in Arize Phoenix | shows where each second of an answer goes |

The search is available in the React app, through a FastAPI service, and to Claude through an MCP server. The exam radar ranks the course pages that past exams draw on most.

## Results

The benchmark has 102 questions about my 9 courses of this year: 15 real past-exam questions graded against the official corrections, 67 questions written from course pages (17 of them on scanned pages), and 20 questions the courses don't cover. I checked every question against its source pages, and 20 random ones a second time. The past exams these questions come from are never indexed.

| | First version | This version |
|---|---:|---:|
| Right page in the top 5 | 17% | **90%** |
| Correct answers | 20% | **82%** |
| Declines when the courses don't cover it | 25% | **95%** |
| Cited pages that back the sentence | N/A | **80%** |
| Median time for a full answer | 16.3 s | **5.6 s** |
| PDFs it couldn't read | 10 of 134 | **0** |

| | |
|---|---|
| ![Each change to the search, and how often the right page is in the top 5](docs/retrieval.png) | ![Correct answers and answer time for each local chat model](docs/models.png) |

An LLM judge (qwen3, with a fixed rubric) grades each answer against the reference. Answers can vary from one run to the next even at temperature 0, so each version was measured several times: 81.7% correct on all three runs of this one, 75.6% to 78.0% over four runs before the fine-tuning.

Backed citations went from 87% to 80% with the fine-tuning. The new search finds the course page for more past-exam computations, which the model then attempts, citing that page for the values it computes; the judge rightly refuses those. On questions about course text pages, 96% of citations are backed.

### Fine-Tuning on the Courses

- First try: bge-m3 on 4,000 generic questions gained nothing. The misses were past-exam questions: right page in the top 5 for 60% of them, against 94% for course text pages.
- Second try: qwen3 wrote 2,600 exam-style questions, and I dropped the 29 too close to a benchmark question. bge-m3 and the reranker were then fine-tuned with LoRA, about 20 minutes each on the laptop GPU.
- Memorization test: a second pair, trained without Computer Architecture (AO), the course all 15 past-exam questions come from.

| | Base models | Fine-tuned | Fine-tuned without AO |
|---|---:|---:|---:|
| Right page in the top 5 | 86.6% | **90.2%** | **90.2%** |
| Same, past-exam questions (AO) | 60% | 67% | 67% |
| Right page first, AO questions | 48% | 52% | 52% |
| Correct answers | 77.4% | **81.7%** | 78.0% |
| Same, past-exam questions | 48% | **60%** | 53% |

On AO, the pair that never saw it finds pages as well as the other one, and its reranker went from 0.86 to 0.92 (MRR@10) on 400 generated AO questions: the search gain carries to a course it never trained on. Its answers gain less (53% on past exams, against 60%), so training on the course itself still helps. On the 82 real questions, the fine-tuned search found 6 more pages and lost 3, which a bigger benchmark would confirm.

### Also Measured

- Reasoning mode (the app's "Raisonner d'abord" switch): 64% correct on past exams against 60%, but 18.5 s per answer, so it stays off by default.
- Chroma: at 5,400 chunks, an exact search takes 1 ms, so Chroma doesn't make search faster. It returned exactly the same 40 nearest chunks on all 102 questions, and brings course filters and incremental updates (6 PDFs added in 1.5 minutes).

## Quick Start

You need Python 3.11+, Node 20+, [Ollama](https://ollama.com/) and about 12 GB of disk for the models. An 8 GB GPU is enough.

```bash
pip install -r requirements.txt && pip install -e .
ollama pull qwen3:8b && ollama pull gemma4:e4b
cd app && npm install && npm run build && cd ..
```

Put your courses in `data/courses/`, one folder per course (`IE AO`, `IE SGBD (Done)`...), or try it on the three notes in `data/sample/` with `RAG_CORPUS_DIR=data/sample`. Then:

```bash
uvicorn schoolwork_rag.api.main:create_app --factory --port 8000
curl -X POST http://localhost:8000/api/index      # the first time: reads and indexes the folder
```

The app is at http://localhost:8000, and the API docs at http://localhost:8000/docs.

### Tracing

```bash
docker run -p 6006:6006 -p 4317:4317 -e PHOENIX_ENABLE_AUTH=false arizephoenix/phoenix:version-23.3.0
RAG_TRACING_ENDPOINT=http://localhost:4317 uvicorn schoolwork_rag.api.main:create_app --factory --port 8000
```

Each answer then shows up at http://localhost:6006, step by step. `docker compose up` starts Phoenix too.

### With Claude

```bash
claude mcp add schoolwork -- python -m schoolwork_rag.mcp_server
```

Claude can then list the courses, search them, read a page, or ask the local model for a cited answer.

### On Your Own Courses

```bash
python eval/review.py --corpus data/courses    # write and check benchmark questions
python eval/run.py --corpus data/courses --system v2-qwen3
python training/make_pairs.py && python training/make_exam_questions.py
python training/prepare_pairs.py
python training/finetune.py --output models/bge-m3-courses
python training/finetune_reranker.py --output models/reranker-courses
```

Point `RAG_EMBEDDING_MODEL` and `RAG_RERANK_MODEL` at the two folders and index again. Questions and per-question results stay in `eval/data/`, which git ignores.

## Where the Project Comes From

The first version, from May, was a typical RAG demo that I had never measured. On this semester's courses, it couldn't open 10 of its 134 PDFs, read nothing from scans, and found the right page for 1 question in 6.

So this version started with a benchmark instead of code. Then I rebuilt the pipeline one stage at a time, and kept what moved the score:
- Reading scans with a vision model: right page in the top 5 from 74% to 82%
- Hybrid search and a reranker: 87%
- One cited, streamed answer instead of grading every chunk with the LLM: 3× faster
- Fine-tuning on exam-style questions, once the first attempt had failed: 90%

## Project Structure

```text
schoolwork-rag/
|-- src/schoolwork_rag/
|   |-- ingestion/        # PDF pages with PyMuPDF, scans with a vision model
|   |-- retrieval/        # BM25, bge-m3, Chroma, fusion and reranking
|   |-- agent/            # LangGraph answering agent
|   |-- api/              # FastAPI routes, streamed answers
|   |-- library.py        # index, search, answers, exam radar
|   |-- tracing.py        # OpenTelemetry spans for Phoenix
|   `-- mcp_server.py     # tools Claude can call
|-- app/                  # React + TypeScript study app
|-- eval/                 # benchmark review tool, evaluation, LLM judge, charts
|-- training/             # generated questions, LoRA fine-tuning of both models
|-- results/              # scores of every version
|-- data/sample/
|-- tests/
`-- docs/
```

## License

MIT. See [LICENSE](LICENSE).
