# Schoolwork RAG

> Answers questions about your own course PDFs, in French or English, and cites the page it got the answer from. Everything runs on your laptop.

[![CI](https://github.com/rayanemy/schoolwork-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/rayanemy/schoolwork-rag/actions/workflows/ci.yml)
[![LangGraph](https://img.shields.io/badge/LangGraph-1C3C3C?logo=langchain&logoColor=white)](https://www.langchain.com/langgraph)
[![Ollama](https://img.shields.io/badge/Ollama-000000?logo=ollama&logoColor=white)](https://ollama.com/)
[![React](https://img.shields.io/badge/React%20%2B%20TypeScript-20232A?logo=react&logoColor=61DAFB)](app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

On 102 questions about my courses, it finds the right page in its top 5 for 87% of them (17% for the first version of this project) and answers 77% correctly (20% before), 3 times faster. When the courses don't cover a question, it says so 90% of the time instead of making up an answer.

| An answer, with the page it cites | What past exams draw on most |
|---|---|
| ![A question about PL/SQL cursors, answered with two cited pages; the cited slide is open on the right](docs/answer.png) | ![The exam radar: course pages ranked by how many past exam pages match them](docs/radar.png) |

## Model credits

All models run locally, through [Ollama](https://ollama.com/) or [sentence-transformers](https://sbert.net/):

| Used for | Model | By |
|---|---|---|
| Reading scanned pages | [Gemma 4 E4B](https://ollama.com/library/gemma4) | Google |
| Embeddings | [bge-m3](https://huggingface.co/BAAI/bge-m3) | BAAI |
| Reranking | [bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) | BAAI |
| Answers and judging | [Qwen3 8B](https://ollama.com/library/qwen3) | Qwen team, Alibaba |

## How It Works

![Indexing reads each page, with a vision model for scans, and stores chunks in Chroma; a question is searched by keywords and meaning, reranked, then answered with citations](docs/architecture.png)

| Step | How | Why |
|---|---|---|
| Reading | PyMuPDF for each PDF page; gemma4 for pages with almost no text | 494 pages are scans or image-only slides, Russian lessons included |
| Searching | BM25 and bge-m3 rankings, merged by reciprocal rank fusion | keywords catch `PL/SQL` or `msp430`, embeddings catch paraphrases and other languages |
| Reranking | a cross-encoder rereads the question with every candidate from both searches | keeps the 5 pages that really answer it |
| Answering | qwen3 cites the pages as `[1]`, `[2]`, or says the courses don't cover it | one model call, streamed word by word |
| Storing | chunks, metadata and vectors in a Chroma collection | adding a PDF only embeds its new pages |

The same search is available three ways: the React app, a FastAPI service, and an MCP server, so Claude can search the courses too. The exam radar matches every past exam page with its closest course pages, and ranks the pages that come up most.

## Results

The benchmark has 102 questions about my 9 courses of this year: 15 real past-exam questions graded against the official corrections, 67 questions written from course pages (17 of them on scanned pages), and 20 questions the courses don't cover. I checked every question against its source pages, and 20 random ones a second time. The past exams these questions come from are never indexed.

| | First version | This version |
|---|---:|---:|
| Right page in the top 5 | 17% | **87%** |
| Correct answers | 20% | **77%** |
| Declines when the courses don't cover it | 25% | **90%** |
| Cited pages that back the sentence | | **87%** |
| Median time for a full answer | 16.3 s | **5.6 s** (first word after 1.5 s) |
| PDFs it couldn't read | 10 of 134 | **0** |

| | |
|---|---|
| ![Each change to the search, and how often the right page is in the top 5](docs/retrieval.png) | ![Correct answers and answer time for each local chat model](docs/models.png) |

An LLM judge (qwen3, with a fixed rubric) grades each answer against the reference. Answers vary a little from one run to the next even at temperature 0, so qwen3 was measured three times: 75.6%, 78.0% and 78.0% correct, 77% on average.

### Fine-Tuning the Embedder

I had qwen3 write a revision question for 4,000 course chunks, leaving out every page the benchmark uses, and fine-tuned bge-m3 on them with LoRA: 1.2% of its 575 million parameters, in 13 minutes on an 8 GB laptop GPU. On 300 held-out generated questions, the right chunk reached the top 5 98.7% of the time, up from 94.3%.

On the real benchmark, it found one more page in the top 5 (87.8%) but answered no better, and a second recipe with hard negatives did the same. The generated questions are easier than real ones, so they overstate the gain. The project keeps the original bge-m3, and `training/` has both recipes.

### Why Chroma Changes Nothing Here

At 5,400 chunks, comparing a question with every vector takes 1 ms, and an approximate index can only lose results. I store them in Chroma anyway, for the metadata filters (one course at a time) and the incremental updates (adding six PDFs re-embedded 134 chunks, in 1.5 minutes). With a wide search beam, Chroma returned exactly the same 40 nearest chunks as an exact search on all 102 questions, in 2 ms.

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

### With Claude

```bash
claude mcp add schoolwork -- python -m schoolwork_rag.mcp_server
```

Claude can then list the courses, search them, read a page, or ask the local model for a cited answer.

### On Your Own Courses

```bash
python eval/review.py --corpus data/courses    # write and check benchmark questions
python eval/run.py --corpus data/courses --system v2-qwen3
python training/make_pairs.py && python training/finetune.py
```

The questions and per-question results stay in `eval/data/`, which git ignores: only the aggregate scores in `results/` are published.

## Where the Project Comes From

The first version, from May, had what a RAG demo usually has: a FastAPI service, a LangGraph agent that asked the LLM to grade every retrieved chunk, and ChromaDB or FAISS behind one interface. I had never measured it. On this semester's courses, it couldn't open 10 of its 134 PDFs, read nothing from scanned pages, and found the right page for one question in six.

So this version started with a benchmark instead of code: 102 questions about my 9 courses, real past-exam questions with their official corrections included, each checked against the pages that answer it. Then I rebuilt the pipeline one stage at a time, and kept what moved the score. The old README's roadmap said "no reranker or hybrid retrieval yet" and "no streaming": both are in now.

## Project Structure

```text
schoolwork-rag/
|-- src/schoolwork_rag/
|   |-- ingestion/        # PDF pages with PyMuPDF, scans with a vision model
|   |-- retrieval/        # BM25, bge-m3, Chroma, fusion and reranking
|   |-- agent/            # LangGraph answering agent
|   |-- api/              # FastAPI routes, streamed answers
|   |-- library.py        # index, search, answers, exam radar
|   `-- mcp_server.py     # tools Claude can call
|-- app/                  # React + TypeScript study app
|-- eval/                 # benchmark review tool, evaluation, LLM judge, charts
|-- training/             # training pairs, LoRA fine-tuning
|-- results/              # scores of every version
|-- data/sample/
|-- tests/
`-- docs/
```

## License

MIT. See [LICENSE](LICENSE).
