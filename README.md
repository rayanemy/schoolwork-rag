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

The same search is available three ways: the React app, a FastAPI service, and an MCP server, so Claude can search the courses too. The exam radar matches every past exam page with its closest course pages, and ranks the pages that come up most.

## Results

The benchmark has 102 questions about my 9 courses of this year: 15 real past-exam questions graded against the official corrections, 67 questions written from course pages (17 of them on scanned pages), and 20 questions the courses don't cover. I checked every question against its source pages, and 20 random ones a second time. The past exams these questions come from are never indexed.

| | First version | This version |
|---|---:|---:|
| Right page in the top 5 | 17% | **90%** |
| Correct answers | 20% | **82%** |
| Declines when the courses don't cover it | 25% | **95%** |
| Cited pages that back the sentence | | **80%** |
| Median time for a full answer | 16.3 s | **5.6 s** (3.6 s in the laptop's performance mode) |
| PDFs it couldn't read | 10 of 134 | **0** |

| | |
|---|---|
| ![Each change to the search, and how often the right page is in the top 5](docs/retrieval.png) | ![Correct answers and answer time for each local chat model](docs/models.png) |

An LLM judge (qwen3, with a fixed rubric) grades each answer against the reference. Answers can vary from one run to the next even at temperature 0, so each version was measured several times: 81.7% correct on all three runs of this one, 75.6% to 78.0% over four runs before the fine-tuning.

Backed citations went from 87% to 80% with the fine-tuning. The new search finds the course page for more past-exam computations, which the model then attempts, citing that page for the values it computes; the judge rightly refuses those. On questions about course text pages, 96% of citations are backed.

### Fine-Tuning on the Courses

My first fine-tuning of bge-m3, on 4,000 quick revision questions, found one more page and answered no better. Splitting the failures by question type showed where the gap was: past-exam questions found the right page 60% of the time, against 94% for questions about course text pages.

So I had qwen3 write 2,600 more questions in the style of real exams (computations, "why" questions, true or false to justify), with questions from the AC, MDD and TSI exams as style examples. I dropped every question within 0.80 similarity of a benchmark question (29 of them), and fine-tuned both bge-m3 and the reranker with LoRA on the 6,400 questions left, about 20 minutes each on the laptop GPU.

To check that the models learn how exams ask rather than memorizing this semester's courses, I trained a second pair without AO, the course all 15 past-exam questions come from:

| | Base models | Fine-tuned | Fine-tuned without AO |
|---|---:|---:|---:|
| Right page in the top 5 | 86.6% | **90.2%** | **90.2%** |
| Same, past-exam questions (AO) | 60% | 67% | 67% |
| Right page first, AO questions | 48% | 52% | 52% |
| Correct answers | 77.4% | **81.7%** | |
| Same, past-exam questions | 48% | **60%** | |

The pair that never saw AO does as well on it as the pair that did. On 400 generated AO questions, its reranker put the right page higher than the original one (MRR@10 from 0.86 to 0.92), so the gain carries to a course it never trained on. On 82 real questions, the search found the right page for 6 more questions and lost 3: a real gain, which a bigger benchmark would make certain.

### Reasoning Mode

The app's "Raisonner d'abord" switch lets qwen3 think step by step before it answers. On the 15 past-exam questions, it solves two computations the normal mode always misses, but its sampling also breaks others: 64% correct over three runs, against 60%, in 18.5 s per answer instead of 3.6 s. So it stays a switch, off by default.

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

### Tracing

```bash
docker run -p 6006:6006 -p 4317:4317 -e PHOENIX_ENABLE_AUTH=false arizephoenix/phoenix:version-23.3.0
RAG_TRACING_ENDPOINT=http://localhost:4317 uvicorn schoolwork_rag.api.main:create_app --factory --port 8000
```

Each answer then appears at http://localhost:6006 as a tree of steps with their timings, inputs and outputs: both searches, the reranking, the model call with its token counts, and the citation check. `docker compose up` starts Phoenix with the rest.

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

Set `RAG_EMBEDDING_MODEL` and `RAG_RERANK_MODEL` to the two folders to use them, then index again: the index notices the new embedder and embeds every page again. The questions and per-question results stay in `eval/data/`, which git ignores: only the aggregate scores in `results/` are published.

## Where the Project Comes From

The first version, from May, had what a RAG demo usually has: a FastAPI service, a LangGraph agent that asked the LLM to grade every retrieved chunk, and ChromaDB or FAISS behind one interface. I had never measured it. On this semester's courses, it couldn't open 10 of its 134 PDFs, read nothing from scanned pages, and found the right page for one question in six.

So this version started with a benchmark instead of code: 102 questions about my 9 courses, real past-exam questions with their official corrections included, each checked against the pages that answer it. Then I rebuilt the pipeline one stage at a time, and kept what moved the score. The benchmark also said when something didn't work: my first fine-tuning gained nothing, and looking at which questions failed is what led to the second one. The old README's roadmap said "no reranker or hybrid retrieval yet" and "no streaming": both are in now.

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
