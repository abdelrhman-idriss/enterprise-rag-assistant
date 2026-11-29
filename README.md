<div align="center">

# Enterprise RAG Assistant

**A fast, accurate, fully local Retrieval-Augmented Generation (RAG) assistant for your Markdown docs.**
Tuned to give quick answers on a 4-core, CPU-only PC. No GPU, no cloud, and your data never leaves your machine.

[![CI](https://github.com/abdelrhman-idriss/enterprise-rag-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/abdelrhman-idriss/enterprise-rag-assistant/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Ollama](https://img.shields.io/badge/LLM-Ollama-black)
![License](https://img.shields.io/badge/license-MIT-green)

</div>

---

## Overview

`rag.py` indexes every `*.md` file under `./docs`, then answers questions in an interactive prompt.
It uses only the passages it retrieves and lists its sources. If the docs don't cover a question it
replies **"I don't know"** instead of guessing.

```text
$ python rag.py
Indexed 4 chunks from 1 files in 0.2s

Ask: How do I submit an expense claim?

Answer: Submit accurate expense claims with the required receipts and approvals.
Sources: handbook.md > Office Handbook > Time off and expenses
```

## Features

| | |
|---|---|
| **Hybrid search** | Dense vectors (`nomic-embed-text`) plus BM25 keyword scoring, merged with Reciprocal Rank Fusion |
| **Heading-aware chunking** | Each chunk keeps its `file > H1 > H2` path so it still makes sense out of context. Code fences are never split. |
| **Grounded answers** | Answers only from retrieved context and cites sources. Low-relevance questions skip the LLM and return "I don't know". |
| **Incremental index** | Embeddings are cached per file by content hash, so only new or changed files are re-embedded |
| **CPU-optimised** | Pre-normalised vectors (search is one mat-vec product), a capped context budget, model preloading and a persistent HTTP connection |
| **Streaming output** | Tokens stream as they are generated. Any `<think>` reasoning is filtered out. |
| **Zero infrastructure** | One Python file, two dependencies, no vector database |

## How it works

```mermaid
flowchart LR
    A[docs/**/*.md] --> B[Heading-aware chunker]
    B --> C[nomic-embed-text<br/>embeddings]
    C --> D[(.rag_cache<br/>vectors + chunks)]
    Q[Question] --> E[Query embedding]
    Q --> F[BM25 keywords]
    D --> G{Reciprocal<br/>Rank Fusion}
    E --> G
    F --> G
    G --> H{Relevance gate<br/>MIN_SIM / REL_GAP}
    H -- no match --> I["I don't know"]
    H -- top-k chunks --> J[qwen3:4b-instruct<br/>via Ollama]
    J --> K[Answer + sources]
```

1. **Chunk.** Markdown is split into paragraphs under their heading path and merged up to `CHUNK_MAX_WORDS`.
2. **Embed.** Chunks are embedded with the `search_document:` prefix that `nomic-embed-text` was trained on, normalised, and cached.
3. **Retrieve.** The question is embedded with `search_query:` and scored by cosine similarity and BM25, and the two rankings are fused with RRF.
4. **Gate.** If the best cosine score is below `MIN_SIM`, the answer is "I don't know". Chunks far below the best match are dropped unless they have a strong keyword hit.
5. **Generate.** Up to `TOP_K` chunks within `CONTEXT_WORD_BUDGET` go to the chat model at temperature 0.

## Quick start

### Prerequisites

- Python 3.11+
- [Ollama](https://ollama.com/download) running locally

### Install

```bash
git clone https://github.com/abdelrhman-idriss/enterprise-rag-assistant.git
cd enterprise-rag-assistant

ollama pull nomic-embed-text
ollama pull qwen3:4b-instruct

pip install -r requirements.txt
```

### Run

Put your Markdown files in `docs/` (sub-folders are supported), then:

```bash
python rag.py
```

The first run embeds everything. Later runs only re-embed files that changed.

### Commands

| Command | Action |
|---|---|
| `/debug` | Show retrieval scores, the selected chunks and timing breakdowns |
| `/reindex` | Rebuild the whole index from scratch |
| `/quit` | Exit (`Ctrl+C` / `Ctrl+D` also work) |

## Configuration

All settings are constants at the top of [`rag.py`](rag.py).

| Setting | Default | Description |
|---|---|---|
| `OLLAMA` | `http://127.0.0.1:11434` | Ollama endpoint. Use `127.0.0.1` rather than `localhost`, which adds about 2 s per connection on Windows. |
| `EMBED_MODEL` | `nomic-embed-text:latest` | Embedding model |
| `CHAT_MODEL` | `qwen3:4b-instruct` | Generation model |
| `DOCS_DIR` | `docs` | Folder to index |
| `NUM_THREAD` | `4` | Set to your number of physical CPU cores |
| `CHUNK_MAX_WORDS` | `180` | Max words per chunk. Smaller chunks give more precise retrieval. |
| `TOP_K` | `4` | Max chunks sent to the LLM |
| `CONTEXT_WORD_BUDGET` | `550` | Context size cap. This has the biggest effect on CPU latency. |
| `MIN_SIM` | `0.50` | Below this best cosine score, reply "I don't know". Tune it with `/debug`. |
| `REL_GAP` | `0.10` | Drop chunks scoring more than this below the best one |
| `NUM_CTX` / `NUM_PREDICT` | `2048` / `200` | LLM context window and max answer tokens |

> **Tip:** Run `/debug`, ask a few questions your docs *can* and *cannot* answer, and set `MIN_SIM` between the two groups of scores.

## Project structure

```text
.
├── rag.py               # the whole pipeline: chunking, embedding, BM25, retrieval, LLM
├── docs/                # your knowledge base (Markdown)
│   └── handbook.md      # sample document
├── tests/
│   └── test_rag.py      # unit tests (no Ollama needed)
├── requirements.txt
├── pyproject.toml       # project metadata, pytest and ruff config
└── .github/workflows/   # CI: lint + tests on Python 3.11 / 3.12 / 3.13
```

## Development

```bash
pip install -r requirements.txt pytest ruff
ruff check .
pytest -q
```

## Troubleshooting

| Problem | Fix |
|---|---|
| `Can't reach Ollama` | Start the server with `ollama serve` |
| `warning: <model> is not installed` | Run `ollama pull <model>` |
| Too many "I don't know" answers | Lower `MIN_SIM` (check the scores with `/debug`) |
| Answers are slow | Lower `CONTEXT_WORD_BUDGET` / `TOP_K` and make sure `NUM_THREAD` matches your physical cores |
| Stale results after editing code | Bump `INDEX_VERSION` or run `/reindex` |

## License

Released under the [MIT License](LICENSE).
