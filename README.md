# KAIStudy

<p align="center">
  <a href="./README.md"><img src="https://img.shields.io/badge/English-README-blue?style=for-the-badge" alt="English README"></a>
  <a href="./README_ZH.md"><img src="https://img.shields.io/badge/中文-README-lightgrey?style=for-the-badge" alt="中文 README"></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/Protocol-MCP-111827?style=flat-square" alt="MCP">
  <img src="https://img.shields.io/badge/Retrieval-Dense%20%2B%20BM25%20%2B%20Rerank-16A34A?style=flat-square" alt="Dense + BM25 + Rerank">
  <img src="https://img.shields.io/badge/Vector%20DB-Qdrant-F97316?style=flat-square" alt="Qdrant">
  <img src="https://img.shields.io/badge/Evaluation-Ablation%20%2B%20Stability-7E22CE?style=flat-square" alt="Ablation + Stability">
</p>

KAIStudy is a local knowledge base retrieval tool for personal learning. It turns books, tutorials, papers, and notebooks into a knowledge source that agents can search, cite, and evaluate.

It combines **Dense Retrieval + BM25**, merges the candidates with **RRF Fusion**, and reorders them with a **Rerank** step. The results are served through [MCP](https://modelcontextprotocol.io/) as two tools, `search` and `read`. KAIStudy only finds the source text; the calling agent writes the answer.

---

## Architecture

<p align="center">
  <img src="./docs/architecture.svg" alt="KAIStudy architecture">
</p>

---

## Key Features

- **Multi-path retrieval**: combines Dense Retrieval and BM25 Retrieval.
- **RRF Fusion + Rerank**: merges both candidate lists, then reorders up to 60 candidates.
- **MCP tools**: provides `search` and `read` to MCP-compatible clients and agents.
- **Graceful degradation**: falls back to keyword retrieval when the embedding API is unavailable, and to the fusion order when the rerank API is unavailable. The reason is returned in `warning`.
- **Multiple clients**: supports concurrent searches from several clients.
- **Incremental indexing**: only reprocesses what changed when the source files are updated.

---

## Evaluation Results

Retrieval is evaluated on 90 single-source questions over a knowledge base of 10,332 chunks.

| Method | Hit@5 | Candidate Recall |
|---|---:|---:|
| BM25 | 43.3% | 66.7% |
| BM25 + Rerank | 65.6% | 66.7% |
| Dense | 64.4% | 92.2% |
| Dense + Rerank | 87.8% | 92.2% |
| BM25 + Dense + RRF Fusion | 68.9% | 93.3% |
| **BM25 + Dense + RRF Fusion + Rerank** (default) | **86.7%** | **93.3%** |

- **Hit@5**: share of questions with a passage that answers them in the top 5 results. **Candidate Recall**: share of questions with such a passage among the candidates before reranking.
- Rerank raises the Hit@5 of hybrid retrieval from 68.9% to 86.7% (McNemar test, p < 0.001).
- With reranking, hybrid and dense-only retrieval do not differ significantly (p = 1.00).

| Stability | Result | Notes |
|---|---:|---|
| Success rate | **150 / 150** | 50 questions searched 3 times each, with identical top-5 results per question. |
| Latency P50 / P95 | **4.47 / 7.18 s** | Rerank API: 3.85 / 6.01 s. |
| Embedding API unresponsive | **12.4 s** | Still returns 5 results after degrading. |
| Rerank API unresponsive | **11.5 s** | Still returns 5 results after degrading. |
| 3 concurrent processes | **All succeeded** | No degradation, identical results. |

---

## Project Structure

```text
KAIStudy/
├── src/kaistudy/                   # Core retrieval service
│   ├── ingest.py                   # Markdown conversion, cleaning, and chunking
│   ├── library.py                  # Adding and removing documents while the server runs
│   ├── convert.py                  # Parsing uploaded files in a separate process
│   ├── corpus.py                   # Chunk definition and I/O
│   ├── bm25.py                     # BM25 keyword retrieval
│   ├── vectors.py                  # Embedding, Qdrant storage, in-memory search
│   ├── rerank.py                   # Candidate reranking
│   ├── retriever.py                # Multi-path retrieval, RRF Fusion, degradation
│   ├── server.py                   # MCP server: search and read
│   ├── cli.py                      # Command-line entry point
│   └── config.py                   # Environment-based settings
│
├── evals/                          # Evaluation scripts and data
│   ├── questions.jsonl             # Evaluation set
│   ├── questions_dev.jsonl         # Questions used during development
│   ├── run_retrieval.py            # Retrieval ablation study
│   ├── run_stability.py            # Latency, consistency, and fault tests
│   ├── results.jsonl               # Recorded retrieval results
│   └── judgments.md                # Relevance judgment log
│
├── docs/                           # Architecture diagrams
├── tests/                          # Unit tests
├── pyproject.toml
├── uv.lock
├── .env.example
├── README.md
└── README_ZH.md
```

---

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/KaliumJelly/KAIStudy.git
cd KAIStudy
```

### 2. Install dependencies

Install [uv](https://docs.astral.sh/uv/) first, then run:

```bash
uv sync
```

### 3. Configure the API key

The project reads an Alibaba Cloud Model Studio API key from the `Qwen_API` environment variable.

Windows PowerShell:

```powershell
$env:Qwen_API="YOUR_API_KEY"
```

macOS / Linux:

```bash
export Qwen_API="YOUR_API_KEY"
```

See `.env.example` for optional settings such as API endpoints, models, and the data directory.

---

## Build the Local Knowledge Base

### 1. Prepare source files

Put PDF, Markdown, and Notebook files in `data/raw/`. This directory is not tracked by git.

### 2. Process the files

```bash
uv run kaistudy ingest
```

Files are converted to Markdown, then split by headings, paragraphs, and code blocks into chunks of about 800 characters.

### 3. Build the index

```bash
uv run kaistudy index
```

### 4. Try a search

```bash
uv run kaistudy search "Why does attention divide by the square root of d?"
```

---

## MCP Tools

| Tool | Description | Input | Output |
|---|---|---|---|
| `search` | Finds the source text most relevant to a question in the local knowledge base. | `query`, `top_k` | Chunk id, source, heading, and text |
| `read` | Reads the text around a chunk. | `id`, `before`, `after` | Source, heading, and continuous text |

Add this to your MCP client:

```json
{
  "mcpServers": {
    "kaistudy": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/KAIStudy", "kaistudy", "serve"],
      "env": { "Qwen_API": "YOUR_API_KEY" }
    }
  }
}
```

Restart the server after running `ingest` or `index` again.

While the server is running, [KAIgent](https://github.com/KaliumJelly/KAIgent) can also add and remove documents without a restart, through its `/kb` command. Uploaded files are kept in `data/raw/uploads`, apart from the original material.

---

## Evaluation

```bash
uv run python -m evals.run_retrieval             # Retrieval ablation study
uv run python -m evals.run_retrieval --rescore   # Rescore saved results without API calls
uv run python -m evals.run_stability             # Stability tests
uv run pytest                                    # Unit tests
```
