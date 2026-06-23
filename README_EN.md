# KAIStudy

<p align="center">
  <a href="./README.md"><img src="https://img.shields.io/badge/中文-README-lightgrey?style=for-the-badge" alt="中文 README"></a>
  <a href="./README_EN.md"><img src="https://img.shields.io/badge/English-README-blue?style=for-the-badge" alt="English README"></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/RAG-Dense%20%2B%20BM25%20%2B%20Exact-16A34A?style=flat-square" alt="RAG Dense + BM25 + Exact">
  <img src="https://img.shields.io/badge/Vector%20DB-Qdrant-F97316?style=flat-square" alt="Qdrant">
  <img src="https://img.shields.io/badge/Frontend-Streamlit-DC2626?style=flat-square" alt="Streamlit">
  <img src="https://img.shields.io/badge/Evaluation-RAGAS%20%2B%20Retrieval-7E22CE?style=flat-square" alt="RAGAS + Retrieval">
</p>

KAIStudy is a local knowledge-base RAG system designed for personal learning scenarios. It turns course materials, paper notes, Markdown documents and other personal knowledge assets into a searchable, interactive and evaluable QA system.

The project uses a multi-route retrieval pipeline with **Dense Retrieval + BM25 + Exact Match**. Candidate chunks are merged through **RRF Fusion**, reranked with **embedding-3 bi-encoder rerank**, compressed into a compact evidence context, and then passed to an LLM for grounded answer generation. KAIStudy supports local Qdrant persistence, a Streamlit frontend, retrieval evaluation and RAGAS-based generation evaluation. It can also be connected to KAIgent as the `rag_search` tool in a multi-Agent system.

---

## Architecture

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "Inter, Arial, sans-serif", "primaryColor": "#EEF2FF", "primaryTextColor": "#111827", "primaryBorderColor": "#8B5CF6", "lineColor": "#6B7280", "secondaryColor": "#ECFDF5", "tertiaryColor": "#FFF7ED", "clusterBkg": "#FAFAFA", "clusterBorder": "#D1D5DB"}}}%%
flowchart LR
    subgraph KB[Local Knowledge Base]
        M[Markdown / PDF / Notebook]
        P[Preprocessing]
        CH[Chunking]
        V[Qdrant Vector Store]
        M --> P --> CH --> V
    end

    Q[User Query] --> R[Query Rewrite / Search Plan]

    V --> D
    R --> D[Dense Retrieval<br/>Qdrant + embedding-3]
    R --> B[BM25 Retrieval<br/>keyword matching]
    R --> E[Exact Match<br/>special terms / titles]

    D --> F[RRF Fusion]
    B --> F
    E --> F

    F --> RR[Bi-encoder Rerank<br/>embedding-3 similarity]
    RR --> C[Context Compression<br/>top evidence chunks]
    C --> A[LLM Answer Generation<br/>grounded response]
    A --> U[Final Answer]

    subgraph EV[Evaluation Pipeline]
        ER[Retrieval Eval<br/>Recall / MRR / NDCG]
        EG[Generation Cache]
        RA[RAGAS Eval<br/>faithfulness / relevance]
    end

    RR --> ER
    A --> EG --> RA
```

---

## Features

- **Multi-route retrieval**: combines Dense Retrieval, BM25 Retrieval and Exact Match to cover semantic matching, keyword matching and exact terminology hits.
- **RRF Fusion**: merges candidates from multiple retrieval routes to reduce the risk of single-route failure.
- **Bi-encoder Rerank**: reranks candidate evidence chunks with embedding-3 semantic similarity.
- **Local Qdrant Vector Store**: uses path-mode persistence without requiring a standalone Qdrant service.
- **Streamlit frontend**: provides a local interactive QA interface.
- **Evaluation Pipeline**: includes Retrieval Evaluation, Generation Cache and RAGAS Evaluation.
- **KAIgent integration**: can be used as the `rag_search` tool inside KAIgent.

---

## Evaluation Results

| Evaluation Area | Metric | Result | Description |
|---|---:|---:|---|
| Retrieval | RRF Recall@4 | **82.5%** | The ratio of reference evidence covered by the Top-4 results after RRF Fusion. |
| Retrieval | Rerank Recall@4 | **80.5%** | The ratio of reference evidence covered by the Top-4 results after embedding-3 bi-encoder rerank. |
| Retrieval | RRF MRR@4 | **0.732** | Mean reciprocal rank of reference evidence in RRF ranking results. |
| Retrieval | Rerank MRR@4 | **0.708** | Mean reciprocal rank of reference evidence after reranking. |
| RAGAS | Faithfulness | **0.916** | Measures whether the generated answer is faithful to the retrieved context. |
| RAGAS | Context Recall | **0.818** | Measures how well the retrieved context covers the information needed by the reference answer. |
| RAGAS | Context Precision | **0.687** | Measures the proportion of useful information in the retrieved context. |
| RAGAS | Answer Relevancy | **0.754** | Measures the relevance of the generated answer to the user question. |

---

## Project Structure

```text
KAIStudy/
├── rag/                          # Core RAG logic
│   ├── __init__.py
│   ├── core.py                   # Multi-route retrieval, RRF Fusion, rerank, context compression, answer generation
│   └── vector_store.py           # Local Qdrant vector store wrapper
│
├── indexing/                     # Knowledge-base indexing
│   ├── __init__.py
│   ├── chunker.py                # Fine-grained Markdown chunking
│   └── embedder.py               # Sync JSONL chunks to Qdrant
│
├── preprocessing/                # Document preprocessing
│   ├── __init__.py
│   ├── clean.py                  # Markdown cleaning
│   ├── pdf_to_md.py              # PDF to Markdown conversion
│   ├── ipynb_to_md.py            # Notebook to Markdown conversion
│   ├── centralize_images.py      # Centralized image asset management
│   └── audit_quality.py          # Markdown quality audit before indexing
│
├── evaluation/                   # Evaluation scripts
│   ├── __init__.py
│   ├── eval_retrieval.py         # Retrieval Evaluation
│   ├── eval_ragas.py             # RAGAS Evaluation
│   ├── generate_dataset.py       # Evaluation dataset generation
│   └── generate_cache.py         # Generation cache creation
│
├── results/                      # Evaluation summary results
│   ├── ragas_score_summary.json
│   └── retrieval_eval_summary.json
│
├── app.py                        # Streamlit app entry
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/KaliumJelly/KAIStudy.git
cd KAIStudy
```

### 2. Create a Python environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scriptsctivate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

macOS / Linux:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 3. Configure API key and local paths

Runtime paths are configured through environment variables. See `.env.example`:

```env
GLM_API_KEY_PATH=./GLM_API.txt
RAG_PERSIST_DIRECTORY=./storage2/vector_index2
RAG_JSONL_DATA_DIR=./Data2/chunk2
RAG_APP_CACHE_DIR=./app_cache
RAW_PDF_DIR=./data/raw
PROCESSED_DIR=./data/processed
```

Create `GLM_API.txt` in the project root and write your GLM API key into it.

You can also set temporary environment variables in PowerShell:

```powershell
$env:GLM_API_KEY_PATH="./GLM_API.txt"
$env:RAG_PERSIST_DIRECTORY="./storage2/vector_index2"
$env:RAG_JSONL_DATA_DIR="./Data2/chunk2"
$env:RAG_APP_CACHE_DIR="./app_cache"
```

### 4. Run the Streamlit app

```bash
streamlit run app.py
```

---

## Build Your Own Knowledge Base

### 1. Prepare source documents

Place PDF, Markdown and Notebook files under your local data folders, for example:

```text
data/raw/
data/processed/
Data2/chunk2/
```

### 2. Convert PDF to Markdown

```powershell
$env:RAW_PDF_DIR="./data/raw"
python -m preprocessing.pdf_to_md
```

### 3. Clean Markdown files

```powershell
$env:PROCESSED_PDF_SELECTED_DIR="./data/processed_pdf_selected"
python -m preprocessing.clean
```

### 4. Audit Markdown quality

```powershell
$env:PROCESSED_DIR="./data/processed"
python -m preprocessing.audit_quality
```

### 5. Chunking

```powershell
$env:CHUNK_INPUT_DIR="./Data2/chunk2"
python -m indexing.chunker
```

### 6. Sync chunks to Qdrant Vector Store

```powershell
$env:GLM_API_KEY_PATH="./GLM_API.txt"
$env:RAG_JSONL_DATA_DIR="./Data2/chunk2"
$env:RAG_PERSIST_DIRECTORY="./storage2/vector_index2"
python -m indexing.embedder
```

---

## Evaluation

### Retrieval Evaluation

```bash
python -m evaluation.eval_retrieval
```

### Generation Cache

```bash
python -m evaluation.generate_cache
```

### RAGAS Evaluation

```bash
python -m evaluation.eval_ragas
```

---

## Tool Registry: KAIgent Integration

KAIStudy can be used as a standalone Streamlit RAG system, or as the `rag_search` tool inside KAIgent.

| Tool | Description Design | Input | Output |
|---|---|---|---|
| `rag_search` | Used when the question depends on local learning materials, course notes, paper notes or a private knowledge base. Compared with web search, it prioritizes private corpus and local evidence. | Natural language query | Grounded answer with retrieved evidence chunks |

```text
KAIgent: https://github.com/KaliumJelly/KAIgent
```

---

## Relationship with KAIgent

KAIStudy is the local RAG knowledge-base component. KAIgent is the higher-level multi-Agent system that can call KAIStudy, web search and paper search to solve complex learning and research tasks.

- **Use KAIStudy independently** for local knowledge-base QA, course material retrieval and paper-note retrieval.
- **Use KAIgent with KAIStudy** for complex tasks that require Planner / Researcher / Synthesizer, multi-tool calls and Memory.
