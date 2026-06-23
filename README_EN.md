# KAIStudy

[![中文](https://img.shields.io/badge/Language-中文-red)](README.md)
[![English](https://img.shields.io/badge/Language-English-blue)](README_EN.md)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![RAG](https://img.shields.io/badge/RAG-Dense%20%2B%20BM25%20%2B%20Exact-green)
![Vector DB](https://img.shields.io/badge/Vector%20DB-Qdrant-orange)
![Frontend](https://img.shields.io/badge/Frontend-Streamlit-red)
![Evaluation](https://img.shields.io/badge/Evaluation-RAGAS%20%2B%20Retrieval-purple)

KAIStudy is a local knowledge-base RAG system designed for personal learning scenarios. It turns course materials, paper notes, Markdown documents and other personal knowledge assets into a local QA system that is searchable, follow-up friendly and evaluation-oriented.

The project uses a multi-route retrieval strategy with **Dense Retrieval + BM25 + Exact Match**. Candidate results are fused with **RRF Fusion**, reranked with **embedding-3 bi-encoder rerank**, compressed into compact evidence chunks and then passed to the LLM for grounded answer generation. KAIStudy supports local Qdrant persistence, a Streamlit interface, retrieval evaluation, RAGAS generation evaluation, and integration with KAIgent as the `rag_search` tool.

---

## Architecture

> Click the architecture diagram below to open the SVG version in your browser. You can zoom in, zoom out and inspect details there.

<p align="center">
  <a href="https://mermaid.ink/svg/pako:XVNdb9owFH3nV1wx8bSiDibaqpoq5ct0aplouvJi8WCSC7EIdmSbUlT1v-_GoU1YIjmOzzn324PBu1TS3cJ73xW4w_4t9FfCYv8CmoOFMFKsSrT9mrPWyjGxk-WxJv5WDs0FBMQoL8AKZYcWjVzX4srInTDHSJfa1NxvScLGjHWgv_jmWng0Gt2MrztwqE2OpiXchJOIXdWEUipsz6_C6_HNj_rcYqZVfu40YjGb-GTQOHmGMcauk7jGsnJvCQ-3mwYI6rcL-FA8Fo_iSRz2Pz4-BoPeutSHrBDGwWPaA3rsfrUxoirgIeSPOhMlPCh9KDHfIIRU1aVn1c-Mz4TZ5vqg4BLmMaP1j3a40nrbkuZ8brAyOkNrpdq0QHTPo2KvtmeHC_6UG6EcLDBz2sAzLV2PMBzewdyv0b3_LDyIKu_5zRN_ofbB0x7NcekJKfc_kOLBSIcU5DMKkxUwL4VaNqqFZ8Z-nzZ7HqOySCpnJL6K8tfKXN6dgvsOuFthnlPow5_Ljirk4Ww8-U-0xeOBig874bLiK9tGkPDkTWQOZjXm2bbCjEYRqGU7S8E66WhwT3HGXsR4mjJgeyu1aoyFzbnfJ6e9_2FNCVIeyiGqTNMIUHSUxNY766QBVtKVoIvijqcAmwgjHtF9oTGHSO8qU3dRKy92ugJ8lTnZRcjqVtpGGXlhwB8fZxAoeyCfU1Tk1X1KN0bvVY45kL1Kq8-hCrzwhTOpqAKN9JT511QmC55QZffeGMxlhfVVakckSflX-SH57EGKNMgllXNGadGYxtG0I5nyNj6IRFZ07KUBT4Np8NzaWgvpivW-VFQLsmWwJF9Ug-X5JJ7ql6Sd1JJp04-g9w8">
    <img src="https://mermaid.ink/svg/pako:XVNdb9owFH3nV1wx8bSiDibaqpoq5ct0aplouvJi8WCSC7EIdmSbUlT1v-_GoU1YIjmOzzn324PBu1TS3cJ73xW4w_4t9FfCYv8CmoOFMFKsSrT9mrPWyjGxk-WxJv5WDs0FBMQoL8AKZYcWjVzX4srInTDHSJfa1NxvScLGjHWgv_jmWng0Gt2MrztwqE2OpiXchJOIXdWEUipsz6_C6_HNj_rcYqZVfu40YjGb-GTQOHmGMcauk7jGsnJvCQ-3mwYI6rcL-FA8Fo_iSRz2Pz4-BoPeutSHrBDGwWPaA3rsfrUxoirgIeSPOhMlPCh9KDHfIIRU1aVn1c-Mz4TZ5vqg4BLmMaP1j3a40nrbkuZ8brAyOkNrpdq0QHTPo2KvtmeHC_6UG6EcLDBz2sAzLV2PMBzewdyv0b3_LDyIKu_5zRN_ofbB0x7NcekJKfc_kOLBSIcU5DMKkxUwL4VaNqqFZ8Z-nzZ7HqOySCpnJL6K8tfKXN6dgvsOuFthnlPow5_Ljirk4Ww8-U-0xeOBig874bLiK9tGkPDkTWQOZjXm2bbCjEYRqGU7S8E66WhwT3HGXsR4mjJgeyu1aoyFzbnfJ6e9_2FNCVIeyiGqTNMIUHSUxNY766QBVtKVoIvijqcAmwgjHtF9oTGHSO8qU3dRKy92ugJ8lTnZRcjqVtpGGXlhwB8fZxAoeyCfU1Tk1X1KN0bvVY45kL1Kq8-hCrzwhTOpqAKN9JT511QmC55QZffeGMxlhfVVakckSflX-SH57EGKNMgllXNGadGYxtG0I5nyNj6IRFZ07KUBT4Np8NzaWgvpivW-VFQLsmWwJF9Ug-X5JJ7ql6Sd1JJp04-g9w8" alt="KAIStudy Architecture" width="100%">
  </a>
</p>

<details>
<summary>View Mermaid source</summary>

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

</details>

---

## Features

- **Multi-route retrieval**: combines Dense Retrieval, BM25 and Exact Match to cover semantic matching, keyword matching and exact terminology hits.
- **RRF Fusion**: merges candidates from multiple retrieval routes and reduces the risk of single-route retrieval failure.
- **Bi-encoder Rerank**: reranks candidate evidence chunks with embedding-3 similarity.
- **Local Qdrant persistence**: uses Qdrant path mode without requiring a standalone Qdrant service.
- **Streamlit interface**: provides an interactive local QA frontend.
- **Evaluation pipeline**: includes retrieval evaluation, generation cache and RAGAS evaluation.
- **Agent integration**: can be used as the `rag_search` tool in KAIgent for local knowledge retrieval.

---

## Evaluation Results

| Evaluation Area | Metric | Result | Description |
|---|---:|---:|---|
| Retrieval | RRF Recall@4 | **82.5%** | Top-4 reference evidence hit rate after RRF Fusion. |
| Retrieval | Rerank Recall@4 | **80.5%** | Top-4 reference evidence hit rate after embedding-3 bi-encoder rerank. |
| Retrieval | RRF MRR@4 | **0.732** | Mean reciprocal rank of reference evidence in RRF results. |
| Retrieval | Rerank MRR@4 | **0.708** | Mean reciprocal rank of reference evidence after rerank. |
| RAGAS | Faithfulness | **0.916** | Measures whether answers are faithful to the retrieved context; higher means lower hallucination risk. |
| RAGAS | Context Recall | **0.818** | Measures how well retrieved contexts cover the information needed for the reference answer. |
| RAGAS | Context Precision | **0.687** | Measures the proportion of useful information in retrieved contexts. |
| RAGAS | Answer Relevancy | **0.754** | Measures how relevant the generated answer is to the user question. |

> The repository keeps only summary-level results under `results/`. Full knowledge-base data, local vector indexes and intermediate evaluation caches are excluded.

---

## Project Structure

```text
KAIStudy/
├── rag/                          # Core RAG logic
│   ├── __init__.py
│   ├── core.py                   # Multi-route retrieval, RRF Fusion, rerank, context compression, answer generation
│   └── vector_store.py           # Local Qdrant vector store wrapper
│
├── indexing/                     # Knowledge base construction
│   ├── __init__.py
│   ├── chunker.py                # Fine-grained Markdown chunking
│   └── embedder.py               # Sync JSONL chunks to Qdrant
│
├── preprocessing/                # Source document preprocessing
│   ├── __init__.py
│   ├── clean.py                  # Markdown cleaning
│   ├── pdf_to_md.py              # PDF to Markdown conversion
│   ├── ipynb_to_md.py            # Notebook to Markdown conversion
│   ├── centralize_images.py      # Centralized image management
│   └── audit_quality.py          # Markdown indexing quality audit
│
├── evaluation/                   # Evaluation scripts
│   ├── __init__.py
│   ├── eval_retrieval.py         # Retrieval evaluation
│   ├── eval_ragas.py             # RAGAS evaluation
│   ├── generate_dataset.py       # Evaluation dataset generation
│   └── generate_cache.py         # Generation cache creation
│
├── results/                      # Evaluation summary results
│   ├── ragas_score_summary.json
│   └── retrieval_eval_summary.json
│
├── app.py                        # Streamlit app entrypoint
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## Usage Guide

### 1. Clone the repository

```bash
git clone https://github.com/KaliumJelly/KAIStudy.git
cd KAIStudy
```

### 2. Create a Python environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scriptsctivate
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

The project reads runtime paths from environment variables. A template is provided in `.env.example`:

```env
GLM_API_KEY_PATH=./GLM_API.txt
RAG_PERSIST_DIRECTORY=./storage2/vector_index2
RAG_JSONL_DATA_DIR=./Data2/chunk2
RAG_APP_CACHE_DIR=./app_cache
RAW_PDF_DIR=./data/raw
PROCESSED_DIR=./data/processed
```

For local use, create a private API key file in the project root:

```text
GLM_API.txt
```

Write your GLM API key into this file. Do **not** commit it to GitHub. It is already ignored by `.gitignore`.

You can also set environment variables manually before launching the app:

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

The app loads local resources from:

- `RAG_PERSIST_DIRECTORY`: Qdrant vector store
- `RAG_JSONL_DATA_DIR`: JSONL chunks
- `RAG_APP_CACHE_DIR`: BM25 cache
- `GLM_API_KEY_PATH`: model API key file

---

## Build Your Own Knowledge Base

KAIStudy does not include private knowledge-base files. You can build your own local knowledge base with the following pipeline.

### 1. Prepare source documents

Put raw PDF, Markdown and Notebook files under local data directories, for example:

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

### 5. Chunk Markdown files

```powershell
$env:CHUNK_INPUT_DIR="./Data2/chunk2"
python -m indexing.chunker
```

This step converts Markdown files into JSONL chunks.

### 6. Sync chunks to Qdrant

```powershell
$env:GLM_API_KEY_PATH="./GLM_API.txt"
$env:RAG_JSONL_DATA_DIR="./Data2/chunk2"
$env:RAG_PERSIST_DIRECTORY="./storage2/vector_index2"
python -m indexing.embedder
```

After this step, the local Qdrant vector store is ready for retrieval.

---

## Evaluation Pipeline

KAIStudy includes both retrieval and generation evaluation.

### Retrieval evaluation

```bash
python -m evaluation.eval_retrieval
```

This evaluates Recall, MRR and NDCG across the RRF and rerank stages.

### Generate answer cache

```bash
python -m evaluation.generate_cache
```

This generates model answers based on retrieved contexts and saves them for RAGAS scoring.

### RAGAS evaluation

```bash
python -m evaluation.eval_ragas
```

This evaluates Faithfulness, Context Recall, Context Precision and Answer Relevancy.

> Evaluation scripts require local evaluation datasets, model API keys and runtime path configuration. The repository only keeps summary-level results and excludes full evaluation caches.

---

## Tool Registry: KAIgent Integration

KAIStudy can be used as a standalone local QA system or as the `rag_search` tool in KAIgent.

| Tool | Description Design | Input | Output |
|---|---|---|---|
| `rag_search` | Used when a question depends on private learning materials, course notes, paper notes or the local knowledge base. It should be preferred over web search when the answer is likely contained in the personal corpus. | Natural language query, optional conversation context | Grounded answer with retrieved evidence chunks |

Design logic:

- `rag_search` is responsible for **private/local knowledge retrieval**, not open-web information retrieval.
- `web_search` is better for time-sensitive public information.
- `paper_search` is better for academic literature discovery.
- KAIStudy focuses on evidence retrieval; KAIgent handles tool selection, planning, multi-step research and final synthesis.

Related project:

```text
KAIgent: https://github.com/KaliumJelly/KAIgent
```

---

## Key Design Decisions

### Why not rely entirely on LangChain?

KAIStudy implements the retrieval pipeline manually to keep fine-grained control over each stage:

- separate evaluation of Dense Retrieval, BM25 and Exact Match
- transparent RRF Fusion behavior
- controllable rerank and context compression logic
- easier debugging of retrieval failures
- lower coupling between the app, vector store and evaluation scripts

LangChain-style abstractions are useful for rapid prototyping, but this project prioritizes observability, evaluation and controllability of the retrieval chain.

### Why use multi-route retrieval?

Learning materials often contain formulas, abbreviations, Chinese-English mixed terms, section titles and special concepts. A single dense retriever may miss exact terminology, while a pure keyword retriever may miss semantic paraphrases. KAIStudy combines multiple retrieval signals to improve robustness.

### Why use local Qdrant path mode?

Local path persistence makes the system easy to run on a personal machine without starting an external vector database service. It also keeps the private knowledge base local by default.

---

## Security Notes

The following files and directories should not be committed to GitHub:

```text
GLM_API.txt
.env
storage2/
Data2/
app_cache/
data/
eval_outputs/
__pycache__/
```

The repository is intended to publish code, project structure and summary-level evaluation results, not private learning materials, local vector indexes or API keys.

---

## Relationship with KAIgent

KAIStudy is the local RAG knowledge-base component. KAIgent is the higher-level multi-Agent system that can call KAIStudy as one of its tools.

```mermaid
flowchart LR
    User[User] --> KAIgent[KAIgent<br/>Planner / Researcher / Synthesizer]
    KAIgent --> RAG[rag_search<br/>KAIStudy]
    KAIgent --> Web[web_search<br/>Bocha]
    KAIgent --> Paper[paper_search<br/>Semantic Scholar]
    RAG --> KB[Local Learning Knowledge Base]
```

- Use **KAIStudy** when you want a standalone local knowledge-base QA system.
- Use **KAIgent + KAIStudy** when you want an Agent that can combine local notes, web information and academic paper search.
