# KAIStudy

<p align="center">
  <a href="./README.md"><img src="https://img.shields.io/badge/中文-README-blue?style=for-the-badge" alt="中文 README"></a>
  <a href="./README_EN.md"><img src="https://img.shields.io/badge/English-README-lightgrey?style=for-the-badge" alt="English README"></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/RAG-Dense%20%2B%20BM25%20%2B%20Exact-16A34A?style=flat-square" alt="RAG Dense + BM25 + Exact">
  <img src="https://img.shields.io/badge/Vector%20DB-Qdrant-F97316?style=flat-square" alt="Qdrant">
  <img src="https://img.shields.io/badge/Frontend-Streamlit-DC2626?style=flat-square" alt="Streamlit">
  <img src="https://img.shields.io/badge/Evaluation-RAGAS%20%2B%20Retrieval-7E22CE?style=flat-square" alt="RAGAS + Retrieval">
</p>

KAIStudy 是一个面向个人学习场景的本地知识库 RAG 系统，目标是把课程资料、论文笔记、Markdown 文档等个人知识资产转化为可检索、可追问、可评估的本地问答系统。

项目采用 **Dense Retrieval + BM25 + Exact Match** 的多路召回策略，通过 **RRF Fusion** 融合候选结果，再使用 **embedding-3 bi-encoder rerank** 进行语义重排，最终将压缩后的上下文交给大模型生成回答。系统支持本地 Qdrant 向量库持久化、Streamlit 前端交互、检索评估和 RAGAS 生成评估，也可以作为 KAIgent 的 `rag_search` 工具接入多 Agent 系统。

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

## 核心功能

- **多路召回检索**：结合 Dense Retrieval、BM25 Retrieval 和 Exact Match，兼顾语义匹配、关键词匹配和专有名词命中。
- **RRF Fusion**：融合多路候选结果，降低单一召回链路失效风险。
- **Bi-encoder Rerank**：使用 embedding-3 对候选证据进行语义重排。
- **本地 Qdrant Vector Store**：使用 path 模式持久化向量库，不依赖独立 Qdrant 服务。
- **Streamlit 前端**：提供本地交互式问答界面。
- **Evaluation Pipeline**：包含 Retrieval Evaluation、Generation Cache 和 RAGAS Evaluation。
- **KAIgent 集成**：可作为 KAIgent 中的 `rag_search` 工具，为多 Agent 系统提供本地知识库检索能力。

---

## 评估结果

| 评估维度 | 指标 | 结果 | 说明 |
|---|---:|---:|---|
| 检索 | RRF Recall@4 | **82.5%** | 多路召回结果经 RRF Fusion 后，Top-4 命中参考证据的比例。 |
| 检索 | Rerank Recall@4 | **80.5%** | RRF 候选经 embedding-3 bi-encoder rerank 后，Top-4 命中参考证据的比例。 |
| 检索 | RRF MRR@4 | **0.732** | 衡量参考证据在 RRF 排序结果中的平均倒数排名。 |
| 检索 | Rerank MRR@4 | **0.708** | 衡量参考证据在 rerank 排序结果中的平均倒数排名。 |
| RAGAS | Faithfulness | **0.916** | 衡量回答是否忠实于检索上下文，数值越高表示幻觉风险越低。 |
| RAGAS | Context Recall | **0.818** | 衡量检索上下文对标准答案所需信息的覆盖程度。 |
| RAGAS | Context Precision | **0.687** | 衡量检索上下文中有效信息占比。 |
| RAGAS | Answer Relevancy | **0.754** | 衡量生成回答与用户问题的相关性。 |

---

## 项目结构

```text
KAIStudy/
├── rag/                          # RAG 核心逻辑
│   ├── __init__.py
│   ├── core.py                   # 多路召回、RRF Fusion、rerank、上下文压缩、回答生成
│   └── vector_store.py           # Qdrant 本地向量库封装
│
├── indexing/                     # 知识库构建
│   ├── __init__.py
│   ├── chunker.py                # Markdown 精细分块
│   └── embedder.py               # JSONL chunks 同步到 Qdrant
│
├── preprocessing/                # 原始数据预处理
│   ├── __init__.py
│   ├── clean.py                  # Markdown 清洗
│   ├── pdf_to_md.py              # PDF 转 Markdown
│   ├── ipynb_to_md.py            # Notebook 转 Markdown
│   ├── centralize_images.py      # 图片集中管理
│   └── audit_quality.py          # Markdown 入库质量审计
│
├── evaluation/                   # 评估脚本
│   ├── __init__.py
│   ├── eval_retrieval.py         # Retrieval Evaluation
│   ├── eval_ragas.py             # RAGAS Evaluation
│   ├── generate_dataset.py       # 评估集生成
│   └── generate_cache.py         # 生成结果缓存
│
├── results/                      # 评估结果 summary
│   ├── ragas_score_summary.json
│   └── retrieval_eval_summary.json
│
├── app.py                        # Streamlit 前端入口
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## 快速开始

### 1. 克隆仓库

```bash
git clone https://github.com/KaliumJelly/KAIStudy.git
cd KAIStudy
```

### 2. 创建 Python 环境

Windows PowerShell：

```powershell
python -m venv .venv
.\.venv\Scriptsctivate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

macOS / Linux：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 3. 配置 API Key 和本地路径

项目通过环境变量读取运行路径。可参考 `.env.example`：

```env
GLM_API_KEY_PATH=./GLM_API.txt
RAG_PERSIST_DIRECTORY=./storage2/vector_index2
RAG_JSONL_DATA_DIR=./Data2/chunk2
RAG_APP_CACHE_DIR=./app_cache
RAW_PDF_DIR=./data/raw
PROCESSED_DIR=./data/processed
```

在项目根目录新建 `GLM_API.txt`，并写入你的 GLM API Key。

也可以在 PowerShell 中临时设置路径：

```powershell
$env:GLM_API_KEY_PATH="./GLM_API.txt"
$env:RAG_PERSIST_DIRECTORY="./storage2/vector_index2"
$env:RAG_JSONL_DATA_DIR="./Data2/chunk2"
$env:RAG_APP_CACHE_DIR="./app_cache"
```

### 4. 启动 Streamlit 前端

```bash
streamlit run app.py
```

---

## 构建本地知识库

### 1. 准备原始资料

将 PDF、Markdown、Notebook 等资料放入本地数据目录，例如：

```text
data/raw/
data/processed/
Data2/chunk2/
```

### 2. PDF 转 Markdown

```powershell
$env:RAW_PDF_DIR="./data/raw"
python -m preprocessing.pdf_to_md
```

### 3. 清洗 Markdown

```powershell
$env:PROCESSED_PDF_SELECTED_DIR="./data/processed_pdf_selected"
python -m preprocessing.clean
```

### 4. 审计 Markdown 质量

```powershell
$env:PROCESSED_DIR="./data/processed"
python -m preprocessing.audit_quality
```

### 5. Chunking

```powershell
$env:CHUNK_INPUT_DIR="./Data2/chunk2"
python -m indexing.chunker
```

### 6. 写入 Qdrant Vector Store

```powershell
$env:GLM_API_KEY_PATH="./GLM_API.txt"
$env:RAG_JSONL_DATA_DIR="./Data2/chunk2"
$env:RAG_PERSIST_DIRECTORY="./storage2/vector_index2"
python -m indexing.embedder
```

---

## 评估流程

### 检索评估

```bash
python -m evaluation.eval_retrieval
```

### 生成回答缓存

```bash
python -m evaluation.generate_cache
```

### RAGAS 评估

```bash
python -m evaluation.eval_ragas
```

---

## Tool Registry：KAIgent 集成

KAIStudy 可以独立作为 Streamlit RAG 系统使用，也可以作为 KAIgent 中的 `rag_search` 工具使用。

| 工具 | 描述 | 输入 | 输出 |
|---|---|---|---|
| `rag_search` | 当问题依赖用户的本地学习资料、课程笔记、论文笔记或个人知识库时使用。相比 web search，它优先面向私有语料和本地 evidence。 | 自然语言查询 | 附带检索证据的有据可查的回答 |

```text
KAIgent: https://github.com/KaliumJelly/KAIgent
```

---

## 与 KAIgent 的关系

KAIStudy 是本地 RAG knowledge base 组件。KAIgent 是更高层的多 Agent 系统，可以调用 KAIStudy、web search 和 paper search 来完成复杂学习与研究任务。

- **单独使用 KAIStudy**：适合本地知识库问答、课程资料检索、论文笔记检索。
- **结合 KAIgent 使用**：适合需要 Planner / Researcher / Synthesizer、多工具调用和 Memory 的复杂任务。
