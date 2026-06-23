# KAIStudy

[![中文](https://img.shields.io/badge/Language-中文-red)](README.md)
[![English](https://img.shields.io/badge/Language-English-blue)](README_EN.md)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![RAG](https://img.shields.io/badge/RAG-Dense%20%2B%20BM25%20%2B%20Exact-green)
![Vector DB](https://img.shields.io/badge/Vector%20DB-Qdrant-orange)
![Frontend](https://img.shields.io/badge/Frontend-Streamlit-red)
![Evaluation](https://img.shields.io/badge/Evaluation-RAGAS%20%2B%20Retrieval-purple)

KAIStudy 是一个面向个人学习场景的本地知识库 RAG 系统，目标是把课程资料、论文笔记、Markdown 文档等个人知识资产转化为可检索、可追问、可评估的本地问答系统。

项目采用 **Dense Retrieval + BM25 + Exact Match** 的多路召回策略，通过 **RRF Fusion** 融合候选结果，再使用 **embedding-3 bi-encoder rerank** 进行语义重排，最终将压缩后的上下文交给大模型生成回答。系统支持本地 Qdrant 向量库持久化、Streamlit 前端交互、检索评估和 RAGAS 生成评估，也可以作为 KAIgent 的 `rag_search` 工具接入多 Agent 系统。

---

## Architecture

> 点击下方架构图可在浏览器中打开 SVG 版本，支持放大、缩小和查看细节。

<p align="center">
  <a href="https://mermaid.ink/svg/pako:XVNdb9owFH3nV1wx8bSiDibaqpoq5ct0aplouvJi8WCSC7EIdmSbUlT1v-_GoU1YIjmOzzn324PBu1TS3cJ73xW4w_4t9FfCYv8CmoOFMFKsSrT9mrPWyjGxk-WxJv5WDs0FBMQoL8AKZYcWjVzX4srInTDHSJfa1NxvScLGjHWgv_jmWng0Gt2MrztwqE2OpiXchJOIXdWEUipsz6_C6_HNj_rcYqZVfu40YjGb-GTQOHmGMcauk7jGsnJvCQ-3mwYI6rcL-FA8Fo_iSRz2Pz4-BoPeutSHrBDGwWPaA3rsfrUxoirgIeSPOhMlPCh9KDHfIIRU1aVn1c-Mz4TZ5vqg4BLmMaP1j3a40nrbkuZ8brAyOkNrpdq0QHTPo2KvtmeHC_6UG6EcLDBz2sAzLV2PMBzewdyv0b3_LDyIKu_5zRN_ofbB0x7NcekJKfc_kOLBSIcU5DMKkxUwL4VaNqqFZ8Z-nzZ7HqOySCpnJL6K8tfKXN6dgvsOuFthnlPow5_Ljirk4Ww8-U-0xeOBig874bLiK9tGkPDkTWQOZjXm2bbCjEYRqGU7S8E66WhwT3HGXsR4mjJgeyu1aoyFzbnfJ6e9_2FNCVIeyiGqTNMIUHSUxNY766QBVtKVoIvijqcAmwgjHtF9oTGHSO8qU3dRKy92ugJ8lTnZRcjqVtpGGXlhwB8fZxAoeyCfU1Tk1X1KN0bvVY45kL1Kq8-hCrzwhTOpqAKN9JT511QmC55QZffeGMxlhfVVakckSflX-SH57EGKNMgllXNGadGYxtG0I5nyNj6IRFZ07KUBT4Np8NzaWgvpivW-VFQLsmWwJF9Ug-X5JJ7ql6Sd1JJp04-g9w8">
    <img src="https://mermaid.ink/svg/pako:XVNdb9owFH3nV1wx8bSiDibaqpoq5ct0aplouvJi8WCSC7EIdmSbUlT1v-_GoU1YIjmOzzn324PBu1TS3cJ73xW4w_4t9FfCYv8CmoOFMFKsSrT9mrPWyjGxk-WxJv5WDs0FBMQoL8AKZYcWjVzX4srInTDHSJfa1NxvScLGjHWgv_jmWng0Gt2MrztwqE2OpiXchJOIXdWEUipsz6_C6_HNj_rcYqZVfu40YjGb-GTQOHmGMcauk7jGsnJvCQ-3mwYI6rcL-FA8Fo_iSRz2Pz4-BoPeutSHrBDGwWPaA3rsfrUxoirgIeSPOhMlPCh9KDHfIIRU1aVn1c-Mz4TZ5vqg4BLmMaP1j3a40nrbkuZ8brAyOkNrpdq0QHTPo2KvtmeHC_6UG6EcLDBz2sAzLV2PMBzewdyv0b3_LDyIKu_5zRN_ofbB0x7NcekJKfc_kOLBSIcU5DMKkxUwL4VaNqqFZ8Z-nzZ7HqOySCpnJL6K8tfKXN6dgvsOuFthnlPow5_Ljirk4Ww8-U-0xeOBig874bLiK9tGkPDkTWQOZjXm2bbCjEYRqGU7S8E66WhwT3HGXsR4mjJgeyu1aoyFzbnfJ6e9_2FNCVIeyiGqTNMIUHSUxNY766QBVtKVoIvijqcAmwgjHtF9oTGHSO8qU3dRKy92ugJ8lTnZRcjqVtpGGXlhwB8fZxAoeyCfU1Tk1X1KN0bvVY45kL1Kq8-hCrzwhTOpqAKN9JT511QmC55QZffeGMxlhfVVakckSflX-SH57EGKNMgllXNGadGYxtG0I5nyNj6IRFZ07KUBT4Np8NzaWgvpivW-VFQLsmWwJF9Ug-X5JJ7ql6Sd1JJp04-g9w8" alt="KAIStudy Architecture" width="100%">
  </a>
</p>

<details>
<summary>查看 Mermaid 源码</summary>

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

## 核心能力

- **多路召回检索**：Dense Retrieval + BM25 + Exact Match，兼顾语义匹配、关键词匹配和专有名词命中。
- **RRF Fusion**：融合多路候选结果，降低单一路召回失效风险，提升复杂学习资料中的证据召回稳定性。
- **Bi-encoder Rerank**：使用 embedding-3 similarity 对候选 evidence chunks 进行语义重排。
- **本地 Qdrant 持久化**：使用 Qdrant path 模式保存向量库，不依赖独立 Qdrant 服务。
- **Streamlit 前端**：提供可直接交互的本地知识库问答界面。
- **完整评估链路**：包含 retrieval evaluation、generation cache 和 RAGAS evaluation。
- **Agent 工具化接入**：可作为 KAIgent 的 `rag_search` 工具，为多 Agent 系统提供本地知识库检索能力。

---

## 评估结果

| Evaluation Area | Metric | Result | 说明 |
|---|---:|---:|---|
| Retrieval | RRF Recall@4 | **82.5%** | 多路召回结果经 RRF Fusion 后，Top-4 命中参考证据的比例。 |
| Retrieval | Rerank Recall@4 | **80.5%** | RRF 候选经 embedding-3 bi-encoder rerank 后，Top-4 命中参考证据的比例。 |
| Retrieval | RRF MRR@4 | **0.732** | 衡量参考证据在 RRF 排序结果中的平均倒数排名。 |
| Retrieval | Rerank MRR@4 | **0.708** | 衡量参考证据在 rerank 排序结果中的平均倒数排名。 |
| RAGAS | Faithfulness | **0.916** | 衡量回答是否忠实于检索上下文，数值越高表示幻觉风险越低。 |
| RAGAS | Context Recall | **0.818** | 衡量检索上下文对标准答案所需信息的覆盖程度。 |
| RAGAS | Context Precision | **0.687** | 衡量检索上下文中有效信息的占比。 |
| RAGAS | Answer Relevancy | **0.754** | 衡量生成回答与用户问题的相关性。 |

> 仓库仅保留 `results/` 下的 summary 结果，用于展示检索链路和生成质量的整体效果；完整知识库数据、向量库文件和评估中间缓存不随仓库发布。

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
│   ├── eval_retrieval.py         # Retrieval evaluation
│   ├── eval_ragas.py             # RAGAS evaluation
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

## 使用教程

### 1. 克隆仓库

```bash
git clone https://github.com/KaliumJelly/KAIStudy.git
cd KAIStudy
```

### 2. 创建 Python 环境

Windows PowerShell：

```powershell
python -m venv .venv
.\.venv\Scriptsctivate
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

### 3. 配置 API Key 与本地路径

项目通过环境变量读取运行路径，仓库提供 `.env.example` 作为配置模板：

```env
GLM_API_KEY_PATH=./GLM_API.txt
RAG_PERSIST_DIRECTORY=./storage2/vector_index2
RAG_JSONL_DATA_DIR=./Data2/chunk2
RAG_APP_CACHE_DIR=./app_cache
RAW_PDF_DIR=./data/raw
PROCESSED_DIR=./data/processed
```

本地运行时，在项目根目录新建私有密钥文件：

```text
GLM_API.txt
```

把你的 GLM API Key 写入该文件。不要把它提交到 GitHub，`.gitignore` 已经默认忽略该文件。

也可以在启动前手动设置环境变量：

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

启动后，系统会从以下位置加载本地资源：

- `RAG_PERSIST_DIRECTORY`：Qdrant vector store
- `RAG_JSONL_DATA_DIR`：JSONL chunks
- `RAG_APP_CACHE_DIR`：BM25 cache
- `GLM_API_KEY_PATH`：模型 API Key 文件

---

## 构建自己的知识库

KAIStudy 不包含私人知识库文件。你可以按照下面流程构建自己的本地知识库。

### 1. 准备原始资料

建议将原始 PDF、Markdown、Notebook 文件放在本地数据目录中，例如：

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

### 5. 切分 Markdown

```powershell
$env:CHUNK_INPUT_DIR="./Data2/chunk2"
python -m indexing.chunker
```

该步骤会把 Markdown 文件转换为 JSONL chunks。

### 6. 同步 chunks 到 Qdrant

```powershell
$env:GLM_API_KEY_PATH="./GLM_API.txt"
$env:RAG_JSONL_DATA_DIR="./Data2/chunk2"
$env:RAG_PERSIST_DIRECTORY="./storage2/vector_index2"
python -m indexing.embedder
```

完成后，本地 Qdrant vector store 即可用于检索。

---

## 评估流程

KAIStudy 包含 retrieval 和 generation 两部分评估流程。

### Retrieval evaluation

```bash
python -m evaluation.eval_retrieval
```

该脚本评估 RRF 和 rerank 阶段的 Recall、MRR、NDCG 等指标。

### 生成回答缓存

```bash
python -m evaluation.generate_cache
```

该脚本基于检索上下文生成模型回答，并保存为 RAGAS scoring 所需的缓存。

### RAGAS evaluation

```bash
python -m evaluation.eval_ragas
```

该脚本评估 Faithfulness、Context Recall、Context Precision 和 Answer Relevancy 等生成质量指标。

> 评估脚本依赖本地 evaluation dataset、模型 API Key 和运行路径配置。仓库仅保留 summary-level 结果，不上传完整评估缓存。

---

## Tool Registry：KAIgent 集成

KAIStudy 可以独立运行，也可以作为 KAIgent 中的 `rag_search` 工具使用。

| Tool | Description 设计逻辑 | Input | Output |
|---|---|---|---|
| `rag_search` | 当问题依赖用户的私人学习资料、课程笔记、论文笔记或本地知识库时使用。若答案更可能来自个人语料，应优先于 web search。 | Natural language query，可选 conversation context | Grounded answer + retrieved evidence chunks |

设计逻辑：

- `rag_search` 负责 **private/local knowledge retrieval**，不是 open-web information retrieval。
- `web_search` 适合 time-sensitive public information。
- `paper_search` 适合 academic literature discovery。
- KAIStudy 专注于 evidence retrieval；KAIgent 负责 tool selection、planning、multi-step research 和 final synthesis。

相关项目：

```text
KAIgent: https://github.com/KaliumJelly/KAIgent
```

---

## 关键设计决策

### 为什么不完全依赖 LangChain？

KAIStudy 手写 retrieval pipeline，是为了对每个阶段保持细粒度控制：

- 可以分别评估 Dense、BM25、Exact Match 的召回效果。
- RRF Fusion 行为透明，便于调试和复现实验。
- Rerank 和 context compression 逻辑可控。
- App、vector store 和 evaluation scripts 之间的耦合更低。

LangChain 适合快速原型，但本项目更重视 retrieval chain 的可观测性、可评估性和可控性。

### 为什么使用多路召回？

学习资料中经常包含公式、缩写、中英文混合术语、章节标题和特殊概念。单一 dense retriever 可能漏掉精确术语，纯关键词检索又可能漏掉语义改写。KAIStudy 通过 Dense + BM25 + Exact Match 组合提升鲁棒性。

### 为什么使用本地 Qdrant path 模式？

Qdrant path 模式适合个人本地使用，不需要额外启动向量数据库服务，也能让私人知识库默认保留在本地环境中。

---

## 安全说明

以下文件和目录不应提交到 GitHub：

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

仓库用于发布代码、项目结构和 summary-level evaluation results，不包含私人学习资料、本地向量库和 API Key。

---

## 与 KAIgent 的关系

KAIStudy 是本地 RAG knowledge base 组件。KAIgent 是更上层的多 Agent 系统，可以把 KAIStudy 作为其中一个工具调用。

```mermaid
flowchart LR
    User[User] --> KAIgent[KAIgent<br/>Planner / Researcher / Synthesizer]
    KAIgent --> RAG[rag_search<br/>KAIStudy]
    KAIgent --> Web[web_search<br/>Bocha]
    KAIgent --> Paper[paper_search<br/>Semantic Scholar]
    RAG --> KB[Local Learning Knowledge Base]
```

- 只需要本地知识库问答时，可以单独使用 **KAIStudy**。
- 需要结合本地笔记、web information 和 academic paper search 时，可以使用 **KAIgent + KAIStudy**。
