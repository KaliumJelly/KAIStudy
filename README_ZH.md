# KAIStudy

<p align="center">
  <a href="./README.md"><img src="https://img.shields.io/badge/English-README-lightgrey?style=for-the-badge" alt="English README"></a>
  <a href="./README_ZH.md"><img src="https://img.shields.io/badge/中文-README-blue?style=for-the-badge" alt="中文 README"></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/协议-MCP-111827?style=flat-square" alt="MCP">
  <img src="https://img.shields.io/badge/检索-向量%20%2B%20BM25%20%2B%20重排-16A34A?style=flat-square" alt="向量 + BM25 + 重排">
  <img src="https://img.shields.io/badge/向量库-Qdrant-F97316?style=flat-square" alt="Qdrant">
  <img src="https://img.shields.io/badge/评测-消融%20%2B%20稳定性-7E22CE?style=flat-square" alt="消融 + 稳定性">
</p>

KAIStudy 是一个面向个人学习场景的本地知识库检索工具，目标是把书籍、教程、论文和 Notebook 等个人知识资产转化为 Agent 可检索、可引用、可评估的知识来源。

项目采用 **向量检索 + BM25 关键词检索** 的多路召回策略，通过 **RRF** 融合候选结果，再用**重排模型**重新排序，最后通过 [MCP](https://modelcontextprotocol.io/) 提供 `search` 和 `read` 两个工具。KAIStudy 只负责找到原文，不生成回答，回答由调用它的 Agent 完成。

---

## 系统架构

<p align="center">
  <img src="./docs/architecture_zh.svg" alt="KAIStudy 系统架构">
</p>

---

## 核心功能

- **多路召回检索**：结合向量检索和 BM25 关键词检索。
- **RRF 融合 + 重排**：融合两路候选结果，再对最多 60 条候选重新排序。
- **MCP 工具**：提供 `search` 和 `read`，可接入支持 MCP 的客户端和 Agent。
- **故障降级**：向量接口不可用时只用关键词召回，重排接口不可用时按融合名次返回，并在 `warning` 中说明原因。
- **多客户端共用**：支持多个客户端同时检索。
- **增量索引**：资料变动后，只重新处理有变化的部分。

---

## 评估结果

检索评估使用 90 道单一来源的题，知识库共 10,332 个片段。

| 方案 | Hit@5 | 候选召回率 |
|---|---:|---:|
| BM25 | 43.3% | 66.7% |
| BM25 + 重排 | 65.6% | 66.7% |
| 向量检索 | 64.4% | 92.2% |
| 向量检索 + 重排 | 87.8% | 92.2% |
| BM25 + 向量检索 + RRF 融合 | 68.9% | 93.3% |
| **BM25 + 向量检索 + RRF 融合 + 重排**（默认） | **86.7%** | **93.3%** |

- **Hit@5**：前 5 条结果中包含可回答问题的原文的题目占比。**候选召回率**：重排前的候选中包含这类原文的题目占比。
- 重排将混合召回的 Hit@5 从 68.9% 提升到 86.7%（McNemar 检验 p < 0.001）。
- 加重排后，混合召回与纯向量检索没有显著差异（p = 1.00）。

| 稳定性 | 结果 | 说明 |
|---|---:|---|
| 成功率 | **150 / 150** | 50 题各检索 3 遍，同一题的前 5 条结果完全一致。 |
| 延迟 P50 / P95 | **4.47 / 7.18 秒** | 其中重排接口 3.85 / 6.01 秒。 |
| 向量接口不响应 | **12.4 秒** | 降级后仍返回 5 条结果。 |
| 重排接口不响应 | **11.5 秒** | 降级后仍返回 5 条结果。 |
| 3 个进程同时检索 | **全部成功** | 没有降级，结果一致。 |

---

## 项目结构

```text
KAIStudy/
├── src/kaistudy/                   # 检索服务核心代码
│   ├── ingest.py                   # 资料转 Markdown、清理和切分
│   ├── corpus.py                   # 片段的定义和读写
│   ├── bm25.py                     # BM25 关键词召回
│   ├── vectors.py                  # 向量化、Qdrant 存储和内存检索
│   ├── rerank.py                   # 候选重排
│   ├── retriever.py                # 多路召回、RRF 融合和故障降级
│   ├── server.py                   # MCP 服务：search 和 read
│   ├── library.py                  # 运行时添加和删除资料
│   ├── convert.py                  # 在单独的进程里解析上传的文件
│   ├── cli.py                      # 命令行入口
│   └── config.py                   # 环境变量配置
│
├── evals/                          # 评估脚本和数据
│   ├── questions.jsonl             # 正式评测集
│   ├── questions_dev.jsonl         # 开发阶段使用的题目
│   ├── run_retrieval.py            # 检索消融实验
│   ├── run_stability.py            # 延迟、一致性和故障测试
│   ├── results.jsonl               # 检索结果记录
│   └── judgments.md                # 改判依据
│
├── docs/                           # 架构图
├── tests/                          # 单元测试
├── pyproject.toml
├── uv.lock
├── .env.example
├── README.md
└── README_ZH.md
```

---

## 快速开始

### 1. 克隆仓库

```bash
git clone https://github.com/KaliumJelly/KAIStudy.git
cd KAIStudy
```

### 2. 安装依赖

需要先安装 [uv](https://docs.astral.sh/uv/)：

```bash
uv sync
```

### 3. 配置 API Key

项目从系统环境变量 `Qwen_API` 读取阿里云百炼的 API Key。

Windows PowerShell：

```powershell
$env:Qwen_API="YOUR_API_KEY"
```

macOS / Linux：

```bash
export Qwen_API="YOUR_API_KEY"
```

接口地址、模型和数据目录等可选配置见 `.env.example`。

---

## 构建本地知识库

### 1. 准备原始资料

将 PDF、Markdown、Notebook 等资料放入 `data/raw/`。该目录不会进入 git。

### 2. 处理资料

```bash
uv run kaistudy ingest
```

资料会统一转成 Markdown，再按标题、段落和代码块切分为约 800 字的片段。

### 3. 建立索引

```bash
uv run kaistudy index
```

### 4. 测试检索

```bash
uv run kaistudy search "多头注意力为什么要除以根号 d"
```

---

## MCP 工具

| 工具 | 描述 | 输入 | 输出 |
|---|---|---|---|
| `search` | 在本地知识库中查找与问题最相关的原文。 | `query`、`top_k` | 片段 id、出处、标题和原文 |
| `read` | 读取某个片段前后的原文。 | `id`、`before`、`after` | 出处、标题和连续原文 |

在 MCP 客户端中添加：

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

重新运行 `ingest` 或 `index` 后，需重启服务。

服务运行时也可以由 [KAIgent](https://github.com/KaliumJelly/KAIgent) 添加和删除资料，不用重启，见它的 `/kb` 命令。上传的文件放在 `data/raw/uploads`，和原来的资料分开。

---

## 评估流程

```bash
uv run python -m evals.run_retrieval             # 检索消融实验
uv run python -m evals.run_retrieval --rescore   # 用已有结果重新算分，不调用 API
uv run python -m evals.run_stability             # 稳定性测试
uv run pytest                                    # 单元测试
```
