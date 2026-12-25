# KAIStudy

把个人学习资料（书籍、教程、论文、Notebook）变成 Agent 可以调用的检索工具，通过 [MCP](https://modelcontextprotocol.io/) 提供服务。

KAIStudy 只负责找到原文，不生成回答，回答由调用它的 Agent 完成。

| 工具 | 作用 |
|---|---|
| `search(query, top_k)` | 返回最相关的原文片段、出处和标题 |
| `read(id, before, after)` | 读取某个片段前后的原文 |

## 检索流程

```mermaid
flowchart LR
    Q[查询] --> B[BM25 关键词召回]
    Q --> D[向量召回<br/>Qdrant]
    B --> F[RRF 融合]
    D --> F
    F --> R[去重后返回片段]
```

向量服务不可用时，`search` 会退回关键词召回，并在 `warning` 中说明原因。

## 使用

需要先安装 [uv](https://docs.astral.sh/uv/)。

```bash
uv sync
cp .env.example .env     # 填写 EMBEDDING_API_KEY
uv run kaistudy ingest   # 处理 data/raw 下的资料，首次转换 PDF 较慢
uv run kaistudy index    # 建立索引；资料变动后重新运行，只处理有变化的部分
uv run kaistudy search "多头注意力为什么要除以根号 d"
```

接入 MCP 客户端：

```json
{
  "mcpServers": {
    "kaistudy": {
      "command": "uv",
      "args": ["run", "--directory", "D:\\KAIStudy", "kaistudy", "serve"]
    }
  }
}
```

本地文件模式的 Qdrant 同一时间只能由一个进程打开。多个客户端要同时使用时，可以运行 `uv run kaistudy serve --http`，让它们连接 `http://127.0.0.1:8765/mcp`；也可以在 `.env` 中设置 `QDRANT_URL`，改用 Qdrant 服务。

## 资料处理

资料放在 `data/raw/` 下，支持 Markdown、Notebook 和 PDF，不进入 git。

```mermaid
flowchart LR
    R[data/raw<br/>原始资料] -->|统一转成 Markdown| M[data/markdown] -->|切分| C[data/chunks.jsonl] -->|向量化| I[data/index]
```

`kaistudy ingest` 完成前两步，`kaistudy index` 完成最后一步。

- **切分**：按标题、段落和代码块组成约 800 字的片段，上限 1200 字，片段之间不重叠；超过上限的段落或代码从换行或句末切开。检索时会带上文件名和所在标题。
- **清理**：只有两处。删除超过 1 万字的单个段落或代码块（都是运行日志和内嵌的图片、脚本数据）；把 PDF 中的部首字符换回普通汉字（`⽤` → `用`），否则关键词搜不到。

## 评测

> 切分方式已更换，现有题目标注的片段 id 对不上新片段，换题之前评测无法运行。

200 道题，每题标注了答案所在的片段。命中分两种口径：

- **片段级**：召回到标注的那个片段。
- **文件级**：召回到同一个文件里的任意片段。

```bash
uv run python -m evals.run_retrieval
```

脚本会同时跑单路召回、现行方案、加精确匹配、加重排，以及 v1 的完整流程，并做配对检验。汇总写入 `evals/results/`。

v1 的结果（embedding-3，Top 4）：

| | 片段级 | 文件级 |
|---|---:|---:|
| 多路召回 + RRF | 66.5% | 82.5% |
| 再加重排 | 62.5% | 80.5% |

v1 当时只报告了文件级数字，原始汇总在 `evals/results_v1/`。

## 开发

```bash
uv run pytest
```

重构前的完整代码在标签 `v1-legacy`。
