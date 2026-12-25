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
    F --> K[qwen3-rerank 重排]
    K --> R[返回片段]
```

两路各召回 20 条，全部交给重排。向量服务不可用时退回关键词召回，重排不可用时按融合名次返回，原因都写在 `warning` 里。

## 使用

需要先安装 [uv](https://docs.astral.sh/uv/)，并把阿里云百炼的 API Key 设为系统环境变量 `Qwen_API`。向量模型默认是 `text-embedding-v4`，其他可选配置见 `.env.example`。

```bash
uv sync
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

有些 MCP 客户端启动服务时不会传递系统环境变量，这时 `search` 会在 `warning` 里提示缺少 `Qwen_API`，需要在客户端配置的 `env` 中显式传入。

本地文件模式的 Qdrant 同一时间只能由一个进程打开。多个客户端要同时使用时，可以运行 `uv run kaistudy serve --http`，让它们连接 `http://127.0.0.1:8765/mcp`；也可以在 `.env` 中设置 `QDRANT_URL`，改用 Qdrant 服务。

## 资料处理

资料放在 `data/raw/` 下，支持 Markdown、Notebook 和 PDF，不进入 git。

```mermaid
flowchart LR
    R[data/raw<br/>原始资料] -->|统一转成 Markdown| M[data/markdown] -->|切分| C[data/chunks.jsonl] -->|向量化| I[data/index]
```

`kaistudy ingest` 完成前两步，`kaistudy index` 完成最后一步。

- **切分**：按标题、段落和代码块组成约 800 字的片段，上限 1200 字，片段之间不重叠；超过上限的段落或代码从换行或句末切开。检索时会带上文件名和所在标题。
- **清理**：只有三处。删除超过 1 万字的单个段落或代码块（都是运行日志和内嵌的图片、脚本数据）；把 PDF 中的部首字符换回普通汉字（`⽤` → `用`），否则关键词搜不到；跳过乱码超过 5% 的段落。

## 评测

`evals/questions.jsonl` 有 68 道题：同义改写 25、术语与代码 25、中文问英文资料 12、资料库里没有答案的 6。每题标注的是答案所在的原文短语，片段里出现该短语就算命中，所以更换切分方式后不用重新标注。

```bash
uv run python -m evals.run_retrieval --bm25-only   # 不调用 API
uv run python -m evals.run_retrieval               # 关键词、向量、混合（RRF）三种召回，都经过重排
```

## 开发

```bash
uv run pytest
```

重构前的完整代码在标签 `v1-legacy`。
