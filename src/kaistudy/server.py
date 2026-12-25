"""MCP 服务：search 找片段，read 读上下文。回答由调用方的 Agent 完成。"""
from __future__ import annotations

from typing import Annotated, TypedDict

import anyio.to_thread
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from kaistudy.retriever import Retriever, join_overlapping

EXCERPT_CHARS = 1200
READ_CHARS = 12_000

INSTRUCTIONS = """\
检索用户的个人学习资料库，内容是机器学习、深度学习、大模型和 PyTorch 的书籍、教程与论文。
先用 search 找到相关片段；片段不完整或需要上下文时，用 read 读取它前后的原文。
引用资料时请注明 source 和 heading。"""


class Hit(TypedDict):
    id: str
    source: str
    heading: str
    text: str
    truncated: bool


class SearchOutput(TypedDict):
    results: list[Hit]
    warning: str | None


class ReadOutput(TypedDict):
    source: str
    heading: str
    first_id: str
    last_id: str
    text: str
    truncated: bool


def create_server(retriever: Retriever) -> MCPServer:
    server = MCPServer("kaistudy", instructions=INSTRUCTIONS, log_level="WARNING")

    @server.tool()
    async def search(
        query: Annotated[str, Field(min_length=1, max_length=500, description="要查找的内容，用自然语言或关键词")],
        top_k: Annotated[int, Field(ge=1, le=20, description="返回的片段数")] = 5,
    ) -> SearchOutput:
        """在个人学习资料库中检索，返回最相关的原文片段和出处。"""
        found = await anyio.to_thread.run_sync(retriever.search, query, top_k)
        return {
            "results": [
                {
                    "id": chunk.id,
                    "source": chunk.doc,
                    "heading": chunk.heading,
                    "text": chunk.text[:EXCERPT_CHARS],
                    "truncated": len(chunk.text) > EXCERPT_CHARS,
                }
                for chunk in found.chunks
            ],
            "warning": f"向量召回不可用，结果只来自关键词匹配：{found.degraded}"
            if found.degraded
            else None,
        }

    @server.tool()
    async def read(
        id: Annotated[str, Field(description="search 返回的片段 id")],
        before: Annotated[int, Field(ge=0, le=5, description="向前多读几个片段")] = 1,
        after: Annotated[int, Field(ge=0, le=5, description="向后多读几个片段")] = 1,
    ) -> ReadOutput:
        """读取某个片段及其前后的原文。"""
        try:
            chunks = retriever.read(id, before, after)
        except KeyError:
            raise ToolError(f"没有这个片段：{id}。请使用 search 返回的 id。") from None
        text = join_overlapping([chunk.text for chunk in chunks])
        center = next(chunk for chunk in chunks if chunk.id == id)
        return {
            "source": center.doc,
            "heading": center.heading,
            "first_id": chunks[0].id,
            "last_id": chunks[-1].id,
            "text": text[:READ_CHARS],
            "truncated": len(text) > READ_CHARS,
        }

    return server
