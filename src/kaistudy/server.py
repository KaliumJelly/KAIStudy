"""MCP 服务：search 找片段，read 读上下文。回答由调用方的 Agent 完成。

以 admin_ 开头的工具用来添加和删除资料，由客户端程序在用户要求时调用。它们不会出现在工具列表里，模型看不到。
"""
from __future__ import annotations

import base64
import json
from collections.abc import Callable
from typing import Annotated, Any

import anyio.to_thread
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field
from typing_extensions import TypedDict  # Python 3.12 之前 pydantic 不支持 typing.TypedDict

from kaistudy.convert import Rejected
from kaistudy.library import Library
from kaistudy.retriever import Retriever

INSTRUCTIONS = """\
检索用户的个人学习资料库，内容是机器学习、深度学习、大模型和 PyTorch 的书籍、教程与论文。
先用 search 找到相关片段；需要上下文时，用 read 读取它前后的原文。
引用资料时请注明 source 和 heading。"""


class Hit(TypedDict):
    id: str
    source: str
    heading: str
    text: str


class SearchOutput(TypedDict):
    results: list[Hit]
    warning: str | None


class ReadOutput(TypedDict):
    source: str
    heading: str
    first_id: str
    last_id: str
    text: str


ADMIN = "admin_"


class _Server(MCPServer):
    async def list_tools(self) -> list[Any]:
        return [tool for tool in await super().list_tools() if not tool.name.startswith(ADMIN)]


def create_server(retriever: Retriever | None = None, library: Library | None = None) -> MCPServer:
    """给了 library 就用它现在的检索，还能添加和删除资料。"""
    server = _Server("kaistudy", instructions=INSTRUCTIONS, log_level="WARNING")

    def current() -> Retriever:
        return library.retriever if library else retriever

    @server.tool()
    async def search(
        query: Annotated[str, Field(min_length=1, max_length=500, description="要查找的内容，用自然语言或关键词")],
        top_k: Annotated[int, Field(ge=1, le=20, description="返回的片段数")] = 5,
    ) -> SearchOutput:
        """在个人学习资料库中检索，返回最相关的原文片段和出处。"""
        found = await anyio.to_thread.run_sync(current().search, query, top_k)
        return {
            "results": [
                {
                    "id": chunk.id,
                    "source": chunk.doc,
                    "heading": chunk.heading,
                    "text": chunk.text,
                }
                for chunk in found.chunks
            ],
            "warning": found.warning,
        }

    @server.tool()
    async def read(
        id: Annotated[str, Field(description="search 返回的片段 id")],
        before: Annotated[int, Field(ge=0, le=5, description="向前多读几个片段")] = 1,
        after: Annotated[int, Field(ge=0, le=5, description="向后多读几个片段")] = 1,
    ) -> ReadOutput:
        """读取某个片段及其前后的原文。"""
        try:
            chunks = current().read(id, before, after)
        except KeyError:
            raise ToolError(f"没有这个片段：{id}。请使用 search 返回的 id。") from None
        center = next(chunk for chunk in chunks if chunk.id == id)
        return {
            "source": center.doc,
            "heading": center.heading,
            "first_id": chunks[0].id,
            "last_id": chunks[-1].id,
            "text": "\n\n".join(chunk.text for chunk in chunks),
        }

    if library:
        _add_admin_tools(server, library)
    return server


def _add_admin_tools(server: MCPServer, library: Library) -> None:
    async def run(action: Callable[..., Any], *args: Any) -> str:
        try:
            return json.dumps(await anyio.to_thread.run_sync(action, *args), ensure_ascii=False)
        except Rejected as exc:
            raise ToolError(str(exc)) from None

    @server.tool(structured_output=False)
    async def admin_upload(upload: str, offset: int, data: str) -> str:
        """收下文件的一段，data 是 base64。"""
        return await run(library.receive, upload, offset, base64.b64decode(data))

    @server.tool(structured_output=False)
    async def admin_add(upload: str, name: str, sha256: str) -> str:
        """文件传完了，开始处理。"""
        return await run(library.add, upload, name, sha256)

    @server.tool(structured_output=False)
    async def admin_overview() -> str:
        """上传的资料和处理进度。"""
        return await run(library.overview)

    @server.tool(structured_output=False)
    async def admin_remove(name: str) -> str:
        """删除一份上传的资料。"""
        return await run(library.remove, name)
