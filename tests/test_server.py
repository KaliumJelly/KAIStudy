import asyncio

import pytest
from mcp import Client

from kaistudy.retriever import Retriever
from kaistudy.server import create_server


@pytest.fixture
def call(chunks):
    app = create_server(Retriever(chunks, lambda query, limit: ["LLM/transformer.md#1"]))

    def run(name, **arguments):
        async def go():
            async with Client(app) as client:
                return await client.call_tool(name, arguments)

        return asyncio.run(go())

    return run


def test_search_then_read(call):
    hit = call("search", query="多头注意力", top_k=1).structured_content["results"][0]
    assert hit["id"] == "LLM/transformer.md#1"
    assert hit["source"] == "LLM/transformer.md"

    page = call("read", id=hit["id"]).structured_content
    assert (page["first_id"], page["last_id"]) == ("LLM/transformer.md#0", "LLM/transformer.md#2")
    assert "位置编码" in page["text"]


def test_unknown_id_tells_the_agent_what_to_do(call):
    result = call("read", id="不存在#0")
    assert result.is_error
    assert "search" in result.content[0].text


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [("search", {"query": "x", "top_k": 999}), ("search", {"query": ""})],
)
def test_bad_input_returns_an_error(call, tool, arguments):
    assert call(tool, **arguments).is_error
