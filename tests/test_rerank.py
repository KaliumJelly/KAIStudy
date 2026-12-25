import json

import httpx
import pytest

from kaistudy.rerank import Reranker


def _with_response(settings, handler):
    reranker = Reranker(settings)
    reranker._client = httpx.Client(transport=httpx.MockTransport(handler))
    return reranker


def test_chunks_are_ordered_by_score(settings, chunks):
    def handler(request):
        body = json.loads(request.content)
        assert body["documents"][0] == chunks[0].search_text
        scores = [{"index": 0, "relevance_score": 0.1}, {"index": 1, "relevance_score": 0.9}]
        return httpx.Response(200, json={"results": scores})

    assert _with_response(settings, handler).rerank("问题", chunks[:2]) == [chunks[1], chunks[0]]


def test_errors_include_the_reason(settings, chunks):
    reranker = _with_response(settings, lambda request: httpx.Response(400, text="文本过长"))
    with pytest.raises(RuntimeError, match="文本过长"):
        reranker.rerank("问题", chunks)
