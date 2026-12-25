"""重排：用专门的模型给候选片段重新打分。"""
from __future__ import annotations

import httpx

from kaistudy.config import Settings
from kaistudy.corpus import Chunk

INSTRUCT = "Given a question, retrieve passages that answer the question."


class Reranker:
    def __init__(self, settings: Settings):
        if not settings.embedding_api_key:
            raise RuntimeError("没有找到环境变量 Qwen_API（阿里云百炼的 API Key）")
        self._model = settings.rerank_model
        self._url = settings.rerank_url
        self._client = httpx.Client(
            headers={"Authorization": f"Bearer {settings.embedding_api_key}"},
            timeout=30,
            transport=httpx.HTTPTransport(retries=3),
        )

    def rerank(self, query: str, chunks: list[Chunk]) -> list[Chunk]:
        if not chunks:
            return []
        response = self._client.post(
            self._url,
            json={
                "model": self._model,
                "query": query,
                "documents": [chunk.search_text for chunk in chunks],
                "instruct": INSTRUCT,
            },
        )
        if response.is_error:
            raise RuntimeError(f"重排失败 {response.status_code}：{response.text[:300]}")
        results = sorted(response.json()["results"], key=lambda r: r["relevance_score"], reverse=True)
        return [chunks[result["index"]] for result in results]
