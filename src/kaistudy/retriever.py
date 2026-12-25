"""混合检索：BM25 和向量各召回一批，用 RRF 按名次融合。"""
from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from kaistudy.bm25 import BM25, searchable_text
from kaistudy.config import Settings
from kaistudy.corpus import Chunk, load_chunks
from kaistudy.vectors import Embedder, VectorStore

logger = logging.getLogger(__name__)

CANDIDATES = 20
RRF_K = 60


def rrf(rankings: Iterable[list[str]]) -> list[str]:
    """标准 RRF：score = Σ 1 / (60 + 名次)。只看名次，不混合不可比的分数。"""
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, key in enumerate(ranking, 1):
            scores[key] += 1 / (RRF_K + rank)
    return sorted(scores, key=scores.__getitem__, reverse=True)


@dataclass(frozen=True)
class SearchResult:
    chunks: list[Chunk]
    # 向量召回不可用时为原因，此时结果只来自 BM25
    degraded: str | None = None


class Retriever:
    def __init__(
        self,
        chunks: list[Chunk],
        vector_search: Callable[[str, int], list[str]],
    ):
        self._chunks = {chunk.id: chunk for chunk in chunks}
        self._ids = list(self._chunks)
        self._bm25 = BM25([searchable_text(chunk) for chunk in chunks])
        self._vector_search = vector_search

    def search(self, query: str, top_k: int) -> SearchResult:
        keyword = self.keyword_search(query, CANDIDATES)
        try:
            vector = self.vector_search(query, CANDIDATES)
        except Exception as exc:
            logger.warning("向量召回失败，本次只用 BM25：%s", exc)
            return SearchResult(self.to_chunks(keyword, top_k), degraded=str(exc))
        return SearchResult(self.to_chunks(rrf([keyword, vector]), top_k))

    def keyword_search(self, query: str, limit: int) -> list[str]:
        return [self._ids[i] for i in self._bm25.search(query, limit)]

    def vector_search(self, query: str, limit: int) -> list[str]:
        return self._vector_search(query, limit)

    def to_chunks(self, ids: list[str], limit: int) -> list[Chunk]:
        """按 id 取片段，并去掉正文相同的重复项。"""
        unique: dict[str, Chunk] = {}
        for chunk_id in ids:
            chunk = self._chunks.get(chunk_id)
            if chunk is not None:
                unique.setdefault(chunk.text_hash, chunk)
        return list(unique.values())[:limit]

    def read(self, chunk_id: str, before: int, after: int) -> list[Chunk]:
        """返回指定片段及其前后片段，按原文顺序。"""
        if chunk_id not in self._chunks:
            raise KeyError(chunk_id)
        center = self._chunks[chunk_id]
        wanted = range(center.index - before, center.index + after + 1)
        ids = (f"{center.doc}#{index}" for index in wanted)
        return [self._chunks[i] for i in ids if i in self._chunks]


def open_retriever(settings: Settings) -> Retriever:
    """向量库或 API Key 不可用时仍能打开，检索会退回 BM25 并说明原因。"""
    chunks = load_chunks(settings.chunks_dir)
    try:
        embedder = Embedder(settings)
        store = VectorStore(settings)
        if store.count() == 0:
            raise RuntimeError("还没有向量索引，请先运行 kaistudy index")
    except Exception as exc:
        reason = str(exc)
        logger.warning("向量召回不可用：%s", reason)

        def unavailable(query: str, limit: int) -> list[str]:
            raise RuntimeError(reason)

        return Retriever(chunks, unavailable)

    return Retriever(
        chunks, lambda query, limit: store.search(embedder.embed([query])[0], limit)
    )


def join_overlapping(texts: list[str], max_overlap: int = 200) -> str:
    """拼接相邻片段，去掉分块时留下的重叠部分。"""
    joined = texts[0]
    for text in texts[1:]:
        for size in range(min(max_overlap, len(joined), len(text)), 19, -1):
            if joined.endswith(text[:size]):
                joined += text[size:]
                break
        else:
            joined += "\n\n" + text
    return joined
