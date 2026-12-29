"""混合检索：BM25 和向量各召回一批，RRF 按名次融合，再用专门的模型重排。"""
from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from kaistudy.bm25 import BM25
from kaistudy.config import Settings
from kaistudy.corpus import Chunk, load_chunks
from kaistudy.rerank import Reranker
from kaistudy.vectors import Embedder, VectorStore

logger = logging.getLogger(__name__)

KEYWORD_CANDIDATES = 20
VECTOR_CANDIDATES = 40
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
    # 向量召回或重排不可用时的说明，此时结果仍可用，但质量会下降
    warning: str | None = None


class Retriever:
    def __init__(
        self,
        chunks: list[Chunk],
        vector_search: Callable[[str, int], list[str]],
        rerank: Callable[[str, list[Chunk]], list[Chunk]] = lambda query, chunks: chunks,
    ):
        self.chunks = chunks
        self._chunks = {chunk.id: chunk for chunk in chunks}
        self._ids = list(self._chunks)
        self._bm25 = BM25([chunk.search_text for chunk in chunks])
        self._vector_search = vector_search
        self._rerank = rerank

    def search(self, query: str, top_k: int) -> SearchResult:
        warnings = []
        routes = [self.keyword_search(query, KEYWORD_CANDIDATES)]
        try:
            routes.append(self.vector_search(query, VECTOR_CANDIDATES))
        except Exception as exc:
            warnings.append(f"向量召回不可用，只用了关键词召回：{exc}")

        # 两路的候选全部交给重排，由它决定取舍。
        chunks = self.to_chunks(rrf(routes))
        try:
            chunks = self._rerank(query, chunks)
        except Exception as exc:
            warnings.append(f"重排不可用，结果按融合名次排序：{exc}")

        for warning in warnings:
            logger.warning(warning)
        return SearchResult(chunks[:top_k], "；".join(warnings) or None)

    def keyword_search(self, query: str, limit: int) -> list[str]:
        return [self._ids[i] for i in self._bm25.search(query, limit)]

    def vector_search(self, query: str, limit: int) -> list[str]:
        return self._vector_search(query, limit)

    def to_chunks(self, ids: list[str]) -> list[Chunk]:
        """按 id 取片段，并去掉正文相同的重复项。"""
        unique: dict[str, Chunk] = {}
        for chunk_id in ids:
            chunk = self._chunks.get(chunk_id)
            if chunk is not None:
                unique.setdefault(chunk.text_hash, chunk)
        return list(unique.values())

    def read(self, chunk_id: str, before: int, after: int) -> list[Chunk]:
        """返回指定片段及其前后片段，按原文顺序。"""
        if chunk_id not in self._chunks:
            raise KeyError(chunk_id)
        center = self._chunks[chunk_id]
        wanted = range(center.index - before, center.index + after + 1)
        ids = (f"{center.doc}#{index}" for index in wanted)
        return [self._chunks[i] for i in ids if i in self._chunks]


def build_retriever(settings: Settings) -> Retriever:
    """向量库或 API Key 不可用时抛出异常。"""
    chunks = load_chunks(settings.chunks_file)
    embedder = Embedder(settings)
    store = VectorStore(settings)
    try:
        index = store.load()
    finally:
        store.close()  # 向量已在内存里，放开文件给其他进程用
    return Retriever(
        chunks,
        lambda query, limit: index.search(embedder.embed([query])[0], limit),
        Reranker(settings).rerank,
    )


def open_retriever(settings: Settings) -> Retriever:
    """向量库或 API Key 不可用时仍能打开，检索会退回 BM25 并说明原因。还没有资料时也能打开，之后再添加。"""
    try:
        return build_retriever(settings)
    except Exception as exc:
        reason = str(exc)
        logger.warning("向量召回不可用：%s", reason)

        def unavailable(query: str, limit: int) -> list[str]:
            raise RuntimeError(reason)

        chunks = load_chunks(settings.chunks_file) if settings.chunks_file.exists() else []
        return Retriever(chunks, unavailable)
