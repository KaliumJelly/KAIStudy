"""向量化（OpenAI 兼容接口）和向量库（Qdrant）。"""
from __future__ import annotations

import time
import uuid
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from openai import OpenAI
from qdrant_client import QdrantClient, models

from kaistudy.config import Settings
from kaistudy.corpus import Chunk


class Embedder:
    """默认的超时和重试次数用于检索，接口卡住时约 10 秒放弃；建索引可以等更久。"""

    def __init__(self, settings: Settings, timeout: float = 5, max_retries: int = 1):
        if not settings.embedding_api_key:
            raise RuntimeError("没有找到环境变量 Qwen_API（阿里云百炼的 API Key）")
        self._settings = settings
        self._client = OpenAI(
            api_key=settings.embedding_api_key,
            base_url=settings.embedding_base_url,
            timeout=timeout,
            max_retries=max_retries,
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        """texts 的条数不能超过 embedding_batch_size。"""
        response = self._client.embeddings.create(
            model=self._settings.embedding_model,
            input=texts,
            dimensions=self._settings.embedding_dimensions,
            encoding_format="float",
        )
        return [row.embedding for row in sorted(response.data, key=lambda row: row.index)]


class VectorIndex:
    """读进内存的全部向量。片段只有一万左右，直接逐个比较只要几毫秒。"""

    def __init__(self, ids: list[str], vectors: list[list[float]]):
        self._ids = ids
        matrix = np.asarray(vectors, dtype=np.float32)
        self._matrix = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)

    def search(self, vector: list[float], limit: int) -> list[str]:
        scores = self._matrix @ np.asarray(vector, dtype=np.float32)
        return [self._ids[i] for i in np.argsort(-scores, kind="stable")[:limit]]


class VectorStore:
    """只存向量和片段 id，正文以 chunks.jsonl 为准。"""

    def __init__(self, settings: Settings, client: QdrantClient | None = None):
        self._collection = settings.collection
        self._dimensions = settings.embedding_dimensions
        if client is not None:
            self._client = client
        elif settings.qdrant_url:
            self._client = QdrantClient(url=settings.qdrant_url)
        else:
            settings.index_dir.mkdir(parents=True, exist_ok=True)
            self._client = _open_local(str(settings.index_dir))

    def close(self) -> None:
        self._client.close()

    def count(self) -> int:
        if not self._client.collection_exists(self._collection):
            return 0
        return self._client.count(self._collection).count

    def load(self) -> VectorIndex:
        if self.count() == 0:
            raise RuntimeError("还没有向量索引，请先运行 kaistudy index")
        points = list(self._scroll(with_payload=True, with_vectors=True))
        return VectorIndex([p.payload["chunk_id"] for p in points], [p.vector for p in points])

    def sync(
        self,
        chunks: list[Chunk],
        embed: Callable[[list[str]], list[list[float]]],
        batch_size: int,
        on_progress: Callable[[int, int], None] = lambda done, total: None,
    ) -> dict[str, int]:
        """让向量库与 chunks 一致：只为新增或改动的片段计算向量，并删除过期的。

        点 id 由片段 id 和检索文本算出，所以中断后重新运行会从断点继续。
        """
        self._ensure_collection()
        wanted = {_point_id(chunk): chunk for chunk in chunks}
        existing = {str(point.id) for point in self._scroll(with_payload=False)}
        stale = list(existing - wanted.keys())
        missing = [(pid, chunk) for pid, chunk in wanted.items() if pid not in existing]

        if stale:
            self._client.delete(self._collection, models.PointIdsList(points=stale))

        batches = [missing[i : i + batch_size] for i in range(0, len(missing), batch_size)]
        done = 0
        with ThreadPoolExecutor(max_workers=10) as pool:
            vectors = pool.map(lambda batch: embed([chunk.search_text for _, chunk in batch]), batches)
            for batch, batch_vectors in zip(batches, vectors, strict=True):
                self._client.upsert(
                    self._collection,
                    [
                        models.PointStruct(id=pid, vector=vector, payload={"chunk_id": chunk.id})
                        for (pid, chunk), vector in zip(batch, batch_vectors, strict=True)
                    ],
                )
                done += len(batch)
                on_progress(done, len(missing))
        return {"added": len(missing), "deleted": len(stale), "total": len(wanted)}

    def add(self, chunks: list[Chunk], vectors: list[list[float]], batch_size: int = 256) -> None:
        """加上已经算好向量的片段，不动其他的。"""
        self._ensure_collection()
        points = [
            models.PointStruct(id=_point_id(chunk), vector=vector, payload={"chunk_id": chunk.id})
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        for at in range(0, len(points), batch_size):
            self._client.upsert(self._collection, points[at : at + batch_size])

    def remove(self, doc: str) -> None:
        """删掉一份资料的全部向量。"""
        if not self._client.collection_exists(self._collection):
            return
        found = [point.id for point in self._scroll(with_payload=True) if point.payload["chunk_id"].rpartition("#")[0] == doc]
        if found:
            self._client.delete(self._collection, models.PointIdsList(points=found))

    def _ensure_collection(self) -> None:
        if not self._client.collection_exists(self._collection):
            self._client.create_collection(
                self._collection,
                vectors_config=models.VectorParams(size=self._dimensions, distance=models.Distance.COSINE),
            )

    def _scroll(self, **options) -> Iterator[models.Record]:
        offset = None
        while True:
            points, offset = self._client.scroll(
                self._collection, limit=1000, offset=offset, **options
            )
            yield from points
            if offset is None:
                return


def _open_local(path: str) -> QdrantClient:
    """本地文件同一时间只能由一个进程打开。别的进程读完就会放开，所以稍等再试。"""
    deadline = time.monotonic() + 15
    while True:
        try:
            return QdrantClient(path=path, force_disable_check_same_thread=True)
        except RuntimeError as exc:
            if "already accessed" not in str(exc) or time.monotonic() > deadline:
                raise
            time.sleep(0.3)


def _point_id(chunk: Chunk) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{chunk.id}\n{chunk.search_text}"))
