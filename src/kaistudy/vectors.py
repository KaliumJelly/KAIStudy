"""向量化（OpenAI 兼容接口）和向量库（Qdrant）。"""
from __future__ import annotations

import threading
import uuid
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor

from openai import OpenAI
from qdrant_client import QdrantClient, models

from kaistudy.config import Settings
from kaistudy.corpus import Chunk

MAX_EMBEDDING_CHARS = 3000


class Embedder:
    def __init__(self, settings: Settings):
        if not settings.embedding_api_key:
            raise RuntimeError("没有配置 EMBEDDING_API_KEY，请在 .env 中填写")
        self._settings = settings
        self._client = OpenAI(
            api_key=settings.embedding_api_key,
            base_url=settings.embedding_base_url,
            timeout=30,
            max_retries=5,
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        """texts 的条数不能超过 embedding_batch_size。"""
        response = self._client.embeddings.create(
            model=self._settings.embedding_model,
            input=[text[:MAX_EMBEDDING_CHARS] for text in texts],
            dimensions=self._settings.embedding_dimensions,
            encoding_format="float",
        )
        return [row.embedding for row in sorted(response.data, key=lambda row: row.index)]


class VectorStore:
    """只存向量和片段 id，正文以 chunks 目录为准。"""

    def __init__(self, settings: Settings, client: QdrantClient | None = None):
        self._collection = settings.collection
        self._dimensions = settings.embedding_dimensions
        # 本地模式不是线程安全的，用锁保护。
        self._lock = threading.Lock()
        if client is not None:
            self._client = client
        elif settings.qdrant_url:
            self._client = QdrantClient(url=settings.qdrant_url)
        else:
            settings.index_dir.mkdir(parents=True, exist_ok=True)
            self._client = QdrantClient(
                path=str(settings.index_dir), force_disable_check_same_thread=True
            )

    def close(self) -> None:
        self._client.close()

    def count(self) -> int:
        with self._lock:
            if not self._client.collection_exists(self._collection):
                return 0
            return self._client.count(self._collection).count

    def search(self, vector: list[float], limit: int) -> list[str]:
        with self._lock:
            points = self._client.query_points(
                self._collection, query=vector, limit=limit, with_payload=True
            ).points
        return [point.payload["chunk_id"] for point in points]

    def sync(
        self,
        chunks: list[Chunk],
        embed: Callable[[list[str]], list[list[float]]],
        batch_size: int,
        on_progress: Callable[[int, int], None] = lambda done, total: None,
    ) -> dict[str, int]:
        """让向量库与 chunks 一致：只为新增或改动的片段计算向量，并删除过期的。

        点 id 由片段 id 和正文算出，所以中断后重新运行会从断点继续。
        """
        if not self._client.collection_exists(self._collection):
            self._client.create_collection(
                self._collection,
                vectors_config=models.VectorParams(
                    size=self._dimensions, distance=models.Distance.COSINE
                ),
            )
        wanted = {_point_id(chunk): chunk for chunk in chunks}
        existing = set(self._existing_ids())
        stale = list(existing - wanted.keys())
        missing = [(pid, chunk) for pid, chunk in wanted.items() if pid not in existing]

        if stale:
            self._client.delete(self._collection, models.PointIdsList(points=stale))

        batches = [missing[i : i + batch_size] for i in range(0, len(missing), batch_size)]
        done = 0
        with ThreadPoolExecutor(max_workers=4) as pool:
            vectors = pool.map(lambda batch: embed([chunk.text for _, chunk in batch]), batches)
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

    def _existing_ids(self) -> Iterator[str]:
        offset = None
        while True:
            points, offset = self._client.scroll(
                self._collection, limit=1000, offset=offset, with_payload=False
            )
            yield from (str(point.id) for point in points)
            if offset is None:
                return


def _point_id(chunk: Chunk) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{chunk.id}:{chunk.text_hash}"))
