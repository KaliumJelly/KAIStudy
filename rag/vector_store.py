"""Qdrant 向量数据库后端。"""
from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    from qdrant_client import QdrantClient, models
except Exception as exc:  # pragma: no cover - 用户环境缺依赖时给出清晰提示
    QdrantClient = None  # type: ignore
    models = None  # type: ignore
    _QDRANT_IMPORT_ERROR = exc
else:
    _QDRANT_IMPORT_ERROR = None

from zhipuai import ZhipuAI as NativeZhipuAI

from . import core

DEFAULT_COLLECTION_NAME = "kaistudy_chunks"
STATE_FILENAME = "qdrant_embedder_state.json"


def require_qdrant() -> None:
    if QdrantClient is None or models is None:
        raise ImportError(
            "缺少 qdrant-client 依赖。请先执行：pip install qdrant-client\n"
            f"原始导入错误：{_QDRANT_IMPORT_ERROR}"
        )


def stable_point_id(raw: Any) -> str:
    """Qdrant 字符串 ID 推荐使用 UUID；用 uuid5 保证同一 chunk 多次入库 ID 稳定。"""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, str(raw)))


def sha1_text(text: str) -> str:
    return hashlib.sha1(str(text or "").encode("utf-8")).hexdigest()


def sha1_file(file_path: Path) -> str:
    h = hashlib.sha1()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_api_key(key_path: str) -> str:
    with open(key_path, "r", encoding="utf-8") as f:
        return f.read().strip()


def atomic_write_json(file_path: str | Path, data: Dict[str, Any]) -> None:
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = file_path.with_suffix(file_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_path, file_path)


def load_state(state_file: str | Path) -> Dict[str, Any]:
    state_file = Path(state_file)
    if state_file.exists():
        try:
            data = json.loads(state_file.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("files"), dict):
                return data
        except Exception:
            pass
    return {"version": 2, "backend": "qdrant", "collection": DEFAULT_COLLECTION_NAME, "files": {}}


def normalize_payload_value(value: Any, max_text_chars: int = 200000) -> Any:
    """Qdrant payload 需要 JSON-like 数据；清理不可序列化对象，并限制超大文本。"""
    if value is None or isinstance(value, (bool, int, float, str)):
        if isinstance(value, str) and len(value) > max_text_chars:
            return value[:max_text_chars]
        return value
    if isinstance(value, dict):
        return {str(k): normalize_payload_value(v, max_text_chars=max_text_chars) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [normalize_payload_value(x, max_text_chars=max_text_chars) for x in value]
    return str(value)


def load_chunks_from_jsonl(jsonl_path: Path) -> List[Dict[str, Any]]:
    chunks: List[Dict[str, Any]] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            data = json.loads(line)
            text = str(data.get("text", "")).strip()
            if not text:
                continue
            metadata = dict(data.get("metadata", {}) or {})
            chunk_id = data.get("chunk_id") or metadata.get("_chunk_id") or f"{jsonl_path.stem}:{line_no}"
            source = metadata.get("source") or data.get("source") or jsonl_path.name
            raw_id = f"{jsonl_path.resolve()}::{chunk_id}::{line_no}::{sha1_text(text)}"
            point_id = stable_point_id(raw_id)
            record = {
                "id": point_id,
                "chunk_id": str(chunk_id),
                "text": text,
                "text_hash": core.text_hash(text),
                "source": source,
                "metadata": metadata,
                "_source_jsonl": str(jsonl_path.resolve()),
                "_source_line_no": line_no,
            }
            record["search_text"] = f"{text}\n{core.metadata_blob(record)}".strip()
            chunks.append(record)
    return chunks


def qdrant_storage_path(persist_directory: str) -> Path:
    """Qdrant 实际数据目录。"""
    return Path(persist_directory) / "qdrant_local"


def make_qdrant_client(persist_directory: str) -> Any:
    """使用 Qdrant 本地持久化模式；不改变外部传入的 persist_directory 配置。"""
    require_qdrant()
    Path(persist_directory).mkdir(parents=True, exist_ok=True)
    db_path = qdrant_storage_path(persist_directory)
    db_path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(db_path))


def collection_exists(client: Any, collection_name: str) -> bool:
    try:
        return bool(client.collection_exists(collection_name=collection_name))
    except Exception:
        try:
            client.get_collection(collection_name=collection_name)
            return True
        except Exception:
            return False


def ensure_collection(client: Any, collection_name: str, vector_size: int, recreate: bool = False) -> None:
    require_qdrant()
    if recreate and collection_exists(client, collection_name):
        client.delete_collection(collection_name=collection_name)

    if collection_exists(client, collection_name):
        return

    # on_disk=True 能减少大库重启时的内存压力；旧版 qdrant-client 不支持时自动回退。
    try:
        vectors_config = models.VectorParams(
            size=vector_size,
            distance=models.Distance.COSINE,
            on_disk=True,
        )
    except TypeError:
        vectors_config = models.VectorParams(size=vector_size, distance=models.Distance.COSINE)

    client.create_collection(collection_name=collection_name, vectors_config=vectors_config)

    # 给常用字段建 payload index，方便后续按文件/来源过滤和删除；失败不影响主流程。
    for field_name in ("chunk_id", "source", "_source_jsonl", "text_hash"):
        try:
            client.create_payload_index(
                collection_name=collection_name,
                field_name=field_name,
                field_schema=models.PayloadSchemaType.KEYWORD,
            )
        except Exception:
            pass


def count_points(client: Any, collection_name: str) -> int:
    if not collection_exists(client, collection_name):
        return 0
    try:
        return int(client.count(collection_name=collection_name, exact=True).count)
    except Exception:
        return 0



def get_collection_vector_size(client: Any, collection_name: str) -> Optional[int]:
    """读取现有 collection 向量维度；读取失败时返回 None，不阻断主流程。"""
    if not collection_exists(client, collection_name):
        return None
    try:
        info = client.get_collection(collection_name=collection_name)
        vectors = info.config.params.vectors
        if hasattr(vectors, "size"):
            return int(vectors.size)
        if isinstance(vectors, dict) and vectors:
            first = next(iter(vectors.values()))
            return int(getattr(first, "size", 0) or 0) or None
    except Exception:
        return None
    return None


def sanitize_embedding_input(text: Any, max_chars: int = 3000) -> str:
    text = str(text or "").replace("\x00", " ")
    text = text.replace("\u200b", "").replace("\ufeff", "")
    text = " ".join(text.split())
    return text[:max_chars] if max_chars and len(text) > max_chars else text


def embed_texts(
    client: NativeZhipuAI,
    model: str,
    texts: Sequence[str],
    batch_size: int = 16,
    max_chars: int = 3000,
) -> List[List[float]]:
    """稳健 embedding：批量失败时自动单条降级并进一步截断。"""
    def _embed_batch(batch_texts: List[str]) -> List[List[float]]:
        resp = client.embeddings.create(model=model, input=batch_texts)
        data = sorted(resp.data, key=lambda x: getattr(x, "index", 0))
        out = []
        for row in data:
            emb = getattr(row, "embedding", None)
            if not emb:
                raise RuntimeError("embedding API 返回空向量")
            out.append([float(v) for v in emb])
        if len(out) != len(batch_texts):
            raise RuntimeError(f"embedding 返回数量不匹配：期望 {len(batch_texts)}，实际 {len(out)}")
        return out

    def _embed_one(raw_text: str) -> List[float]:
        last_error: Optional[Exception] = None
        for limit in (max_chars, 2000, 1200, 600):
            cleaned = sanitize_embedding_input(raw_text, max_chars=limit)
            if not cleaned:
                continue
            try:
                resp = client.embeddings.create(model=model, input=cleaned)
                emb = getattr(resp.data[0], "embedding", None)
                if not emb:
                    raise RuntimeError("embedding API 返回空向量")
                return [float(v) for v in emb]
            except Exception as exc:
                last_error = exc
                time.sleep(0.2)
        raise RuntimeError(f"单条 embedding 失败，已尝试截断降级。最后错误：{last_error}")

    embeddings: List[List[float]] = []
    for start in range(0, len(texts), batch_size):
        raw_batch = list(texts[start:start + batch_size])
        batch = [sanitize_embedding_input(x, max_chars=max_chars) for x in raw_batch]
        try:
            embeddings.extend(_embed_batch(batch))
            continue
        except Exception:
            # 常见 400/1210 参数错误可能由单条异常文本触发；拆单条重试。
            for raw_text in raw_batch:
                embeddings.append(_embed_one(raw_text))
    return embeddings

def build_payload(record: Dict[str, Any]) -> Dict[str, Any]:
    return normalize_payload_value({
        "chunk_id": record.get("chunk_id"),
        "text": record.get("text"),
        "text_hash": record.get("text_hash"),
        "source": record.get("source"),
        "metadata": record.get("metadata", {}),
        "search_text": record.get("search_text"),
        "_source_jsonl": record.get("_source_jsonl"),
        "_source_line_no": record.get("_source_line_no"),
    })


def upsert_records(
    qdrant_client: Any,
    collection_name: str,
    records: Sequence[Dict[str, Any]],
    vectors: Sequence[Sequence[float]],
    batch_size: int = 64,
) -> List[str]:
    require_qdrant()
    ids: List[str] = []
    for start in range(0, len(records), batch_size):
        batch_records = list(records[start:start + batch_size])
        batch_vectors = list(vectors[start:start + batch_size])
        points = []
        for rec, vec in zip(batch_records, batch_vectors):
            point_id = str(rec["id"])
            points.append(models.PointStruct(id=point_id, vector=list(vec), payload=build_payload(rec)))
            ids.append(point_id)
        if points:
            qdrant_client.upsert(collection_name=collection_name, points=points, wait=True)
    return ids


def delete_points_by_ids(qdrant_client: Any, collection_name: str, point_ids: Sequence[str]) -> None:
    if not point_ids or not collection_exists(qdrant_client, collection_name):
        return
    require_qdrant()
    for start in range(0, len(point_ids), 256):
        batch = list(point_ids[start:start + 256])
        qdrant_client.delete(
            collection_name=collection_name,
            points_selector=models.PointIdsList(points=batch),
            wait=True,
        )


def delete_by_source_jsonl(qdrant_client: Any, collection_name: str, source_jsonl: str) -> None:
    if not source_jsonl or not collection_exists(qdrant_client, collection_name):
        return
    require_qdrant()
    flt = models.Filter(
        must=[models.FieldCondition(key="_source_jsonl", match=models.MatchValue(value=str(Path(source_jsonl).resolve())))]
    )
    qdrant_client.delete(
        collection_name=collection_name,
        points_selector=models.FilterSelector(filter=flt),
        wait=True,
    )


def payload_to_item(point: Any, rank: int, route: str = "qdrant_dense") -> Dict[str, Any]:
    payload = getattr(point, "payload", None) or {}
    text = str(payload.get("text", "") or "")
    metadata = payload.get("metadata", {}) or {}
    source = payload.get("source") or metadata.get("source") or metadata.get("file_path")
    chunk_id = payload.get("chunk_id") or metadata.get("chunk_id") or metadata.get("_chunk_id")
    score = float(getattr(point, "score", 0.0) or 0.0)
    return {
        "text": text,
        "text_hash": payload.get("text_hash") or core.text_hash(text),
        "source": source,
        "chunk_id": chunk_id,
        "metadata": metadata,
        "dense_score": score,
        "rank": rank,
        "retrieval_type": route,
        "point_id": str(getattr(point, "id", "")),
    }


class QdrantDenseRetriever:
    """供 rag_core.multi_route_retrieve 调用的 dense retriever。"""

    def __init__(self, qdrant_client: Any, collection_name: str, embed_client: NativeZhipuAI, embedding_model: str):
        self.client = qdrant_client
        self.collection_name = collection_name
        self.embed_client = embed_client
        self.embedding_model = embedding_model

    def retrieve(self, query: str, top_k: int = 8, route: str = "qdrant_dense") -> List[Dict[str, Any]]:
        if count_points(self.client, self.collection_name) <= 0:
            return []
        q_emb = embed_texts(self.embed_client, self.embedding_model, [query], batch_size=1)[0]
        try:
            response = self.client.query_points(
                collection_name=self.collection_name,
                query=q_emb,
                limit=top_k,
                with_payload=True,
                with_vectors=False,
            )
            points = getattr(response, "points", response)
        except Exception:
            # 兼容旧 qdrant-client。
            points = self.client.search(
                collection_name=self.collection_name,
                query_vector=q_emb,
                limit=top_k,
                with_payload=True,
                with_vectors=False,
            )
        return [payload_to_item(p, rank=i + 1, route=route) for i, p in enumerate(points)]


def sync_collection_from_jsonl(
    api_key_path: str,
    jsonl_data_dir: str,
    persist_directory: str,
    embedding_model: str,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    recreate: bool = False,
    batch_size: int = 32,
) -> Dict[str, Any]:
    """把 JSONL chunk 目录同步到 Qdrant。
    - 新文件：仅新增该文件 chunks。
    - 修改文件：删除该文件旧 points 后重新 upsert。
    - 删除文件：按 state 记录删除对应 points。
    """
    api_key = load_api_key(api_key_path)
    embed_client = NativeZhipuAI(api_key=api_key)
    qclient = make_qdrant_client(persist_directory)
    state_file = Path(persist_directory) / STATE_FILENAME
    state = load_state(state_file)
    state["backend"] = "qdrant"
    state["collection"] = collection_name
    files_state: Dict[str, Any] = state.setdefault("files", {})

    if recreate and collection_exists(qclient, collection_name):
        qclient.delete_collection(collection_name=collection_name)
        files_state.clear()

    jsonl_files = sorted(Path(jsonl_data_dir).glob("**/*.jsonl"))
    current_paths = {str(p.resolve()) for p in jsonl_files}
    deleted_files = [path for path in list(files_state.keys()) if path not in current_paths]

    deleted_points = 0
    for old_path in deleted_files:
        old_state = files_state.get(old_path, {}) or {}
        old_ids = old_state.get("point_ids", []) or []
        delete_points_by_ids(qclient, collection_name, old_ids)
        if old_ids:
            deleted_points += len(old_ids)
        else:
            delete_by_source_jsonl(qclient, collection_name, old_path)
        files_state.pop(old_path, None)

    processed_files = 0
    skipped_files = 0
    upserted_points = 0
    failed_files: List[Dict[str, Any]] = []
    vector_size: Optional[int] = None

    for idx, file_path in enumerate(jsonl_files, 1):
        full_path = str(file_path.resolve())
        try:
            file_hash = sha1_file(file_path)
            old_state = files_state.get(full_path)
            if old_state and old_state.get("status") == "done" and old_state.get("file_hash") == file_hash and collection_exists(qclient, collection_name):
                skipped_files += 1
                continue

            records = load_chunks_from_jsonl(file_path)
            # 文件被修改时，先删除旧 points，再重新写入。
            if old_state:
                delete_points_by_ids(qclient, collection_name, old_state.get("point_ids", []) or [])
                if not old_state.get("point_ids"):
                    delete_by_source_jsonl(qclient, collection_name, full_path)

            if not records:
                files_state[full_path] = {"status": "done", "file_hash": file_hash, "doc_count": 0, "point_ids": []}
                atomic_write_json(state_file, state)
                skipped_files += 1
                continue

            vectors = embed_texts(embed_client, embedding_model, [r["text"] for r in records], batch_size=batch_size)
            current_vector_size = len(vectors[0])
            existing_vector_size = get_collection_vector_size(qclient, collection_name)
            if existing_vector_size and existing_vector_size != current_vector_size:
                raise RuntimeError(
                    f"Qdrant collection 向量维度不一致：现有 {existing_vector_size}，当前模型输出 {current_vector_size}。"
                    "请确认 embedding_model 是否变化；如确实换模型，需要备份后重建 collection。"
                )
            if vector_size is None:
                vector_size = current_vector_size
                ensure_collection(qclient, collection_name, vector_size=vector_size, recreate=False)
            elif not collection_exists(qclient, collection_name):
                ensure_collection(qclient, collection_name, vector_size=vector_size, recreate=False)

            point_ids = upsert_records(qclient, collection_name, records, vectors, batch_size=64)
            files_state[full_path] = {
                "status": "done",
                "file_hash": file_hash,
                "doc_count": len(records),
                "point_ids": point_ids,
                "updated_at": time.time(),
            }
            atomic_write_json(state_file, state)
            processed_files += 1
            upserted_points += len(point_ids)
        except Exception as exc:
            failed_files.append({"file": str(file_path), "error": str(exc)})
            files_state[full_path] = {"status": "failed", "error": str(exc), "updated_at": time.time()}
            atomic_write_json(state_file, state)

    # 若没有任何新文件但 collection 还不存在，尝试用第一个文件建立 collection；主要用于 state 存在但数据库目录被删的情况。
    if not collection_exists(qclient, collection_name) and jsonl_files:
        first_records = load_chunks_from_jsonl(jsonl_files[0])
        if first_records:
            vectors = embed_texts(embed_client, embedding_model, [first_records[0]["text"]], batch_size=1)
            ensure_collection(qclient, collection_name, vector_size=len(vectors[0]), recreate=False)

    total_points = count_points(qclient, collection_name)
    atomic_write_json(state_file, state)
    try:
        qclient.close()
    except Exception:
        pass
    return {
        "backend": "qdrant",
        "collection": collection_name,
        "processed_files": processed_files,
        "skipped_files": skipped_files,
        "deleted_files": len(deleted_files),
        "deleted_points": deleted_points,
        "upserted_points": upserted_points,
        "failed_files": failed_files,
        "total_points": total_points,
        "state_file": str(state_file),
    }


def open_dense_retriever(
    api_key_path: str,
    persist_directory: str,
    embedding_model: str,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> Tuple[NativeZhipuAI, Any, QdrantDenseRetriever, Dict[str, Any]]:
    api_key = load_api_key(api_key_path)
    embed_client = NativeZhipuAI(api_key=api_key)
    qclient = make_qdrant_client(persist_directory)
    retriever = QdrantDenseRetriever(qclient, collection_name, embed_client, embedding_model)
    status = {
        "backend": "qdrant",
        "collection": collection_name,
        "path": str(qdrant_storage_path(persist_directory).resolve()),
        "persist_directory": str(Path(persist_directory).resolve()),
        "point_count": count_points(qclient, collection_name),
        "collection_exists": collection_exists(qclient, collection_name),
    }
    return embed_client, qclient, retriever, status
