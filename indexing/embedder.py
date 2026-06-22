"""基于 Qdrant 的向量入库脚本。"""
import os
import json
from pathlib import Path
from rag import vector_store as qdrant_backend


def main():
    API_KEY_PATH = os.getenv("GLM_API_KEY_PATH", "GLM_API.txt")
    JSONL_DATA_DIR = os.getenv("RAG_JSONL_DATA_DIR", "./Data2/chunk2")
    PERSIST_DIRECTORY = os.getenv("RAG_PERSIST_DIRECTORY", "./storage2/vector_index2")
    EMBEDDING_MODEL = "embedding-3"
    COLLECTION_NAME = qdrant_backend.DEFAULT_COLLECTION_NAME

    print("正在同步 JSONL chunks 到 Qdrant 向量数据库...")
    print(f"API Key: {API_KEY_PATH}")
    print(f"Chunk 目录: {JSONL_DATA_DIR}")
    print(f"Qdrant 本地库目录: {PERSIST_DIRECTORY}")
    print(f"Collection: {COLLECTION_NAME}")

    try:
        summary = qdrant_backend.sync_collection_from_jsonl(
            api_key_path=API_KEY_PATH,
            jsonl_data_dir=JSONL_DATA_DIR,
            persist_directory=PERSIST_DIRECTORY,
            embedding_model=EMBEDDING_MODEL,
            collection_name=COLLECTION_NAME,
            recreate=False,
            batch_size=8,
        )
    except Exception as exc:
        print(f"❌ Qdrant 入库失败: {exc}")
        print("如果提示缺少依赖，请执行：pip install qdrant-client")
        return

    print("\n" + "=" * 50)
    print("Qdrant 同步完成")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if summary.get("failed_files"):
        print("\n⚠️ 存在失败文件，请根据上面的 failed_files 检查。")


if __name__ == "__main__":
    main()
