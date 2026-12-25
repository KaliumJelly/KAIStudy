"""所有配置都从环境变量读取；项目根目录有 .env 时会自动加载，但不覆盖系统环境变量。"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    data_dir: Path = PROJECT_ROOT / "data"
    embedding_api_key: str = field(default="", repr=False)
    embedding_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    embedding_model: str = "text-embedding-v4"
    embedding_dimensions: int = 1024
    embedding_batch_size: int = 10
    rerank_model: str = "qwen3-rerank"
    rerank_url: str = "https://dashscope.aliyuncs.com/compatible-api/v1/reranks"
    qdrant_url: str = ""

    @property
    def chunks_file(self) -> Path:
        return self.data_dir / "chunks.jsonl"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def collection(self) -> str:
        """名字里带模型和维度，换模型时自动用新的 collection，不会混用向量。"""
        return f"{self.embedding_model}-{self.embedding_dimensions}".replace("/", "_")


def load_settings() -> Settings:
    load_dotenv(PROJECT_ROOT / ".env")

    def env(name: str, default: str) -> str:
        return os.getenv(name, "").strip() or default

    return Settings(
        data_dir=Path(env("KAISTUDY_DATA_DIR", str(Settings.data_dir))),
        embedding_api_key=env("Qwen_API", ""),
        embedding_base_url=env("EMBEDDING_BASE_URL", Settings.embedding_base_url),
        embedding_model=env("EMBEDDING_MODEL", Settings.embedding_model),
        embedding_dimensions=int(env("EMBEDDING_DIMENSIONS", str(Settings.embedding_dimensions))),
        embedding_batch_size=int(env("EMBEDDING_BATCH_SIZE", str(Settings.embedding_batch_size))),
        rerank_model=env("RERANK_MODEL", Settings.rerank_model),
        rerank_url=env("RERANK_URL", Settings.rerank_url),
        qdrant_url=env("QDRANT_URL", ""),
    )
