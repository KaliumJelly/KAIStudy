"""读取分块后的资料。每个片段有一个稳定的 id：`相对路径#序号`。"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

# 正常片段不超过 1 万字符，超过的都是 Notebook 的运行日志，只保留开头。
MAX_CHUNK_CHARS = 10_000


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    return re.sub(r"\s+", " ", text).strip()


@dataclass(frozen=True)
class Chunk:
    doc: str  # 相对 chunks 目录的路径，例如 "LLM/Happy-LLM-v1.0"
    index: int  # 在文档中的序号，从 0 开始
    text: str
    heading: str  # 例如 "第4章 > 4.1 注意力机制"

    @property
    def id(self) -> str:
        return f"{self.doc}#{self.index}"

    @property
    def text_hash(self) -> str:
        return hashlib.sha1(normalize(self.text).encode()).hexdigest()


def load_chunks(chunks_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(chunks_dir.rglob("*_chunks.jsonl")):
        doc = path.relative_to(chunks_dir).as_posix().removesuffix("_chunks.jsonl")
        with path.open(encoding="utf-8") as f:
            for index, line in enumerate(f):
                row = json.loads(line)
                metadata = row.get("metadata", {})
                headings = [metadata[k] for k in sorted(metadata) if k.startswith("Header_")]
                chunks.append(
                    Chunk(
                        doc=doc,
                        index=index,
                        text=row["text"].strip()[:MAX_CHUNK_CHARS],
                        heading=" > ".join(headings),
                    )
                )
    if not chunks:
        raise FileNotFoundError(f"{chunks_dir} 下没有找到 *_chunks.jsonl")
    return chunks
