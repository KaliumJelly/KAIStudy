"""片段的定义和读写。片段 id 是 `文件相对路径#序号`。"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    return re.sub(r"\s+", " ", text).strip()


@dataclass(frozen=True)
class Chunk:
    doc: str  # 相对 data/raw 的路径，例如 "LLM/Happy-LLM-v1.0.pdf"
    index: int  # 在文档中的序号，从 0 开始
    text: str
    heading: str  # 例如 "第4章 > 4.1 注意力机制"

    @property
    def id(self) -> str:
        return f"{self.doc}#{self.index}"

    @property
    def search_text(self) -> str:
        """用于检索的文本：带上文件名和标题，片段离开上下文后仍知道在讲什么。"""
        return f"{self.doc}\n{self.heading}\n{self.text}"

    @property
    def text_hash(self) -> str:
        return hashlib.sha1(normalize(self.text).encode()).hexdigest()


def save_chunks(chunks: list[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")


def load_chunks(path: Path) -> list[Chunk]:
    if not path.exists():
        raise FileNotFoundError(f"没有找到 {path}，请先运行 kaistudy ingest")
    with path.open(encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f]
