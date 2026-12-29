"""资料处理：data/raw 下的文件 → Markdown → 片段。

只做三处清理，都是因为不处理会直接影响检索：
1. 删除超长块（运行日志、内嵌图片数据）；
2. 把 PDF 抽取出的康熙部首字符换回普通汉字（⽤ → 用），否则搜不到；
3. 跳过乱码块（PDF 字体损坏，字符还原不出来）。
"""
from __future__ import annotations

import ctypes
import json
import os
import re
import sys
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from kaistudy.config import Settings
from kaistudy.corpus import Chunk, save_chunks

SUFFIXES = {".md", ".mdx", ".ipynb", ".pdf"}

TARGET_CHARS = 800  # 片段攒到这个长度就收尾
MAX_CHARS = 1200  # 单个片段的上限
MIN_CHARS = 200  # 比这短时不在标题处断开，避免只剩一个标题的片段
NOISE_CHARS = 10_000  # 没有哪个正常的段落或代码块会这么长
MAX_GARBLED = 0.05  # 乱码字符超过这个比例，整块就读不通了

_FENCE = re.compile(r"^\s*(```|~~~)")
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
_MARKED_H1 = re.compile(r"^#\s+(\*\*|<u>|<mark>)", re.MULTILINE)
# 标题里的格式符号：加粗、HTML 标签、[[锚点]]、[¶](...) 永久链接、行首多余的 #
_MARKUP = re.compile(r"\*\*|</?(?:u|mark|su[bp])>|\[\[.*?\]\]|\[¶\]\(.*?\)|^[#\s]+")
_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
# PDF 字体常把普通汉字映射成外形相同的部首字符。⼀ 这类用 NFKC 就能还原，其余的列在表里。
_KANGXI = re.compile(r"[\u2f00-\u2fd5]")
_RADICALS = str.maketrans("⺠⻁⻄⻅⻆⻉⻓⻔⻚⻛⻜⻝⻢⻥⻩⻬", "民虎西见角贝长门页风飞食马鱼黄齐")


def ingest(settings: Settings) -> list[Chunk]:
    raw, markdown = settings.data_dir / "raw", settings.data_dir / "markdown"
    chunks: list[Chunk] = []
    for path in sorted(p for p in raw.rglob("*") if p.suffix.lower() in SUFFIXES):
        doc = path.relative_to(raw).as_posix()
        # PDF 转换很慢，所以保留转换结果，原文件没变就直接用。
        cached = markdown / f"{doc}.md"
        if not cached.exists() or cached.stat().st_mtime < path.stat().st_mtime:
            try:
                text = to_markdown(path)
            except Exception as error:  # 单个文件损坏不影响其他资料
                print(f"跳过 {doc}：{error}")
                continue
            cached.parent.mkdir(parents=True, exist_ok=True)
            cached.write_text(text, encoding="utf-8")
            print(f"已转换 {doc}")
        chunks += split(doc, cached.read_text(encoding="utf-8"))
    save_chunks(chunks, settings.chunks_file)
    return chunks


def to_markdown(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        load_system_runtime()
        import pymupdf4llm  # 加载较慢，只在处理 PDF 时导入

        # force_text=False：不要图片里的文字，公式图会被抽成乱码。
        text = pymupdf4llm.to_markdown(str(path), header=False, footer=False, force_text=False)
        return restore_radicals(text)
    text = path.read_text(encoding="utf-8")
    return _notebook_to_markdown(text) if path.suffix.lower() == ".ipynb" else text


def load_system_runtime() -> None:
    """有的 Python（例如 Anaconda）自带很旧的 VC++ 运行库，PDF 版面分析用的 onnxruntime 遇到它会让整个进程崩溃。
    先载入系统里新的那份，后面就都用它。"""
    path = Path(os.environ.get("SYSTEMROOT", "")) / "System32" / "msvcp140.dll"
    if sys.platform == "win32" and path.exists():
        ctypes.WinDLL(str(path))


def restore_radicals(text: str) -> str:
    return _KANGXI.sub(lambda m: unicodedata.normalize("NFKC", m[0]), text).translate(_RADICALS)


def _notebook_to_markdown(text: str) -> str:
    """只保留文字和代码，不要运行输出。"""
    parts = []
    for cell in json.loads(text)["cells"]:
        source = "".join(cell["source"]).strip()
        if source:
            parts.append(f"```python\n{source}\n```" if cell["cell_type"] == "code" else source)
    return "\n\n".join(parts)


@dataclass(frozen=True)
class Block:
    """一个标题、段落或完整的代码块。"""

    text: str
    level: int = 0  # 标题级别，0 表示不是标题


def split(doc: str, markdown: str) -> list[Chunk]:
    """按顺序把块攒成片段，遇到标题或长度够了就断开。"""
    chunks: list[Chunk] = []
    path: dict[int, str] = {}  # 当前所在的各级标题
    parts: list[str] = []
    heading = ""
    # PDF 正文代码里的注释（# 计算损失）会混成一级标题。书里真正的一级标题带加粗等字体标记，
    # 所以只要全书有带标记的一级标题，不带标记的就当作正文。
    comments = doc.endswith(".pdf") and bool(_MARKED_H1.search(markdown))

    def flush() -> None:
        if parts:
            chunks.append(Chunk(doc, len(chunks), "\n\n".join(parts), heading))
            parts.clear()

    for block in filter(_is_usable, _blocks(markdown)):
        if comments and block.level == 1 and not _MARKED_H1.match(block.text):
            block = Block(block.text)
        size = sum(len(part) + 2 for part in parts)
        if (block.level and size >= MIN_CHARS) or size + len(block.text) > MAX_CHARS:
            flush()
        if block.level:
            path = {level: title for level, title in path.items() if level < block.level}
            path[block.level] = _clean_title(_HEADING.match(block.text)[2])
        if not parts:
            heading = " > ".join(path.values())
        *full, rest = _pieces(block.text)
        for piece in full:
            parts.append(piece)
            flush()
        parts.append(rest)
        if sum(len(part) + 2 for part in parts) >= TARGET_CHARS:
            flush()
    flush()
    return chunks


def _clean_title(title: str) -> str:
    return " ".join(_LINK.sub(r"\1", _MARKUP.sub("", title)).split())


def _is_usable(block: Block) -> bool:
    size = len(block.text)
    return size <= NOISE_CHARS and block.text.count("\ufffd") <= size * MAX_GARBLED


def _blocks(markdown: str) -> Iterator[Block]:
    lines: list[str] = []
    fence = ""

    def take() -> Iterator[Block]:
        text = "\n".join(lines).strip("\n")
        lines.clear()
        if text.strip():
            yield Block(text)

    for line in markdown.splitlines():
        marker = _FENCE.match(line)
        if fence:
            lines.append(line)
            if marker and marker[1] == fence:
                fence = ""
                yield from take()
        elif marker:
            yield from take()
            fence = marker[1]
            lines.append(line)
        elif heading := _HEADING.match(line):
            yield from take()
            yield Block(line.strip(), level=len(heading[1]))
        elif line.strip():
            lines.append(line)
        else:
            yield from take()
    yield from take()


def _pieces(text: str) -> list[str]:
    """超过上限的块依次尝试在换行、句末、空格处切开，都没有就硬切。"""
    pieces = []
    while len(text) > MAX_CHARS:
        window = text[:MAX_CHARS]
        cut = next(
            (
                ends[-1]
                for pattern in (r"\n", r"[。！？；]|[.!?;]\s", r"\s")
                if (ends := [m.end() for m in re.finditer(pattern, window) if m.end() > MAX_CHARS // 2])
            ),
            MAX_CHARS,
        )
        pieces.append(text[:cut].rstrip())
        text = text[cut:]
    return [*pieces, text]
