import json
from pathlib import Path
from typing import List, Dict, Any
from langchain_text_splitters import MarkdownHeaderTextSplitter

from kaistudy.config import load_settings


# 分块配置
class ChunkingConfig:
    # 标题切分配置：定义追踪哪些级别的标题及其元数据名称
    HEADERS_TO_SPLIT_ON = [
        ("#", "Header_1"),
        ("##", "Header_2"),
        ("###", "Header_3"),
        ("####", "Header_4"),
    ]

    # 长度切分参数
    CHUNK_SIZE = 800  # 分块大小
    CHUNK_OVERLAP = 120  # 重叠区大小
    # 切分优先级：优先在段落间切分 -> 换行 -> 标点
    SEPARATORS = ["\n\n", "\n", "。", "！", "？", " ", ""]


# 结构感知分块
class PrecisionMarkdownChunker:
    def __init__(self, config: ChunkingConfig):
        self.config = config
        # 初始化 LangChain 的标题切分器
        self.header_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=self.config.HEADERS_TO_SPLIT_ON,
            strip_headers=False
        )

    def _find_safe_cut_point(self, text: str, target_index: int) -> int:
        """边界保护机制：确保切分点不在代码块(```)或公式块($$)内部。"""
        prefix = text[:target_index]
        # 检查是否在代码块内部
        if prefix.count('```') % 2 != 0:
            end_of_block = text.find('```', target_index)
            if end_of_block != -1:
                return end_of_block + 3
        # 检查是否在 LaTeX 公式块内部
        if prefix.count('$$') % 2 != 0:
            end_of_block = text.find('$$', target_index)
            if end_of_block != -1:
                return end_of_block + 2

        return target_index

    def split_text_safely(self, text: str) -> List[str]:
        """结构感知的递归切分逻辑"""
        chunks = []
        start = 0
        text_len = len(text)

        while start < text_len:
            end = start + self.config.CHUNK_SIZE
            if end >= text_len:
                chunks.append(text[start:])
                break

            search_start = max(start, end - self.config.CHUNK_OVERLAP)
            cut_point = -1

            for sep in self.config.SEPARATORS:
                pos = text.rfind(sep, search_start, end)
                if pos != -1:
                    cut_point = pos + len(sep)
                    break

            if cut_point == -1:
                cut_point = end

            # 执行边界保护，防止截断代码和公式
            safe_cut_point = self._find_safe_cut_point(text, cut_point)

            chunks.append(text[start:safe_cut_point])
            start = safe_cut_point - self.config.CHUNK_OVERLAP if safe_cut_point > self.config.CHUNK_OVERLAP else 0

            if safe_cut_point <= start + 1 and start < text_len:
                start += 1

        return chunks

    def process_file(self, file_path: Path) -> List[Dict[str, Any]]:
        """处理单个文件：标题切分 -> 结构感知切分"""
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()

        # 基于标题的语义切分
        header_splits = self.header_splitter.split_text(text)

        final_chunks = []
        for i, doc in enumerate(header_splits):
            # 在语义块内部进行安全长度切分
            sub_splits = self.split_text_safely(doc.page_content)

            for j, split_text in enumerate(sub_splits):
                final_chunks.append({
                    "chunk_id": f"{file_path.stem}_b{i}_s{j}",
                    "text": split_text,
                    "metadata": {
                        "source": file_path.name,
                        "file_path": str(file_path),
                        **doc.metadata
                    }
                })

        return final_chunks


# 超过这个大小的都是夹带大量运行输出的 Notebook，分块极慢，也没有检索价值
MAX_DOCUMENT_BYTES = 2_000_000


# 执行管线
def run_chunking(processed_dir: Path, chunks_dir: Path) -> int:
    """把清洗后的文档分块写入 chunks_dir，保持相对路径，不改动源文件。"""
    chunker = PrecisionMarkdownChunker(ChunkingConfig())
    files = sorted(p for p in processed_dir.rglob("*_cleaned.*") if p.suffix in (".md", ".mdx"))
    skipped = [path for path in files if path.stat().st_size > MAX_DOCUMENT_BYTES]
    for path in skipped:
        print(f"跳过过大的文档：{path.relative_to(processed_dir)}")
    files = [path for path in files if path not in skipped]
    for path in files:
        name = path.stem.removesuffix("_cleaned") + "_chunks.jsonl"
        target = chunks_dir / path.parent.relative_to(processed_dir) / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as f:
            for chunk in chunker.process_file(path):
                chunk["metadata"]["file_path"] = path.relative_to(processed_dir).as_posix()
                f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    return len(files)


if __name__ == "__main__":
    settings = load_settings()
    count = run_chunking(settings.data_dir / "processed", settings.chunks_dir)
    print(f"已分块 {count} 个文档，写入 {settings.chunks_dir}")
