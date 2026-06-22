import os
import json
from pathlib import Path
from typing import List, Dict, Any
from langchain_text_splitters import MarkdownHeaderTextSplitter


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


# 执行管线
def run_chunking_and_cleanup_pipeline(input_dir: str):
    config = ChunkingConfig()
    chunker = PrecisionMarkdownChunker(config)

    input_path = Path(input_dir)
    # 递归遍历所有 .md 和 .mdx 文件
    files = list(input_path.glob('**/*.md')) + list(input_path.glob('**/*.mdx'))

    if not files:
        print("No .md or .mdx files found in the specified directory.")
        return

    print(f"Found {len(files)} files. Starting chunking and cleanup...")

    success_count = 0
    for file_path in files:
        # 避免处理已经生成的 jsonl 碎片文件
        if file_path.suffix not in ['.md', '.mdx']:
            continue
        try:
            # 执行分块处理
            chunks = chunker.process_file(file_path)
            # 定义输出路径
            base_name = file_path.stem.replace('_cleaned', '')
            output_filename = f"{base_name}_chunks.jsonl"
            target_file = file_path.parent / output_filename

            # 将结果写入 JSONL 文件
            with open(target_file, 'w', encoding='utf-8') as f:
                for chunk in chunks:
                    f.write(json.dumps(chunk, ensure_ascii=False) + '\n')

            # 确认文件写入成功后，删除原源文件
            if target_file.exists():
                file_path.unlink()  # 删除原 .md 或 .mdx 文件
                success_count += 1
                print(f"Processed & Deleted: {file_path.name} -> {output_filename}")

        except Exception as e:
            print(f"Error processing {file_path.name}: {e}")

    print(f"\nPipeline finished. Successfully processed and deleted {success_count} files.")


if __name__ == "__main__":
    DATA_DIR = os.getenv("CHUNK_INPUT_DIR", "./Data2/chunk2")
    run_chunking_and_cleanup_pipeline(DATA_DIR)