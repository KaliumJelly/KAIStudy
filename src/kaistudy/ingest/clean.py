import os
import re
import ftfy
from pathlib import Path

from kaistudy.config import load_settings


# 清洗配置
class CleaningConfig:
    SECTION_TRIGGERS = {
        "PREFACE": [
            r"^#+\s*[\*]*(前言|使用说明|致谢|Acknowledgments|Preface|内容贡献|贡献者|符号表|常用符号表|序言|序)[\*]*\s*$",
            r"^\*\*+(前言|使用说明|致谢|Acknowledgments|Preface|内容贡献|贡献者|符号表|常用符号表|序言|序)\*\*+\s*$"
        ],
        "TOC": [
            r"^#+\s*[\*]*(目录|目\s*录|Table of Contents|CONTENTS)[\*]*\s*$",
            r"^\*\*+(目录|目\s*录|Table of Contents|CONTENTS)\*\*+\s*$",
            r"^(目录|目\s*录|Table of Contents|CONTENTS)\s*$"
        ],
        "REFERENCES": [
            r"^(#+)?\s*[\*]*(参考文献|References|Bibliography|Works Cited)[\*]*\s*[\d\s年月日\-\./]*$"
        ]
    }

    CONTENT_RECOVERY_PATTERNS = [
        r"^(#+)?\s*\d*\s*[\*]*(第\s*[零一二三四五六七八九十百千万\d]+\s*[章篇部])",
        r"^(#+)?\s*\d*\s*[\*]*(Chapter\s*\d+)",
        r"^(#+)?\s*\d*\s*[\*]*(Section\s*\d+)",
        r"^#+\s*\d*\s*[\*]*(Introduction|引言|绪论|概述)[\*]*\s*$",
        r"^\*\*+\s*\d*\s*(Introduction|引言|绪论|概述)\*\*+\s*$",
        r"^#+\s*\d*\s*[\*]*(Abstract|摘要)[\*]*\s*$",
        r"^\*\*+\s*\d*\s*(Abstract|摘要)\*\*+\s*$",

        # 数字章节如 ## 1.1 或 # 1 Introduction
        r"^#+\s*\d+(\.\d+)+\s+.*",
        r"^#+\s*\d+\s+.*",

        # 附录
        r"^(#+)?\s*\d*\s*[\*]*(附录|Appendix)[\*]*",
        r"^(#+)?\s*[\*]+[A-Z][\*]+\s+[\*]+.*",
        r"^#+\s+[A-Z]\.?\s+.*",
        r"^#+\s*[A-Z]\s+[A-Z\s]{5,}$",
        r"^#+\s*[A-Z]\.\d+\s+.*"
    ]

    # 通用噪声
    GENERAL_NOISE_PATTERNS = [
        r"^#+\s*(第\s*\d+\s*[页张]|Page\s*\d+)\s*$",
        r"^\s*\d+\s*$",
        r"^\s*[ivxlcdmIVXLCDM]+\s*$",
        r"Page\s*\d+\s*of\s*\d+",
        r"^\s*[-_*]{5,}\s*$",
        r"^\s*\.{5,}\s*$",
    ]

    # PDF 抽取残渣
    PDF_RESIDUE_PATTERNS = [
        r"^\(continues on next page\)\s*$",
        r"^\(continued from previous page\)\s*$",
        r"^\s*##\s*第\s*\d+\s*页\s*$",
        r"^\s*第\s*\d+\s*页\s*$",
        r"^\s*Preprint\.\s*Under\s+review\.\s*$",
        r"^\s*arXiv:.*$",
    ]

    # 目录项风格
    TOC_ENTRY_PATTERNS = [
        r"^(第[一二三四五六七八九十百千万\d]+[章节篇部].*?)\s+\d+\s*$",
        r"^(\d+(\.\d+)+\s+.+?)\s+\d+\s*$",
        r"^(Chapter\s+\d+.*?|Section\s+\d+.*?)\s+\d+\s*$",
        r"^.+(\.{3,}|·{3,}|…{2,})\s*[\divxlcdmIVXLCDM]+\s*$",
        r"^.+(\.{3,}|·{3,}|…{2,})\s*\d+\s*$",
    ]

    MIN_ALPHANUM_RATIO = 0.1

# 清洗核心逻辑
class RAGDataCleaner:
    def __init__(self, config: CleaningConfig):
        self.config = config
        self.noise_regex = [re.compile(p, re.IGNORECASE) for p in config.GENERAL_NOISE_PATTERNS]
        self.recovery_regex = [re.compile(p, re.IGNORECASE) for p in config.CONTENT_RECOVERY_PATTERNS]
        self.pdf_residue_regex = [re.compile(p, re.IGNORECASE) for p in config.PDF_RESIDUE_PATTERNS]
        self.toc_entry_regex = [re.compile(p, re.IGNORECASE) for p in config.TOC_ENTRY_PATTERNS]

    def _is_explicit_chapter_start(self, line: str) -> bool:
        """主干锁定"""
        patterns = [
            r"^#+\s*\d*\s*[\*]*(第\s*[零一二三四五六七八九十百千万\d]+\s*[章篇部])",
            r"^#+\s*\d*\s*[\*]*(Chapter\s*\d+|Section\s*\d+)",
            r"^#+\s*\d+(\.\d+)+\s+.*",
            r"^#+\s*\d+\s+.*"
        ]
        return any(re.search(p, line, re.IGNORECASE) for p in patterns)

    def _is_math_content(self, text: str) -> bool:
        math_symbols = ['_', '^', '=', '\\', '∑', '∫', '∏', '$$', '$', '{', '}', '⊤', '∆', '∥']
        return any(sym in text for sym in math_symbols)

    def _is_cid_polluted(self, text: str) -> bool:
        return bool(re.search(r"\(cid:\d+\)|cid:\d+", text, re.IGNORECASE))

    def _is_pdf_residue_line(self, line: str) -> bool:
        clean_line = line.strip()
        if not clean_line:
            return True

        for reg in self.pdf_residue_regex:
            if reg.search(clean_line):
                return True

        # 单独一行的代码行号/页码风格数字
        if re.fullmatch(r"\d{1,3}", clean_line):
            return True

        return False

    def _looks_like_toc_entry(self, line: str) -> bool:
        clean_line = line.strip()
        if not clean_line:
            return False

        for reg in self.toc_entry_regex:
            if reg.search(clean_line):
                return True
        return False

    def _normalize_pdf_artifacts(self, text: str) -> str:
        """轻量预清洗：修正编码，删除 cid 污染 token，删除跨页续接标记，删除大量连续分页分隔线"""
        text = ftfy.fix_text(text).replace('\r\n', '\n').replace('\r', '\n')
        # 去除最明显的 PDF 污染 token
        text = re.sub(r"\(cid:\d+\)", " ", text, flags=re.IGNORECASE)
        text = re.sub(r"cid:\d+", " ", text, flags=re.IGNORECASE)
        # 去掉跨页续接提示
        text = re.sub(r"^\(continues on next page\)\s*$", "", text, flags=re.IGNORECASE | re.MULTILINE)
        text = re.sub(r"^\(continued from previous page\)\s*$", "", text, flags=re.IGNORECASE | re.MULTILINE)
        # 去掉 pdf 常见分隔线
        text = re.sub(r"^\s*[-_]{5,}\s*$", "", text, flags=re.MULTILINE)
        # 压缩过多空行
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text

    def _is_low_quality(self, block: str) -> bool:
        stripped = block.strip()
        if not stripped:
            return True

        # 纯目录项块直接丢
        lines = [x.strip() for x in stripped.split('\n') if x.strip()]
        if lines and sum(1 for x in lines if self._looks_like_toc_entry(x)) >= max(2, len(lines) // 2):
            return True

        # 对数学块比较宽容
        if self._is_math_content(stripped):
            return False

        # 特种乱码猎杀
        mojibake_chars = set("ꢀⵈ᐀ᗣ")
        if sum(1 for c in stripped if c in mojibake_chars) >= 2:
            return True

        # cid 污染非常重的块直接丢
        cid_hits = len(re.findall(r"\(cid:\d+\)|cid:\d+", stripped, flags=re.IGNORECASE))
        if cid_hits >= 3:
            return True

        alnum_count = sum(1 for char in stripped if char.isalnum())
        if len(stripped) > 5 and alnum_count / len(stripped) < self.config.MIN_ALPHANUM_RATIO:
            return True

        return False

    def clean_text(self, text: str) -> str:
        text = self._normalize_pdf_artifacts(text)
        blocks = text.split('\n\n')

        cleaned_blocks = []
        current_state = "CONTENT"
        has_seen_chapter_heading = False
        in_code_block = False

        for block in blocks:
            stripped = block.strip()
            if not stripped:
                continue

            code_markers = stripped.count('```')
            in_code_block_after = in_code_block
            if code_markers % 2 != 0:
                in_code_block_after = not in_code_block

            is_code_related = in_code_block or in_code_block_after or '```' in stripped

            if is_code_related and current_state == "CONTENT":
                code_lines = []
                for line in stripped.split('\n'):
                    if not self._is_pdf_residue_line(line):
                        code_lines.append(line)
                if code_lines:
                    cleaned_blocks.append('\n'.join(code_lines))
                in_code_block = in_code_block_after
                continue

            lines = stripped.split('\n')
            block_kept_lines = []

            for line in lines:
                clean_line = line.strip()
                if not clean_line:
                    continue

                # A. 先去掉明显的 PDF 残渣行
                if self._is_pdf_residue_line(clean_line):
                    continue

                # B. 目录状态下的目录项直接过滤
                if current_state == "TOC" and self._looks_like_toc_entry(clean_line):
                    continue

                # C. 从黑名单恢复到正文
                if current_state != "CONTENT":
                    is_recovery = False
                    for reg in self.recovery_regex:
                        if reg.search(clean_line):
                            is_recovery = True
                            break

                    # 上下文感知防伪墙
                    if is_recovery:
                        if current_state == "TOC":
                            if clean_line.startswith('#'):
                                pass
                            elif self._looks_like_toc_entry(clean_line):
                                is_recovery = False

                        elif current_state == "REFERENCES":
                            is_strong = (
                                clean_line.startswith('#')
                                or re.search(
                                    r"^(#+)?\s*\d*\s*[\*]*(第\s*[零一二三四五六七八九十百千万\d]+\s*[章篇部]|Chapter\s*\d+|Section\s*\d+)",
                                    clean_line,
                                    re.IGNORECASE
                                )
                                or re.match(r"^(#+)?\s*[\*]+[A-Z][\*]+\s+[\*]+.*", clean_line)
                                or re.match(r"^#+\s*[A-Z]\s+[A-Z\s]{5,}$", clean_line)
                            )
                            if not is_strong:
                                is_recovery = False

                    if is_recovery:
                        current_state = "CONTENT"
                        has_seen_chapter_heading = True
                        block_kept_lines.append(line)
                        continue

                # D. 正文起点锁定
                if current_state == "CONTENT" and not has_seen_chapter_heading:
                    if self._is_explicit_chapter_start(clean_line):
                        has_seen_chapter_heading = True

                # E. 从正文踏入黑名单
                state_changed = False
                for state, patterns in self.config.SECTION_TRIGGERS.items():
                    if has_seen_chapter_heading and state in ["PREFACE", "TOC"]:
                        continue
                    for p in patterns:
                        if re.search(p, clean_line, re.IGNORECASE):
                            current_state = state
                            state_changed = True
                            break
                    if state_changed:
                        break

                if state_changed and current_state != "CONTENT":
                    continue

                # F. 黑名单中直接丢弃
                if current_state in ["PREFACE", "TOC", "REFERENCES"]:
                    continue

                # G. 正文区进行通用清理
                if current_state == "CONTENT":
                    # 目录风格行在正文中也尽量去掉
                    if self._looks_like_toc_entry(clean_line):
                        continue

                    is_noise = False
                    for reg in self.noise_regex:
                        if reg.search(clean_line):
                            is_noise = True
                            break

                    if not is_noise:
                        block_kept_lines.append(line)

            in_code_block = in_code_block_after

            # H. 块级质量终检
            if block_kept_lines:
                temp_block = '\n'.join(block_kept_lines).strip()
                if not temp_block:
                    continue

                # 再次压缩块内空白
                temp_block = re.sub(r"\n{3,}", "\n\n", temp_block)

                if '```' in stripped or in_code_block:
                    cleaned_blocks.append(temp_block)
                else:
                    if not self._is_low_quality(temp_block):
                        cleaned_blocks.append(temp_block)

        final_text = '\n\n'.join(cleaned_blocks)
        final_text = re.sub(r"\n{3,}", "\n\n", final_text).strip()
        return final_text + "\n" if final_text else ""


# 执行管线
def run_cleaning_pipeline(input_dir: str):
    config = CleaningConfig()
    cleaner = RAGDataCleaner(config)
    input_path = Path(input_dir)
    files = list(input_path.glob('**/*.md')) + list(input_path.glob('**/*.mdx'))

    for file_path in files:
        if "_cleaned" in file_path.name:
            continue
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()

            cleaned_content = cleaner.clean_text(content)

            new_filename = f"{file_path.stem}_cleaned{file_path.suffix}"
            target_file = file_path.parent / new_filename
            with open(target_file, 'w', encoding='utf-8') as f:
                f.write(cleaned_content)

            print(f"Cleaned: {file_path.name} -> {new_filename}")
        except Exception as e:
            print(f"Error {file_path.name}: {e}")


if __name__ == "__main__":
    run_cleaning_pipeline(os.getenv("PROCESSED_PDF_SELECTED_DIR", str(load_settings().data_dir / "processed_pdf_selected")))