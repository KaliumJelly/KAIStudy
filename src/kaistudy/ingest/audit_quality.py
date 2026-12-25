import os
import re
import ast
import json
import csv
import unicodedata
from pathlib import Path

from kaistudy.config import load_settings
from typing import Dict, Any, List


TARGET_DIRECTORY = os.getenv("PROCESSED_DIR", str(load_settings().data_dir / "processed"))
# 是否只检查 _cleaned 文件
ONLY_CHECK_CLEANED_FILES = True
CHECK_EXTENSIONS = {".md", ".mdx"}
# 报告文件名
JSONL_REPORT_NAME = "md_index_quality_report.jsonl"
CSV_REPORT_NAME = "md_index_quality_report.csv"

MIN_TOTAL_CHARS = 200
MIN_NONEMPTY_LINES = 8

BAD_CID_RE = re.compile(r"\(cid:\d+\)|cid:\d+", re.IGNORECASE)
CONT_PAGE_RE = re.compile(
    r"^\s*(\(continues on next page\)|\(continued from previous page\))\s*$",
    re.IGNORECASE | re.MULTILINE,
)
PAGE_HEADER_RE = re.compile(
    r"^\s*(##\s*第\s*\d+\s*页|第\s*\d+\s*页|page\s*\d+)\s*$",
    re.IGNORECASE | re.MULTILINE,
)
TOC_ENTRY_RE_LIST = [
    re.compile(r"^(第[一二三四五六七八九十百千万\d]+[章节篇部].*?)\s+\d+\s*$", re.IGNORECASE),
    re.compile(r"^(\d+(\.\d+)+\s+.+?)\s+\d+\s*$", re.IGNORECASE),
    re.compile(r"^(chapter\s+\d+.*?|section\s+\d+.*?)\s+\d+\s*$", re.IGNORECASE),
    re.compile(r"^.+(\.{3,}|·{3,}|…{2,})\s*[\divxlcdmIVXLCDM]+\s*$", re.IGNORECASE),
    re.compile(r"^.+(\.{3,}|·{3,}|…{2,})\s*\d+\s*$", re.IGNORECASE),
]
PURE_ROMAN_RE = re.compile(r"^\s*[ivxlcdmIVXLCDM]+\s*$")
PURE_DIGIT_RE = re.compile(r"^\s*\d{1,4}\s*$")
ARXIV_RE = re.compile(r"^\s*arXiv:.*$", re.IGNORECASE | re.MULTILINE)
PREPRINT_RE = re.compile(r"^\s*Preprint\.\s*Under\s+review\.\s*$", re.IGNORECASE | re.MULTILINE)
MOJIBAKE_CHAR_SET = set("ꢀⵈ᐀ᗣ")

HEADER_RE = re.compile(r"^\s*#{1,6}\s+\S+", re.MULTILINE)
CODE_FENCE_RE = re.compile(r"```")
LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
MARKDOWN_TABLE_RE = re.compile(r"^\|.*\|$", re.MULTILINE)

LIKELY_GOOD_TECH_TOKENS = [
    "transformcomponent",
    "mseloss",
    "nn.mseloss",
    "torch.optim",
    "pytorch",
    "llamaindex",
    "lora",
    "rag",
    "transformer",
    "attention",
    "functionagent",
    "reactagent",
    "codeactagent",
]

# 基础工具
def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text

def safe_ratio(a: int, b: int) -> float:
    return round(a / b, 6) if b else 0.0

def count_toc_like_lines(lines: List[str]) -> int:
    count = 0
    for line in lines:
        s = line.strip()
        if not s:
            continue
        if any(p.search(s) for p in TOC_ENTRY_RE_LIST):
            count += 1
    return count

def count_pure_noise_lines(lines: List[str]) -> int:
    count = 0
    for line in lines:
        s = line.strip()
        if not s:
            continue
        if PURE_DIGIT_RE.fullmatch(s) or PURE_ROMAN_RE.fullmatch(s):
            count += 1
    return count

def count_mojibake_chars(text: str) -> int:
    return sum(1 for ch in text if ch in MOJIBAKE_CHAR_SET)

def extract_nonempty_lines(text: str) -> List[str]:
    return [x for x in text.split("\n") if x.strip()]

def alnum_ratio(text: str) -> float:
    visible = [ch for ch in text if not ch.isspace()]
    if not visible:
        return 0.0
    alnum = sum(ch.isalnum() for ch in visible)
    return round(alnum / len(visible), 6)

def header_count(text: str) -> int:
    return len(HEADER_RE.findall(text))

def code_fence_count(text: str) -> int:
    return len(CODE_FENCE_RE.findall(text))

def markdown_link_count(text: str) -> int:
    return len(LINK_RE.findall(text))

def markdown_table_line_count(text: str) -> int:
    return len(MARKDOWN_TABLE_RE.findall(text))

def good_token_hits(text: str) -> int:
    t = text.lower()
    return sum(1 for tok in LIKELY_GOOD_TECH_TOKENS if tok in t)

def safe_literal_list_parse(text: str):
    try:
        return ast.literal_eval(text)
    except Exception:
        return None

# 质量评估
def assess_md_quality(file_path: Path) -> Dict[str, Any]:
    raw_text = file_path.read_text(encoding="utf-8", errors="replace")
    text = normalize_text(raw_text)
    lines = extract_nonempty_lines(text)
    total_chars = len(text)
    nonempty_lines = len(lines)
    cid_count = len(BAD_CID_RE.findall(text))
    continue_marker_count = len(CONT_PAGE_RE.findall(text))
    page_header_count = len(PAGE_HEADER_RE.findall(text))
    toc_like_lines = count_toc_like_lines(lines)
    pure_noise_lines = count_pure_noise_lines(lines)
    mojibake_count = count_mojibake_chars(text)
    md_headers = header_count(text)
    md_code_fences = code_fence_count(text)
    md_links = markdown_link_count(text)
    md_table_lines = markdown_table_line_count(text)
    alpha_num_ratio = alnum_ratio(text)
    good_hits = good_token_hits(text)
    toc_ratio = safe_ratio(toc_like_lines, nonempty_lines)
    page_header_ratio = safe_ratio(page_header_count, nonempty_lines)
    pure_noise_ratio = safe_ratio(pure_noise_lines, nonempty_lines)

    score = 100
    reasons = []
    warnings = []

    if total_chars < MIN_TOTAL_CHARS:
        score -= 35
        reasons.append(f"文本过短({total_chars} chars)")
    if nonempty_lines < MIN_NONEMPTY_LINES:
        score -= 20
        reasons.append(f"非空行过少({nonempty_lines})")

    if cid_count > 0:
        penalty = min(45, cid_count * 4)
        score -= penalty
        reasons.append(f"检测到 {cid_count} 处 cid 污染")

    if continue_marker_count > 0:
        penalty = min(20, continue_marker_count * 2)
        score -= penalty
        reasons.append(f"检测到 {continue_marker_count} 处跨页续接标记")

    if page_header_count > 0:
        penalty = min(18, page_header_count)
        score -= penalty
        reasons.append(f"检测到 {page_header_count} 处页眉/页码标题残留")

    if mojibake_count > 0:
        penalty = min(25, mojibake_count * 3)
        score -= penalty
        reasons.append(f"检测到 {mojibake_count} 个疑似乱码字符")

    if toc_ratio >= 0.30:
        score -= 18
        reasons.append(f"目录风格行占比高({toc_ratio:.2%})")
    elif toc_ratio >= 0.15:
        score -= 10
        reasons.append(f"目录风格行偏多({toc_ratio:.2%})")
    elif toc_ratio >= 0.08:
        warnings.append(f"存在一定目录风格行({toc_ratio:.2%})")

    if pure_noise_ratio >= 0.12:
        score -= 10
        reasons.append(f"纯页码/纯罗马数字行偏多({pure_noise_ratio:.2%})")
    elif pure_noise_ratio >= 0.05:
        warnings.append(f"存在少量纯页码/纯罗马数字行({pure_noise_ratio:.2%})")

    if page_header_ratio >= 0.08:
        score -= 8
        reasons.append(f"页眉/页码标题占比偏高({page_header_ratio:.2%})")

    if md_headers >= 3:
        score += 4
        warnings.append("检测到较明显的标题结构")
    if md_code_fences > 0 and md_code_fences % 2 == 0:
        score += 2
        warnings.append("代码块围栏成对，结构较稳定")
    elif md_code_fences % 2 != 0:
        score -= 6
        reasons.append("代码块围栏不成对")

    if md_table_lines >= 2:
        warnings.append("存在 Markdown 表格")
    if md_links >= 3:
        warnings.append("存在多条 Markdown 链接")

    if alpha_num_ratio < 0.12:
        score -= 12
        reasons.append(f"字母数字占比过低({alpha_num_ratio:.2%})")
    elif alpha_num_ratio < 0.18:
        score -= 6
        reasons.append(f"字母数字占比偏低({alpha_num_ratio:.2%})")

    if good_hits >= 3:
        score += 4
        warnings.append("检测到多个技术关键词，正文主干可能较完整")
    elif good_hits >= 1:
        score += 2

    if ARXIV_RE.search(text):
        warnings.append("包含 arXiv 元信息")
    if PREPRINT_RE.search(text):
        warnings.append("包含预印本标记")

    score = max(0, min(100, score))

    if score >= 85:
        quality_label = "good"
    elif score >= 65:
        quality_label = "medium"
    else:
        quality_label = "bad"

    should_index = quality_label != "bad"

    if cid_count >= 20:
        quality_label = "bad"
        should_index = False
        reasons.append("cid 污染过重，强制判定为 bad")

    if continue_marker_count >= 30 and quality_label == "good":
        quality_label = "medium"
        reasons.append("跨页续接标记过多，降级为 medium")

    if toc_ratio >= 0.45:
        quality_label = "bad"
        should_index = False
        reasons.append("目录风格行比例过高，强制判定为 bad")

    if not reasons:
        reasons.append("未发现明显结构性污染")

    return {
        "file_path": str(file_path),
        "status": "assessed",
        "quality_score": score,
        "quality_label": quality_label,
        "should_index": should_index,
        "total_chars": total_chars,
        "nonempty_lines": nonempty_lines,
        "cid_count": cid_count,
        "continue_marker_count": continue_marker_count,
        "page_header_count": page_header_count,
        "toc_like_lines": toc_like_lines,
        "pure_noise_lines": pure_noise_lines,
        "mojibake_count": mojibake_count,
        "alnum_ratio": alpha_num_ratio,
        "header_count": md_headers,
        "code_fence_count": md_code_fences,
        "markdown_link_count": md_links,
        "markdown_table_line_count": md_table_lines,
        "good_token_hits": good_hits,
        "reasons": reasons,
        "warnings": warnings,
    }



def run_quality_audit(target_directory: str = TARGET_DIRECTORY) -> None:
    target_dir = Path(target_directory)

    target_dir = Path(target_directory)

    if not target_dir.exists() or not target_dir.is_dir():
        raise FileNotFoundError(f"目录不存在: {target_directory}")

    all_files = []
    for ext in CHECK_EXTENSIONS:
        all_files.extend(target_dir.rglob(f"*{ext}"))

    if ONLY_CHECK_CLEANED_FILES:
        all_files = [p for p in all_files if "_cleaned" in p.stem]

    all_files = sorted(set(all_files))

    print(f"发现待评估文件数: {len(all_files)}")

    jsonl_path = target_dir / JSONL_REPORT_NAME
    csv_path = target_dir / CSV_REPORT_NAME

    results: List[Dict[str, Any]] = []

    for idx, file_path in enumerate(all_files, 1):
        print(f"[{idx}/{len(all_files)}] 正在评估: {file_path.name}")
        try:
            result = assess_md_quality(file_path)
        except Exception as e:
            result = {
                "file_path": str(file_path),
                "status": "failed",
                "quality_score": 0,
                "quality_label": "bad",
                "should_index": False,
                "total_chars": 0,
                "nonempty_lines": 0,
                "cid_count": 0,
                "continue_marker_count": 0,
                "page_header_count": 0,
                "toc_like_lines": 0,
                "pure_noise_lines": 0,
                "mojibake_count": 0,
                "alnum_ratio": 0.0,
                "header_count": 0,
                "code_fence_count": 0,
                "markdown_link_count": 0,
                "markdown_table_line_count": 0,
                "good_token_hits": 0,
                "reasons": [f"评估失败: {e}"],
                "warnings": [],
            }

        results.append(result)

    with open(jsonl_path, "w", encoding="utf-8") as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    csv_fields = [
        "file_path",
        "status",
        "quality_score",
        "quality_label",
        "should_index",
        "total_chars",
        "nonempty_lines",
        "cid_count",
        "continue_marker_count",
        "page_header_count",
        "toc_like_lines",
        "pure_noise_lines",
        "mojibake_count",
        "alnum_ratio",
        "header_count",
        "code_fence_count",
        "markdown_link_count",
        "markdown_table_line_count",
        "good_token_hits",
        "reasons",
        "warnings",
    ]

    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for item in results:
            row = item.copy()
            row["reasons"] = " | ".join(item.get("reasons", []))
            row["warnings"] = " | ".join(item.get("warnings", []))
            writer.writerow(row)

    total = len(results)
    good = sum(1 for x in results if x["quality_label"] == "good")
    medium = sum(1 for x in results if x["quality_label"] == "medium")
    bad = sum(1 for x in results if x["quality_label"] == "bad")
    index_yes = sum(1 for x in results if x["should_index"])
    index_no = total - index_yes

    print("\n" + "=" * 60)
    print("Markdown 入库质量评估完成")
    print(f"总文件数: {total}")
    print(f"good: {good}")
    print(f"medium: {medium}")
    print(f"bad: {bad}")
    print(f"建议入库: {index_yes}")
    print(f"建议先排除: {index_no}")
    print(f"JSONL 报告: {jsonl_path}")
    print(f"CSV 报告: {csv_path}")
    print("=" * 60)


def main() -> None:
    run_quality_audit()


if __name__ == "__main__":
    main()
