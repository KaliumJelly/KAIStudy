import os
import json
import re
from pathlib import Path
from typing import Dict, Any, Tuple, List
import pymupdf4llm
import pdfplumber

from kaistudy.config import load_settings


TARGET_DIRECTORY = os.getenv("RAW_PDF_DIR", str(load_settings().data_dir / "raw"))
# 是否覆盖已存在的 .md
OVERWRITE_EXISTING_MD = True
# 是否为所有 PDF 都写出 .md
WRITE_MARKDOWN_FOR_BAD_DOCS = True
# 报告文件
REPORT_FILENAME = "pdf_conversion_report.jsonl"
# Markdown 最低有效长度
MIN_VALID_TEXT_LENGTH = 80

# 基础工具
def normalize_md_text(text: str) -> str:
    """轻量标准化，不做激进清洗。"""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip() + "\n"

def detect_toc_like_lines(text: str) -> int:
    count = 0
    for line in text.splitlines():
        line = line.strip()
        if re.search(r"(\.{3,}|·{3,}|…{2,})\s*[\divxlcdmIVXLCDM]+$|\s+\d+$", line):
            if len(re.findall(r"[\u4e00-\u9fffA-Za-z]", line)) >= 4:
                count += 1
    return count

def assess_text_quality(md_text: str, engine_used: str) -> Dict[str, Any]:
    """文本质量评估"""
    text = md_text or ""
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    line_count = len(lines)

    cid_count = len(re.findall(r"\(cid:\d+\)|cid:\d+", text, flags=re.IGNORECASE))
    continue_markers = len(
        re.findall(
            r"\(continues on next page\)|\(continued from previous page\)",
            text,
            flags=re.IGNORECASE,
        )
    )
    mojibake_count = len(re.findall(r"[ꢀⵈ᐀ᗣ]", text))
    toc_like_lines = detect_toc_like_lines(text)
    page_heading_count = len(re.findall(r"^## 第 \d+ 页$", text, flags=re.MULTILINE))
    code_fence_count = text.count("```")

    alpha_num_count = sum(ch.isalnum() for ch in text)
    total_visible_count = sum(not ch.isspace() for ch in text)
    alnum_ratio = alpha_num_count / total_visible_count if total_visible_count else 0.0

    score = 100
    reasons = []

    if len(text.strip()) < MIN_VALID_TEXT_LENGTH:
        score -= 50
        reasons.append("文本过短，疑似抽取失败")

    if cid_count > 0:
        penalty = min(40, cid_count * 3)
        score -= penalty
        reasons.append(f"检测到 {cid_count} 处 cid 污染")

    if continue_markers > 0:
        penalty = min(15, continue_markers * 3)
        score -= penalty
        reasons.append(f"检测到 {continue_markers} 处分页续接标记")

    if mojibake_count > 0:
        penalty = min(20, mojibake_count * 4)
        score -= penalty
        reasons.append(f"检测到 {mojibake_count} 处疑似乱码字符")

    if toc_like_lines >= 12:
        score -= 15
        reasons.append("目录风格行过多，疑似目录页/结构噪声较重")
    elif toc_like_lines >= 6:
        score -= 8
        reasons.append("存在较多目录风格行")

    if page_heading_count >= 15 and engine_used.startswith("fallback"):
        score -= 8
        reasons.append("大量按页拼接的纯文本，结构信息较弱")

    if alnum_ratio < 0.18:
        score -= 12
        reasons.append("字母数字占比偏低，疑似噪声/公式污染较重")

    # pdfplumber 作为 fallback 本身不是错误，但通常结构保真较差
    if engine_used.startswith("fallback"):
        score -= 5
        reasons.append("使用了备用引擎，结构保真度可能较低")

    # 代码围栏成对性：不成对可能说明抽取断裂
    if code_fence_count % 2 != 0:
        score -= 6
        reasons.append("代码块围栏不成对，可能存在结构断裂")

    score = max(0, min(100, score))

    if score >= 85:
        quality_label = "good"
    elif score >= 65:
        quality_label = "medium"
    else:
        quality_label = "bad"

    should_index = quality_label != "bad"

    if not reasons:
        reasons.append("未发现明显结构性污染")

    return {
        "quality_score": score,
        "quality_label": quality_label,
        "should_index": should_index,
        "line_count": line_count,
        "cid_count": cid_count,
        "continue_markers": continue_markers,
        "mojibake_count": mojibake_count,
        "toc_like_lines": toc_like_lines,
        "page_heading_count": page_heading_count,
        "alnum_ratio": round(alnum_ratio, 4),
        "reasons": reasons,
    }


def try_convert_with_primary_engine(pdf_path: Path) -> Tuple[str, str]:
    """pymupdf4llm"""
    md_text = pymupdf4llm.to_markdown(str(pdf_path))
    md_text = normalize_md_text(md_text)
    return md_text, "primary:pymupdf4llm"


def try_convert_with_fallback_engine(pdf_path: Path) -> Tuple[str, str]:
    """备用引擎：pdfplumber"""
    text_blocks: List[str] = []
    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages):
            text = page.extract_text()
            if text and text.strip():
                text_blocks.append(f"## 第 {page_num + 1} 页\n\n{text.strip()}\n")

    md_text = "\n\n".join(text_blocks)
    md_text = normalize_md_text(md_text)
    return md_text, "fallback:pdfplumber"


def convert_one_pdf(pdf_path: Path) -> Dict[str, Any]:
    md_path = pdf_path.with_suffix(".md")
    quality_path = pdf_path.with_suffix(".quality.json")

    result: Dict[str, Any] = {
        "pdf_path": str(pdf_path),
        "md_path": str(md_path),
        "quality_path": str(quality_path),
        "status": "unknown",
        "engine_used": None,
        "written_markdown": False,
        "written_quality_json": False,
    }

    if md_path.exists() and not OVERWRITE_EXISTING_MD:
        result["status"] = "skipped_existing_md"
        return result

    md_text = ""
    engine_used = ""

    try:
        md_text, engine_used = try_convert_with_primary_engine(pdf_path)
    except Exception as e:
        result["primary_error"] = str(e)
        try:
            md_text, engine_used = try_convert_with_fallback_engine(pdf_path)
        except Exception as e2:
            result["status"] = "failed_both_engines"
            result["fallback_error"] = str(e2)
            return result

    result["engine_used"] = engine_used

    if not md_text or len(md_text.strip()) < MIN_VALID_TEXT_LENGTH:
        result["status"] = "failed_empty_or_too_short"
        return result

    quality_info = assess_text_quality(md_text, engine_used)
    result.update(quality_info)

    # 是否写出 markdown
    if quality_info["quality_label"] != "bad" or WRITE_MARKDOWN_FOR_BAD_DOCS:
        md_path.write_text(md_text, encoding="utf-8")
        result["written_markdown"] = True

    quality_path.write_text(
        json.dumps(
            {
                "pdf_path": str(pdf_path),
                "md_path": str(md_path),
                "engine_used": engine_used,
                **quality_info,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    result["written_quality_json"] = True

    if quality_info["should_index"]:
        result["status"] = "converted_ok_for_index"
    else:
        result["status"] = "converted_but_marked_bad"

    return result

# 主流程：遍历目录下所有 PDF
def convert_pdf_and_report(directory_path: str):
    target_dir = Path(directory_path)
    if not target_dir.exists() or not target_dir.is_dir():
        print(f"目录不存在: {directory_path}")
        return

    pdf_files = list(target_dir.rglob("*.pdf"))
    total_files = len(pdf_files)

    print(f"发现 {total_files} 个 PDF 文件。")
    if total_files == 0:
        return

    report_path = target_dir / REPORT_FILENAME

    success_for_index = 0
    converted_but_bad = 0
    failed_count = 0

    with open(report_path, "w", encoding="utf-8") as report_f:
        for idx, pdf_path in enumerate(pdf_files, 1):
            print(f"[{idx}/{total_files}] 正在处理: {pdf_path.name}")
            result = convert_one_pdf(pdf_path)

            report_f.write(json.dumps(result, ensure_ascii=False) + "\n")

            status = result["status"]
            if status == "converted_ok_for_index":
                success_for_index += 1
                print(
                    f"  -> 转换成功 | engine={result['engine_used']} | "
                    f"quality={result['quality_label']}({result['quality_score']}) | "
                    f"建议入库"
                )
            elif status == "converted_but_marked_bad":
                converted_but_bad += 1
                print(
                    f"  -> 已转换，但质量较差 | engine={result['engine_used']} | "
                    f"quality={result['quality_label']}({result['quality_score']}) | "
                    f"建议先不要入库"
                )
            else:
                failed_count += 1
                print(f"  -> 失败 | status={status}")

    print("\n" + "=" * 60)
    print("PDF 转换完成")
    print(f"总数: {total_files}")
    print(f"可直接入库: {success_for_index}")
    print(f"已转换但建议先排除: {converted_but_bad}")
    print(f"失败: {failed_count}")
    print(f"总报告: {report_path}")
    print("=" * 60)


if __name__ == "__main__":
    convert_pdf_and_report(TARGET_DIRECTORY)