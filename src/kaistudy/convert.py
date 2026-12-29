"""在单独的进程里把一份上传的资料转成 Markdown：解析很慢，坏文件还可能让进程崩溃，都不能影响检索。

python -m kaistudy.convert 文件 结果文件

标准输出每行一个 JSON：{"pages": 页数}，失败时是 {"error": 原因}。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from kaistudy.ingest import load_system_runtime, to_markdown

# 每页平均不到这么多字（不算空白）就当作扫描件。现有的书和论文最少也有 580 字，图多的也一样；扫描件通常只有页码或水印。
SCANNED_CHARS = 50


class Rejected(ValueError):
    """资料不能入库，原因可以直接给用户看。"""


def check_pdf(path: Path) -> int:
    """返回页数。打不开、加密和扫描的 PDF 抛出 Rejected。"""
    load_system_runtime()
    import pymupdf

    pymupdf.TOOLS.mupdf_display_errors(False)
    try:
        document = pymupdf.open(path, filetype="pdf")
    except Exception as exc:
        raise Rejected("文件已经损坏，或者不是 PDF") from exc
    with document:
        if document.needs_pass:
            raise Rejected("PDF 有密码，去掉密码后再添加")
        pages = len(document)
        if not pages:
            raise Rejected("PDF 里没有页面")
        chars = sum(len("".join(page.get_text().split())) for page in document)
    if chars / pages < SCANNED_CHARS:
        raise Rejected("这是扫描件，页面是图片，没有文字，现在不支持")
    return pages


def convert(path: Path, output: Path) -> None:
    if path.suffix.lower() == ".pdf":
        print(json.dumps({"pages": check_pdf(path)}), flush=True)
    try:
        text = to_markdown(path)
    except UnicodeDecodeError as exc:
        raise Rejected("文件不是 UTF-8 编码") from exc
    except (ValueError, KeyError, TypeError) as exc:
        raise Rejected("文件的格式不对，读不出内容") from exc
    output.write_text(text, encoding="utf-8")


def main() -> None:
    path, output = map(Path, sys.argv[1:3])
    try:
        convert(path, output)
    except Rejected as exc:
        print(json.dumps({"error": str(exc)}), flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
