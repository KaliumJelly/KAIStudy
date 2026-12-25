"""把目录下的 Notebook 转成同名 Markdown，保留原文件。"""
import sys
from pathlib import Path

from nbconvert import MarkdownExporter

from kaistudy.config import load_settings


def convert_notebooks(directory: Path) -> int:
    failed = 0
    for path in sorted(directory.rglob("*.ipynb")):
        try:
            markdown, resources = MarkdownExporter().from_filename(str(path))
        except Exception as exc:
            failed += 1
            print(f"转换失败 {path.name}：{exc}", file=sys.stderr)
            continue
        path.with_suffix(".md").write_text(markdown, encoding="utf-8")
        for name, content in resources["outputs"].items():
            (path.parent / name).write_bytes(content)
        print(f"已转换 {path.name}")
    return failed


if __name__ == "__main__":
    sys.exit(1 if convert_notebooks(load_settings().data_dir / "processed") else 0)
