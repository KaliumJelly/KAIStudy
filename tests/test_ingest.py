import json

from kaistudy.corpus import load_chunks
from kaistudy.ingest import MAX_CHARS, ingest, restore_radicals, split


def test_headings_start_new_chunks_and_are_kept_as_context():
    chunks = split("a.md", f"# 第一章\n\n## 注意力\n\n{'甲' * 300}\n\n## 位置编码\n\n{'乙' * 300}")
    assert [c.heading for c in chunks] == ["第一章", "第一章 > 位置编码"]
    assert [c.id for c in chunks] == ["a.md#0", "a.md#1"]


def test_code_is_kept_whole_and_its_comments_are_not_headings():
    code = "```python\n# 训练\n\nstep()\n```"
    [chunk] = split("a.md", f"# 训练循环\n\n说明\n\n{code}")
    assert code in chunk.text
    assert chunk.heading == "训练循环"


def test_pdf_code_comments_are_not_headings():
    markdown = "# **第1章 训练**\n\n# 计算损失 loss = f(x)\n\n正文"
    assert {c.heading for c in split("书.pdf", markdown)} == {"第1章 训练"}
    # 全书标题都不带标记时无从区分，按标题处理
    assert split("书.pdf", "# 第1章\n\n正文")[0].heading == "第1章"


def test_headings_drop_markup():
    markdown = '# **1.3** <u>LoRA</u> [微调](http://a.b) [¶](#lora "链接") [[lora]]\n\n正文'
    assert split("a.md", markdown)[0].heading == "1.3 LoRA 微调"


def test_long_blocks_are_split_without_losing_text():
    lines = "\n".join(f"第 {i} 行" for i in range(1000))
    chunks = split("a.md", lines)
    assert len(chunks) > 1
    assert max(len(c.text) for c in chunks) <= MAX_CHARS
    assert "\n".join(c.text for c in chunks) == lines


def test_logs_and_embedded_data_are_dropped():
    [chunk] = split("a.md", f"正文\n\n```\n{'loss 0.1 ' * 2000}\n```\n\n{'x' * 20_000}\n\n结尾")
    assert chunk.text == "正文\n\n结尾"


def test_ingest_reads_notebooks_and_skips_broken_files(settings):
    raw = settings.data_dir / "raw"
    raw.mkdir()
    cells = [
        {"cell_type": "markdown", "source": ["# 标题"]},
        {"cell_type": "code", "source": ["print(1)"], "outputs": [{"text": ["运行输出"]}]},
    ]
    (raw / "a.ipynb").write_text(json.dumps({"cells": cells}), encoding="utf-8")
    (raw / "broken.pdf").write_bytes(b"")
    [chunk] = ingest(settings)
    assert chunk.text == "# 标题\n\n```python\nprint(1)\n```"
    assert load_chunks(settings.chunks_file) == [chunk]


def test_radicals_become_ordinary_characters():
    assert restore_radicals("使⽤⻓⽂本") == "使用长文本"


def test_garbled_blocks_are_skipped_but_single_bad_characters_are_kept():
    readable = "这一段只有一个字符�坏了，其余内容都能正常阅读，不应该因此丢掉"
    [chunk] = split("a.md", f"{readable}\n\n第1��第4�是������")
    assert chunk.text == readable
