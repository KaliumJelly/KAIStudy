import json

import pytest

from kaistudy.config import Settings
from kaistudy.corpus import load_chunks

DOCS = {
    "LLM/transformer": ["注意力机制让模型关注重要的词", "多头注意力并行计算多组注意力", "位置编码补充顺序信息"],
    "深度学习/优化": ["学习率决定参数更新的步长", "Adam 结合动量和自适应学习率"],
}


@pytest.fixture
def settings(tmp_path):
    for doc, texts in DOCS.items():
        path = tmp_path / "chunks" / f"{doc}_chunks.jsonl"
        path.parent.mkdir(parents=True)
        rows = [{"text": text, "metadata": {"Header_1": "第一章", "Header_2": doc}} for text in texts]
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return Settings(data_dir=tmp_path, embedding_api_key="test", embedding_dimensions=4)


@pytest.fixture
def chunks(settings):
    return load_chunks(settings.chunks_dir)
