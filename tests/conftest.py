import pytest

from kaistudy.config import Settings
from kaistudy.corpus import Chunk, load_chunks, save_chunks

DOCS = {
    "LLM/transformer.md": ["注意力机制让模型关注重要的词", "多头注意力并行计算多组注意力", "位置编码补充顺序信息"],
    "深度学习/优化.md": ["学习率决定参数更新的步长", "Adam 结合动量和自适应学习率"],
}


@pytest.fixture
def settings(tmp_path):
    settings = Settings(data_dir=tmp_path, embedding_api_key="test", embedding_dimensions=4)
    save_chunks(
        [Chunk(doc, i, text, "第一章") for doc, texts in DOCS.items() for i, text in enumerate(texts)],
        settings.chunks_file,
    )
    return settings


@pytest.fixture
def chunks(settings):
    return load_chunks(settings.chunks_file)
