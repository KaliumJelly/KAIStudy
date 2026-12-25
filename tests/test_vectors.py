from qdrant_client import QdrantClient

from kaistudy.corpus import Chunk
from kaistudy.retriever import open_retriever
from kaistudy.vectors import VectorStore


class FakeEmbedder:
    def __init__(self):
        self.texts = []

    def __call__(self, texts):
        self.texts += texts
        return [[1.0, float("学习率" in t), float("注意力" in t), 0.0] for t in texts]


def test_sync_only_embeds_what_changed(settings, chunks):
    store = VectorStore(settings, QdrantClient(":memory:"))
    embed = FakeEmbedder()
    assert store.sync(chunks, embed, 2) == {"added": 5, "deleted": 0, "total": 5}
    assert set(store.load().search([1.0, 1.0, 0.0, 0.0], 2)) == {"深度学习/优化.md#0", "深度学习/优化.md#1"}

    changed = [*chunks[:3], Chunk("深度学习/优化.md", 0, "学习率预热", "第一章")]
    embed.texts.clear()
    assert store.sync(changed, embed, 2) == {"added": 1, "deleted": 2, "total": 4}
    assert embed.texts == ["深度学习/优化.md\n第一章\n学习率预热"]
    assert store.count() == 4


def test_interrupted_sync_resumes(settings, chunks):
    store = VectorStore(settings, QdrantClient(":memory:"))
    embed = FakeEmbedder()

    def fails_on_last_batch(texts):
        if any("Adam" in t for t in texts):
            raise ConnectionError
        return embed(texts)

    try:
        store.sync(chunks, fails_on_last_batch, 2)
    except ConnectionError:
        pass
    saved = store.count()
    assert 0 < saved < 5
    assert store.sync(chunks, embed, 2)["added"] == 5 - saved


def test_index_persists_on_disk(settings, chunks):
    store = VectorStore(settings)
    store.sync(chunks, FakeEmbedder(), 2)
    store.close()
    assert VectorStore(settings).count() == 5


def test_clients_share_the_index(settings, chunks, monkeypatch):
    store = VectorStore(settings)
    store.sync(chunks, FakeEmbedder(), 2)
    store.close()
    monkeypatch.setattr("kaistudy.vectors.Embedder.embed", lambda self, texts: [[1.0, 1.0, 0.0, 0.0]])
    monkeypatch.setattr("kaistudy.rerank.Reranker.rerank", lambda self, query, chunks: chunks)
    first, second = open_retriever(settings), open_retriever(settings)
    assert first.search("学习率", 2).warning is None
    assert second.search("学习率", 2).warning is None
