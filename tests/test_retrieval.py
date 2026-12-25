import pytest

from kaistudy.bm25 import BM25, tokenize
from kaistudy.retriever import Retriever, open_retriever, rrf


def test_chunk_ids_are_relative_and_ordered(chunks):
    assert [c.id for c in chunks][:2] == ["LLM/transformer.md#0", "LLM/transformer.md#1"]


def test_tokenize_handles_chinese_and_identifiers():
    tokens = tokenize("使用 torch.nn 计算梯度")
    assert {"torch.nn", "计算梯度", "计算", "算梯度"} <= set(tokens)


def test_bm25_ranks_matching_text_first_and_ignores_the_rest():
    index = BM25(["苹果 香蕉", "苹果 苹果", "西瓜"])
    assert index.search("苹果", 10) == [1, 0]


def test_rrf_prefers_items_found_by_both_routes():
    assert rrf([["a", "b"], ["c", "b"]])[0] == "b"


def test_search_merges_both_routes(chunks):
    retriever = Retriever(chunks, lambda query, limit: ["深度学习/优化.md#1"])
    ids = [c.id for c in retriever.search("位置编码", 5).chunks]
    assert set(ids) >= {"LLM/transformer.md#2", "深度学习/优化.md#1"}


def test_search_reports_when_vectors_fail(chunks):
    def broken(query, limit):
        raise RuntimeError("超时")

    result = Retriever(chunks, broken).search("学习率", 5)
    assert "超时" in result.warning
    assert result.chunks[0].doc == "深度学习/优化.md"


def test_rerank_decides_the_final_order(chunks):
    retriever = Retriever(chunks, lambda query, limit: ["深度学习/优化.md#1"], lambda q, found: found[::-1])
    plain = Retriever(chunks, lambda query, limit: ["深度学习/优化.md#1"])
    assert retriever.search("位置编码", 5).chunks == plain.search("位置编码", 5).chunks[::-1]


def test_search_survives_a_broken_reranker(chunks):
    def broken(query, found):
        raise RuntimeError("限流")

    result = Retriever(chunks, lambda query, limit: ["LLM/transformer.md#1"], broken).search("注意力", 5)
    assert result.chunks
    assert "限流" in result.warning


def test_open_without_index_falls_back_to_keywords(settings):
    result = open_retriever(settings).search("学习率", 5)
    assert "kaistudy index" in result.warning
    assert result.chunks


def test_read_stays_inside_the_document(chunks):
    retriever = Retriever(chunks, lambda query, limit: [])
    assert [c.index for c in retriever.read("深度学习/优化.md#0", 5, 5)] == [0, 1]
    with pytest.raises(KeyError):
        retriever.read("不存在#0", 1, 1)
