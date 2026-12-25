"""v1 的完整检索流程，只用于和新流程对比，得出结论后可以删除。

v1：规则改写出多条查询，BM25、向量、精确匹配多路召回，RRF 取前 8，再用 embedding 重排。
与原实现的唯一差别：重排时超长片段直接截断，不做句子级抽取。
"""
from __future__ import annotations

import math
import re
from collections.abc import Callable

from kaistudy.bm25 import BM25, tokenize
from kaistudy.corpus import Chunk, normalize
from kaistudy.retriever import rrf

Embed = Callable[[list[str]], list[list[float]]]


class LegacyPipeline:
    def __init__(self, chunks: list[Chunk], vector_search: Callable[[str, int], list[str]], embed: Embed):
        self._chunks = {chunk.id: chunk for chunk in chunks}
        self._ids = list(self._chunks)
        self._bm25 = BM25([f"{chunk.text}\n{_metadata(chunk)}" for chunk in chunks])
        self._compact = [_compact(f"{normalize(chunk.text)} {normalize(_metadata(chunk))}") for chunk in chunks]
        self._vector_search = vector_search
        self._embed = embed

    def recall(self, question: str) -> list[str]:
        dense, bm25, exact = _queries(question)
        rankings = [self._vector_search(q, 8) for q in dense]
        rankings += [[self._ids[i] for i in self._bm25.search(q, 16)] for q in bm25]
        rankings += [self.exact(q, 8) for q in exact]
        return rrf(rankings)[:8]

    def exact(self, query: str, limit: int) -> list[str]:
        """整句命中优先，其次是所有关键词都出现。"""
        whole = _compact(query)
        terms = _dedupe([_compact(t) for t in [*_special_terms(query), *dict.fromkeys(tokenize(query))]], 12)
        full = [i for i, text in enumerate(self._compact) if whole and whole in text]
        seen = set(full)
        partial = [
            i
            for i, text in enumerate(self._compact)
            if i not in seen and terms and all(term in text for term in terms)
        ]
        return [self._ids[i] for i in (full + partial)[:limit]]

    def rerank(self, question: str, ids: list[str]) -> list[str]:
        if not ids:
            return []
        texts = [f"{_metadata(self._chunks[i])}\n{self._chunks[i].text}"[:2600] for i in ids]
        query, *documents = self._embed([question, *texts])
        scores = [_cosine(query, document) for document in documents]
        return [i for _, i in sorted(zip(scores, ids, strict=True), key=lambda pair: -pair[0])]


def _queries(question: str) -> tuple[list[str], list[str], list[str]]:
    terms = _special_terms(question)
    tokens = list(dict.fromkeys(tokenize(question)))
    lexical = " ".join((terms or tokens)[:12]) or question
    term_query = " ".join(terms[:10])
    dense = _dedupe([question, lexical], 3)
    bm25 = _dedupe([lexical, question, term_query], 4)
    exact = _dedupe([term_query, lexical, question], 2) if terms else []
    return dense, bm25, exact


def _special_terms(query: str) -> list[str]:
    patterns = [
        r"`([^`]+)`",
        r"'([^']+)'",
        r'"([^"]+)"',
        r"\b[A-Za-z_][A-Za-z0-9_./\-]*\b",
        r"\.[A-Za-z0-9_]+",
        r"\b(?:19|20)\d{2}\b",
        r"\b\d+(?:\.\d+){1,}\b",
        r"\b\d+\b",
        r"[Φφδϵεσλβγμπτω∞∑√≤≥≈≠±×÷]",
    ]
    found = [term.strip() for pattern in patterns for term in re.findall(pattern, query)]
    return [term for term in dict.fromkeys(found) if term]


def _dedupe(values: list[str], limit: int) -> list[str]:
    unique: dict[str, str] = {}
    for value in values:
        if value.strip():
            unique.setdefault(normalize(value), value.strip())
    return list(unique.values())[:limit]


def _compact(text: str) -> str:
    return re.sub(r"[^\w\u4e00-\u9fff./\-_()=*+,]+", "", normalize(text))


def _metadata(chunk: Chunk) -> str:
    return f"{chunk.doc} {chunk.heading.replace(' > ', ' ')}"


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return dot / (math.hypot(*a) * math.hypot(*b))
