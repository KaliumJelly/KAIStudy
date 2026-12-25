"""BM25 关键词召回，用倒排表实现，只计算包含查询词的片段。"""
from __future__ import annotations

import heapq
import math
import re
from collections import Counter, defaultdict

from kaistudy.corpus import Chunk, normalize

_WORD = re.compile(r"[a-z_][a-z0-9_./\-]*|\d+\.\d+\.\d+|\d+")
_CHINESE = re.compile(r"[\u4e00-\u9fff]{2,}")
_SYMBOL = re.compile(r"[φδϵεσλβγμπτω∞∑√≤≥≈≠±×÷]")


def tokenize(text: str) -> list[str]:
    """英文和数字按词切分；中文取整段加 2-gram、3-gram，不依赖分词词典。"""
    text = normalize(text)
    tokens = _WORD.findall(text)
    for segment in _CHINESE.findall(text):
        tokens.append(segment)
        for n in (2, 3):
            tokens.extend(segment[i : i + n] for i in range(len(segment) - n + 1))
    tokens.extend(_SYMBOL.findall(text))
    return tokens


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        lengths: list[int] = []
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, text in enumerate(texts):
            counts = Counter(tokenize(text))
            lengths.append(sum(counts.values()))
            for token, freq in counts.items():
                postings[token].append((i, freq))

        n = len(texts)
        average = sum(lengths) / n
        self._k1 = k1
        self._norm = [k1 * (1 - b + b * length / average) for length in lengths]
        self._postings = dict(postings)
        self._idf = {
            token: math.log(1 + (n - len(docs) + 0.5) / (len(docs) + 0.5))
            for token, docs in postings.items()
        }

    def search(self, query: str, limit: int) -> list[int]:
        """返回得分最高的片段下标，得分相同时按原顺序。"""
        scores: dict[int, float] = defaultdict(float)
        for token, count in Counter(tokenize(query)).items():
            for i, freq in self._postings.get(token, ()):
                gain = freq * (self._k1 + 1) / (freq + self._norm[i])
                scores[i] += count * self._idf[token] * gain
        return heapq.nsmallest(limit, scores, key=lambda i: (-scores[i], i))


def searchable_text(chunk: Chunk) -> str:
    """文档路径和标题也参与匹配，方便按书名、章节名查找。"""
    return f"{chunk.text}\n{chunk.doc}\n{chunk.heading}"
