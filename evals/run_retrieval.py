"""检索评测：比较 BM25、向量和混合召回。

题目标注的是原文短语（evidence），片段里包含任意一条就算命中，
所以更换切分方式后不用重新标注。
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
import unicodedata
from collections.abc import Callable
from pathlib import Path

from kaistudy.config import load_settings
from kaistudy.corpus import Chunk, load_chunks
from kaistudy.retriever import CANDIDATES, Retriever, rrf
from kaistudy.vectors import Embedder, VectorStore

HERE = Path(__file__).parent
TOP_K = 5


def squash(text: str) -> str:
    """去掉空白：PDF 会在词语中间换行。"""
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text)).lower()


def load_questions() -> list[dict]:
    lines = (HERE / "questions.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def first_hit(results: list[Chunk], evidence: list[str]) -> int | None:
    phrases = [squash(phrase) for phrase in evidence]
    for rank, chunk in enumerate(results, 1):
        text = squash(chunk.text)
        if any(phrase in text for phrase in phrases):
            return rank
    return None


def summarize(ranks: list[int | None]) -> dict[str, float]:
    found = [rank for rank in ranks if rank is not None]
    return {
        "hit@1": sum(rank == 1 for rank in found) / len(ranks),
        f"hit@{TOP_K}": len(found) / len(ranks),
        f"mrr@{TOP_K}": sum(1 / rank for rank in found) / len(ranks),
    }


def mcnemar(a: list[int | None], b: list[int | None]) -> tuple[int, int, float]:
    """配对检验：返回只有 a 命中、只有 b 命中的题数和精确 p 值。"""
    wins = sum(x is not None and y is None for x, y in zip(a, b, strict=True))
    losses = sum(x is None and y is not None for x, y in zip(a, b, strict=True))
    n = wins + losses
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n
    return wins, losses, min(1.0, 2 * tail)


def main() -> None:
    parser = argparse.ArgumentParser(description="检索评测")
    parser.add_argument("--bm25-only", action="store_true", help="只跑 BM25，不调用 API")
    args = parser.parse_args()

    settings = load_settings()
    chunks = load_chunks(settings.chunks_file)
    # 无答案的题没有可命中的片段，留给 Agent 的端到端评测使用。
    questions = [q for q in load_questions() if q["evidence"]]

    if args.bm25_only:
        retriever = Retriever(chunks, lambda query, limit: [])
    else:
        embedder, store = Embedder(settings), VectorStore(settings)
        retriever = Retriever(chunks, lambda q, limit: store.search(embedder.embed([q])[0], limit))

    def bm25(query: str) -> list[str]:
        return retriever.keyword_search(query, CANDIDATES)

    def dense(query: str) -> list[str]:
        return retriever.vector_search(query, CANDIDATES)

    variants: dict[str, Callable[[str], list[str]]] = {"bm25": bm25}
    if not args.bm25_only:
        variants |= {"dense": dense, "hybrid": lambda q: rrf([bm25(q), dense(q)])}

    ranks: dict[str, list[int | None]] = {}
    for name, search in variants.items():
        start = time.perf_counter()
        found = [retriever.to_chunks(search(q["question"]), TOP_K) for q in questions]
        seconds = (time.perf_counter() - start) / len(questions)
        ranks[name] = [first_hit(c, q["evidence"]) for c, q in zip(found, questions, strict=True)]
        print(f"{name:7}", _format(ranks[name]), f"平均 {seconds:.2f}s")
        for kind in dict.fromkeys(q["type"] for q in questions):
            part = [r for r, q in zip(ranks[name], questions, strict=True) if q["type"] == kind]
            print(f"  {kind:13}", _format(part), f"n={len(part)}")

    for other in ranks.keys() - {"hybrid"} if "hybrid" in ranks else ():
        wins, losses, p = mcnemar(ranks["hybrid"], ranks[other])
        print(f"hybrid 对 {other}：多命中 {wins}，少命中 {losses}，p={p:.3f}")


def _format(ranks: list[int | None]) -> str:
    return "  ".join(f"{name} {value:.3f}" for name, value in summarize(ranks).items())


if __name__ == "__main__":
    main()
