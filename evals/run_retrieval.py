"""检索评测：比较 BM25、向量和混合（RRF）召回，默认都经过重排。

题目标注的是原文短语（evidence），片段里包含任意一条就算命中，
所以更换切分方式后不用重新标注。
"""
from __future__ import annotations

import argparse
import json
import math
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

from kaistudy.config import load_settings
from kaistudy.corpus import Chunk, load_chunks
from kaistudy.rerank import Reranker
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
    """recall 是全部候选里有没有答案，反映召回；hit@5 反映排序。"""

    def hit(k: int) -> float:
        return sum(rank is not None and rank <= k for rank in ranks) / len(ranks)

    mrr = sum(1 / rank for rank in ranks if rank is not None and rank <= TOP_K) / len(ranks)
    recall = sum(rank is not None for rank in ranks) / len(ranks)
    return {"hit@1": hit(1), f"hit@{TOP_K}": hit(TOP_K), "recall": recall, f"mrr@{TOP_K}": mrr}


def mcnemar(a: list[int | None], b: list[int | None]) -> tuple[int, int, float]:
    """对 hit@5 做配对检验：返回只有 a 命中、只有 b 命中的题数和精确 p 值。"""
    hits = [(x is not None and x <= TOP_K, y is not None and y <= TOP_K) for x, y in zip(a, b, strict=True)]
    wins = sum(x and not y for x, y in hits)
    losses = sum(y and not x for x, y in hits)
    n = wins + losses
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n
    return wins, losses, min(1.0, 2 * tail)


def main() -> None:
    parser = argparse.ArgumentParser(description="检索评测")
    parser.add_argument("--bm25-only", action="store_true", help="只跑 BM25，不调用 API")
    parser.add_argument("--no-rerank", action="store_true", help="去掉重排，用于消融")
    parser.add_argument("--limit", type=int, help="只跑前几题，用来试通接口")
    args = parser.parse_args()

    settings = load_settings()
    chunks = load_chunks(settings.chunks_file)
    # 无答案的题没有可命中的片段，留给 Agent 的端到端评测使用。
    questions = [q for q in load_questions() if q["evidence"]][: args.limit]
    texts = [q["question"] for q in questions]

    retriever = Retriever(chunks, lambda query, limit: [])
    recalled = {"bm25": [retriever.keyword_search(text, CANDIDATES) for text in texts]}
    if not args.bm25_only:
        embedder, store = Embedder(settings), VectorStore(settings)
        with ThreadPoolExecutor(8) as pool:
            vectors = list(pool.map(lambda text: embedder.embed([text])[0], texts))
        wide = [store.search(vector, 2 * CANDIDATES) for vector in vectors]
        recalled["dense"] = [ids[:CANDIDATES] for ids in wide]
        # 混合召回最多有 40 条候选，用同样 40 条的向量召回作对照。
        recalled["dense40"] = wide
        recalled["hybrid"] = [
            rrf(list(pair)) for pair in zip(recalled["bm25"], recalled["dense"], strict=True)
        ]
    results = {
        name: [retriever.to_chunks(ids, len(ids)) for ids in per_question]
        for name, per_question in recalled.items()
    }
    if not (args.bm25_only or args.no_rerank):
        reranker = Reranker(settings)
        for name, candidates in results.items():
            with ThreadPoolExecutor(8) as pool:
                results[name] = list(pool.map(reranker.rerank, texts, candidates))

    ranks = {
        name: [first_hit(c, q["evidence"]) for c, q in zip(found, questions, strict=True)]
        for name, found in results.items()
    }
    for name, values in ranks.items():
        print(f"{name:12}", _format(values))
        for kind in dict.fromkeys(q["type"] for q in questions):
            part = [r for r, q in zip(values, questions, strict=True) if q["type"] == kind]
            print(f"  {kind:12}", _format(part), f"n={len(part)}")

    print(f"\n配对比较 hit@{TOP_K}（前者多命中 / 后者多命中 / p）")
    for a, b in combinations(ranks, 2):
        wins, losses, p = mcnemar(ranks[a], ranks[b])
        print(f"{a} 对 {b}：{wins} / {losses} / {p:.3f}")

    # 逐题明细，用来检查没命中的题。
    detail = settings.data_dir / "eval_detail.jsonl"
    with detail.open("w", encoding="utf-8") as f:
        for i, question in enumerate(questions):
            row = {
                "id": question["id"],
                "rank": {name: ranks[name][i] for name in ranks},
                "top": {name: [c.id for c in found[i][:TOP_K]] for name, found in results.items()},
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"\n逐题明细：{detail}")


def _format(ranks: list[int | None]) -> str:
    return "  ".join(f"{name} {value:.3f}" for name, value in summarize(ranks).items())


if __name__ == "__main__":
    main()
