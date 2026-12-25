"""检索评测：比较关键词、向量、混合三种召回，各自加和不加重排。

evidence 是标准原文，分成一到三处（跨来源题有多处）。每处有一条或多条短语，
片段里包含任意一条就算找到这一处。标的是原文而不是片段 id，更换切分方式后不用重新标注。
"""
from __future__ import annotations

import argparse
import json
import math
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from kaistudy.config import load_settings
from kaistudy.corpus import Chunk, load_chunks
from kaistudy.rerank import Reranker
from kaistudy.retriever import KEYWORD_CANDIDATES, VECTOR_CANDIDATES, Retriever, rrf
from kaistudy.vectors import Embedder, VectorStore

HERE = Path(__file__).parent
RESULTS = HERE / "results.jsonl"
TOP_K = 5
AGENT_TYPES = {"multi_source", "unanswerable"}
FINAL = "hybrid+rerank"  # search 工具实际使用的方案


def squash(text: str) -> str:
    """去掉空白：PDF 会在词语中间换行。"""
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text)).lower()


def load_questions(name: str = "questions.jsonl") -> list[dict]:
    lines = (HERE / name).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def found_ranks(results: list[Chunk], evidence: list[list[str]]) -> list[int | None]:
    """每一处标准原文最早出现在第几条结果里，没有就是 None。"""
    texts = [squash(chunk.text) for chunk in results]

    def first(phrases: list[str]) -> int | None:
        wanted = [squash(phrase) for phrase in phrases]
        return next((i for i, text in enumerate(texts, 1) if any(p in text for p in wanted)), None)

    return [first(phrases) for phrases in evidence]


def is_hit(ranks: list[int | None]) -> bool:
    return all(rank is not None and rank <= TOP_K for rank in ranks)


def summarize(per_question: list[list[int | None]]) -> dict[str, float]:
    """hit@5：前 5 条找全的题；recall@5：平均找到几成；candidates：全部候选里找到几成。"""
    n = len(per_question)
    return {
        f"hit@{TOP_K}": sum(map(is_hit, per_question)) / n,
        f"recall@{TOP_K}": sum(
            sum(r is not None and r <= TOP_K for r in ranks) / len(ranks) for ranks in per_question
        ) / n,
        "candidates": sum(sum(r is not None for r in ranks) / len(ranks) for ranks in per_question) / n,
    }


def mcnemar(a: list[bool], b: list[bool]) -> tuple[int, int, float]:
    """配对检验：返回只有 a 命中、只有 b 命中的题数和精确 p 值。"""
    wins = sum(x and not y for x, y in zip(a, b, strict=True))
    losses = sum(y and not x for x, y in zip(a, b, strict=True))
    n = wins + losses
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n
    return wins, losses, min(1.0, 2 * tail)


def run(questions: list[dict]) -> list[dict]:
    """调用 API 检索，返回每道题在每个方案下的结果顺序。"""
    settings = load_settings()
    texts = [q["question"] for q in questions]
    retriever = Retriever(load_chunks(settings.chunks_file), lambda query, limit: [])
    embedder, index, reranker = Embedder(settings), VectorStore(settings).load(), Reranker(settings)

    with ThreadPoolExecutor(8) as pool:
        vectors = list(pool.map(lambda text: embedder.embed([text])[0], texts))
        # 单路的候选数等于混合两路之和，让重排拿到同样多的候选。
        wide = KEYWORD_CANDIDATES + VECTOR_CANDIDATES
        keyword = [retriever.keyword_search(text, wide) for text in texts]
        vector = [index.search(v, wide) for v in vectors]
        recalled = {
            "bm25": keyword,
            "vector": vector,
            "hybrid": [
                rrf([k[:KEYWORD_CANDIDATES], v[:VECTOR_CANDIDATES]])
                for k, v in zip(keyword, vector, strict=True)
            ],
        }
        arms = {}
        for name, ids in recalled.items():
            arms[name] = [retriever.to_chunks(i) for i in ids]
            arms[f"{name}+rerank"] = list(pool.map(reranker.rerank, texts, arms[name]))
    return [
        {"id": q["id"], **{arm: [c.id for c in found[i]] for arm, found in arms.items()}}
        for i, q in enumerate(questions)
    ]


def report(questions: list[dict], results: list[dict]) -> None:
    chunks = {chunk.id: chunk for chunk in load_chunks(load_settings().chunks_file)}
    arms = [key for key in results[0] if key != "id"]
    ranks = {
        arm: [
            found_ranks([chunks[i] for i in row[arm]], q["evidence"])
            for q, row in zip(questions, results, strict=True)
        ]
        for arm in arms
    }
    kinds = list(dict.fromkeys(q["type"] for q in questions))
    for arm in arms:
        print(f"{arm:14}", _format(ranks[arm]))
        for kind in kinds:
            part = [r for r, q in zip(ranks[arm], questions, strict=True) if q["type"] == kind]
            print(f"  {kind:14}", _format(part), f"n={len(part)}")

    print(f"\n{FINAL} 对其他方案（只有前者命中 / 只有后者命中 / p）")
    hits = {arm: list(map(is_hit, ranks[arm])) for arm in arms}
    for arm in arms:
        if arm != FINAL:
            wins, losses, p = mcnemar(hits[FINAL], hits[arm])
            print(f"  {arm:14} {wins} / {losses} / {p:.4f}")


def _format(per_question: list[list[int | None]]) -> str:
    return "  ".join(f"{name} {value:.3f}" for name, value in summarize(per_question).items())


def main() -> None:
    parser = argparse.ArgumentParser(description="检索评测")
    parser.add_argument("--rescore", action="store_true", help="用上次的检索结果重新算分，不调用 API")
    args = parser.parse_args()

    # 没有答案的题没有可命中的原文；综合多处的题需要拆开多次搜索。两类都留给 Agent 的端到端评测。
    questions = [q for q in load_questions() if q["type"] not in AGENT_TYPES]
    if args.rescore:
        rows = {row["id"]: row for row in map(json.loads, RESULTS.read_text(encoding="utf-8").splitlines())}
        results = [rows[q["id"]] for q in questions]
    else:
        results = run(questions)
        RESULTS.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in results), encoding="utf-8"
        )
    report(questions, results)


if __name__ == "__main__":
    main()
