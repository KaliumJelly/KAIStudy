"""检索评测：同一批问题跑多种方案，分别按“正确片段”和“正确文件”统计命中。

用法：
    uv run python -m evals.run_retrieval                 # 全部方案，需要 API Key 和索引
    uv run python -m evals.run_retrieval --only bm25     # 只跑关键词召回，不调用 API
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from evals.legacy import LegacyPipeline
from kaistudy.config import load_settings
from kaistudy.corpus import Chunk, load_chunks
from kaistudy.retriever import CANDIDATES, Retriever, rrf
from kaistudy.vectors import Embedder, VectorStore

HERE = Path(__file__).parent
KS = (1, 3, 4, 5, 10)
VARIANTS = {
    "bm25": "只用 BM25",
    "dense": "只用向量",
    "hybrid": "BM25 + 向量 + RRF（现行方案）",
    "hybrid_exact": "现行方案 + 精确匹配",
    "hybrid_rerank": "现行方案 + 重排前 8",
    "v1_recall": "v1 多查询多路召回 + RRF",
    "v1_full": "v1 完整流程（含重排）",
}


def load_questions() -> list[dict]:
    with (HERE / "questions.jsonl").open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def first_hit(results: list[Chunk], accept: Callable[[Chunk], bool]) -> int | None:
    """第一个命中结果的名次，从 1 开始。"""
    return next((rank for rank, chunk in enumerate(results, 1) if accept(chunk)), None)


def score(results: list[Chunk], references: list[Chunk]) -> dict[str, int | None]:
    texts = {chunk.text_hash for chunk in references}
    docs = {chunk.doc for chunk in references}
    return {
        "chunk": first_hit(results, lambda chunk: chunk.text_hash in texts),
        "file": first_hit(results, lambda chunk: chunk.doc in docs),
    }


def summarize(ranks: list[int | None]) -> dict[str, float]:
    n = len(ranks)
    summary = {f"hit@{k}": sum(r is not None and r <= k for r in ranks) / n for k in KS}
    summary["mrr@10"] = sum(1 / r for r in ranks if r is not None and r <= 10) / n
    return {name: round(value, 4) for name, value in summary.items()}


def compare(a: list[int | None], b: list[int | None], k: int) -> dict[str, float | int]:
    """配对比较 hit@k：只看两种方案结果不同的题，p 值来自精确 McNemar 检验。"""
    hits = [(x is not None and x <= k, y is not None and y <= k) for x, y in zip(a, b, strict=True)]
    wins = sum(x and not y for x, y in hits)
    losses = sum(y and not x for x, y in hits)
    n = wins + losses
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n if n else 1.0
    return {"wins": wins, "losses": losses, "p": round(min(1.0, 2 * tail), 4)}


def main() -> None:
    parser = argparse.ArgumentParser(description="检索评测")
    parser.add_argument("--only", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    args = parser.parse_args()

    settings = load_settings()
    chunks = load_chunks(settings.chunks_file)
    by_id = {chunk.id: chunk for chunk in chunks}
    questions = load_questions()

    if args.only == ["bm25"]:
        embed = vector_search = _not_available
    else:
        embedder = Embedder(settings)
        store = VectorStore(settings)
        if store.count() != len(chunks):
            raise SystemExit(f"索引有 {store.count()} 个片段，资料有 {len(chunks)} 个，请先运行 kaistudy index")
        embed = embedder.embed

        def vector_search(query: str, limit: int) -> list[str]:
            return store.search(embed([query])[0], limit)

    retriever = Retriever(chunks, vector_search)
    legacy = LegacyPipeline(chunks, vector_search, embed)

    def hybrid(query: str) -> list[list[str]]:
        return [retriever.keyword_search(query, CANDIDATES), vector_search(query, CANDIDATES)]

    pipelines: dict[str, Callable[[str], list[str]]] = {
        "bm25": lambda q: retriever.keyword_search(q, CANDIDATES),
        "dense": lambda q: vector_search(q, CANDIDATES),
        "hybrid": lambda q: rrf(hybrid(q)),
        "hybrid_exact": lambda q: rrf([*hybrid(q), legacy.exact(q, CANDIDATES)]),
        "hybrid_rerank": lambda q: legacy.rerank(q, rrf(hybrid(q))[:8]),
        "v1_recall": legacy.recall,
        "v1_full": lambda q: legacy.rerank(q, legacy.recall(q)),
    }

    details = []
    summary: dict[str, dict] = {}
    ranks: dict[str, dict[str, list[int | None]]] = {}
    for name in args.only:
        rows = []
        for question in questions:
            start = time.perf_counter()
            ids = pipelines[name](question["question"])
            elapsed = time.perf_counter() - start
            results = retriever.to_chunks(ids, max(KS))
            rank = score(results, [by_id[i] for i in question["references"]])
            rows.append({"variant": name, **question, "results": [c.id for c in results], "rank": rank, "seconds": round(elapsed, 4)})
        details += rows
        ranks[name] = {level: [row["rank"][level] for row in rows] for level in ("chunk", "file")}
        seconds = sorted(row["seconds"] for row in rows)
        summary[name] = {
            "description": VARIANTS[name],
            "chunk": summarize(ranks[name]["chunk"]),
            "file": summarize(ranks[name]["file"]),
            "seconds_p50": statistics.median(seconds),
            "seconds_p95": seconds[math.ceil(len(seconds) * 0.95) - 1],
        }
        chunk, file = summary[name]["chunk"], summary[name]["file"]
        print(f"{name:14} 片段 hit@5 {chunk['hit@5']:.1%}  mrr {chunk['mrr@10']:.3f} | 文件 hit@5 {file['hit@5']:.1%}")

    if "hybrid" in ranks:
        for name in ranks.keys() - {"hybrid"}:
            summary[name]["hybrid_vs_this_chunk_hit@5"] = compare(
                ranks["hybrid"]["chunk"], ranks[name]["chunk"], 5
            )

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    report = {
        "time": stamp,
        "questions": len(questions),
        "chunks": len(chunks),
        "embedding": None if args.only == ["bm25"] else settings.collection,
        "candidates": CANDIDATES,
        "variants": summary,
    }
    for folder, suffix, text in (
        ("results", "json", json.dumps(report, ensure_ascii=False, indent=2) + "\n"),
        ("runs", "jsonl", "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in details)),
    ):
        path = HERE / folder / f"retrieval-{stamp}.{suffix}"
        path.parent.mkdir(exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(path)


def _not_available(*_: object) -> list:
    raise RuntimeError("--only bm25 不使用向量")


if __name__ == "__main__":
    main()
