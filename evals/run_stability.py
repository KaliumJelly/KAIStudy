"""稳定性测试：耗时、重复检索是否一致、外部接口故障、两个进程同时使用。"""
from __future__ import annotations

import random
import socket
import subprocess
import sys
import time
from dataclasses import replace

from evals.run_retrieval import TOP_K, load_questions
from kaistudy.config import load_settings
from kaistudy.corpus import load_chunks
from kaistudy.rerank import Reranker
from kaistudy.retriever import Retriever
from kaistudy.vectors import Embedder, VectorStore

SAMPLE = 50
ROUNDS = 3


def percentile(values: list[float], q: float) -> float:
    return sorted(values)[min(len(values) - 1, int(len(values) * q))]


def main() -> None:
    settings = load_settings()
    chunks, store = load_chunks(settings.chunks_file), VectorStore(settings)
    index = store.load()
    store.close()
    spent: dict[str, float] = {}

    def timed(name, func):
        def wrapper(*args):
            start = time.perf_counter()
            try:
                return func(*args)
            finally:
                spent[name] = time.perf_counter() - start

        return wrapper

    def build(embedding_url: str, rerank_url: str) -> Retriever:
        embed = timed("向量化", Embedder(replace(settings, embedding_base_url=embedding_url)).embed)
        rerank = timed("重排", Reranker(replace(settings, rerank_url=rerank_url)).rerank)
        return Retriever(chunks, lambda query, n: index.search(embed([query])[0], n), rerank)

    normal = build(settings.embedding_base_url, settings.rerank_url)
    questions = random.Random(0).sample([q["question"] for q in load_questions()], SAMPLE)

    # 逐个检索，不并发：并发时测到的主要是接口限流。
    times: dict[str, list[float]] = {"总耗时": [], "向量化": [], "重排": [], "本地检索": []}
    tops: dict[str, list[tuple[str, ...]]] = {question: [] for question in questions}
    warnings = 0
    for done in range(ROUNDS):
        for i, question in enumerate(questions, 1):
            start = time.perf_counter()
            result = normal.search(question, TOP_K)
            total = time.perf_counter() - start
            warnings += result.warning is not None
            tops[question].append(tuple(chunk.id for chunk in result.chunks))
            times["总耗时"].append(total)
            times["向量化"].append(spent["向量化"])
            times["重排"].append(spent["重排"])
            times["本地检索"].append(total - spent["向量化"] - spent["重排"])
            n, total_n = done * SAMPLE + i, ROUNDS * SAMPLE
            print(f"\r[{'█' * (30 * n // total_n):<30}] {n}/{total_n}", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    print(f"{SAMPLE} 题 × {ROUNDS} 遍，出现警告 {warnings} 次")
    for name, values in times.items():
        print(f"  {name}：P50 {percentile(values, 0.5):.2f} 秒，P95 {percentile(values, 0.95):.2f} 秒")
    same_order = sum(len(set(runs)) == 1 for runs in tops.values())
    same_items = sum(len(set(map(frozenset, runs))) == 1 for runs in tops.values())
    print(f"  前 {TOP_K} 条完全一致 {same_order}/{SAMPLE}，内容一致只是顺序不同也算 {same_items}/{SAMPLE}")

    print("外部接口故障")
    with socket.create_server(("127.0.0.1", 0), backlog=50) as silent:  # 能连上但从不回复
        hang = f"http://127.0.0.1:{silent.getsockname()[1]}"
        dead = "http://127.0.0.1:9"  # 拒绝连接
        for label, embedding_url, rerank_url in [
            ("向量接口拒绝连接", dead, settings.rerank_url),
            ("重排接口拒绝连接", settings.embedding_base_url, dead),
            ("两个接口都拒绝连接", dead, dead),
            ("重排接口不响应", settings.embedding_base_url, hang),
            ("向量接口不响应", hang, settings.rerank_url),
        ]:
            broken = build(embedding_url, rerank_url)
            start = time.perf_counter()
            result = broken.search(questions[0], TOP_K)
            print(
                f"  {label}：返回 {len(result.chunks)} 条，用时 {time.perf_counter() - start:.1f} 秒，"
                f"{(result.warning or '没有警告')[:60]}",
                flush=True,
            )

    print("同时启动 3 个进程检索")
    command = [sys.executable, "-c", "from kaistudy.cli import main; main()", "search", questions[0]]
    start = time.perf_counter()
    running = [
        subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, encoding="utf-8")
        for _ in range(3)
    ]
    outputs = [process.communicate()[0] for process in running]
    degraded = sum("[注意]" in output for output in outputs)
    print(
        f"  {sum(p.returncode == 0 for p in running)} 个成功，{degraded} 个降级，"
        f"结果一致：{len(set(outputs)) == 1}，全部完成用时 {time.perf_counter() - start:.1f} 秒"
    )


if __name__ == "__main__":
    main()
