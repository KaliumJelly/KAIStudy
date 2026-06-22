"""
检索评估脚本：评估 rewrite + Qdrant Dense/BM25/Exact 多路召回 + RRF + embedding-3 bi-encoder rerank。

输出：
- retrieval_eval_summary.json
- retrieval_eval_logs.jsonl：人工检查用日志，候选只保留 preview
- retrieval_results_cache.jsonl：生成评估可复用缓存，候选保留完整字段

指标：Recall@K、NDCG@K、MRR@K、ReferenceHit@K
说明：not_answerable / NOT_FOUND 样本会写入日志和缓存，但不参与检索指标均值。
"""
import os
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from zhipuai import ZhipuAI as NativeZhipuAI

from rag import core
from rag import vector_store as qdrant_backend

API_KEY_PATH = os.getenv("GLM_API_KEY_PATH", "GLM_API.txt")
PERSIST_DIRECTORY = os.getenv("RAG_PERSIST_DIRECTORY", "./storage2/vector_index2")
JSONL_DATA_DIR = os.getenv("RAG_JSONL_DATA_DIR", "./Data2/chunk2")
DATASET_PATH = os.getenv("EVAL_DATASET_PATH", "./eval_dataset.json")
OUTPUT_DIR = os.getenv("EVAL_OUTPUT_DIR", "./eval_outputs")

EMBEDDING_MODEL = "embedding-3"
LLM_MODEL = "glm-4.7"

DENSE_TOP_K = core.DEFAULT_DENSE_TOP_K
BM25_TOP_K = core.DEFAULT_BM25_TOP_K
RRF_TOP_K = core.DEFAULT_RRF_TOP_K
RERANK_TOP_K = core.DEFAULT_RERANK_TOP_K
ENABLE_LLM_REWRITE = core.DEFAULT_ENABLE_LLM_REWRITE
EVAL_KS = core.DEFAULT_EVAL_KS

RETRIEVAL_CACHE_FILENAME = "retrieval_results_cache.jsonl"
RETRIEVAL_CACHE_VERSION = 1


def load_api_key(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()


def load_dataset(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("评估集必须是 list[dict]")
    return data


def to_jsonable(obj: Any) -> Any:
    """把 numpy 标量、Path 等对象转成 JSONL 可安全写入的类型。"""
    if obj is None or isinstance(obj, (str, bool, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(x) for x in obj]
    if hasattr(obj, "item"):
        try:
            return to_jsonable(obj.item())
        except Exception:
            pass
    return str(obj)


def append_jsonl(fp, row: Dict[str, Any]) -> None:
    fp.write(json.dumps(to_jsonable(row), ensure_ascii=False) + "\n")
    fp.flush()


def load_jsonl_rows(path: Path) -> List[Dict[str, Any]]:
    """读取已有 JSONL。若上次中断留下半行/坏行，会跳过坏行继续恢复。"""
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    bad_lines = 0
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    rows.append(obj)
            except json.JSONDecodeError:
                bad_lines += 1
                print(f"[WARN] 跳过损坏 JSONL 行: {path} line={line_no}")
    if bad_lines:
        print(f"[WARN] {path.name} 中共有 {bad_lines} 行损坏，已跳过。")
    return rows


def stable_sample_key(sample: Dict[str, Any]) -> str:
    """基于题目和标注信息生成稳定 key，用于断点续评与缓存匹配。"""
    material = {
        "question": sample.get("question", ""),
        "chunk_id": sample.get("chunk_id"),
        "source": sample.get("source"),
        "ground_truth": sample.get("ground_truth"),
        "reference_chunks": sample.get("reference_chunks"),
    }
    raw = json.dumps(material, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def build_resume_maps(rows: Sequence[Dict[str, Any]]) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    by_key: Dict[str, Dict[str, Any]] = {}
    by_question: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        key = row.get("eval_key")
        question = row.get("question")
        if key:
            by_key[str(key)] = row
        if question:
            # 兼容旧日志：旧日志没有 eval_key，只能用 question 兜底断点续跑。
            by_question[str(question)] = row
    return by_key, by_question


def find_existing_for_sample(
    sample: Dict[str, Any],
    by_key: Dict[str, Dict[str, Any]],
    by_question: Dict[str, Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    key = stable_sample_key(sample)
    if key in by_key:
        return by_key[key]
    question = sample.get("question")
    if question and question in by_question:
        return by_question[question]
    return None


def collect_rows_for_samples(samples: Sequence[Dict[str, Any]], rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_key, by_question = build_resume_maps(rows)
    collected: List[Dict[str, Any]] = []
    seen = set()
    for sample in samples:
        row = find_existing_for_sample(sample, by_key, by_question)
        if not row:
            continue
        row_id = row.get("eval_key") or row.get("question")
        if row_id in seen:
            continue
        seen.add(row_id)
        collected.append(row)
    return collected


def is_answerable_for_retrieval_metrics(sample: Dict[str, Any]) -> bool:
    return sample.get("answer_type") != "not_answerable" and sample.get("ground_truth") != "NOT_FOUND"


def build_eval_rewrite_plan(client, question: str) -> Dict[str, Any]:
    if ENABLE_LLM_REWRITE:
        return core.rewrite_query_plan(client, LLM_MODEL, question, history_text="", max_retries=2)
    plan = core.make_fallback_rewrite_plan(question)
    plan["mode"] = "fast_rule_no_llm_eval_aligned"
    return plan


def get_references(sample: Dict[str, Any]) -> List[Dict[str, Any]]:
    refs = sample.get("reference_chunks")
    if isinstance(refs, list) and refs:
        return refs
    return [{
        "chunk_id": sample.get("chunk_id"),
        "source": sample.get("source"),
        "reference_text": sample.get("reference_text"),
    }]


def relevance_vector(sample: Dict[str, Any], candidates: Sequence[Dict[str, Any]]) -> List[float]:
    refs = get_references(sample)
    rels = []
    for cand in candidates:
        rel = max(core.reference_match_score(ref, cand) for ref in refs)
        rels.append(rel)
    return rels


def hit_all_required_refs(sample: Dict[str, Any], candidates: Sequence[Dict[str, Any]], k: int) -> float:
    refs = get_references(sample)
    if not refs:
        return 0.0
    top = candidates[:k]
    hit_count = 0
    for ref in refs:
        if any(core.reference_match_score(ref, cand) > 0 for cand in top):
            hit_count += 1
    return hit_count / len(refs)


def mrr_at_k(relevance: Sequence[float], k: int) -> float:
    for i, rel in enumerate(relevance[:k], 1):
        if rel > 0:
            return 1.0 / i
    return 0.0


def build_retrieval_metrics(sample: Dict[str, Any], fused: Sequence[Dict[str, Any]], reranked: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    fused_rel = relevance_vector(sample, fused)
    rerank_rel = relevance_vector(sample, reranked)
    metrics: Dict[str, float] = {}
    for k in EVAL_KS:
        metrics[f"rrf_recall@{k}"] = core.recall_at_k(fused_rel, k)
        metrics[f"rrf_ndcg@{k}"] = core.ndcg_at_k(fused_rel, k)
        metrics[f"rrf_mrr@{k}"] = mrr_at_k(fused_rel, k)
        metrics[f"rrf_reference_hit@{k}"] = hit_all_required_refs(sample, fused, k)
        metrics[f"rerank_recall@{k}"] = core.recall_at_k(rerank_rel, k)
        metrics[f"rerank_ndcg@{k}"] = core.ndcg_at_k(rerank_rel, k)
        metrics[f"rerank_mrr@{k}"] = mrr_at_k(rerank_rel, k)
        metrics[f"rerank_reference_hit@{k}"] = hit_all_required_refs(sample, reranked, k)
    return metrics


def evaluate_one(client, index, corpus, bm25_index, sample: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    question = sample["question"]
    eval_key = stable_sample_key(sample)
    compute_metrics = is_answerable_for_retrieval_metrics(sample)

    t0 = time.perf_counter()
    rewrite_plan = build_eval_rewrite_plan(client, question)
    fused, route_debug = core.multi_route_retrieve(
        index=index,
        corpus=corpus,
        bm25_index=bm25_index,
        original_question=question,
        rewrite_plan=rewrite_plan,
        dense_top_k=DENSE_TOP_K,
        bm25_top_k=BM25_TOP_K,
        fusion_top_k=RRF_TOP_K,
    )
    reranked = core.biencoder_rerank(
        client=client,
        embedding_model=EMBEDDING_MODEL,
        query=rewrite_plan.get("rewritten_query", question),
        candidates=fused,
        top_k=RERANK_TOP_K,
    )
    elapsed = time.perf_counter() - t0

    metrics = build_retrieval_metrics(sample, fused, reranked) if compute_metrics else {}

    common = {
        "eval_key": eval_key,
        "question": question,
        "question_type": sample.get("question_type"),
        "answer_type": sample.get("answer_type"),
        "ground_truth": sample.get("ground_truth"),
        "is_answerable_for_retrieval_metrics": compute_metrics,
        "rewrite_plan": rewrite_plan,
        "metrics": metrics,
        "elapsed_s": round(elapsed, 4),
        "references": get_references(sample),
        "route_debug": route_debug,
    }

    log_row = {
        **common,
        "rrf_candidates": [preview_candidate(x) for x in fused],
        "reranked_candidates": [preview_candidate(x) for x in reranked],
    }

    cache_row = {
        **common,
        "retrieval_cache_version": RETRIEVAL_CACHE_VERSION,
        "rrf_candidates": fused,
        "reranked_candidates": reranked,
    }
    return log_row, cache_row


def preview_candidate(item: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "source": item.get("source"),
        "chunk_id": item.get("chunk_id"),
        "retrieval_type": item.get("retrieval_type"),
        "route_ranks": item.get("route_ranks", {}),
        "rrf_score": item.get("rrf_score", item.get("combined_score")),
        "bi_encoder_score": item.get("bi_encoder_score"),
        "rerank_score": item.get("rerank_score"),
        "snippet": core.snippet(item.get("text", ""), 240),
    }


def average_metrics(logs: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    totals: Dict[str, float] = {}
    counts: Dict[str, int] = {}
    for row in logs:
        if not row.get("is_answerable_for_retrieval_metrics", True):
            continue
        for k, v in row.get("metrics", {}).items():
            totals[k] = totals.get(k, 0.0) + float(v)
            counts[k] = counts.get(k, 0) + 1
    return {k: round(totals[k] / counts[k], 6) for k in sorted(totals)}


def main():
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    api_key = load_api_key(API_KEY_PATH)
    client = NativeZhipuAI(api_key=api_key)

    print("同步/加载 Qdrant 索引与语料...")
    sync_summary = qdrant_backend.sync_collection_from_jsonl(
        api_key_path=API_KEY_PATH,
        jsonl_data_dir=JSONL_DATA_DIR,
        persist_directory=PERSIST_DIRECTORY,
        embedding_model=EMBEDDING_MODEL,
        collection_name=qdrant_backend.DEFAULT_COLLECTION_NAME,
        recreate=False,
    )
    print(f"Qdrant 同步结果: {sync_summary}")
    _, _, index, qdrant_status = qdrant_backend.open_dense_retriever(
        api_key_path=API_KEY_PATH,
        persist_directory=PERSIST_DIRECTORY,
        embedding_model=EMBEDDING_MODEL,
        collection_name=qdrant_backend.DEFAULT_COLLECTION_NAME,
    )
    print(f"Qdrant 状态: {qdrant_status}")
    corpus = core.load_chunk_corpus(JSONL_DATA_DIR)
    bm25_index = core.build_bm25_index(corpus)
    dataset = load_dataset(DATASET_PATH)

    log_path = Path(OUTPUT_DIR) / "retrieval_eval_logs.jsonl"
    cache_path = Path(OUTPUT_DIR) / RETRIEVAL_CACHE_FILENAME

    existing_logs = load_jsonl_rows(log_path)
    existing_cache = load_jsonl_rows(cache_path)
    log_by_key, log_by_question = build_resume_maps(existing_logs)
    cache_by_key, cache_by_question = build_resume_maps(existing_cache)

    answerable_count = sum(1 for x in dataset if is_answerable_for_retrieval_metrics(x))
    print(f"总样本: {len(dataset)}；参与检索指标均值的样本: {answerable_count}")
    print(f"已读取历史日志: {len(existing_logs)}；已读取检索缓存: {len(existing_cache)}")

    skipped = 0
    evaluated = 0
    with open(log_path, "a", encoding="utf-8") as log_fw, open(cache_path, "a", encoding="utf-8") as cache_fw:
        for i, sample in enumerate(dataset, 1):
            question = sample.get("question")
            old_log = find_existing_for_sample(sample, log_by_key, log_by_question)
            old_cache = find_existing_for_sample(sample, cache_by_key, cache_by_question)

            if old_log is not None and old_cache is not None:
                skipped += 1
                print(f"[{i}/{len(dataset)}] 跳过已完成: {question}")
                continue

            print(f"[{i}/{len(dataset)}] 评估并写入缓存: {question}")
            log_row, cache_row = evaluate_one(client, index, corpus, bm25_index, sample)
            append_jsonl(log_fw, log_row)
            append_jsonl(cache_fw, cache_row)

            # 立刻更新内存索引，避免同一次运行中重复题目被重复计算。
            key = log_row["eval_key"]
            log_by_key[key] = log_row
            cache_by_key[key] = cache_row
            if question:
                log_by_question[str(question)] = log_row
                cache_by_question[str(question)] = cache_row

            existing_logs.append(log_row)
            existing_cache.append(cache_row)
            evaluated += 1

    final_logs_all = collect_rows_for_samples(dataset, existing_logs)
    final_logs_for_metrics = [r for r in final_logs_all if r.get("is_answerable_for_retrieval_metrics", True)]

    summary = {
        "script": "evaluation/eval_retrieval.py",
        "pipeline": "rewrite + dense/BM25/exact multi-route recall + RRF + embedding-3 bi-encoder rerank",
        "dataset_count": len(dataset),
        "logged_count": len(final_logs_all),
        "answerable_count_for_metrics": len(final_logs_for_metrics),
        "skipped_count": skipped,
        "newly_evaluated_count": evaluated,
        "retrieval_cache_path": str(cache_path),
        "ks": EVAL_KS,
        "metrics_avg": average_metrics(final_logs_for_metrics),
        "config": {
            "dense_top_k": DENSE_TOP_K,
            "bm25_top_k": BM25_TOP_K,
            "rrf_top_k": RRF_TOP_K,
            "rerank_top_k": RERANK_TOP_K,
            "enable_llm_rewrite": ENABLE_LLM_REWRITE,
            "embedding_model": EMBEDDING_MODEL,
            "llm_model": LLM_MODEL,
            "retrieval_cache_version": RETRIEVAL_CACHE_VERSION,
        },
    }
    summary_path = Path(OUTPUT_DIR) / "retrieval_eval_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(summary), f, ensure_ascii=False, indent=2)

    print("\n完成。")
    print(f"日志: {log_path}")
    print(f"检索缓存: {cache_path}")
    print(f"汇总: {summary_path}")
    print(json.dumps(summary["metrics_avg"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
