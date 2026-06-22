"""RAG 生成缓存脚本：读取检索缓存，调用当前 RAG 生成答案，并写入生成结果缓存。

职责边界：
1. 只负责“检索缓存 -> 上下文压缩 -> RAG 生成答案 -> 生成结果缓存”。
2. 不执行 RAGAS 打分；RAGAS 评分请运行 evaluation_ragas_score_ds.py。
3. 支持断点续跑：已成功生成的样本会跳过；失败样本默认下次继续重试。

运行前提：
1. 已先运行检索评估脚本，生成 eval_outputs/retrieval_results_cache.jsonl。
2. 当前项目环境中可导入 rag.core，且 GLM_API_KEY_PATH 或默认 GLM_API.txt 路径有效。

主要输出：
- eval_outputs/generation_results_cache.jsonl：逐题生成结果缓存，供 RAGAS 评分脚本读取。
- eval_outputs/generation_cache_summary.json：本次生成阶段汇总。
"""

from __future__ import annotations

import os
import hashlib
import json
import math
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path, PureWindowsPath
from typing import Any, Dict, List, Optional, Sequence, Tuple

from zhipuai import ZhipuAI as NativeZhipuAI

from rag import core


# 路径配置
API_KEY_PATH = os.getenv("GLM_API_KEY_PATH", "GLM_API.txt")
DATASET_PATH = os.getenv("EVAL_DATASET_PATH", "./eval_dataset.json")
OUTPUT_DIR = os.getenv("EVAL_OUTPUT_DIR", "./eval_outputs")

# 输入/输出文件名
RETRIEVAL_CACHE_FILENAME = "retrieval_results_cache.jsonl"
GENERATION_CACHE_FILENAME = "generation_results_cache.jsonl"
GENERATION_SUMMARY_FILENAME = "generation_cache_summary.json"

# 生成模型配置
LLM_MODEL = "glm-4.7"
LLM_TEMPERATURE = 0.1
LLM_MAX_RETRIES = 2
LLM_RETRY_SLEEP_S = 8
LLM_REQUEST_TIMEOUT_S = 60
LLM_MAX_TOKENS: Optional[int] = None  # 取消生成长度硬截断，避免异常截断/空 content
# GLM-4.7 并发上限为 2，因此默认严格限制为 2。
LLM_MAX_WORKERS = 2
# GLM 偶发返回空 content 时不能再记为 success；先重试，再用抽取式兜底。
MIN_ANSWER_CHARS = 2
EMPTY_ANSWER_RETRY_SLEEP_S = 2
EXTRACTIVE_FALLBACK_ON_EMPTY_ANSWER = True
EMPTY_ANSWER_RETRY_WITH_COMPACT_CONTEXT = True

# RAG 上下文压缩配置
MAX_CONTEXT_CHARS_PER_CHUNK = core.DEFAULT_MAX_CONTEXT_CHARS_PER_CHUNK
TOTAL_CONTEXT_CHARS = core.DEFAULT_TOTAL_CONTEXT_CHARS
GENERATION_CONTEXT_TOP_K = 6
# short_span/单事实题默认跳过句子级压缩，直接截断原 chunk，避免关键短答案句被 BM25 压缩误删。
SHORT_SPAN_SKIP_COMPRESSION = core.DEFAULT_SHORT_SPAN_SKIP_COMPRESSION
SHORT_SPAN_CONTEXT_TOP_K = 6
LIST_MIN_SENTENCES = 5
EXPLANATION_MIN_SENTENCES = core.DEFAULT_CONTEXT_MIN_SENTENCES

# 小样本测试配置
GENERATION_SAMPLE_LIMIT: Optional[int] = None
TEST_OUTPUT_SUFFIX = "_test"

# 续跑策略
# True：之前失败的样本下次运行会再次尝试；成功样本永远跳过。
RETRY_FAILED_GENERATION = True
# True：检索缓存缺失时写入 failed 记录并继续后面的样本；False：直接报错停止。
CONTINUE_WHEN_RETRIEVAL_CACHE_MISSING = True

SCHEMA_VERSION = 1

_write_lock = threading.Lock()
_thread_local = threading.local()


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def sibling_file_path(path: str, filename: str) -> str:
    """返回与 path 同目录下的 filename，兼容 Windows 绝对路径字符串。"""
    if "\\" in path or ":" in path:
        return str(PureWindowsPath(path).with_name(filename))
    return str(Path(path).with_name(filename))


def filename_with_suffix(filename: str, suffix: str) -> str:
    p = Path(filename)
    return f"{p.stem}{suffix}{p.suffix}"


def is_limited_test_mode(limit: Optional[int]) -> bool:
    return limit is not None and int(limit) > 0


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


def append_jsonl(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(to_jsonable(row), ensure_ascii=False) + "\n")
        f.flush()


def append_jsonl_safe(path: Path, row: Dict[str, Any]) -> None:
    with _write_lock:
        append_jsonl(path, row)


def write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(obj), f, ensure_ascii=False, indent=2)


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


def build_latest_maps(rows: Sequence[Dict[str, Any]]) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """后出现的同 key 记录覆盖前面的记录，用于失败后重试的最新状态判断。"""
    by_key: Dict[str, Dict[str, Any]] = {}
    by_question: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        key = row.get("eval_key")
        question = row.get("question")
        if key:
            by_key[str(key)] = row
        if question:
            by_question[str(question)] = row
    return by_key, by_question


def find_row_for_sample(
    sample: Dict[str, Any],
    by_key: Dict[str, Dict[str, Any]],
    by_question: Dict[str, Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    key = stable_sample_key(sample)
    if key in by_key:
        return by_key[key]
    question = sample.get("question")
    if question and question in by_question:
        return by_question[str(question)]
    return None


def should_skip_generation(existing_row: Optional[Dict[str, Any]]) -> bool:
    if not existing_row:
        return False
    status = existing_row.get("status", "success")
    if status == "success":
        # 兼容旧缓存：之前可能把空字符串 answer 也写成 success。
        # 这种样本必须重跑，否则 RAGAS 会直接跳过，测试样本数量变少。
        return not is_effectively_empty_answer(existing_row.get("answer"))
    return not RETRY_FAILED_GENERATION


def infer_answer_type(sample: Dict[str, Any]) -> str:
    answer_type = sample.get("answer_type") or "explanation"
    if answer_type == "not_answerable":
        return "explanation"
    return answer_type


def build_answer_prompt(question: str, contexts: List[str], answer_type: str, force_non_empty: bool = False) -> str:
    joined_contexts = "\n\n".join(f"[片段{i + 1}]\n{ctx}" for i, ctx in enumerate(contexts))
    non_empty_rule = "\n7. 输出不能为空；如果只能得到部分信息，也必须输出片段中最相关、可支持的内容。" if force_non_empty else ""
    return f"""
你是一个严格基于资料回答的 RAG 助手。

规则：
1. 只能使用参考片段中的信息作答，不能使用外部知识。
2. 如果参考片段信息不完整，请基于现有片段尽力作答，并在末尾注明“（基于有限参考信息）”。只有完全找不到任何相关信息时，才输出：知识库证据不足。
3. 不要因为片段不是严格定义句就直接拒答；能从片段中归纳出答案时应直接回答。
4. 回答要直接，避免无关寒暄。
5. answer_type={answer_type}：short_span 尽量一句话；list 使用条目；explanation 用 1-3 段说明。
6. 不要编造片段中不存在的名称、数字、结论。{non_empty_rule}

问题：
{question}

参考片段：
{joined_contexts if joined_contexts else '（无）'}

请输出最终答案：
""".strip()


def get_references(sample: Dict[str, Any]) -> List[Dict[str, Any]]:
    refs = sample.get("reference_chunks")
    if isinstance(refs, list) and refs:
        return refs
    return [{
        "chunk_id": sample.get("chunk_id"),
        "source": sample.get("source"),
        "reference_text": sample.get("reference_text"),
    }]


def preview_source(item: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "source": item.get("source"),
        "chunk_id": item.get("chunk_id"),
        "retrieval_type": item.get("retrieval_type"),
        "rrf_score": item.get("rrf_score", item.get("combined_score")),
        "bi_encoder_score": item.get("bi_encoder_score"),
        "rerank_score": item.get("rerank_score"),
        "compression_stats": item.get("compression_stats", {}),
        "snippet": core.snippet(item.get("compressed_text", item.get("text", "")), 280),
    }


def _candidate_key(item: Dict[str, Any]) -> str:
    return str(
        item.get("chunk_id")
        or item.get("text_hash")
        or core.text_hash(item.get("text") or item.get("snippet") or "")
    )


def merge_candidates_for_generation(
    reranked: Sequence[Dict[str, Any]],
    fused: Sequence[Dict[str, Any]],
    limit: int = GENERATION_CONTEXT_TOP_K,
) -> List[Dict[str, Any]]:
    """生成阶段候选合并：rerank 优先，rrf 补足。"""
    out: List[Dict[str, Any]] = []
    seen = set()
    for source in (reranked, fused):
        for item in source or []:
            key = _candidate_key(item)
            if not key or key in seen:
                continue
            item2 = dict(item)
            if not item2.get("text") and item2.get("snippet"):
                item2["text"] = item2.get("snippet")
                item2.setdefault("text_from_preview_only", True)
            out.append(item2)
            seen.add(key)
            if len(out) >= limit:
                return out
    return out


def prepare_context_items(
    rewritten_query: str,
    candidates: Sequence[Dict[str, Any]],
    answer_type: str,
) -> List[Dict[str, Any]]:
    if answer_type == "short_span" and SHORT_SPAN_SKIP_COMPRESSION:
        return core.truncate_contexts(
            list(candidates)[:SHORT_SPAN_CONTEXT_TOP_K],
            max_chars_per_chunk=MAX_CONTEXT_CHARS_PER_CHUNK,
            total_max_chars=TOTAL_CONTEXT_CHARS,
        )

    min_sentences = LIST_MIN_SENTENCES if answer_type == "list" else EXPLANATION_MIN_SENTENCES
    return core.compress_contexts(
        rewritten_query,
        list(candidates)[:GENERATION_CONTEXT_TOP_K],
        max_chars_per_chunk=MAX_CONTEXT_CHARS_PER_CHUNK,
        total_max_chars=TOTAL_CONTEXT_CHARS,
        min_sentences=min_sentences,
    )


def build_retrieval_from_cache(sample: Dict[str, Any], cached: Dict[str, Any]) -> Dict[str, Any]:
    """把检索缓存标准化为生成阶段需要的字段。"""
    question = sample["question"]
    rewrite_plan = cached.get("rewrite_plan") or core.make_fallback_rewrite_plan(question)
    reranked = cached.get("reranked_candidates") or cached.get("reranked_candidates_full") or []
    fused = cached.get("rrf_candidates") or cached.get("fused_candidates") or []

    generation_candidates = merge_candidates_for_generation(reranked, fused, limit=GENERATION_CONTEXT_TOP_K)

    return {
        "eval_key": stable_sample_key(sample),
        "question": question,
        "rewrite_plan": rewrite_plan,
        "route_debug": cached.get("route_debug", {}),
        "rrf_candidates": fused,
        "reranked_candidates": reranked,
        "generation_candidates": generation_candidates,
        "retrieval_elapsed_s": cached.get("elapsed_s"),
        "retrieval_cache_used": True,
        "retrieval_cache_version": cached.get("retrieval_cache_version"),
    }


def get_thread_glm_client(api_key: str) -> NativeZhipuAI:
    client = getattr(_thread_local, "glm_client", None)
    if client is None:
        client = NativeZhipuAI(api_key=api_key, timeout=LLM_REQUEST_TIMEOUT_S)
        _thread_local.glm_client = client
    return client


def _get_attr_or_key(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def is_effectively_empty_answer(answer: Any) -> bool:
    text = str(answer or "").strip()
    if len(text) < MIN_ANSWER_CHARS:
        return True
    # 只含标点/空白也视为空答案。
    return not any(ch.isalnum() or "\u4e00" <= ch <= "\u9fff" for ch in text)


def _extract_glm_answer_and_meta(resp: Any) -> Tuple[str, Dict[str, Any]]:
    choices = list(_get_attr_or_key(resp, "choices", []) or [])
    if not choices:
        return "", {"finish_reason": None, "empty_reason": "no_choices"}
    choice0 = choices[0]
    msg = _get_attr_or_key(choice0, "message")
    content = _get_attr_or_key(msg, "content", "") if msg is not None else ""
    finish_reason = _get_attr_or_key(choice0, "finish_reason")
    answer = str(content or "").strip()
    return answer, {
        "finish_reason": finish_reason,
        "choice_count": len(choices),
        "content_chars": len(answer),
    }


def call_llm_once(client: NativeZhipuAI, prompt: str) -> Tuple[str, Dict[str, Any]]:
    kwargs = {
        "model": LLM_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": LLM_TEMPERATURE,
        "timeout": LLM_REQUEST_TIMEOUT_S,
    }
    if LLM_MAX_TOKENS:
        kwargs["max_tokens"] = LLM_MAX_TOKENS
    try:
        resp = client.chat.completions.create(**kwargs)
    except TypeError:
        # 兼容旧版 SDK：如果不支持 max_tokens，则退回原调用。
        kwargs.pop("max_tokens", None)
        resp = client.chat.completions.create(**kwargs)
    return _extract_glm_answer_and_meta(resp)


def call_llm_with_retry(
    client: NativeZhipuAI,
    prompt: str,
    fallback_prompts: Optional[Sequence[str]] = None,
) -> Tuple[str, Dict[str, Any]]:
    prompts = [prompt] + list(fallback_prompts or [])
    last_error: Optional[BaseException] = None
    attempt_trace: List[Dict[str, Any]] = []

    for prompt_index, active_prompt in enumerate(prompts):
        for attempt in range(1, LLM_MAX_RETRIES + 1):
            try:
                answer, meta = call_llm_once(client, active_prompt)
                meta.update({
                    "prompt_index": prompt_index,
                    "attempt": attempt,
                    "prompt_chars": len(active_prompt),
                    "empty_answer": is_effectively_empty_answer(answer),
                })
                attempt_trace.append(meta)
                if not is_effectively_empty_answer(answer):
                    return answer, {
                        "attempt_trace": attempt_trace,
                        "used_prompt_index": prompt_index,
                        "used_retry_prompt": prompt_index > 0,
                    }
                last_error = RuntimeError(f"GLM 返回空答案: {meta}")
                print(f"[WARN] GLM 返回空答案，准备重试 prompt_index={prompt_index}, attempt={attempt}: {meta}")
            except Exception as exc:
                last_error = exc
                attempt_trace.append({
                    "prompt_index": prompt_index,
                    "attempt": attempt,
                    "prompt_chars": len(active_prompt),
                    "error": str(exc),
                })
                print(f"[WARN] GLM 生成失败，准备重试 prompt_index={prompt_index}, attempt={attempt}/{LLM_MAX_RETRIES}: {exc}")

            if attempt < LLM_MAX_RETRIES:
                sleep_s = EMPTY_ANSWER_RETRY_SLEEP_S if isinstance(last_error, RuntimeError) and "空答案" in str(last_error) else LLM_RETRY_SLEEP_S * attempt
                if sleep_s > 0:
                    time.sleep(sleep_s)

    raise RuntimeError(f"GLM 生成失败或返回空答案: {last_error}; trace={attempt_trace}")


def build_compact_retry_contexts(contexts: Sequence[str]) -> List[str]:
    # 第二轮提示缩短上下文，避免长上下文下模型偶发空输出。
    return [str(ctx or "")[:1000] for ctx in list(contexts)[:4] if str(ctx or "").strip()]


def build_extractive_fallback_answer(question: str, contexts: Sequence[str], answer_type: str) -> str:
    """当 LLM 连续返回空答案时，用片段抽取兜底，保证生成缓存有评估价值。"""
    sentences: List[str] = []
    for ctx in contexts:
        for sent in core.split_sentences(str(ctx or "")):
            sent = sent.strip()
            if sent and not sent.startswith("来源："):
                sentences.append(sent)
    if not sentences:
        joined = " ".join(str(x or "").strip() for x in contexts if str(x or "").strip())
        return joined[:300].strip() or "知识库证据不足。"

    q_tokens = set(core.mixed_tokens(question, dedupe=True))
    special_terms = [x.lower() for x in core.extract_special_terms(question)]
    scored = []
    for idx, sent in enumerate(sentences):
        s_norm = core.normalize_text(sent)
        s_tokens = set(core.mixed_tokens(sent, dedupe=True))
        overlap = len(q_tokens & s_tokens) / max(len(q_tokens), 1)
        special_hits = sum(1 for t in special_terms if t and t in s_norm)
        score = overlap + 0.25 * special_hits
        # 没有词面重叠时保留前部信息，避免完全空答案。
        score += max(0.0, 0.03 - idx * 0.0005)
        scored.append((score, idx, sent))
    scored.sort(key=lambda x: (-x[0], x[1]))
    keep_n = 4 if answer_type == "list" else 3
    chosen = sorted(scored[:keep_n], key=lambda x: x[1])
    chosen_sents = [sent for _, _, sent in chosen]
    if answer_type == "list":
        return "\n".join(f"- {s}" for s in chosen_sents)[:800].strip()
    if answer_type == "short_span":
        return chosen_sents[0][:260].strip()
    return " ".join(chosen_sents)[:900].strip()


def make_failed_row(sample: Dict[str, Any], sample_index: int, stage: str, error: BaseException) -> Dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "failed",
        "stage": stage,
        "created_at": now_iso(),
        "eval_key": stable_sample_key(sample),
        "sample_index": sample_index,
        "question": sample.get("question"),
        "ground_truth": sample.get("ground_truth"),
        "answer": None,
        "contexts": [],
        "context_count": 0,
        "sources": [],
        "references": get_references(sample),
        "question_type": sample.get("question_type"),
        "answer_type": sample.get("answer_type"),
        "error": str(error),
        "traceback": traceback.format_exc(),
    }


def generate_one(
    api_key: str,
    sample: Dict[str, Any],
    sample_index: int,
    retrieval: Dict[str, Any],
) -> Dict[str, Any]:
    question = sample["question"]
    t0 = time.perf_counter()

    rewrite_plan = retrieval.get("rewrite_plan") or core.make_fallback_rewrite_plan(question)
    rewritten_query = rewrite_plan.get("rewritten_query", question)
    candidates = retrieval.get("generation_candidates") or retrieval.get("reranked_candidates") or []
    answer_type = infer_answer_type(sample)

    final_items = prepare_context_items(rewritten_query, candidates, answer_type)
    contexts = [x.get("compressed_text", x.get("text", "")) for x in final_items]
    prompt = build_answer_prompt(question, contexts, answer_type)
    fallback_prompts: List[str] = []
    if EMPTY_ANSWER_RETRY_WITH_COMPACT_CONTEXT:
        compact_contexts = build_compact_retry_contexts(contexts)
        if compact_contexts:
            fallback_prompts.append(build_answer_prompt(question, compact_contexts, answer_type, force_non_empty=True))

    client = get_thread_glm_client(api_key)
    generation_fallback_used = False
    generation_warning = ""
    try:
        answer, llm_debug = call_llm_with_retry(client, prompt, fallback_prompts=fallback_prompts)
    except Exception as exc:
        if EXTRACTIVE_FALLBACK_ON_EMPTY_ANSWER and contexts:
            answer = build_extractive_fallback_answer(question, contexts, answer_type)
            llm_debug = {"error_before_extractive_fallback": str(exc)}
            generation_fallback_used = True
            generation_warning = "LLM 返回空答案或生成失败，已使用检索片段抽取式兜底答案。"
        else:
            raise

    if is_effectively_empty_answer(answer):
        raise RuntimeError("生成答案仍为空，拒绝写入 success 缓存。")

    elapsed = time.perf_counter() - t0

    return {
        "schema_version": SCHEMA_VERSION,
        "status": "success",
        "created_at": now_iso(),
        "eval_key": stable_sample_key(sample),
        "sample_index": sample_index,
        "question": question,
        "ground_truth": sample.get("ground_truth"),
        "answer": answer,
        "answer_chars": len(str(answer or "").strip()),
        "contexts": contexts,
        "context_count": len(contexts),
        "rewrite_plan": rewrite_plan,
        "route_debug": retrieval.get("route_debug", {}),
        "sources": [preview_source(x) for x in final_items],
        "elapsed_s": round(elapsed, 4),
        "retrieval_elapsed_s": retrieval.get("retrieval_elapsed_s"),
        "retrieval_cache_used": bool(retrieval.get("retrieval_cache_used")),
        "retrieval_cache_version": retrieval.get("retrieval_cache_version"),
        "question_type": sample.get("question_type"),
        "answer_type": sample.get("answer_type"),
        "references": get_references(sample),
        "generation_model": LLM_MODEL,
        "llm_debug": llm_debug,
        "generation_fallback_used": generation_fallback_used,
        "generation_warning": generation_warning,
    }


def summarize_latest_generation(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    latest_by_key, _ = build_latest_maps(rows)
    latest = list(latest_by_key.values())
    success = [r for r in latest if r.get("status") == "success"]
    failed = [r for r in latest if r.get("status") != "success"]
    empty_success = [r for r in success if is_effectively_empty_answer(r.get("answer"))]
    fallback_success = [r for r in success if r.get("generation_fallback_used")]
    return {
        "latest_total": len(latest),
        "latest_success": len(success),
        "latest_failed": len(failed),
        "latest_empty_answer_success": len(empty_success),
        "latest_extractive_fallback_success": len(fallback_success),
        "avg_generation_elapsed_s": round(
            sum(float(r.get("elapsed_s") or 0) for r in success) / len(success), 4
        ) if success else None,
        "failed_examples": [
            {
                "eval_key": r.get("eval_key"),
                "question": r.get("question"),
                "stage": r.get("stage"),
                "error": r.get("error"),
            }
            for r in failed[:10]
        ],
    }


def main() -> None:
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    retrieval_cache_path = output_dir / RETRIEVAL_CACHE_FILENAME
    limited_mode = is_limited_test_mode(GENERATION_SAMPLE_LIMIT)
    generation_filename = filename_with_suffix(GENERATION_CACHE_FILENAME, TEST_OUTPUT_SUFFIX) if limited_mode else GENERATION_CACHE_FILENAME
    summary_filename = filename_with_suffix(GENERATION_SUMMARY_FILENAME, TEST_OUTPUT_SUFFIX) if limited_mode else GENERATION_SUMMARY_FILENAME
    generation_cache_path = output_dir / generation_filename
    summary_path = output_dir / summary_filename

    dataset_all = load_dataset(DATASET_PATH)
    dataset = dataset_all[: int(GENERATION_SAMPLE_LIMIT)] if limited_mode else dataset_all
    retrieval_rows = load_jsonl_rows(retrieval_cache_path)
    generation_rows = load_jsonl_rows(generation_cache_path)

    retrieval_by_key, retrieval_by_question = build_latest_maps(retrieval_rows)
    generation_by_key, generation_by_question = build_latest_maps(generation_rows)

    api_key = load_api_key(API_KEY_PATH)

    skipped = 0
    generated = 0
    failed = 0
    missing_cache = 0

    print(f"总样本: {len(dataset_all)}；本次生成样本: {len(dataset)}；测试模式: {limited_mode}")
    print(f"检索缓存: {retrieval_cache_path}；读取行数: {len(retrieval_rows)}")
    print(f"生成缓存: {generation_cache_path}；已有行数: {len(generation_rows)}")

    pending_tasks: List[Tuple[int, Dict[str, Any], Dict[str, Any]]] = []

    for i, sample in enumerate(dataset, 1):
        question = sample.get("question", "")
        existing = find_row_for_sample(sample, generation_by_key, generation_by_question)
        if should_skip_generation(existing):
            skipped += 1
            print(f"[{i}/{len(dataset)}] 跳过已成功生成: {question}")
            continue

        cached = find_row_for_sample(sample, retrieval_by_key, retrieval_by_question)
        if cached is None:
            missing_cache += 1
            err = RuntimeError("样本缺少检索缓存")
            row = make_failed_row(sample, i, "load_retrieval_cache", err)
            append_jsonl_safe(generation_cache_path, row)
            generation_by_key[row["eval_key"]] = row
            if question:
                generation_by_question[str(question)] = row
            failed += 1
            print(f"[{i}/{len(dataset)}] 缺少检索缓存: {question}")
            if not CONTINUE_WHEN_RETRIEVAL_CACHE_MISSING:
                raise err
            continue

        retrieval = build_retrieval_from_cache(sample, cached)
        pending_tasks.append((i, sample, retrieval))

    print(f"本次待生成: {len(pending_tasks)}；GLM 并发: {LLM_MAX_WORKERS}")

    with ThreadPoolExecutor(max_workers=max(1, int(LLM_MAX_WORKERS))) as executor:
        futures = {
            executor.submit(generate_one, api_key, sample, i, retrieval): (i, sample)
            for i, sample, retrieval in pending_tasks
        }
        for done_idx, future in enumerate(as_completed(futures), 1):
            i, sample = futures[future]
            question = sample.get("question", "")
            try:
                row = future.result()
                generated += 1
                print(f"[OK {done_idx}/{len(futures)}] [{i}/{len(dataset)}] 生成完成: {question}")
            except Exception as exc:
                row = make_failed_row(sample, i, "generation", exc)
                failed += 1
                print(f"[ERROR {done_idx}/{len(futures)}] [{i}/{len(dataset)}] 生成失败: {question} | {exc}")

            append_jsonl_safe(generation_cache_path, row)
            generation_by_key[row["eval_key"]] = row
            if question:
                generation_by_question[str(question)] = row

    all_generation_rows = load_jsonl_rows(generation_cache_path)
    latest_summary = summarize_latest_generation(all_generation_rows)

    summary = {
        "script": "evaluation/generate_cache.py",
        "created_at": now_iso(),
        "dataset_count": len(dataset_all),
        "this_run_dataset_count": len(dataset),
        "limited_test_mode": limited_mode,
        "generation_sample_limit": GENERATION_SAMPLE_LIMIT,
        "retrieval_cache_path": str(retrieval_cache_path),
        "generation_cache_path": str(generation_cache_path),
        "retrieval_cache_rows": len(retrieval_rows),
        "generation_cache_rows": len(all_generation_rows),
        "this_run": {
            "skipped_success": skipped,
            "newly_generated_success": generated,
            "newly_failed": failed,
            "missing_retrieval_cache": missing_cache,
        },
        "latest_status": latest_summary,
        "config": {
            "llm_model": LLM_MODEL,
            "llm_temperature": LLM_TEMPERATURE,
            "llm_max_retries": LLM_MAX_RETRIES,
            "llm_retry_sleep_s": LLM_RETRY_SLEEP_S,
            "llm_request_timeout_s": LLM_REQUEST_TIMEOUT_S,
            "llm_max_tokens": LLM_MAX_TOKENS,
            "llm_max_workers": LLM_MAX_WORKERS,
            "max_context_chars_per_chunk": MAX_CONTEXT_CHARS_PER_CHUNK,
            "total_context_chars": TOTAL_CONTEXT_CHARS,
            "generation_context_top_k": GENERATION_CONTEXT_TOP_K,
            "short_span_skip_compression": SHORT_SPAN_SKIP_COMPRESSION,
            "short_span_context_top_k": SHORT_SPAN_CONTEXT_TOP_K,
            "list_min_sentences": LIST_MIN_SENTENCES,
            "explanation_min_sentences": EXPLANATION_MIN_SENTENCES,
            "retry_failed_generation": RETRY_FAILED_GENERATION,
            "continue_when_retrieval_cache_missing": CONTINUE_WHEN_RETRIEVAL_CACHE_MISSING,
        },
    }
    write_json(summary_path, summary)

    print("\n生成阶段完成。")
    print(f"生成缓存: {generation_cache_path}")
    print(f"生成汇总: {summary_path}")
    print(json.dumps(summary["this_run"], ensure_ascii=False, indent=2))
    print(json.dumps(summary["latest_status"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
