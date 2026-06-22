import json
import os
import random
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional, Tuple

from zhipuai import ZhipuAI

from rag import core

# 配置区
API_KEY_PATH = os.getenv("GLM_API_KEY_PATH", "GLM_API.txt")
JSONL_DATA_DIR = os.getenv("RAG_JSONL_DATA_DIR", "./Data2/chunk2")

OUTPUT_DATASET_PATH = os.getenv("EVAL_DATASET_PATH", "./eval_dataset.json")
FAILED_LOG_PATH = os.getenv("EVAL_FAILED_LOG_PATH", "./eval_dataset_failed_samples.jsonl")
CHECKPOINT_PATH = os.getenv("EVAL_CHECKPOINT_PATH", "./eval_dataset_generation_checkpoint.json")

# 生成候选集，后续人工筛选。
TARGET_SAMPLE_SIZE = 210

# 双模型策略：同一 API Key 下，简单题走快模型，复杂题走强模型。
FAST_MODEL_NAME = "glm-4.5-air"
STRONG_MODEL_NAME = "glm-4.7"

# 速度优化：减少无效重试，JSON 失败时优先用快模型修复，而不是重新生成。
MAX_API_RETRIES = 2
MAX_JSON_REPAIR_RETRIES = 1
RANDOM_SEED = 42

# 并发优化：默认 2 路并发，降低总耗时。若遇到限流，可改成 1。
ENABLE_CONCURRENCY = True
CONCURRENT_WORKERS = 2

# Prompt 长度控制：大幅缩短原来 6000/5000 字符的输入，减少单次调用时间。
SIMPLE_CHUNK_MAX_CHARS = 1800
COMPLEX_CHUNK_MAX_CHARS = 2600
SECOND_CHUNK_MAX_CHARS = 1200

# 一次调用生成多道题：简单题批量生成，复杂题保持单题生成以保证质量。
BATCH_SIZE_BY_TYPE = {
    "fact_short": 3,
    "list": 2,
    "negative": 2,
    "procedure": 2,
    "explanation": 1,
    "comparison": 1,
    "reasoning": 1,
    "multi_hop": 1,
}

FAST_MODEL_TYPES = {"fact_short", "list", "procedure", "negative"}
STRONG_MODEL_TYPES = {"explanation", "comparison", "reasoning", "multi_hop"}

# 题型配比：兼顾检索、生成、拒答和复杂查询能力。
QUESTION_TYPE_QUOTA = {
    "fact_short": 0.25,       # 短事实/实体/参数
    "list": 0.15,             # 列表型
    "explanation": 0.18,      # 概念解释/机制说明
    "comparison": 0.12,       # 对比型
    "procedure": 0.10,        # 步骤/流程型
    "reasoning": 0.12,        # 需要片段内推理/归纳
    "multi_hop": 0.05,        # 两个相关片段联合
    "negative": 0.03,         # 知识库不可答/拒答
}

TYPE_TO_ANSWER_TYPE = {
    "fact_short": "short_span",
    "list": "list",
    "explanation": "explanation",
    "comparison": "explanation",
    "procedure": "list",
    "reasoning": "explanation",
    "multi_hop": "explanation",
    "negative": "not_answerable",
}

IMPORTANT_TERMS = [
    "定义", "概念", "作用", "原因", "步骤", "流程", "方法", "区别", "对比", "优点", "缺点", "限制", "风险",
    "参数", "模型", "训练", "评估", "推理", "实现", "示例", "注意", "输入", "输出", "返回", "调用",
    "definition", "concept", "method", "step", "parameter", "model", "train", "evaluate", "infer",
    "advantage", "disadvantage", "limitation", "example", "function", "class", "return",
]


def load_api_key(key_path: str) -> str:
    with open(key_path, "r", encoding="utf-8") as f:
        return f.read().strip()


def load_existing_dataset(file_path: str) -> List[Dict[str, Any]]:
    if os.path.exists(file_path):
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                print(f"检测到已有数据集，当前包含 {len(data)} 道题目。")
                return data if isinstance(data, list) else []
        except Exception as e:
            print(f"读取已有数据集失败: {e}")
    return []


def save_dataset_atomic(file_path: str, dataset: List[Dict[str, Any]]) -> None:
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


def append_failed_log(payload: Dict[str, Any]) -> None:
    try:
        Path(FAILED_LOG_PATH).parent.mkdir(parents=True, exist_ok=True)
        with open(FAILED_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    except Exception:
        pass


def save_checkpoint(payload: Dict[str, Any]) -> None:
    try:
        Path(CHECKPOINT_PATH).parent.mkdir(parents=True, exist_ok=True)
        with open(CHECKPOINT_PATH, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def strip_code_fence(text: str) -> str:
    text = str(text or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def parse_json_payload(raw_text: str) -> Optional[Any]:
    """兼容 {items:[...]}、[...]、单个对象，以及被 Markdown 包住的 JSON。"""
    raw_text = strip_code_fence(raw_text)
    if not raw_text:
        return None

    candidates = [raw_text]
    # 优先尝试提取数组；其次提取对象。
    lbr, rbr = raw_text.find("["), raw_text.rfind("]")
    if 0 <= lbr < rbr:
        candidates.append(raw_text[lbr:rbr + 1])
    lcb, rcb = raw_text.find("{"), raw_text.rfind("}")
    if 0 <= lcb < rcb:
        candidates.append(raw_text[lcb:rcb + 1])

    for cand in candidates:
        try:
            return json.loads(cand)
        except Exception:
            continue
    return None


def payload_to_items(payload: Any) -> List[Dict[str, Any]]:
    if isinstance(payload, dict) and isinstance(payload.get("items"), list):
        return [x for x in payload["items"] if isinstance(x, dict)]
    if isinstance(payload, list):
        return [x for x in payload if isinstance(x, dict)]
    if isinstance(payload, dict):
        return [payload]
    return []


def normalize_space(text: str) -> str:
    text = str(text or "").replace("\x00", " ")
    text = re.sub(r"[\u200b\ufeff]", "", text)
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def code_like_ratio(text: str) -> float:
    text = str(text or "")
    if not text:
        return 0.0
    code_chars = len(re.findall(r"[{};<>:=#`|\\]", text))
    code_lines = sum(1 for line in text.splitlines() if re.search(r"^\s*(def |class |import |from |if |for |while |return |\{|\}|//|#)", line))
    return min(1.0, code_chars / max(len(text), 1) * 3 + code_lines / max(len(text.splitlines()), 1))


def is_valid_chunk(chunk: Dict[str, Any]) -> bool:
    text = normalize_space(chunk.get("text", ""))
    if len(text) < 160:
        return False
    zh_en = re.findall(r"[A-Za-z\u4e00-\u9fff]", text)
    if len(zh_en) / max(len(text), 1) < 0.25:
        return False
    # 极端代码/目录/符号块跳过，减少模型 invalid 和 JSON 失败。
    if code_like_ratio(text) > 0.78:
        return False
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    if len(lines) >= 8:
        short_lines = sum(1 for x in lines if len(x) <= 24)
        if short_lines / len(lines) > 0.80:
            return False
    return True


def chunk_quality_score(chunk: Dict[str, Any]) -> float:
    text = normalize_space(chunk.get("text", ""))
    score = 0.0
    length = len(text)
    if 300 <= length <= 3000:
        score += 2.0
    elif 3000 < length <= 7000:
        score += 1.0
    if any(term.lower() in text.lower() for term in IMPORTANT_TERMS):
        score += 2.0
    if re.search(r"[。！？.!?]", text):
        score += 1.0
    if re.search(r"\d", text):
        score += 0.3
    score -= code_like_ratio(text) * 2.0
    return score


def sentence_split(text: str) -> List[str]:
    text = normalize_space(text)
    parts = re.split(r"(?<=[。！？!?\.])\s+|\n+", text)
    out = []
    for p in parts:
        p = p.strip()
        if 20 <= len(p) <= 500:
            out.append(p)
    return out


def compress_chunk_for_prompt(text: str, max_chars: int) -> str:
    """轻量压缩 chunk，保留开头、关键词句和结尾，降低 prompt token 成本。"""
    text = normalize_space(text)
    if len(text) <= max_chars:
        return text

    head_budget = min(600, max_chars // 3)
    tail_budget = min(300, max_chars // 6)
    head = text[:head_budget]
    tail = text[-tail_budget:]

    scored: List[Tuple[float, int, str]] = []
    for idx, sent in enumerate(sentence_split(text)):
        s_lower = sent.lower()
        score = 0.0
        for term in IMPORTANT_TERMS:
            if term.lower() in s_lower:
                score += 2.0
        if re.search(r"[:：]\s*[^\n]{3,}", sent):
            score += 0.6
        if re.search(r"\d", sent):
            score += 0.3
        if 50 <= len(sent) <= 220:
            score += 0.5
        score -= code_like_ratio(sent)
        if score > 0:
            scored.append((score, idx, sent))

    selected = sorted(scored, key=lambda x: x[0], reverse=True)[:8]
    selected = sorted(selected, key=lambda x: x[1])

    pieces = [head]
    used = len(head) + len(tail) + 20
    for _, _, sent in selected:
        if used + len(sent) + 1 > max_chars:
            break
        pieces.append(sent)
        used += len(sent) + 1
    pieces.append(tail)

    compressed = "\n".join(dict.fromkeys(x.strip() for x in pieces if x.strip()))
    return compressed[:max_chars]


def choose_model(question_type: str) -> str:
    return FAST_MODEL_NAME if question_type in FAST_MODEL_TYPES else STRONG_MODEL_NAME


def batch_size_for_type(question_type: str) -> int:
    return max(1, int(BATCH_SIZE_BY_TYPE.get(question_type, 1)))


def target_type_counts(total_size: int) -> Dict[str, int]:
    counts = {t: max(1, round(total_size * ratio)) for t, ratio in QUESTION_TYPE_QUOTA.items()}
    delta = total_size - sum(counts.values())
    ordered = sorted(QUESTION_TYPE_QUOTA, key=QUESTION_TYPE_QUOTA.get, reverse=True)
    i = 0
    while delta != 0:
        t = ordered[i % len(ordered)]
        if delta > 0:
            counts[t] += 1
            delta -= 1
        elif counts[t] > 1:
            counts[t] -= 1
            delta += 1
        i += 1
    return counts


def choose_remaining_question_types(dataset: List[Dict[str, Any]], target_size: int) -> List[str]:
    """按目标题型配比补齐，不再只按剩余数量随机分配。"""
    existing = Counter(item.get("question_type", "unknown") for item in dataset)
    target_counts = target_type_counts(target_size)
    remaining: List[str] = []
    for qtype, target_count in target_counts.items():
        gap = max(0, target_count - existing.get(qtype, 0))
        remaining.extend([qtype] * gap)

    # 如果已有分布偏斜导致 remaining 不足，则按全局配比继续补。
    needed = max(0, target_size - len(dataset))
    if len(remaining) < needed:
        ordered = sorted(QUESTION_TYPE_QUOTA, key=QUESTION_TYPE_QUOTA.get, reverse=True)
        i = 0
        while len(remaining) < needed:
            remaining.append(ordered[i % len(ordered)])
            i += 1
    random.shuffle(remaining)
    return remaining[:needed]


def build_prompt(
    question_type: str,
    chunk: Dict[str, Any],
    second_chunk: Optional[Dict[str, Any]] = None,
    batch_size: int = 1,
) -> str:
    type_instruction = {
        "fact_short": "生成短事实题，答案应是实体、类名、参数名、数值、短短语。",
        "list": "生成列表题，答案应由多个要点组成，但不要过长。",
        "explanation": "生成解释题，考察概念、机制、原因或作用。",
        "comparison": "生成对比题，要求比较两个概念/方法/模块/步骤的差异。",
        "procedure": "生成流程/步骤题，要求回答操作顺序或处理链路。",
        "reasoning": "生成片段内推理题，需要根据片段归纳原因、限制、风险或结论，不能只是摘抄一句话。",
        "multi_hop": "生成多跳题，必须同时利用片段A和片段B才能完整回答。",
        "negative": "生成不可答题：问题表面相关，但当前片段不能直接支持答案，标准答案必须是 NOT_FOUND。",
    }[question_type]

    max_chars = SIMPLE_CHUNK_MAX_CHARS if question_type in FAST_MODEL_TYPES else COMPLEX_CHUNK_MAX_CHARS
    chunk_text = compress_chunk_for_prompt(chunk.get("text", ""), max_chars=max_chars)

    second = ""
    if second_chunk:
        second_text = compress_chunk_for_prompt(second_chunk.get("text", ""), max_chars=SECOND_CHUNK_MAX_CHARS)
        second = f"""

片段B：
来源：{second_chunk.get('source')}
chunk_id：{second_chunk.get('chunk_id')}
{second_text}
"""

    item_wording = f"生成 {batch_size} 道候选评估题" if batch_size > 1 else "生成 1 道候选评估题"
    return f"""
你是企业级 RAG 评估集构建器。请基于下面片段{item_wording}，后续会人工筛选。

题型：{question_type}
题型要求：{type_instruction}

通用要求：
1. 问题要像真实用户会问的问题，不要写“根据片段A/根据文本”。
2. 能答题型必须能被给定片段直接支持；不可答题的 ground_truth 必须为 NOT_FOUND。
3. 每道题之间不要重复，尽量覆盖不同问法或不同信息点。
4. ground_truth 要简洁但完整；explanation/reasoning 可以是 1-3 句话。
5. evidence_quote 必须是片段中的短证据摘录；negative 类型 evidence_quote 为空字符串。
6. 如果片段是目录、噪声、重复文本、缺少实质信息，请返回 items=[]。
7. 只输出合法 JSON，不要 Markdown。

输出格式：
{{
  "items": [
    {{
      "invalid": false,
      "question": "问题",
      "ground_truth": "标准答案或 NOT_FOUND",
      "answer_type": "short_span | list | explanation | not_answerable",
      "question_type": "{question_type}",
      "difficulty": "easy | medium | hard",
      "retrieval_difficulty": "lexical | semantic | mixed | multi_hop | negative",
      "evidence_quote": "片段中的短证据",
      "requires_context": true,
      "fragile": false,
      "reason": "一句简短说明"
    }}
  ]
}}

片段A：
来源：{chunk.get('source')}
chunk_id：{chunk.get('chunk_id')}
{chunk_text}
{second}
""".strip()


def call_llm_raw(client: ZhipuAI, model: str, prompt: str, temperature: float) -> str:
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
    )
    return resp.choices[0].message.content


def repair_json_with_fast_model(client: ZhipuAI, raw_text: str) -> Optional[Any]:
    raw_text = str(raw_text or "")[:5000]
    prompt = f"""
下面是一个模型输出，里面应该包含 RAG 评估题 JSON，但可能格式不合法。
请只修复 JSON 格式，不要新增题目，不要改写含义。
统一输出格式必须是：{{"items": [{{...}}]}}
如果无法修复，输出：{{"items": []}}

原始输出：
{raw_text}
""".strip()
    for attempt in range(1, MAX_JSON_REPAIR_RETRIES + 1):
        try:
            fixed = call_llm_raw(client, FAST_MODEL_NAME, prompt, temperature=0.05)
            return parse_json_payload(fixed)
        except Exception as exc:
            print(f"  -> JSON 修复第 {attempt} 次失败: {exc}")
            time.sleep(0.6 * attempt)
    return None


def call_llm_items(client: ZhipuAI, prompt: str, question_type: str) -> Tuple[List[Dict[str, Any]], str, Optional[str]]:
    model = choose_model(question_type)
    temperature = 0.28 if model == FAST_MODEL_NAME else 0.42
    last_error = None
    raw_text = ""

    for attempt in range(1, MAX_API_RETRIES + 1):
        try:
            raw_text = call_llm_raw(client, model, prompt, temperature=temperature)
            payload = parse_json_payload(raw_text)
            items = payload_to_items(payload)
            if items:
                return items, model, None

            # JSON 解析失败或 items 为空：先用快模型修复，避免昂贵重试。
            repaired = repair_json_with_fast_model(client, raw_text)
            items = payload_to_items(repaired)
            if items:
                return items, model, "json_repaired_by_fast_model"
            return [], model, "empty_or_invalid_items"
        except Exception as e:
            last_error = str(e)
            print(f"  -> {model} 第 {attempt} 次失败: {e}")
            # 429/timeout 退避；参数错误等不盲目重试太多。
            err = str(e).lower()
            if "429" in err or "rate" in err or "timeout" in err:
                time.sleep(min(6.0 * attempt, 20.0) + random.uniform(0, 0.8))
            else:
                time.sleep(0.8 * attempt)

    return [], model, last_error or "unknown_error"


def find_second_chunk(chunk: Dict[str, Any], chunks_by_source: Dict[str, List[Dict[str, Any]]], all_chunks: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    same_source = [c for c in chunks_by_source.get(chunk.get("source"), []) if c.get("chunk_id") != chunk.get("chunk_id")]
    if same_source:
        return random.choice(same_source)
    candidates = [c for c in all_chunks if c.get("chunk_id") != chunk.get("chunk_id")]
    return random.choice(candidates) if candidates else None


def normalize_record(
    obj: Dict[str, Any],
    chunk: Dict[str, Any],
    second_chunk: Optional[Dict[str, Any]],
    expected_qtype: str,
    generation_model: str,
) -> Optional[Dict[str, Any]]:
    if obj.get("invalid", False):
        return None
    question = str(obj.get("question", "")).strip()
    ground_truth = str(obj.get("ground_truth", "")).strip()
    qtype = str(obj.get("question_type") or expected_qtype).strip()
    if qtype not in QUESTION_TYPE_QUOTA:
        qtype = expected_qtype
    # 强制保持任务题型，避免批量生成时模型漂移。
    qtype = expected_qtype

    if not question or not ground_truth:
        return None
    if len(question) < 4 or len(question) > 220:
        return None
    if qtype == "negative" and ground_truth != "NOT_FOUND":
        ground_truth = "NOT_FOUND"

    reference_chunks = [
        {
            "chunk_id": chunk.get("chunk_id"),
            "source": chunk.get("source"),
            "reference_text_hash": chunk.get("text_hash"),
            "reference_text": chunk.get("text"),
            "metadata": chunk.get("metadata", {}),
        }
    ]
    if second_chunk and qtype == "multi_hop":
        reference_chunks.append({
            "chunk_id": second_chunk.get("chunk_id"),
            "source": second_chunk.get("source"),
            "reference_text_hash": second_chunk.get("text_hash"),
            "reference_text": second_chunk.get("text"),
            "metadata": second_chunk.get("metadata", {}),
        })

    return {
        "question": question,
        "ground_truth": ground_truth,
        "answer_type": obj.get("answer_type") or TYPE_TO_ANSWER_TYPE.get(qtype, "explanation"),
        "question_type": qtype,
        "difficulty": obj.get("difficulty", "medium"),
        "retrieval_difficulty": obj.get("retrieval_difficulty", "mixed"),
        "requires_context": bool(obj.get("requires_context", True)),
        "fragile": bool(obj.get("fragile", False)),
        "fragile_reason": obj.get("reason", ""),
        "evidence_quote": obj.get("evidence_quote", ""),
        "generation_model": generation_model,
        "generation_strategy": "fast_batch" if generation_model == FAST_MODEL_NAME else "strong_single",
        # 兼容旧评估脚本字段
        "chunk_id": chunk.get("chunk_id"),
        "source": chunk.get("source"),
        "file_path": chunk.get("metadata", {}).get("file_path"),
        "reference_text": chunk.get("text"),
        "reference_text_hash": chunk.get("text_hash"),
        "metadata": chunk.get("metadata", {}),
        # 新评估脚本使用多证据字段
        "reference_chunks": reference_chunks,
    }


def build_generation_tasks(
    question_types: List[str],
    all_chunks: List[Dict[str, Any]],
    chunks_by_source: Dict[str, List[Dict[str, Any]]],
    existing_chunk_qtype_pairs: set,
) -> List[Dict[str, Any]]:
    """按题型批量构造生成任务；简单题一个任务生成多道，复杂题一个任务一道。"""
    remaining_by_type = Counter(question_types)
    tasks: List[Dict[str, Any]] = []
    chunk_cursor = 0
    task_id = 0
    max_rounds = max(len(all_chunks), 1) * 2

    for qtype in list(remaining_by_type.keys()):
        needed = remaining_by_type[qtype]
        while needed > 0 and chunk_cursor < max_rounds:
            chunk = all_chunks[chunk_cursor % len(all_chunks)]
            chunk_cursor += 1
            pair = (chunk.get("chunk_id"), qtype)
            # 尽量避免同一个 chunk 同一个题型反复出题，但如果候选不够，第二轮会放宽。
            if pair in existing_chunk_qtype_pairs and chunk_cursor < len(all_chunks):
                continue

            batch_size = min(batch_size_for_type(qtype), needed)
            second_chunk = find_second_chunk(chunk, chunks_by_source, all_chunks) if qtype == "multi_hop" else None
            tasks.append({
                "task_id": task_id,
                "question_type": qtype,
                "batch_size": batch_size,
                "chunk": chunk,
                "second_chunk": second_chunk,
            })
            task_id += 1
            needed -= batch_size

    random.shuffle(tasks)
    return tasks


def run_generation_task(api_key: str, task: Dict[str, Any]) -> Dict[str, Any]:
    qtype = task["question_type"]
    chunk = task["chunk"]
    second_chunk = task.get("second_chunk")
    batch_size = int(task.get("batch_size", 1))
    model = choose_model(qtype)
    client = ZhipuAI(api_key=api_key)
    prompt = build_prompt(qtype, chunk, second_chunk, batch_size=batch_size)
    t0 = time.perf_counter()
    items, used_model, error = call_llm_items(client, prompt, qtype)
    elapsed = time.perf_counter() - t0
    return {
        "task_id": task.get("task_id"),
        "question_type": qtype,
        "chunk": chunk,
        "second_chunk": second_chunk,
        "items": items,
        "model": used_model or model,
        "error": error,
        "elapsed": elapsed,
        "prompt_chars": len(prompt),
        "batch_size": batch_size,
    }


def main():
    random.seed(RANDOM_SEED)
    api_key = load_api_key(API_KEY_PATH)

    dataset = load_existing_dataset(OUTPUT_DATASET_PATH)
    existing_questions = {item.get("question", "").strip() for item in dataset if item.get("question")}
    existing_chunk_qtype_pairs = {
        (item.get("chunk_id"), item.get("question_type"))
        for item in dataset
        if item.get("chunk_id") and item.get("question_type")
    }
    current_count = len(dataset)
    if current_count >= TARGET_SAMPLE_SIZE:
        print(f"当前题目数量 ({current_count}) 已达到目标 ({TARGET_SAMPLE_SIZE})，无需继续生成。")
        return

    raw_chunks = core.load_chunk_corpus(JSONL_DATA_DIR)
    all_chunks = [c for c in raw_chunks if is_valid_chunk(c)]
    if not all_chunks:
        print("未找到适合出题的 jsonl 分块数据。")
        return
    # 高质量 chunk 优先，减少 invalid 和失败。
    random.shuffle(all_chunks)
    all_chunks.sort(key=chunk_quality_score, reverse=True)
    print(f"可用 chunk 数量: {len(all_chunks)}")
    print(f"模型策略: 简单题={FAST_MODEL_NAME} 批量生成；复杂题={STRONG_MODEL_NAME} 单题生成。")

    chunks_by_source: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for chunk in all_chunks:
        chunks_by_source[chunk.get("source")].append(chunk)

    question_types = choose_remaining_question_types(dataset, TARGET_SAMPLE_SIZE)
    if not question_types:
        print("没有需要继续生成的题型。")
        return

    tasks = build_generation_tasks(question_types, all_chunks, chunks_by_source, existing_chunk_qtype_pairs)
    if not tasks:
        print("未能构造生成任务。")
        return

    print(f"待补齐题目数: {TARGET_SAMPLE_SIZE - current_count}")
    print(f"生成任务数: {len(tasks)}，并发: {CONCURRENT_WORKERS if ENABLE_CONCURRENCY else 1}")

    dataset_lock = Lock()
    new_count = 0
    accepted_count = 0
    failed_task_count = 0
    type_counter = Counter(item.get("question_type", "unknown") for item in dataset)
    model_counter = Counter(item.get("generation_model", "unknown") for item in dataset)

    def handle_result(result: Dict[str, Any]) -> None:
        nonlocal new_count, accepted_count, failed_task_count, dataset
        qtype = result["question_type"]
        chunk = result["chunk"]
        model = result["model"]
        items = result.get("items") or []
        elapsed = float(result.get("elapsed", 0.0))

        print(
            f"\n[任务 {result.get('task_id')}] 题型={qtype} 模型={model} "
            f"batch={result.get('batch_size')} chunk={chunk.get('chunk_id')} "
            f"耗时={elapsed:.2f}s 返回={len(items)}"
        )

        if not items:
            failed_task_count += 1
            append_failed_log({
                "task_id": result.get("task_id"),
                "question_type": qtype,
                "model": model,
                "chunk_id": chunk.get("chunk_id"),
                "source": chunk.get("source"),
                "error": result.get("error") or "no_items",
                "elapsed": elapsed,
                "prompt_chars": result.get("prompt_chars"),
            })
            print(f"  -> 未生成有效 items，错误={result.get('error')}")
            return

        local_added = 0
        for obj in items:
            record = normalize_record(
                obj,
                chunk,
                result.get("second_chunk"),
                expected_qtype=qtype,
                generation_model=model,
            )
            if record is None:
                continue

            with dataset_lock:
                if len(dataset) >= TARGET_SAMPLE_SIZE:
                    return
                if record["question"] in existing_questions:
                    continue
                dataset.append(record)
                existing_questions.add(record["question"])
                existing_chunk_qtype_pairs.add((record.get("chunk_id"), record.get("question_type")))
                type_counter[record["question_type"]] += 1
                model_counter[model] += 1
                new_count += 1
                accepted_count += 1
                local_added += 1
                save_dataset_atomic(OUTPUT_DATASET_PATH, dataset)
                save_checkpoint({
                    "target": TARGET_SAMPLE_SIZE,
                    "current_total": len(dataset),
                    "new_count_this_run": new_count,
                    "type_counter": dict(type_counter),
                    "model_counter": dict(model_counter),
                    "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                })

        if local_added:
            print(f"  -> ✅ 接受 {local_added} 道题；当前总数={len(dataset)}/{TARGET_SAMPLE_SIZE}")
        else:
            print("  -> 返回内容未通过校验或重复，未接受。")

    if ENABLE_CONCURRENCY and CONCURRENT_WORKERS > 1:
        # 只保持最多 CONCURRENT_WORKERS 个在途请求，避免一次性提交所有任务。
        # 这样当题目补满时，最多只会等待少量正在运行的请求，不会把剩余队列全部跑完。
        task_iter = iter(tasks)
        pending = {}
        with ThreadPoolExecutor(max_workers=CONCURRENT_WORKERS) as executor:
            for _ in range(CONCURRENT_WORKERS):
                try:
                    task = next(task_iter)
                except StopIteration:
                    break
                pending[executor.submit(run_generation_task, api_key, task)] = task

            while pending and len(dataset) < TARGET_SAMPLE_SIZE:
                for future in as_completed(list(pending.keys()), timeout=None):
                    task = pending.pop(future)
                    try:
                        result = future.result()
                        handle_result(result)
                    except Exception as exc:
                        failed_task_count += 1
                        append_failed_log({
                            "task_id": task.get("task_id"),
                            "question_type": task.get("question_type"),
                            "chunk_id": task.get("chunk", {}).get("chunk_id"),
                            "error": str(exc),
                        })
                        print(f"\n[任务 {task.get('task_id')}] 执行异常: {exc}")

                    if len(dataset) >= TARGET_SAMPLE_SIZE:
                        break

                    try:
                        next_task = next(task_iter)
                        pending[executor.submit(run_generation_task, api_key, next_task)] = next_task
                    except StopIteration:
                        pass
                    break

            for future in pending:
                future.cancel()
    else:
        for task in tasks:
            if len(dataset) >= TARGET_SAMPLE_SIZE:
                break
            result = run_generation_task(api_key, task)
            handle_result(result)

    # 如果第一轮因为失败/重复没有补满，追加一轮小规模兜底任务。
    if len(dataset) < TARGET_SAMPLE_SIZE:
        print("\n第一轮未补满，启动小规模兜底生成...")
        remaining_types = choose_remaining_question_types(dataset, TARGET_SAMPLE_SIZE)
        fallback_tasks = build_generation_tasks(remaining_types, all_chunks, chunks_by_source, existing_chunk_qtype_pairs)
        for task in fallback_tasks[:max(10, len(remaining_types) * 2)]:
            if len(dataset) >= TARGET_SAMPLE_SIZE:
                break
            result = run_generation_task(api_key, task)
            handle_result(result)

    print("\n" + "=" * 60)
    print("任务完成！")
    print(f"原有题目: {current_count}")
    print(f"新增题目: {len(dataset) - current_count}")
    print(f"总题目数: {len(dataset)}")
    print(f"失败任务数: {failed_task_count}")
    print(f"题型分布: {dict(type_counter)}")
    print(f"模型分布: {dict(model_counter)}")
    print(f"输出文件: {OUTPUT_DATASET_PATH}")
    print(f"失败日志: {FAILED_LOG_PATH}")
    print(f"断点状态: {CHECKPOINT_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()
