import os
import re
import time
import json
import math
import uuid
import random
import pickle
import hashlib
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

import streamlit as st

from zhipuai import ZhipuAI as NativeZhipuAI

from rag import core
from rag import vector_store as qdrant_backend


# 配置
DEFAULT_API_KEY_PATH = os.getenv("GLM_API_KEY_PATH", "GLM_API.txt")
DEFAULT_PERSIST_DIRECTORY = os.getenv("RAG_PERSIST_DIRECTORY", "./storage2/vector_index2")
DEFAULT_JSONL_DATA_DIR = os.getenv("RAG_JSONL_DATA_DIR", "./Data2/chunk2")
DEFAULT_APP_CACHE_DIR = os.getenv("RAG_APP_CACHE_DIR", "./app_cache")
DEFAULT_EMBEDDING_MODEL = "embedding-3"
DEFAULT_LLM_MODEL = "glm-4.7"

DEFAULT_DENSE_CANDIDATES = core.DEFAULT_DENSE_TOP_K
DEFAULT_KEYWORD_CANDIDATES = core.DEFAULT_BM25_TOP_K  # BM25 候选数
DEFAULT_FINAL_TOP_K = core.DEFAULT_RRF_TOP_K
DEFAULT_RERANK_TOP_K = core.DEFAULT_RERANK_TOP_K
DEFAULT_ENABLE_RERANK = True
# 默认关闭 LLM rewrite：能明显降低每次提问的延迟；追问/指代复杂时可在侧边栏手动开启。
DEFAULT_ENABLE_LLM_REWRITE = core.DEFAULT_ENABLE_LLM_REWRITE
DEFAULT_AUTO_SAVE_CHAT = True

ANSWER_MAX_RETRIES = 5
ANSWER_RETRY_BASE_SECONDS = 5
MAX_HISTORY_TURNS_FOR_CONTEXT = 6
MAX_HISTORY_TURNS_FOR_REWRITE = 4


# 通用工具
def load_api_key(key_path: str) -> str:
    with open(key_path, "r", encoding="utf-8") as f:
        return f.read().strip()


# 公共文本处理与意图判断统一复用 rag_core，避免 UI 与 core 的分词/hash/规则漂移。
normalize_text = core.normalize_text
normalize_for_match = core.normalize_for_match
text_hash = core.text_hash
mixed_tokens = core.mixed_tokens
extract_special_terms = core.extract_special_terms
has_high_signal_features = core.has_high_signal_features
metadata_blob = core.metadata_blob
snippet = core.snippet


def infer_answer_type(question: str) -> str:
    return core.infer_answer_type(question)

def stream_text(text: str, chunk_size: int = 10):
    for i in range(0, len(text), chunk_size):
        yield text[i:i + chunk_size]
        time.sleep(0.01)


def get_direct_general_answer(question: str) -> Optional[str]:
    """处理不应该走知识库检索的通用聊天/系统介绍类问题。"""
    q = normalize_text(question)
    q_compact = normalize_for_match(question)

    greeting_set = {"你好", "您好", "hello", "hi", "嗨", "哈喽"}
    thanks_set = {"谢谢", "感谢", "多谢", "谢谢你"}
    bye_set = {"再见", "拜拜", "bye"}

    if q_compact in greeting_set:
        return "你好，我是 KAIStudy，可以帮你基于本地个人知识库进行检索、总结和问答。"
    if q_compact in thanks_set:
        return "不客气。后续你可以直接继续提问，我会优先结合你的本地知识库回答。"
    if q_compact in bye_set:
        return "再见，欢迎下次继续使用 KAIStudy。"

    self_intro_patterns = [
        "自我介绍", "介绍一下你自己", "介绍你自己", "你是谁", "你是什么", "你叫什么",
        "介绍一下自己", "请介绍一下你", "请自我介绍一下",
    ]
    if any(p in q for p in self_intro_patterns):
        return (
            "我是 KAIStudy，一个面向本地个人知识库的 RAG 问答助手。"
            "我会先从你的知识库中检索相关片段，再结合多路召回、RRF 融合、重排和上下文压缩生成回答。"
            "对于普通问候、自我介绍这类不依赖知识库的问题，我会直接回答；对于专业问题，我会优先依据知识库内容作答。"
        )

    capability_patterns = ["你能做什么", "你可以做什么", "有什么功能", "怎么使用", "如何使用"]
    if any(p in q for p in capability_patterns):
        return (
            "我可以帮你做本地知识库问答、资料总结、概念解释、片段溯源和多轮追问。"
            "你可以直接输入问题；如果问题涉及已导入资料，我会检索参考片段并给出回答。"
        )

    return None


def build_direct_process(question: str, answer: str, elapsed: float) -> Dict[str, Any]:
    return {
        "question": question,
        "retrieval_query": "未检索：通用聊天/助手介绍问题直接回答",
        "answer_type": "direct_general",
        "pre_candidates": 0,
        "final_candidates": 0,
        "thinking_time_s": round(elapsed, 2),
        "status": "直接回答完成",
        "sources": [],
        "strategy": "命中通用聊天/助手介绍规则，不加载知识库，不执行 rewrite、检索、rerank 和上下文压缩。",
        "rewrite_plan": {"mode": "direct_general", "rewritten_query": question},
        "retrieval_routes": [],
        "compression": [],
    }


def now_ts() -> float:
    return time.time()


def fmt_time(ts: float) -> str:
    try:
        return time.strftime("%Y-%m-%d %H:%M", time.localtime(ts))
    except Exception:
        return "-"


def new_chat_id() -> str:
    return f"chat_{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}"


# 本地聊天记录
def get_chat_store_dir(app_cache_dir: str) -> Path:
    path = Path(app_cache_dir) / "chat_history"
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_chat_index_path(app_cache_dir: str) -> Path:
    return get_chat_store_dir(app_cache_dir) / "chat_index.json"


def get_chat_file_path(app_cache_dir: str, chat_id: str) -> Path:
    return get_chat_store_dir(app_cache_dir) / f"{chat_id}.json"


def derive_chat_title(messages: List[Dict[str, Any]]) -> str:
    for msg in messages:
        if msg.get("role") == "user" and msg.get("content"):
            title = re.sub(r"\s+", " ", msg["content"]).strip()
            return title[:30] + ("..." if len(title) > 30 else "")
    return "新聊天"


def chat_search_text(messages: List[Dict[str, Any]]) -> str:
    parts = []
    for msg in messages[:8]:
        parts.append(str(msg.get("content", ""))[:200])
    return " ".join(parts)


def load_chat_index(app_cache_dir: str) -> List[Dict[str, Any]]:
    index_path = get_chat_index_path(app_cache_dir)
    if not index_path.exists():
        return []
    try:
        data = json.loads(index_path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            data.sort(key=lambda x: x.get("updated_at", 0), reverse=True)
            return data
    except Exception:
        pass
    return []


def save_chat_index(app_cache_dir: str, items: List[Dict[str, Any]]) -> None:
    index_path = get_chat_index_path(app_cache_dir)
    index_path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")


def save_chat_record(
    app_cache_dir: str,
    chat_id: str,
    messages: List[Dict[str, Any]],
    autosaved: bool,
) -> None:
    if not messages:
        return

    chat_path = get_chat_file_path(app_cache_dir, chat_id)
    index_items = load_chat_index(app_cache_dir)
    existing = next((x for x in index_items if x.get("chat_id") == chat_id), None)

    created_at = existing.get("created_at", now_ts()) if existing else now_ts()
    updated_at = now_ts()
    title = derive_chat_title(messages)
    preview = ""
    for msg in messages:
        if msg.get("role") == "assistant" and msg.get("content"):
            preview = re.sub(r"\s+", " ", msg["content"]).strip()[:100]
            break
    if not preview:
        preview = re.sub(r"\s+", " ", messages[0].get("content", "")).strip()[:100]

    record = {
        "chat_id": chat_id,
        "title": title,
        "created_at": created_at,
        "updated_at": updated_at,
        "autosaved": autosaved,
        "message_count": len(messages),
        "preview": preview,
        "search_text": chat_search_text(messages),
    }

    payload = {
        "meta": record,
        "messages": messages,
    }
    chat_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    kept = [x for x in index_items if x.get("chat_id") != chat_id]
    kept.append(record)
    kept.sort(key=lambda x: x.get("updated_at", 0), reverse=True)
    save_chat_index(app_cache_dir, kept[:100])


def load_chat_record(app_cache_dir: str, chat_id: str) -> Optional[Dict[str, Any]]:
    chat_path = get_chat_file_path(app_cache_dir, chat_id)
    if not chat_path.exists():
        return None
    try:
        payload = json.loads(chat_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            return payload
    except Exception:
        return None
    return None


def search_chats(app_cache_dir: str, query: str) -> List[Dict[str, Any]]:
    items = load_chat_index(app_cache_dir)
    q = normalize_text(query)
    if not q:
        return items
    out = []
    for item in items:
        hay = normalize_text(
            f"{item.get('title', '')} {item.get('preview', '')} {item.get('search_text', '')}"
        )
        if q in hay:
            out.append(item)
    return out


# 资源加载与本地 corpus 缓存
def load_chunk_corpus(jsonl_dir: str) -> List[Dict[str, Any]]:
    return core.load_chunk_corpus(jsonl_dir)


def build_jsonl_snapshot(jsonl_dir: str) -> List[Dict[str, Any]]:
    return build_directory_snapshot(jsonl_dir, suffixes={".jsonl"})


def build_directory_snapshot(base_dir: str, suffixes: Optional[set] = None) -> List[Dict[str, Any]]:
    """为本地知识库缓存生成轻量文件快照。"""
    base = Path(base_dir)
    snapshot: List[Dict[str, Any]] = []
    if not base.exists():
        return snapshot

    for file_path in sorted(x for x in base.glob("**/*") if x.is_file()):
        if suffixes and file_path.suffix.lower() not in suffixes:
            continue
        try:
            stat = file_path.stat()
            snapshot.append({
                "rel_path": str(file_path.relative_to(base)).replace("\\", "/"),
                "size": stat.st_size,
                "mtime_ns": getattr(stat, "st_mtime_ns", int(stat.st_mtime * 1_000_000_000)),
            })
        except Exception:
            continue
    return snapshot


def build_file_snapshot(file_path: str | Path) -> Dict[str, Any]:
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        return {"exists": False, "path": str(path)}
    try:
        stat = path.stat()
        return {
            "exists": True,
            "path": str(path),
            "size": stat.st_size,
            "mtime_ns": getattr(stat, "st_mtime_ns", int(stat.st_mtime * 1_000_000_000)),
        }
    except Exception:
        return {"exists": True, "path": str(path), "stat_error": True}


def stable_json_hash(payload: Any) -> str:
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def build_knowledge_base_signature(
    api_key_path: str,
    persist_directory: str,
    jsonl_data_dir: str,
    embedding_model: str,
    llm_model: str,
) -> str:
    """Streamlit 资源缓存的失效签名。"""
    api_key_meta: Dict[str, Any] = {"path": str(Path(api_key_path).resolve())}
    try:
        stat = Path(api_key_path).stat()
        api_key_meta.update({"size": stat.st_size, "mtime_ns": getattr(stat, "st_mtime_ns", int(stat.st_mtime * 1_000_000_000))})
    except Exception:
        pass

    payload = {
        "api_key_meta": api_key_meta,
        "persist_directory": str(Path(persist_directory).resolve()),
        "jsonl_data_dir": str(Path(jsonl_data_dir).resolve()),
        "jsonl_snapshot": build_jsonl_snapshot(jsonl_data_dir),
        "embedding_model": embedding_model,
        "llm_model": llm_model,
        "qdrant_state_snapshot": build_file_snapshot(Path(persist_directory) / qdrant_backend.STATE_FILENAME),
        "cache_version": "rag_app_cache_qdrant_v1",
    }
    return stable_json_hash(payload)


def get_cache_paths(app_cache_dir: str, prefix: str, source_dir: str) -> Tuple[Path, Path]:
    Path(app_cache_dir).mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1(str(Path(source_dir).resolve()).encode("utf-8")).hexdigest()[:16]
    cache_path = Path(app_cache_dir) / f"{prefix}_{key}.pkl"
    meta_path = Path(app_cache_dir) / f"{prefix}_{key}.meta.json"
    return cache_path, meta_path


def get_retrieval_cache_paths(jsonl_dir: str, app_cache_dir: str) -> Tuple[Path, Path]:
    return get_cache_paths(app_cache_dir, "retrieval_cache", jsonl_dir)


def get_index_object_cache_paths(persist_directory: str, app_cache_dir: str) -> Tuple[Path, Path]:
    return get_cache_paths(app_cache_dir, "index_object_cache", persist_directory)


def get_corpus_cache_paths(jsonl_dir: str, app_cache_dir: str) -> Tuple[Path, Path]:
    # 兼容旧按钮和旧缓存文件命名；新版本实际使用 retrieval_cache。
    return get_retrieval_cache_paths(jsonl_dir, app_cache_dir)


def corpus_cache_exists(jsonl_dir: str, app_cache_dir: str) -> bool:
    retrieval_cache_path, retrieval_meta_path = get_retrieval_cache_paths(jsonl_dir, app_cache_dir)
    return retrieval_cache_path.exists() and retrieval_meta_path.exists()


def load_corpus_and_bm25_cached(
    jsonl_dir: str,
    app_cache_dir: str,
) -> Tuple[List[Dict[str, Any]], core.BM25Index, str]:
    """持久化缓存 corpus + BM25。"""
    cache_path, meta_path = get_retrieval_cache_paths(jsonl_dir, app_cache_dir)
    current_snapshot = build_jsonl_snapshot(jsonl_dir)

    if cache_path.exists() and meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("snapshot") == current_snapshot and meta.get("cache_version") == "retrieval_cache_v2":
                with open(cache_path, "rb") as f:
                    payload = pickle.load(f)
                corpus = payload["corpus"]
                bm25_index = payload["bm25_index"]
                return corpus, bm25_index, "retrieval_disk_cache_hit"
        except Exception:
            pass

    corpus = load_chunk_corpus(jsonl_dir)
    for item in corpus:
        item["search_text"] = f"{item.get('text', '')}\n{core.metadata_blob(item)}".strip()
    bm25_index = core.build_bm25_index(corpus)

    try:
        with open(cache_path, "wb") as f:
            pickle.dump({"corpus": corpus, "bm25_index": bm25_index}, f, protocol=pickle.HIGHEST_PROTOCOL)
        meta_path.write_text(
            json.dumps({"snapshot": current_snapshot, "cache_version": "retrieval_cache_v2"}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass

    return corpus, bm25_index, "retrieval_cache_rebuilt"


def purge_legacy_index_object_cache(app_cache_dir: str) -> int:
    """清理旧版 LlamaIndex index pickle 缓存。"""
    deleted = 0
    cache_dir = Path(app_cache_dir)
    if not cache_dir.exists():
        return deleted
    for fp in cache_dir.glob("index_object_cache_*"):
        try:
            if fp.is_file():
                fp.unlink()
                deleted += 1
        except Exception:
            pass
    return deleted


def load_qdrant_dense_retriever_safe(
    api_key_path: str,
    persist_directory: str,
    embedding_model: str,
) -> Tuple[Any, Dict[str, Any]]:
    """
    只打开 Qdrant dense retriever，不在前端自动同步 chunk。
    增量入库统一由 build_database/embedder.py 负责。
    """
    client, qclient, dense_retriever, status = qdrant_backend.open_dense_retriever(
        api_key_path=api_key_path,
        persist_directory=persist_directory,
        embedding_model=embedding_model,
        collection_name=qdrant_backend.DEFAULT_COLLECTION_NAME,
    )
    status["auto_sync"] = "disabled_frontend_only_open"
    return dense_retriever, status


@st.cache_resource(show_spinner=False)
def load_rag_resources(
    knowledge_signature: str,
    api_key_path: str,
    persist_directory: str,
    jsonl_data_dir: str,
    app_cache_dir: str,
    embedding_model: str,
    llm_model: str,
) -> Tuple[NativeZhipuAI, Any, List[Dict[str, Any]], core.BM25Index, Dict[str, Any]]:
    """Streamlit 进程级资源缓存。"""
    _ = knowledge_signature, llm_model
    api_key = load_api_key(api_key_path)

    # 清理旧版 index_object_cache，避免历史坏缓存继续触发 ZhipuAIEmbedding._client 报错。
    legacy_deleted = purge_legacy_index_object_cache(app_cache_dir)

    corpus, bm25_index, retrieval_cache_status = load_corpus_and_bm25_cached(
        jsonl_dir=jsonl_data_dir,
        app_cache_dir=app_cache_dir,
    )
    dense_retriever, qdrant_status = load_qdrant_dense_retriever_safe(
        api_key_path=api_key_path,
        persist_directory=persist_directory,
        embedding_model=embedding_model,
    )
    client = NativeZhipuAI(api_key=api_key)
    cache_status = {
        "streamlit_resource": "resource_cache_miss_or_rebuild",
        "vector_db": "qdrant_local",
        "qdrant": qdrant_status,
        "retrieval": retrieval_cache_status,
        "legacy_index_cache_deleted": legacy_deleted,
    }
    return client, dense_retriever, corpus, bm25_index, cache_status

def history_to_text(messages: List[Dict[str, Any]], max_turns: int) -> str:
    if not messages:
        return ""
    compact = []
    for msg in messages[-max_turns * 2:]:
        role = "用户" if msg["role"] == "user" else "助手"
        compact.append(f"{role}: {msg['content']}")
    return "\n".join(compact)


def build_rewrite_prompt(history_text: str, question: str) -> str:
    return f"""
你是一个检索查询改写助手。
请把当前用户问题改写成适合知识库检索的一句独立查询。

要求：
1. 保留关键名词、命令、类名、参数名、数字和英文术语。
2. 如果当前问题已经足够独立，直接原样返回。
3. 不要解释，不要加引号，不要输出多行。
4. 不要回答问题，只做检索查询改写。

对话历史：
{history_text if history_text else '（无）'}

当前问题：
{question}

独立检索查询：
""".strip()


def build_answer_prompt(history_text: str, question: str, contexts: List[str], answer_type: str) -> str:
    joined_contexts = "\n\n".join([f"[参考片段{i+1}]\n{ctx}" for i, ctx in enumerate(contexts)])

    if answer_type == "list":
        style = "请用自然中文给出完整列表答案，优先覆盖片段里明确出现的项目；项目较少时可用顿号连接，项目较多时可用项目符号。"
    elif answer_type == "short_span":
        style = "请给出简洁、自然、直接的一句话答案，数值、命令、类名、函数名和英文术语尽量保持原样。"
    else:
        style = "请用 1 到 3 句自然、清晰的中文回答，优先贴合用户问题，不要冗长。"

    return f"""
你是 KAIStudy 的知识库问答助手。

要求：
1. 只能根据“参考片段”和“对话历史”回答，不能编造外部知识。
2. 如果参考片段中有相关信息，请尽量综合概括；尤其是“介绍/概述/说明”类问题，不要因为片段不是严格定义句就直接拒答。
3. 如果片段信息不完整，请基于现有片段尽力作答，并在末尾注明“（基于有限参考信息）”；只有完全找不到任何相关信息时，才说明：我目前无法从知识库中确认这个问题。
4. 回答风格尽量像正常 LLM，一定要自然，不要只丢关键词。
5. 如果用户是追问，请结合对话历史理解当前问题。
6. 不要展示你的隐藏推理。只输出最终给用户看的回答。

回答风格：
{style}

对话历史：
{history_text if history_text else '（无）'}

当前问题：
{question}

参考片段：
{joined_contexts}

最终回答：
""".strip()


def build_reasoning_summary(
    original_question: str,
    retrieval_query: str,
    answer_type: str,
    merged_pre: List[Dict[str, Any]],
    final_items: List[Dict[str, Any]],
    thinking_time_s: float,
) -> Dict[str, Any]:
    source_lines = []
    for idx, item in enumerate(final_items, start=1):
        source_lines.append({
            "rank": idx,
            "source": item.get("source") or "未知来源",
            "chunk_id": item.get("chunk_id") or "-",
            "score": round(float(item.get("rerank_score", item.get("combined_score", 0.0))), 4),
            "retrieval_type": item.get("retrieval_type", "-"),
            "snippet": snippet(item.get("text", ""), 220),
        })

    return {
        "question": original_question,
        "retrieval_query": retrieval_query,
        "answer_type": answer_type,
        "pre_candidates": len(merged_pre),
        "final_candidates": len(final_items),
        "thinking_time_s": round(thinking_time_s, 2),
        "status": "思考完成",
        "sources": source_lines,
        "strategy": {
            "short_span": "优先直接回答单个事实、命令、数字或术语。",
            "list": "尽量完整列出知识库中明确支持的项目。",
            "explanation": "基于片段生成自然、简洁的解释性回答。",
        }.get(answer_type, "基于片段作答。"),
    }


def call_chat_once(client: NativeZhipuAI, model: str, prompt: str) -> str:
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    return resp.choices[0].message.content.strip()


def call_with_retry(client: NativeZhipuAI, model: str, prompt: str, purpose: str) -> str:
    last_error = None
    for attempt in range(1, ANSWER_MAX_RETRIES + 1):
        try:
            return call_chat_once(client, model, prompt)
        except Exception as e:
            last_error = e
            err_text = str(e)
            if ("429" in err_text) or ("rate limit" in err_text.lower()) or ("timeout" in err_text.lower()):
                wait_s = min(ANSWER_RETRY_BASE_SECONDS * (2 ** (attempt - 1)), 60) + random.uniform(0, 1.5)
                time.sleep(wait_s)
                continue
            raise
    raise RuntimeError(f"{purpose} 阶段重试耗尽，最后错误: {last_error}")


def build_fast_rewrite_plan(question: str, mode: str = "fast_rule_no_llm") -> Dict[str, Any]:
    plan = core.make_fallback_rewrite_plan(question)
    plan["mode"] = mode
    return plan


def should_use_llm_rewrite(history: List[Dict[str, Any]], question: str, enable_llm_rewrite: bool) -> bool:
    if not enable_llm_rewrite:
        return False
    if not history:
        return False
    q = normalize_text(question)
    followup_cues = [
        "这个", "这些", "这种", "它", "他们", "上述", "上面", "前面", "刚才", "继续",
        "具体", "详细", "展开", "优缺点", "为什么", "怎么做", "如何实现", "有什么区别",
    ]
    return any(cue in q for cue in followup_cues) or len(q) <= 12


def maybe_rewrite_query(client: NativeZhipuAI, model: str, history: List[Dict[str, Any]], question: str) -> str:
    history_text = history_to_text(history, MAX_HISTORY_TURNS_FOR_REWRITE)
    if not history_text:
        return question
    prompt = build_rewrite_prompt(history_text, question)
    try:
        rewritten = call_with_retry(client, model, prompt, "query_rewrite")
        rewritten = rewritten.strip().splitlines()[0].strip()
        if rewritten and len(rewritten) <= 200:
            return rewritten
    except Exception:
        pass
    return question


def generate_reply(
    client: NativeZhipuAI,
    dense_retriever,
    corpus: List[Dict[str, Any]],
    bm25_index: core.BM25Index,
    model: str,
    embedding_model: str,
    history: List[Dict[str, Any]],
    question: str,
    dense_candidates: int,
    keyword_candidates: int,
    final_top_k: int,
    rerank_top_k: int,
    enable_rerank: bool,
    enable_llm_rewrite: bool = DEFAULT_ENABLE_LLM_REWRITE,
) -> Dict[str, Any]:
    t0 = time.perf_counter()

    rewrite_history = history_to_text(history, MAX_HISTORY_TURNS_FOR_REWRITE)
    if should_use_llm_rewrite(history, question, enable_llm_rewrite):
        try:
            rewrite_plan = core.rewrite_query_plan(
                client=client,
                model=model,
                question=question,
                history_text=rewrite_history,
                max_retries=1,
            )
            rewrite_plan["mode"] = rewrite_plan.get("mode") or "llm_rewrite"
        except Exception:
            rewrite_plan = build_fast_rewrite_plan(question, mode="llm_rewrite_failed_fallback")
    else:
        rewrite_plan = build_fast_rewrite_plan(question, mode="fast_rule_no_llm")

    retrieval_query = rewrite_plan.get("rewritten_query", question) or question
    answer_type = core.infer_answer_type(question, rewrite_plan)

    merged_pre, route_debug = core.multi_route_retrieve(
        index=dense_retriever,
        corpus=corpus,
        bm25_index=bm25_index,
        original_question=question,
        rewrite_plan=rewrite_plan,
        dense_top_k=dense_candidates,
        bm25_top_k=keyword_candidates,
        fusion_top_k=final_top_k,
    )

    if enable_rerank:
        reranked_items = core.biencoder_rerank(
            client=client,
            embedding_model=embedding_model,
            query=retrieval_query,
            candidates=merged_pre,
            top_k=rerank_top_k,
        )
    else:
        reranked_items = merged_pre[:rerank_top_k]

    # short_span/单事实题直接截断原 chunk，避免句子级压缩误删关键答案句；
    if answer_type == "short_span" and core.DEFAULT_SHORT_SPAN_SKIP_COMPRESSION:
        final_items = core.truncate_contexts(
            reranked_items,
            max_chars_per_chunk=core.DEFAULT_MAX_CONTEXT_CHARS_PER_CHUNK,
            total_max_chars=core.DEFAULT_TOTAL_CONTEXT_CHARS,
        )
    else:
        min_sentences = 5 if answer_type == "list" else core.DEFAULT_CONTEXT_MIN_SENTENCES
        final_items = core.compress_contexts(
            retrieval_query,
            reranked_items,
            max_chars_per_chunk=core.DEFAULT_MAX_CONTEXT_CHARS_PER_CHUNK,
            total_max_chars=core.DEFAULT_TOTAL_CONTEXT_CHARS,
            min_sentences=min_sentences,
        )

    history_text = history_to_text(history, MAX_HISTORY_TURNS_FOR_CONTEXT)
    contexts = [x.get("compressed_text", x.get("text", "")) for x in final_items]
    answer_prompt = build_answer_prompt(history_text, question, contexts, answer_type)
    answer = call_with_retry(client, model, answer_prompt, "answer")
    elapsed = time.perf_counter() - t0

    if not answer:
        answer = "我目前无法从知识库中确认这个问题。"

    reasoning_summary = build_reasoning_summary(
        original_question=question,
        retrieval_query=retrieval_query,
        answer_type=answer_type,
        merged_pre=merged_pre,
        final_items=final_items,
        thinking_time_s=elapsed,
    )
    reasoning_summary["rewrite_plan"] = rewrite_plan
    reasoning_summary["retrieval_routes"] = route_debug
    reasoning_summary["compression"] = [
        {
            "rank": i + 1,
            "chunk_id": item.get("chunk_id"),
            **item.get("compression_stats", {}),
        }
        for i, item in enumerate(final_items)
    ]
    reasoning_summary["strategy"] = "query rewrite → Qdrant Dense/BM25/Exact 多路召回 → RRF 融合 → embedding-3 Bi-encoder 重排 → 句子级 BM25 上下文压缩 → 生成。"

    return {
        "answer": answer,
        "answer_type": answer_type,
        "retrieval_query": retrieval_query,
        "reasoning_summary": reasoning_summary,
        "sources": final_items,
        "thinking_time_s": elapsed,
    }


# 页面渲染
st.set_page_config(page_title="KAIStudy RAG", page_icon="📚", layout="wide")

# 顶部标题
st.title("📚 KAIStudy RAG")
st.caption("基于 Qdrant Dense + BM25 多路召回 + RRF 融合 + embedding-3 Bi-encoder Rerank 的多轮知识库问答")
st.caption("提示：首次提问会懒加载 Qdrant 连接与本地检索缓存；增量入库请运行 build_database/embedder.py。")


# 初始化会话状态
defaults = {
    "messages": [],
    "current_chat_id": new_chat_id(),
    "rag_loaded": False,
    "rag_bundle": None,
    "rag_bundle_signature": None,
    "knowledge_cache_status": None,
    "autosave_chat": DEFAULT_AUTO_SAVE_CHAT,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


# 左侧栏：像 GPT 一样聚焦“聊天操作”
with st.sidebar:
    st.markdown("## KAIStudy")
    st.caption("聊天与设置")

    app_cache_dir_preview = st.session_state.get("settings_app_cache_dir", DEFAULT_APP_CACHE_DIR)

    c1, c2 = st.columns(2)
    with c1:
        if st.button("➕ 新聊天", width="stretch"):
            if st.session_state.autosave_chat and st.session_state.messages:
                save_chat_record(
                    app_cache_dir_preview,
                    st.session_state.current_chat_id,
                    st.session_state.messages,
                    autosaved=True,
                )
            st.session_state.messages = []
            st.session_state.current_chat_id = new_chat_id()
            st.rerun()

    with c2:
        if st.button("💾 保存当前", width="stretch"):
            if st.session_state.messages:
                save_chat_record(
                    app_cache_dir_preview,
                    st.session_state.current_chat_id,
                    st.session_state.messages,
                    autosaved=False,
                )
                st.success("当前聊天已保存")
            else:
                st.info("当前没有可保存的聊天")

    st.session_state.autosave_chat = st.checkbox(
        "🧷 自动保存当前聊天",
        value=st.session_state.autosave_chat,
        help="开启后，每次收到新回答后会自动保存当前聊天。",
    )

    with st.expander("🔍 搜索聊天", expanded=False):
        chat_search_query = st.text_input("搜索标题或内容", value="")
        matched = search_chats(app_cache_dir_preview, chat_search_query)
        if matched:
            for item in matched[:20]:
                if st.button(f"💬 {item.get('title', '未命名聊天')}", key=f"search_{item['chat_id']}", width="stretch"):
                    if st.session_state.autosave_chat and st.session_state.messages:
                        save_chat_record(
                            app_cache_dir_preview,
                            st.session_state.current_chat_id,
                            st.session_state.messages,
                            autosaved=True,
                        )
                    payload = load_chat_record(app_cache_dir_preview, item["chat_id"])
                    if payload:
                        st.session_state.current_chat_id = item["chat_id"]
                        st.session_state.messages = payload.get("messages", [])
                        st.rerun()
                st.caption(f"{fmt_time(item.get('updated_at', 0))} · {item.get('preview', '')}")
        elif chat_search_query:
            st.info("没有找到匹配的历史聊天。")

    with st.expander("🕘 最近聊天", expanded=True):
        recent_chats = load_chat_index(app_cache_dir_preview)
        if recent_chats:
            for item in recent_chats[:12]:
                label = f"💬 {item.get('title', '未命名聊天')}"
                if st.button(label, key=f"recent_{item['chat_id']}", width="stretch"):
                    if st.session_state.autosave_chat and st.session_state.messages:
                        save_chat_record(
                            app_cache_dir_preview,
                            st.session_state.current_chat_id,
                            st.session_state.messages,
                            autosaved=True,
                        )
                    payload = load_chat_record(app_cache_dir_preview, item["chat_id"])
                    if payload:
                        st.session_state.current_chat_id = item["chat_id"]
                        st.session_state.messages = payload.get("messages", [])
                        st.rerun()
                st.caption(f"{fmt_time(item.get('updated_at', 0))} · {item.get('message_count', 0)} 条消息")
        else:
            st.caption("暂无历史聊天记录。")

    with st.expander("⚙️ 设置", expanded=False):
        api_key_path = st.text_input("API Key 路径", value=st.session_state.get("settings_api_key_path", DEFAULT_API_KEY_PATH))
        persist_directory = st.text_input("向量索引目录", value=st.session_state.get("settings_persist_directory", DEFAULT_PERSIST_DIRECTORY))
        jsonl_data_dir = st.text_input("Chunk 目录", value=st.session_state.get("settings_jsonl_data_dir", DEFAULT_JSONL_DATA_DIR))
        app_cache_dir = st.text_input("本地缓存目录", value=st.session_state.get("settings_app_cache_dir", DEFAULT_APP_CACHE_DIR))
        embedding_model = st.text_input("Embedding 模型", value=st.session_state.get("settings_embedding_model", DEFAULT_EMBEDDING_MODEL))
        llm_model = st.text_input("对话模型", value=st.session_state.get("settings_llm_model", DEFAULT_LLM_MODEL))

        st.markdown("#### 检索参数")
        dense_candidates = st.number_input("Dense 候选数", min_value=1, max_value=20, value=int(st.session_state.get("settings_dense_candidates", DEFAULT_DENSE_CANDIDATES)))
        keyword_candidates = st.number_input("BM25 候选数", min_value=0, max_value=50, value=int(st.session_state.get("settings_keyword_candidates", DEFAULT_KEYWORD_CANDIDATES)))
        final_top_k = st.number_input("RRF 融合后候选数", min_value=1, max_value=30, value=int(st.session_state.get("settings_final_top_k", DEFAULT_FINAL_TOP_K)))
        rerank_top_k = st.number_input("Bi-encoder Rerank 后保留数", min_value=1, max_value=10, value=int(st.session_state.get("settings_rerank_top_k", DEFAULT_RERANK_TOP_K)))
        enable_rerank = st.checkbox("启用 Rerank", value=bool(st.session_state.get("settings_enable_rerank", DEFAULT_ENABLE_RERANK)))
        enable_llm_rewrite = st.checkbox(
            "启用 LLM Query Rewrite（更稳但更慢）",
            value=bool(st.session_state.get("settings_enable_llm_rewrite", DEFAULT_ENABLE_LLM_REWRITE)),
            help="默认关闭以降低延迟；多轮追问、指代复杂时可开启。",
        )

        # 同步保存设置到 session_state
        st.session_state["settings_api_key_path"] = api_key_path
        st.session_state["settings_persist_directory"] = persist_directory
        st.session_state["settings_jsonl_data_dir"] = jsonl_data_dir
        st.session_state["settings_app_cache_dir"] = app_cache_dir
        st.session_state["settings_embedding_model"] = embedding_model
        st.session_state["settings_llm_model"] = llm_model
        st.session_state["settings_dense_candidates"] = int(dense_candidates)
        st.session_state["settings_keyword_candidates"] = int(keyword_candidates)
        st.session_state["settings_final_top_k"] = int(final_top_k)
        st.session_state["settings_rerank_top_k"] = int(rerank_top_k)
        st.session_state["settings_enable_rerank"] = bool(enable_rerank)
        st.session_state["settings_enable_llm_rewrite"] = bool(enable_llm_rewrite)

        st.markdown("#### 缓存")
        cache_hit = corpus_cache_exists(jsonl_data_dir, app_cache_dir) if os.path.exists(jsonl_data_dir) else False
        st.caption(f"本地检索缓存（corpus+BM25）：{'已存在' if cache_hit else '不存在'}")

        if st.button("删除本地知识库缓存", width="stretch"):
            cache_files = list(get_retrieval_cache_paths(jsonl_data_dir, app_cache_dir))
            cache_dir = Path(app_cache_dir)
            if cache_dir.exists():
                # 旧版 index_object_cache 可能有多个 key；必须按通配符全删。
                cache_files.extend(cache_dir.glob("index_object_cache_*"))

            deleted_count = 0
            for fp in cache_files:
                try:
                    if fp.exists() and fp.is_file():
                        fp.unlink()
                        deleted_count += 1
                except Exception:
                    pass

            # 同时清空当前 Streamlit 进程里的资源缓存，避免 UI 仍复用旧对象。
            load_rag_resources.clear()
            st.session_state.rag_loaded = False
            st.session_state.rag_bundle = None
            st.session_state.knowledge_cache_status = None
            if deleted_count:
                st.success(f"已删除 {deleted_count} 个本地知识库缓存文件。下次提问会重新构建。")
            else:
                st.info("未发现可删除的本地知识库缓存，但已清空当前进程资源缓存。")


@st.cache_data(show_spinner=False)
def verify_paths(api_key_path: str, persist_directory: str, jsonl_data_dir: str) -> Tuple[bool, str]:
    if not os.path.exists(api_key_path):
        return False, f"API Key 文件不存在：{api_key_path}"
    if not os.path.exists(jsonl_data_dir):
        return False, f"Chunk 目录不存在：{jsonl_data_dir}"
    try:
        Path(persist_directory).mkdir(parents=True, exist_ok=True)
    except Exception as exc:
        return False, f"Qdrant 本地库目录无法创建：{persist_directory}，错误：{exc}"
    return True, "OK"


ok, msg = verify_paths(api_key_path, persist_directory, jsonl_data_dir)
if not ok:
    st.error(msg)
    st.stop()

Path(app_cache_dir).mkdir(parents=True, exist_ok=True)

knowledge_signature = build_knowledge_base_signature(
    api_key_path=api_key_path,
    persist_directory=persist_directory,
    jsonl_data_dir=jsonl_data_dir,
    embedding_model=embedding_model,
    llm_model=llm_model,
)
current_rag_signature = (
    api_key_path,
    persist_directory,
    jsonl_data_dir,
    app_cache_dir,
    embedding_model,
    llm_model,
    knowledge_signature,
)
if st.session_state.rag_bundle_signature != current_rag_signature:
    st.session_state.rag_loaded = False
    st.session_state.rag_bundle = None
    st.session_state.rag_bundle_signature = current_rag_signature
    st.session_state.knowledge_cache_status = None


def ensure_rag_loaded():
    if st.session_state.rag_loaded and st.session_state.rag_bundle is not None:
        return st.session_state.rag_bundle

    with st.spinner("正在加载知识库；如果本地缓存命中，这一步会明显更快..."):
        client, dense_retriever, corpus, bm25_index, knowledge_cache_status = load_rag_resources(
            knowledge_signature=knowledge_signature,
            api_key_path=api_key_path,
            persist_directory=persist_directory,
            jsonl_data_dir=jsonl_data_dir,
            app_cache_dir=app_cache_dir,
            embedding_model=embedding_model,
            llm_model=llm_model,
        )
    st.session_state.rag_bundle = (client, dense_retriever, corpus, bm25_index)
    st.session_state.rag_loaded = True
    st.session_state.knowledge_cache_status = knowledge_cache_status
    return st.session_state.rag_bundle


if st.session_state.rag_loaded and st.session_state.rag_bundle is not None:
    _, _, corpus_preview, _ = st.session_state.rag_bundle
    cache_status = st.session_state.get("knowledge_cache_status") or {}
    retrieval_status = cache_status.get("retrieval", "unknown") if isinstance(cache_status, dict) else str(cache_status)
    qdrant_status = cache_status.get("qdrant", {}) if isinstance(cache_status, dict) else {}
    point_count = qdrant_status.get("point_count", "unknown") if isinstance(qdrant_status, dict) else "unknown"
    if retrieval_status.endswith("disk_cache_hit"):
        status_text = f"缓存命中：retrieval={retrieval_status}，vector_db=Qdrant，points={point_count}"
    else:
        status_text = f"已完成加载：retrieval={retrieval_status}，vector_db=Qdrant，points={point_count}"
    st.success(f"知识库已就绪：{len(corpus_preview)} 个 chunk（{status_text}）")
else:
    cache_tip = "已检测到本地知识库缓存，首次提问时会优先复用。" if corpus_cache_exists(jsonl_data_dir, app_cache_dir) else "未检测到本地知识库缓存，首次提问会先构建缓存。"
    st.info(f"知识库尚未初始化。首次提问时将自动懒加载 Qdrant 和本地检索缓存。{cache_tip}")

# 当前聊天标题
st.caption(f"当前聊天：{derive_chat_title(st.session_state.messages) if st.session_state.messages else '新聊天'}")

# 渲染历史消息
for msg_item in st.session_state.messages:
    with st.chat_message(msg_item["role"]):
        st.markdown(msg_item["content"])
        if msg_item["role"] == "assistant":
            thinking_time_s = msg_item.get("thinking_time_s")
            if thinking_time_s is not None:
                st.caption(f"🧠 思考完成 · 用时 {thinking_time_s:.2f} 秒")

            process = msg_item.get("process")
            sources = msg_item.get("sources", [])
            if process:
                with st.expander("思考过程（可折叠）", expanded=False):
                    st.markdown(f"**状态**：{process.get('status', '思考完成')}")
                    st.markdown(f"**思考时间**：{process.get('thinking_time_s', 0):.2f} 秒")
                    st.markdown(f"**问题类型**：`{process['answer_type']}`")
                    st.markdown(f"**检索查询**：{process['retrieval_query']}")
                    if process.get("rewrite_plan"):
                        st.markdown("**Query Rewrite 计划**")
                        st.json(process.get("rewrite_plan"), expanded=False)
                    st.markdown(f"**作答策略**：{process['strategy']}")
                    st.markdown(f"**候选数**：合并前 {process['pre_candidates']} → 最终使用 {process['final_candidates']}")
                    if process.get("compression"):
                        st.markdown("**上下文压缩统计**")
                        st.json(process.get("compression"), expanded=False)
                    for src in process["sources"]:
                        st.markdown(
                            f"**#{src['rank']} | {src['source']}**  "
                            f"score={src['score']} · {src['retrieval_type']}  \n"
                            f"`chunk_id: {src['chunk_id']}`  \n"
                            f"{src['snippet']}"
                        )
            if sources:
                with st.expander("参考片段", expanded=False):
                    for idx, src in enumerate(sources, start=1):
                        st.markdown(
                            f"**[{idx}] {src.get('source') or '未知来源'}**  "
                            f"score={round(float(src.get('rerank_score', src.get('combined_score', 0.0))), 4)}"
                        )
                        st.code(src.get("text", ""), language="markdown")


# 输入与回答
user_query = st.chat_input("请输入你的问题，例如：LoRA 的基本思想是什么？")

if user_query:
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        try:
            status_box = st.empty()
            t_direct = time.perf_counter()
            direct_answer = get_direct_general_answer(user_query)
            if direct_answer is not None:
                thinking_time_s = time.perf_counter() - t_direct
                status_box.success(f"✅ 已直接回答，用时 {thinking_time_s:.2f} 秒")
                st.write_stream(stream_text(direct_answer))
                st.caption(f"🧠 直接回答完成 · 用时 {thinking_time_s:.2f} 秒")

                process = build_direct_process(user_query, direct_answer, thinking_time_s)
                with st.expander("思考过程（可折叠）", expanded=False):
                    st.markdown(f"**状态**：{process.get('status', '直接回答完成')}")
                    st.markdown(f"**思考时间**：{process.get('thinking_time_s', 0):.2f} 秒")
                    st.markdown(f"**问题类型**：`{process['answer_type']}`")
                    st.markdown(f"**作答策略**：{process['strategy']}")

                assistant_message = {
                    "role": "assistant",
                    "content": direct_answer,
                    "process": process,
                    "sources": [],
                    "thinking_time_s": thinking_time_s,
                }
                st.session_state.messages.append(assistant_message)
                if st.session_state.autosave_chat:
                    save_chat_record(
                        app_cache_dir,
                        st.session_state.current_chat_id,
                        st.session_state.messages,
                        autosaved=True,
                    )
                st.stop()

            status_box.info("🧠 正在思考并检索知识库...")

            client, dense_retriever, corpus, bm25_index = ensure_rag_loaded()

            result = generate_reply(
                client=client,
                dense_retriever=dense_retriever,
                corpus=corpus,
                bm25_index=bm25_index,
                model=llm_model,
                embedding_model=embedding_model,
                history=st.session_state.messages[:-1],
                question=user_query,
                dense_candidates=int(dense_candidates),
                keyword_candidates=int(keyword_candidates),
                final_top_k=int(final_top_k),
                rerank_top_k=int(rerank_top_k),
                enable_rerank=bool(enable_rerank),
                enable_llm_rewrite=bool(enable_llm_rewrite),
            )

            answer = result["answer"]
            thinking_time_s = float(result.get("thinking_time_s", 0.0))
            status_box.success(f"✅ 思考完成，用时 {thinking_time_s:.2f} 秒")

            st.write_stream(stream_text(answer))
            st.caption(f"🧠 思考完成 · 用时 {thinking_time_s:.2f} 秒")

            process = result["reasoning_summary"]
            sources = result["sources"]

            with st.expander("思考过程（可折叠）", expanded=False):
                st.markdown(f"**状态**：{process.get('status', '思考完成')}")
                st.markdown(f"**思考时间**：{process.get('thinking_time_s', 0):.2f} 秒")
                st.markdown(f"**问题类型**：`{process['answer_type']}`")
                st.markdown(f"**检索查询**：{process['retrieval_query']}")
                if process.get("rewrite_plan"):
                    st.markdown("**Query Rewrite 计划**")
                    st.json(process.get("rewrite_plan"), expanded=False)
                st.markdown(f"**作答策略**：{process['strategy']}")
                st.markdown(f"**候选数**：合并前 {process['pre_candidates']} → 最终使用 {process['final_candidates']}")
                if process.get("compression"):
                    st.markdown("**上下文压缩统计**")
                    st.json(process.get("compression"), expanded=False)
                for src in process["sources"]:
                    st.markdown(
                        f"**#{src['rank']} | {src['source']}**  "
                        f"score={src['score']} · {src['retrieval_type']}  \n"
                        f"`chunk_id: {src['chunk_id']}`  \n"
                        f"{src['snippet']}"
                    )

            with st.expander("参考片段", expanded=False):
                for idx, src in enumerate(sources, start=1):
                    st.markdown(
                        f"**[{idx}] {src.get('source') or '未知来源'}**  "
                        f"score={round(float(src.get('rerank_score', src.get('combined_score', 0.0))), 4)}"
                    )
                    st.code(src.get("text", ""), language="markdown")

            assistant_message = {
                "role": "assistant",
                "content": answer,
                "process": process,
                "sources": sources,
                "thinking_time_s": thinking_time_s,
            }
            st.session_state.messages.append(assistant_message)

            if st.session_state.autosave_chat:
                save_chat_record(
                    app_cache_dir,
                    st.session_state.current_chat_id,
                    st.session_state.messages,
                    autosaved=True,
                )

        except Exception as e:
            err_msg = f"抱歉，当前回答失败：{e}"
            st.error(err_msg)
            st.session_state.messages.append({
                "role": "assistant",
                "content": err_msg,
                "process": None,
                "sources": [],
                "thinking_time_s": None,
            })
            if st.session_state.autosave_chat:
                save_chat_record(
                    app_cache_dir,
                    st.session_state.current_chat_id,
                    st.session_state.messages,
                    autosaved=True,
                )
