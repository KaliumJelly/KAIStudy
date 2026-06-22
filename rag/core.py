import hashlib
import json
import math
import random
import re
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# 统一检索/生成默认参数：UI、召回评测、生成评测都应引用这里，避免评测与生产链路脱节。
DEFAULT_DENSE_TOP_K = 8
DEFAULT_BM25_TOP_K = 16
DEFAULT_RRF_TOP_K = 8
DEFAULT_RERANK_TOP_K = 6
DEFAULT_MAX_CONTEXT_CHARS_PER_CHUNK = 1600
DEFAULT_TOTAL_CONTEXT_CHARS = 8000
# 生成阶段更稳健的上下文策略：short_span 题优先保留原文片段，避免句子级压缩误删答案句。
DEFAULT_CONTEXT_MIN_SENTENCES = 4
DEFAULT_SHORT_SPAN_SKIP_COMPRESSION = True
DEFAULT_ENABLE_LLM_REWRITE = False
DEFAULT_EVAL_KS = [1, 3, 4]


def normalize_text(text: Any) -> str:
    text = unicodedata.normalize("NFKC", str(text or "")).lower()
    return re.sub(r"\s+", " ", text).strip()


def normalize_for_match(text: Any) -> str:
    text = normalize_text(text)
    return re.sub(r"[^\w\u4e00-\u9fff./\-_()=*+,]+", "", text)


def text_hash(text: str) -> str:
    return hashlib.sha1(normalize_text(text).encode("utf-8")).hexdigest()


def mixed_tokens(text: Any, dedupe: bool = True) -> List[str]:
    """面向中英混合、代码标识符、公式符号的轻量 tokenizer。dedupe=False 时保留词频供 BM25 使用。"""
    text = normalize_text(text)
    tokens = re.findall(r"[a-z_][a-z0-9_./\-]*|\d+\.\d+\.\d+|\d+", text)

    # 中文：保留整段 + 2gram/3gram，解决 jieba 依赖和专有名词切分不稳定问题。
    for seg in re.findall(r"[\u4e00-\u9fff]{2,}", text):
        tokens.append(seg)
        for n in (2, 3):
            if len(seg) >= n:
                tokens.extend(seg[i:i + n] for i in range(len(seg) - n + 1))

    for ch in text:
        if ch in set("Φφδϵεσλβγμπτω∞∑√≤≥≈≠±×÷"):
            tokens.append(ch)

    if not dedupe:
        return [tok.strip() for tok in tokens if tok.strip()]

    seen = set()
    out = []
    for tok in tokens:
        tok = tok.strip()
        if tok and tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out


def extract_special_terms(query: Any) -> List[str]:
    query = str(query or "")
    terms = []
    terms += re.findall(r"`([^`]+)`", query)
    terms += re.findall(r"'([^']+)'", query)
    terms += re.findall(r'"([^"]+)"', query)
    terms += re.findall(r"\b[A-Za-z_][A-Za-z0-9_./\-]*\b", query)
    terms += re.findall(r"\.[A-Za-z0-9_]+", query)
    terms += re.findall(r"\b(?:19|20)\d{2}\b", query)
    terms += re.findall(r"\b\d+(?:\.\d+){1,}\b", query)
    terms += re.findall(r"\b\d+\b", query)
    for ch in query:
        if ch in set("Φφδϵεσλβγμπτω∞∑√≤≥≈≠±×÷"):
            terms.append(ch)

    seen = set()
    cleaned = []
    for term in terms:
        term = term.strip()
        if term and term not in seen:
            seen.add(term)
            cleaned.append(term)
    return cleaned


def has_high_signal_features(query: str) -> bool:
    if len(extract_special_terms(query)) >= 2:
        return True
    return bool(
        re.search(r"`[^`]+`", query)
        or re.search(r"\.[A-Za-z0-9_]+", query)
        or re.search(r"\b[A-Z][A-Za-z0-9_]+\b", query)
        or re.search(r"\b\d+(?:\.\d+){1,}\b", query)
    )


def metadata_blob(item: Dict[str, Any]) -> str:
    md = item.get("metadata", {}) or {}
    headers = [str(v) for k, v in md.items() if "Header" in str(k) and v]
    parts = [
        str(item.get("source", "") or ""),
        str(md.get("source", "") or ""),
        str(md.get("file_path", "") or ""),
        str(md.get("_source_jsonl", "") or ""),
        " ".join(headers),
    ]
    return " ".join(x for x in parts if x).strip()


def load_chunk_corpus(jsonl_dir: str) -> List[Dict[str, Any]]:
    corpus: List[Dict[str, Any]] = []
    for file_path in Path(jsonl_dir).glob("**/*.jsonl"):
        with open(file_path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                if not line.strip():
                    continue
                item = json.loads(line)
                text = str(item.get("text", "")).strip()
                if not text:
                    continue
                metadata = item.get("metadata", {}) or {}
                chunk_id = item.get("chunk_id") or metadata.get("_chunk_id") or f"{file_path.stem}:{line_no}"
                source = metadata.get("source") or item.get("source") or file_path.name
                record = {
                    "chunk_id": chunk_id,
                    "text": text,
                    "text_hash": text_hash(text),
                    "source": source,
                    "metadata": metadata,
                }
                record["search_text"] = f"{text}\n{metadata_blob(record)}".strip()
                corpus.append(record)
    return corpus


class BM25Index:
    """纯 Python BM25，避免为了本地 RAG 再引入 rank_bm25 依赖。"""
    def __init__(self, corpus: Sequence[Dict[str, Any]], k1: float = 1.5, b: float = 0.75):
        self.corpus = list(corpus)
        self.k1 = k1
        self.b = b
        self.doc_tokens: List[List[str]] = []
        self.doc_tf: List[Counter] = []
        self.doc_len: List[int] = []
        df: Counter = Counter()

        for item in self.corpus:
            tokens = mixed_tokens(item.get("search_text") or item.get("text", ""), dedupe=False)
            tf = Counter(tokens)
            self.doc_tokens.append(tokens)
            self.doc_tf.append(tf)
            self.doc_len.append(len(tokens))
            for tok in tf.keys():
                df[tok] += 1

        self.n_docs = len(self.corpus)
        self.avgdl = (sum(self.doc_len) / self.n_docs) if self.n_docs else 0.0
        self.idf = {
            tok: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for tok, freq in df.items()
        }

    def score_tokens(self, query_tokens: Sequence[str], idx: int) -> float:
        if not query_tokens or idx >= self.n_docs:
            return 0.0
        score = 0.0
        tf = self.doc_tf[idx]
        dl = self.doc_len[idx] or 1
        denom_base = self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1.0))
        for tok in query_tokens:
            freq = tf.get(tok, 0)
            if freq <= 0:
                continue
            idf = self.idf.get(tok, 0.0)
            score += idf * (freq * (self.k1 + 1)) / (freq + denom_base)
        return score

    def retrieve(self, query: str, top_n: int = 12) -> List[Dict[str, Any]]:
        q_tokens = mixed_tokens(query, dedupe=False)
        scored = []
        for idx, item in enumerate(self.corpus):
            score = self.score_tokens(q_tokens, idx)
            if score > 0:
                scored.append((score, idx, item))
        scored.sort(key=lambda x: x[0], reverse=True)
        out = []
        for rank, (score, idx, item) in enumerate(scored[:top_n], 1):
            item2 = dict(item)
            item2["bm25_score"] = round(float(score), 6)
            item2["rank"] = rank
            item2["retrieval_type"] = "bm25"
            out.append(item2)
        return out


def build_bm25_index(corpus: Sequence[Dict[str, Any]]) -> BM25Index:
    return BM25Index(corpus)


def lexical_score(query: str, text: str, meta_text: str = "") -> float:
    """BM25 词法分数。"""
    search_text = f"{text or ''}\n{meta_text or ''}".strip()
    if not query or not search_text:
        return 0.0
    tmp_index = BM25Index([{"text": text or "", "search_text": search_text}])
    return float(tmp_index.score_tokens(mixed_tokens(query, dedupe=False), 0))


def exact_match_retrieve(query: str, corpus: Sequence[Dict[str, Any]], top_n: int = 8) -> List[Dict[str, Any]]:
    """布尔/分层精确匹配兜底召回。"""
    q_norm = normalize_text(query)
    q_compact = normalize_for_match(query)
    # Tier-2 使用 query 的核心词集合：特殊项 + tokenizer 词项。
    # 只要缺一个核心词，就不属于 Exact Match，由 BM25 负责模糊/部分命中。
    raw_terms = list(extract_special_terms(query)) + list(mixed_tokens(query))
    terms = [normalize_for_match(x) for x in raw_terms if normalize_for_match(x)]
    terms = _dedupe_strings(terms, limit=12)

    scored: List[Tuple[float, int, Dict[str, Any]]] = []
    for original_idx, item in enumerate(corpus):
        text_norm = normalize_text(item.get("text", ""))
        meta_norm = normalize_text(metadata_blob(item))
        joined_norm = f"{text_norm} {meta_norm}".strip()
        joined_compact = normalize_for_match(joined_norm)

        score = 0.0
        matched_tier = ""
        if (q_norm and q_norm in joined_norm) or (q_compact and q_compact in joined_compact):
            score = 100.0
            matched_tier = "full_query_contiguous"
        elif terms and all(term in joined_compact for term in terms):
            score = 50.0
            matched_tier = "all_core_terms_present"

        if score <= 0:
            continue

        item2 = dict(item)
        item2["exact_score"] = score
        item2["exact_match_tier"] = matched_tier
        item2["retrieval_type"] = "exact"
        scored.append((score, original_idx, item2))

    # score 只分离散层级；同层级保持 corpus 原始顺序，避免再造隐性连续权重。
    scored.sort(key=lambda x: (-x[0], x[1]))
    out = []
    for rank, (_, _, item) in enumerate(scored[:top_n], 1):
        item["rank"] = rank
        out.append(item)
    return out


def node_to_item(node: Any, route: str, rank: int) -> Dict[str, Any]:
    text = node.get_content()
    md = getattr(node, "metadata", {}) or {}
    score = float(getattr(node, "score", 0.0) or 0.0)
    return {
        "text": text,
        "text_hash": text_hash(text),
        "source": md.get("source") or md.get("file_name") or md.get("file_path"),
        "chunk_id": md.get("chunk_id") or md.get("_chunk_id"),
        "metadata": md,
        "dense_score": score,
        "rank": rank,
        "retrieval_type": route,
    }


def build_rewrite_prompt(history_text: str, question: str) -> str:
    return f"""
你是企业级 RAG 检索查询改写器。请把用户问题改写为更适合召回的查询计划，只输出合法 JSON。

目标：提高召回率，不回答问题，不编造知识库不存在的事实。

必须遵守：
1. rewritten_query：一句独立检索查询，补全省略指代，保留专有名词、函数/类/参数名、英文缩写、数字、公式符号、文件名。
2. lexical_query：更偏关键词/BM25 的查询，尽量保留原词、同义词少量扩展，避免长句。
3. sub_queries：2 到 4 个召回子查询。必须包含原问题核心词；用于多路召回，不要生成无关泛化问题。
4. key_terms：列出对召回最关键的词、短语、代码标识符、数值。
5. answer_intent：只能是 short_span、list、explanation、comparison、procedure、reasoning 之一。
6. 如果原问题已经独立，也要返回 JSON，但 rewritten_query 可以接近原问题。

输出格式：
{{
  "rewritten_query": "...",
  "lexical_query": "...",
  "sub_queries": ["...", "..."],
  "key_terms": ["...", "..."],
  "answer_intent": "short_span"
}}

最近对话：
{history_text if history_text else '（无）'}

当前问题：
{question}
""".strip()


def _json_candidates(raw: str) -> List[str]:
    """从 LLM 输出中提取可能的 JSON object 字符串，支持 Markdown code fence 和正文混排。"""
    raw = str(raw or "").strip()
    if not raw:
        return []

    candidates: List[str] = [raw]
    fence_blocks = re.findall(r"```(?:json)?\s*(.*?)```", raw, flags=re.IGNORECASE | re.DOTALL)
    candidates.extend(block.strip() for block in fence_blocks if block.strip())

    # 平衡括号扫描：比 r"\{.*\}" 的贪婪截取更稳，能避开前后说明文字。
    for source in list(candidates):
        start_idx = None
        depth = 0
        in_str = False
        escape = False
        for i, ch in enumerate(source):
            if in_str:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                if depth == 0:
                    start_idx = i
                depth += 1
            elif ch == "}" and depth > 0:
                depth -= 1
                if depth == 0 and start_idx is not None:
                    candidates.append(source[start_idx:i + 1])
                    start_idx = None
    return candidates


def _parse_json_object(raw: str) -> Optional[Dict[str, Any]]:
    for candidate in _json_candidates(raw):
        try:
            obj = json.loads(candidate)
        except Exception:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def infer_answer_type(question: str, rewrite_plan: Optional[Dict[str, Any]] = None) -> str:
    if rewrite_plan:
        intent = str(rewrite_plan.get("answer_intent", "")).strip()
        if intent in {"short_span", "list", "explanation", "comparison", "procedure", "reasoning"}:
            if intent in {"comparison", "procedure", "reasoning"}:
                return "explanation"
            return intent
    q = normalize_text(question)
    if any(x in q for x in ["列出", "哪些", "哪几种", "包含哪些", "分别是什么", "步骤", "清单"]):
        return "list"
    if any(x in q for x in ["多少", "多大", "几", "哪个", "哪一个", "what", "which", "where", "when"]):
        return "short_span"
    if has_high_signal_features(question):
        return "short_span"
    return "explanation"


def make_fallback_rewrite_plan(question: str) -> Dict[str, Any]:
    terms = extract_special_terms(question)
    tokens = mixed_tokens(question)
    lexical = " ".join((terms or tokens)[:12]) or question
    sub_queries = [question]
    if lexical != question:
        sub_queries.append(lexical)
    if terms:
        sub_queries.append(" ".join(terms[:8]))
    # 去重
    seen = set()
    uniq_sub = []
    for q in sub_queries:
        q = str(q).strip()
        if q and q not in seen:
            seen.add(q)
            uniq_sub.append(q)
    return {
        "rewritten_query": question.strip(),
        "lexical_query": lexical.strip(),
        "sub_queries": uniq_sub[:4],
        "key_terms": terms[:12],
        "answer_intent": infer_answer_type(question),
        "rewrite_source": "fallback",
    }


def rewrite_query_plan(
    client: Any,
    model: str,
    question: str,
    history_text: str = "",
    max_retries: int = 2,
) -> Dict[str, Any]:
    prompt = build_rewrite_prompt(history_text, question)
    last_error = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
            )
            raw = resp.choices[0].message.content
            obj = _parse_json_object(raw)
            if obj:
                fallback = make_fallback_rewrite_plan(question)
                rewritten = str(obj.get("rewritten_query") or fallback["rewritten_query"]).strip()
                lexical = str(obj.get("lexical_query") or fallback["lexical_query"]).strip()
                sub_queries = obj.get("sub_queries") if isinstance(obj.get("sub_queries"), list) else []
                key_terms = obj.get("key_terms") if isinstance(obj.get("key_terms"), list) else []
                plan = {
                    "rewritten_query": rewritten[:300] or question,
                    "lexical_query": lexical[:300] or rewritten or question,
                    "sub_queries": [str(x).strip()[:300] for x in sub_queries if str(x).strip()][:4],
                    "key_terms": [str(x).strip()[:80] for x in key_terms if str(x).strip()][:16],
                    "answer_intent": str(obj.get("answer_intent") or fallback["answer_intent"]).strip(),
                    "rewrite_source": "llm_json",
                }
                if question not in plan["sub_queries"]:
                    plan["sub_queries"].insert(0, question)
                if plan["lexical_query"] not in plan["sub_queries"]:
                    plan["sub_queries"].append(plan["lexical_query"])
                plan["sub_queries"] = _dedupe_strings(plan["sub_queries"], limit=5)
                return plan
        except Exception as exc:
            last_error = exc
            time.sleep(0.6 * attempt)
    plan = make_fallback_rewrite_plan(question)
    if last_error:
        plan["rewrite_error"] = str(last_error)
    return plan


def _dedupe_strings(values: Iterable[str], limit: int = 8) -> List[str]:
    seen = set()
    out = []
    for value in values:
        value = str(value or "").strip()
        key = normalize_text(value)
        if value and key not in seen:
            seen.add(key)
            out.append(value)
        if len(out) >= limit:
            break
    return out


def build_retrieval_queries(original_question: str, rewrite_plan: Dict[str, Any]) -> Dict[str, List[str]]:
    """构造少量高质量召回查询。"""
    original = str(original_question or "").strip()
    rewritten = str(rewrite_plan.get("rewritten_query") or original).strip()
    lexical = str(rewrite_plan.get("lexical_query") or original).strip()
    sub_queries = [str(x).strip() for x in rewrite_plan.get("sub_queries", []) if str(x).strip()]
    key_terms = [str(x).strip() for x in rewrite_plan.get("key_terms", []) if str(x).strip()]

    # Dense：通常只需要原问题 + 改写问题；只有 LLM rewrite 明确给出不同子问题时才加 1 条。
    dense_seed = [rewritten, original]
    for q in sub_queries:
        if normalize_text(q) not in {normalize_text(original), normalize_text(rewritten)}:
            dense_seed.append(q)
            break
    dense_queries = _dedupe_strings(dense_seed, limit=3)

    # BM25：偏向原词、关键词和少量关键术语，避免长句稀释关键词。
    term_query = " ".join(key_terms[:10])
    bm25_queries = _dedupe_strings([lexical, original, rewritten, term_query], limit=4)

    # Exact：只在存在代码标识符、版本号、路径、公式符号等高信号词时启用。
    exact_queries: List[str] = []
    if has_high_signal_features(original) or key_terms:
        exact_queries = _dedupe_strings([term_query, lexical, original], limit=2)

    return {"dense": dense_queries, "bm25": bm25_queries, "exact": exact_queries}

def reciprocal_rank_fusion(
    ranked_lists: Sequence[Tuple[str, List[Dict[str, Any]], float]],
    top_k: int = 12,
    rrf_k: float = 60.0,
    use_route_weights: bool = False,
) -> List[Dict[str, Any]]:
    """标准 RRF 融合。"""
    fused: Dict[str, Dict[str, Any]] = {}
    for route, items, weight in ranked_lists:
        applied_weight = float(weight) if use_route_weights else 1.0
        for rank, item in enumerate(items, 1):
            text = item.get("text", "")
            key = item.get("text_hash") or text_hash(text)
            if key not in fused:
                base = dict(item)
                base["text_hash"] = key
                base["rrf_score"] = 0.0
                base["routes"] = []
                base["route_ranks"] = {}
                fused[key] = base
            fused[key]["rrf_score"] += applied_weight / (rrf_k + rank)
            fused[key]["routes"].append(route)
            fused[key]["route_ranks"][route] = rank
    out = list(fused.values())
    for item in out:
        item["retrieval_type"] = "+".join(sorted(set(item.get("routes", []))))
        item["combined_score"] = round(float(item.get("rrf_score", 0.0)), 8)
        item["fusion_method"] = "weighted_rrf" if use_route_weights else "standard_rrf"
    out.sort(key=lambda x: x.get("rrf_score", 0.0), reverse=True)
    return out[:top_k]

def _dense_retrieve_any(dense_backend: Any, query: str, top_k: int, route: str) -> List[Dict[str, Any]]:
    """兼容 QdrantDenseRetriever 与旧 LlamaIndex index，方便评估脚本复用。"""
    if hasattr(dense_backend, "retrieve"):
        try:
            # 新版 QdrantDenseRetriever：直接返回标准 item dict。
            items = dense_backend.retrieve(query, top_k=top_k, route=route)
            if isinstance(items, list) and (not items or isinstance(items[0], dict)):
                for rank, item in enumerate(items, 1):
                    item.setdefault("rank", rank)
                    item.setdefault("retrieval_type", route)
                return items
        except TypeError:
            pass

    if hasattr(dense_backend, "as_retriever"):
        retriever = dense_backend.as_retriever(similarity_top_k=top_k)
        nodes = retriever.retrieve(query)
        return [node_to_item(n, route, rank) for rank, n in enumerate(nodes, 1)]

    raise TypeError("dense_backend 必须是 QdrantDenseRetriever 或兼容 LlamaIndex 的 index 对象。")


def multi_route_retrieve(
    index: Any,
    corpus: Sequence[Dict[str, Any]],
    bm25_index: BM25Index,
    original_question: str,
    rewrite_plan: Dict[str, Any],
    dense_top_k: int = 8,
    bm25_top_k: int = 12,
    fusion_top_k: int = 12,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    retrieval_queries = build_retrieval_queries(original_question, rewrite_plan)
    ranked_lists: List[Tuple[str, List[Dict[str, Any]], float]] = []
    route_debug: Dict[str, Any] = {"queries": retrieval_queries, "routes": {}, "dense_backend": type(index).__name__}

    # 向量多查询召回：Qdrant dense search，原问题 + 改写 + 子查询。
    for i, q in enumerate(retrieval_queries["dense"], 1):
        route = f"dense_q{i}"
        try:
            items = _dense_retrieve_any(index, q, dense_top_k, route)
        except Exception as exc:
            items = []
            route_debug["routes"][route] = {"query": q, "count": 0, "error": str(exc), "top": []}
        else:
            route_debug["routes"][route] = _route_preview(q, items)
        ranked_lists.append((route, items, 1.0))

    # BM25 多查询召回：关键词原词、改写词、关键术语。
    for i, q in enumerate(retrieval_queries["bm25"], 1):
        items = bm25_index.retrieve(q, top_n=bm25_top_k)
        ranked_lists.append((f"bm25_q{i}", items, 1.0))
        route_debug["routes"][f"bm25_q{i}"] = _route_preview(q, items)

    # 精确匹配兜底召回：尤其针对代码/公式/路径/文件名。
    for i, q in enumerate(retrieval_queries["exact"], 1):
        items = exact_match_retrieve(q, corpus, top_n=max(4, bm25_top_k // 2))
        ranked_lists.append((f"exact_q{i}", items, 1.0))
        route_debug["routes"][f"exact_q{i}"] = _route_preview(q, items)

    fused = reciprocal_rank_fusion(ranked_lists, top_k=fusion_top_k, rrf_k=60.0, use_route_weights=False)
    route_debug["fusion_method"] = "standard_rrf_unweighted"
    route_debug["fused_count"] = len(fused)
    return fused, route_debug


def _route_preview(query: str, items: Sequence[Dict[str, Any]], limit: int = 5) -> Dict[str, Any]:
    return {
        "query": query,
        "count": len(items),
        "top": [
            {
                "rank": i + 1,
                "source": item.get("source"),
                "chunk_id": item.get("chunk_id"),
                "score": item.get("dense_score", item.get("bm25_score", item.get("exact_score"))),
                "snippet": snippet(item.get("text", ""), 120),
            }
            for i, item in enumerate(items[:limit])
        ],
    }


def sanitize_embedding_text(text: Any, max_chars: int = 3000) -> str:
    """清理 embedding 输入，降低 400/1210 参数错误概率。"""
    text = unicodedata.normalize("NFKC", str(text or ""))
    text = text.replace("\x00", " ")
    text = re.sub(r"[\u200b\ufeff]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:max_chars] if max_chars and len(text) > max_chars else text


def call_embeddings(
    client: Any,
    model: str,
    texts: Sequence[str],
    batch_size: int = 16,
    max_chars: int = 3000,
) -> List[Optional[List[float]]]:
    """带批量降级的 embedding 调用。"""
    def _embed_batch(batch_texts: List[str]) -> List[List[float]]:
        resp = client.embeddings.create(model=model, input=batch_texts)
        data = sorted(resp.data, key=lambda x: getattr(x, "index", 0))
        return [list(row.embedding) for row in data]

    def _embed_one(text: str) -> Optional[List[float]]:
        for limit in (max_chars, 2000, 1200, 600):
            cleaned = sanitize_embedding_text(text, max_chars=limit)
            if not cleaned:
                return None
            try:
                resp = client.embeddings.create(model=model, input=cleaned)
                return list(resp.data[0].embedding)
            except Exception:
                continue
        return None

    results: List[Optional[List[float]]] = []
    for start in range(0, len(texts), batch_size):
        raw_batch = list(texts[start:start + batch_size])
        batch = [sanitize_embedding_text(x, max_chars=max_chars) for x in raw_batch]
        try:
            batch_embeddings = _embed_batch(batch)
            if len(batch_embeddings) == len(batch):
                results.extend(batch_embeddings)
                continue
        except Exception:
            pass
        for raw_text in raw_batch:
            results.append(_embed_one(raw_text))
    return results

def cosine(a: Optional[Sequence[float]], b: Optional[Sequence[float]]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def candidate_text_for_embedding(query: str, item: Dict[str, Any], max_chars: int = 2600) -> str:
    """为 bi-encoder rerank 构造短而信息密度高的文档表示。"""
    meta = metadata_blob(item)
    text = str(item.get("text", "") or "")
    if len(text) > max_chars:
        # 这里只做轻量 query-focused 抽取，减少长 chunk 噪声和 embedding 调用成本。
        compressed = compress_context_item(query, item, max_chars=max_chars, neighbor_window=0, min_sentences=4)
        text = compressed.get("compressed_text", text[:max_chars])
    return sanitize_embedding_text(f"{meta}\n{text}", max_chars=max_chars)


def biencoder_rerank(
    client: Any,
    embedding_model: str,
    query: str,
    candidates: Sequence[Dict[str, Any]],
    top_k: int = 3,
) -> List[Dict[str, Any]]:
    """embedding-3 Bi-encoder rerank。"""
    if not candidates:
        return []

    candidate_texts = [candidate_text_for_embedding(query, item) for item in candidates]
    embeddings = call_embeddings(client, embedding_model, [query, *candidate_texts], batch_size=16, max_chars=3000)
    q_emb = embeddings[0] if embeddings else None
    doc_embs = embeddings[1:] if len(embeddings) > 1 else []

    reranked: List[Dict[str, Any]] = []
    for item, emb in zip(candidates, doc_embs):
        bi_score = cosine(q_emb, emb)
        item2 = dict(item)
        item2["bi_encoder_score"] = round(float(bi_score), 6)
        item2["rerank_score"] = round(float(bi_score), 6)
        item2["rerank_method"] = "embedding_3_biencoder_cosine"
        reranked.append(item2)

    # 若 embedding API 全部失败，则退化为标准 RRF 排序，不再混入手工 lexical 权重。
    if not reranked or all(x.get("bi_encoder_score", 0.0) == 0.0 for x in reranked):
        fallback = []
        for item in candidates:
            item2 = dict(item)
            item2["rerank_score"] = round(float(item.get("rrf_score", item.get("combined_score", 0.0)) or 0.0), 8)
            item2["rerank_method"] = "embedding_failed_fallback_rrf"
            fallback.append(item2)
        fallback.sort(key=lambda x: x.get("rerank_score", 0.0), reverse=True)
        return fallback[:top_k]

    reranked.sort(
        key=lambda x: (
            x.get("rerank_score", 0.0),
            x.get("rrf_score", x.get("combined_score", 0.0)),
        ),
        reverse=True,
    )
    return reranked[:top_k]

def split_sentences(text: str) -> List[str]:
    text = str(text or "").strip()
    if not text:
        return []
    # 保留代码块/列表行的独立性，同时对中文标点切句。
    rough = []
    for part in re.split(r"(?<=[。！？!?；;])\s+|\n{2,}", text):
        part = part.strip()
        if not part:
            continue
        if len(part) > 600:
            rough.extend(x.strip() for x in re.split(r"(?<=[。！？!?；;])", part) if x.strip())
        else:
            rough.append(part)
    lines = []
    for part in rough:
        if "\n" in part and len(part) > 300:
            lines.extend(x.strip() for x in part.splitlines() if x.strip())
        else:
            lines.append(part)
    return lines


def _sentence_redundant(sent: str, selected_sents: Sequence[str], threshold: float = 0.82) -> bool:
    s_tokens = set(mixed_tokens(sent))
    if not s_tokens:
        return False
    for old in selected_sents:
        o_tokens = set(mixed_tokens(old))
        if not o_tokens:
            continue
        jaccard = len(s_tokens & o_tokens) / max(len(s_tokens | o_tokens), 1)
        if jaccard >= threshold:
            return True
    return False


def _sentence_bm25_scores(query: str, sentences: Sequence[str]) -> List[float]:
    """标准 BM25 句子级打分；每个句子视作一个短文档。"""
    if not query or not sentences:
        return [0.0 for _ in sentences]
    sentence_corpus = [
        {"text": sent, "search_text": sent, "metadata": {}, "source": "", "chunk_id": str(i)}
        for i, sent in enumerate(sentences)
    ]
    bm25 = BM25Index(sentence_corpus)
    query_tokens = mixed_tokens(query, dedupe=False)
    return [float(bm25.score_tokens(query_tokens, idx)) for idx in range(len(sentences))]


def compress_context_item(
    query: str,
    item: Dict[str, Any],
    max_chars: int = DEFAULT_MAX_CONTEXT_CHARS_PER_CHUNK,
    neighbor_window: int = 1,
    min_sentences: int = 3,
) -> Dict[str, Any]:
    """基于句子级 BM25 的 query-focused extractive compression。"""
    text = str(item.get("text", "") or "")
    sentences = split_sentences(text)
    meta = metadata_blob(item)
    meta_line = f"来源：{meta}" if meta else ""

    if not sentences:
        item2 = dict(item)
        base = text[:max_chars]
        item2["compressed_text"] = f"{meta_line}\n{base}".strip()[:max_chars]
        item2["compression_stats"] = {"original_chars": len(text), "compressed_chars": len(item2["compressed_text"]), "mode": "empty_sentence_truncate"}
        return item2

    if len(text) <= max_chars:
        item2 = dict(item)
        body = text[:max_chars]
        item2["compressed_text"] = f"{meta_line}\n{body}".strip()[:max_chars]
        item2["compression_stats"] = {"original_chars": len(text), "compressed_chars": len(item2["compressed_text"]), "mode": "unchanged"}
        return item2

    bm25_scores = _sentence_bm25_scores(query, sentences)
    ranked = sorted(
        ((score, idx) for idx, score in enumerate(bm25_scores)),
        key=lambda x: (-x[0], x[1]),
    )

    selected = set()
    selected_sents: List[str] = []
    positive_seen = any(score > 0 for score in bm25_scores)
    for score, idx in ranked:
        if score <= 0 and (positive_seen or len(selected) >= min_sentences):
            break
        cand = sentences[idx]
        if _sentence_redundant(cand, selected_sents):
            continue
        for j in range(max(0, idx - neighbor_window), min(len(sentences), idx + neighbor_window + 1)):
            selected.add(j)
        selected_sents.append(cand)
        if len(selected) >= 10:
            break

    if not selected:
        selected = set(range(min(min_sentences, len(sentences))))

    compressed_parts: List[str] = []
    total = len(meta_line) + 1 if meta_line else 0
    for idx in sorted(selected):
        sent = sentences[idx].strip()
        if not sent or _sentence_redundant(sent, compressed_parts, threshold=0.9):
            continue
        if total + len(sent) + 1 > max_chars:
            break
        compressed_parts.append(sent)
        total += len(sent) + 1

    compressed = "\n".join(compressed_parts).strip() or text[:max_chars]
    if meta_line:
        compressed = f"{meta_line}\n{compressed}".strip()
    compressed = compressed[:max_chars]

    item2 = dict(item)
    item2["compressed_text"] = compressed
    item2["compression_stats"] = {
        "original_chars": len(text),
        "compressed_chars": len(compressed),
        "sentences_total": len(sentences),
        "sentences_kept": len(compressed_parts),
        "mode": "sentence_bm25_window_dedup",
        "bm25_positive_sentences": sum(1 for x in bm25_scores if x > 0),
    }
    return item2


def truncate_context_item(
    item: Dict[str, Any],
    max_chars: int = DEFAULT_MAX_CONTEXT_CHARS_PER_CHUNK,
) -> Dict[str, Any]:
    """不做句子抽取，只按 chunk 顺序截断原文。"""
    text = str(item.get("text") or item.get("compressed_text") or item.get("snippet") or "")
    meta = metadata_blob(item)
    meta_line = f"来源：{meta}" if meta else ""
    body_budget = max(0, int(max_chars) - len(meta_line) - (1 if meta_line else 0))
    body = text[:body_budget] if body_budget else text[:max_chars]
    compressed = f"{meta_line}\n{body}".strip() if meta_line else body

    item2 = dict(item)
    item2["compressed_text"] = compressed[:max_chars]
    item2["compression_stats"] = {
        "original_chars": len(text),
        "compressed_chars": len(item2["compressed_text"]),
        "mode": "raw_chunk_truncate_no_sentence_compression",
    }
    return item2


def truncate_contexts(
    items: Sequence[Dict[str, Any]],
    max_chars_per_chunk: int = DEFAULT_MAX_CONTEXT_CHARS_PER_CHUNK,
    total_max_chars: int = DEFAULT_TOTAL_CONTEXT_CHARS,
) -> List[Dict[str, Any]]:
    truncated = [truncate_context_item(item, max_chars=max_chars_per_chunk) for item in items]
    total = 0
    out: List[Dict[str, Any]] = []
    seen_text_hashes = set()
    for item in truncated:
        text = item.get("compressed_text", item.get("text", ""))
        key = text_hash(text)
        if key in seen_text_hashes:
            continue
        if total + len(text) > total_max_chars and out:
            break
        out.append(item)
        seen_text_hashes.add(key)
        total += len(text)
    return out


def compress_contexts(
    query: str,
    items: Sequence[Dict[str, Any]],
    max_chars_per_chunk: int = DEFAULT_MAX_CONTEXT_CHARS_PER_CHUNK,
    total_max_chars: int = DEFAULT_TOTAL_CONTEXT_CHARS,
    neighbor_window: int = 1,
    min_sentences: int = DEFAULT_CONTEXT_MIN_SENTENCES,
) -> List[Dict[str, Any]]:
    compressed = [
        compress_context_item(
            query,
            item,
            max_chars=max_chars_per_chunk,
            neighbor_window=neighbor_window,
            min_sentences=min_sentences,
        )
        for item in items
    ]
    total = 0
    out: List[Dict[str, Any]] = []
    seen_text_hashes = set()
    for item in compressed:
        text = item.get("compressed_text", item.get("text", ""))
        key = text_hash(text)
        if key in seen_text_hashes:
            continue
        if total + len(text) > total_max_chars and out:
            break
        out.append(item)
        seen_text_hashes.add(key)
        total += len(text)
    return out

def snippet(text: str, limit: int = 220) -> str:
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    return s if len(s) <= limit else s[:limit] + "..."


def reference_match_score(expected: Dict[str, Any], candidate: Dict[str, Any]) -> int:
    """用于检索评估的离散相关性等级。"""
    exp_chunk = str(expected.get("chunk_id") or "")
    exp_source = str(expected.get("source") or "")
    exp_ref = str(expected.get("reference_text") or "")
    cand_chunk = str(candidate.get("chunk_id") or "")
    cand_source = str(candidate.get("source") or "")
    cand_text = str(candidate.get("text") or "")

    if exp_chunk and cand_chunk and exp_chunk == cand_chunk:
        return 3

    grade = 0
    if exp_ref:
        a = normalize_for_match(exp_ref)
        b = normalize_for_match(cand_text)
        if a and b:
            if a in b or b in a:
                grade = max(grade, 2)
            else:
                at = mixed_tokens(exp_ref)
                bt = mixed_tokens(cand_text)
                if at and bt:
                    common = Counter(at) & Counter(bt)
                    overlap = sum(common.values())
                    f1 = 2 * overlap / (len(at) + len(bt))
                    if f1 >= 0.35:
                        grade = max(grade, 1)

    if exp_source and cand_source and exp_source == cand_source:
        grade = max(grade, 1)

    return int(grade)


def recall_at_k(relevance: Sequence[float], k: int) -> float:
    return 1.0 if any(x > 0 for x in relevance[:k]) else 0.0


def _to_discrete_relevance_grade(rel: float) -> int:
    """NDCG 只接受离散整数等级，防止浮点相关度被指数公式放大。"""
    try:
        value = int(round(float(rel)))
    except Exception:
        return 0
    return max(0, min(3, value))


def dcg_at_k(relevance: Sequence[float], k: int) -> float:
    total = 0.0
    for i, rel in enumerate(relevance[:k], 1):
        grade = _to_discrete_relevance_grade(rel)
        total += (2 ** grade - 1) / math.log2(i + 1)
    return total


def ndcg_at_k(relevance: Sequence[float], k: int) -> float:
    graded = [_to_discrete_relevance_grade(x) for x in relevance]
    dcg = dcg_at_k(graded, k)
    ideal = sorted(graded, reverse=True)
    idcg = dcg_at_k(ideal, k)
    return dcg / idcg if idcg > 0 else 0.0
