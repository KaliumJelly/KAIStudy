"""RAGAS 评分脚本：读取 RAG 生成结果缓存评分，
DeepSeek 仅作为 RAGAS 的 LLM judge；GLM embedding-3 仅作为 RAGAS 的 embeddings。
支持断点续跑
推荐流程：
1. python evaluation/generate_cache.py
2. python evaluation/eval_ragas.py
主要输出：
- eval_outputs/ragas_score_logs.jsonl：逐题 RAGAS 评分日志。
- eval_outputs/ragas_score_summary.json：RAGAS 汇总均值和失败样本概览。
- eval_outputs/ragas_dataset_from_generation_cache.jsonl：本次输入 RAGAS 的数据快照。
"""

from __future__ import annotations

import os
import asyncio
import contextvars
import copy
import hashlib
import json
import math
import time
import traceback
import warnings
from datetime import datetime
from pathlib import Path, PureWindowsPath
from typing import Any, Dict, List, Optional, Sequence, Tuple

from zhipuai import ZhipuAI as NativeZhipuAI

warnings.filterwarnings("ignore", category=DeprecationWarning)


# 路径配置：GitHub 版本使用环境变量，并提供相对路径 fallback
API_KEY_PATH = os.getenv("GLM_API_KEY_PATH", "GLM_API.txt")
OUTPUT_DIR = os.getenv("EVAL_OUTPUT_DIR", "./eval_outputs")


def sibling_file_path(path: str, filename: str) -> str:
    """DeepSeek_API.txt 默认与 GLM_API.txt 同目录。"""
    if "\\" in path or ":" in path:
        return str(PureWindowsPath(path).with_name(filename))
    return str(Path(path).with_name(filename))


def filename_with_suffix(filename: str, suffix: str) -> str:
    p = Path(filename)
    return f"{p.stem}{suffix}{p.suffix}"


def is_limited_test_mode(limit: Optional[int]) -> bool:
    return limit is not None and int(limit) > 0


DEEPSEEK_API_KEY_PATH = os.getenv("DEEPSEEK_API_KEY_PATH", sibling_file_path(API_KEY_PATH, "DeepSeek_API.txt"))

# 输入/输出文件名
GENERATION_CACHE_FILENAME = "generation_results_cache.jsonl"
RAGAS_DATASET_FILENAME = "ragas_dataset_from_generation_cache.jsonl"
RAGAS_SCORE_LOG_FILENAME = "ragas_score_logs.jsonl"
RAGAS_SCORE_SUMMARY_FILENAME = "ragas_score_summary.json"

# DeepSeek judge 配置：DeepSeek 只作为 RAGAS LLM judge
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_JUDGE_MODEL = "deepseek-v4-pro"
DEEPSEEK_JUDGE_TEMPERATURE = 0.0
DEEPSEEK_JUDGE_TIMEOUT = 300
DEEPSEEK_JUDGE_MAX_RETRIES = 0
DEEPSEEK_JUDGE_MAX_TOKENS = 2048
# 正规 RAGAS 模式下不强制 DeepSeek JSON mode，不额外发送 thinking 控制，避免与 RAGAS 自己的输出解析冲突。
DEEPSEEK_JUDGE_FORCE_JSON_MODE = False
DEEPSEEK_JUDGE_SEND_THINKING_CONTROL = False
DEEPSEEK_JUDGE_THINKING_ENABLED = False

# DeepSeek 不支持 OpenAI 参数 n>1。为保持 RAGAS 指标定义不变，wrapper 会将 n>1 拆成多次 n=1 调用后合并。
DEEPSEEK_EMULATE_N_WITH_SEQUENTIAL_CALLS = True
# 同一个 n>1 请求内部最多并发多少个 n=1 调用；0/None 表示不限制。
DEEPSEEK_EMULATED_N_PER_REQUEST_CONCURRENCY: Optional[int] = 3
DEEPSEEK_N_EMULATION_DEBUG = False
# 用 contextvar 在并发环境中把 RAGAS 请求的 n 从 generate/agenerate 顶层安全传到 _generate/_agenerate。
_DEEPSEEK_REQUESTED_N_CTX: contextvars.ContextVar[Optional[int]] = contextvars.ContextVar("deepseek_requested_n", default=None)

# GLM embedding 配置：作为 RAGAS embeddings
RAGAS_EMBEDDING_MODEL = "embedding-3"
RAGAS_EMBEDDING_API_KEY_PATH = API_KEY_PATH
RAGAS_EMBEDDING_BATCH_SIZE = 16
RAGAS_EMBEDDING_MAX_RETRIES = 2
RAGAS_EMBEDDING_RETRY_SLEEP_S = 2.0

# RAGAS 运行配置
RAGAS_TIMEOUT_S = 300
RAGAS_MAX_RETRIES = 0
RAGAS_MAX_WAIT_S = 10
RAGAS_MAX_WORKERS = 4
RAGAS_SCORE_BATCH_SIZE = 20
RAGAS_EVALUATE_BATCH_SIZE: Optional[int] = None
RAGAS_SHOW_PROGRESS = True
RAGAS_SPLIT_FAILED_BATCH = True
# False：四个 RAGAS 指标一起 evaluate，减少重复初始化和调用开销
# True：逐指标 evaluate，便于诊断，但更慢。
RAGAS_EVALUATE_PER_METRIC = False
RAGAS_METRIC_NAMES = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
EXPECTED_METRIC_NAMES = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]

# 小样本测试配置
RAGAS_SCORE_SAMPLE_LIMIT: Optional[int] = None
TEST_OUTPUT_SUFFIX = "_test"

# 续跑策略
RETRY_FAILED_RAGAS_SCORE = True
RETRY_PARTIAL_RAGAS_SCORE = True

# 评分异常诊断策略
RAGAS_MARK_ALL_ZERO_EXPECTED_METRICS_AS_FAILED = True
RAGAS_ALL_ZERO_EPS = 1e-12

SCHEMA_VERSION = 2
SCORING_BACKEND = "ragas_official"


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def load_api_key(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()


def to_jsonable(obj: Any) -> Any:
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


def write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(to_jsonable(row), ensure_ascii=False) + "\n")


def write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(obj), f, ensure_ascii=False, indent=2)


def load_jsonl_rows(path: Path) -> List[Dict[str, Any]]:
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


def build_latest_maps(rows: Sequence[Dict[str, Any]]) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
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


def stable_text_key(question: str, ground_truth: str = "") -> str:
    raw = json.dumps({"question": question, "ground_truth": ground_truth}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def normalize_generation_rows(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """只保留每个 eval_key 最新的 success 生成结果，供 RAGAS 打分。"""
    latest_by_key, _ = build_latest_maps(rows)
    usable: List[Dict[str, Any]] = []
    for row in latest_by_key.values():
        if row.get("status") != "success":
            continue
        question = str(row.get("question") or "").strip()
        answer = str(row.get("answer") or "").strip()
        contexts = row.get("contexts") or []
        if not question or not answer or not isinstance(contexts, list):
            continue
        eval_key = row.get("eval_key") or stable_text_key(question, str(row.get("ground_truth") or ""))
        usable.append({
            "eval_key": str(eval_key),
            "sample_index": row.get("sample_index"),
            "question": question,
            "answer": answer,
            "contexts": [str(x or "") for x in contexts],
            "ground_truth": str(row.get("ground_truth") or ""),
            "references": row.get("references") or [],
            "sources": row.get("sources") or [],
            "generation_elapsed_s": row.get("elapsed_s"),
            "generation_model": row.get("generation_model"),
        })
    usable.sort(key=lambda x: (x.get("sample_index") is None, x.get("sample_index") or 10**12, x["eval_key"]))
    return usable


def should_skip_score(eval_key: str, score_by_key: Dict[str, Dict[str, Any]]) -> bool:
    existing = score_by_key.get(str(eval_key))
    if not existing:
        return False
    status = existing.get("status")
    if existing.get("scoring_backend") != SCORING_BACKEND:
        return False
    if status == "success":
        if RAGAS_MARK_ALL_ZERO_EXPECTED_METRICS_AS_FAILED and _is_all_zero_expected_metrics(existing.get("metrics") or {}):
            return False
        return True
    if status == "partial_success":
        return not RETRY_PARTIAL_RAGAS_SCORE
    return not RETRY_FAILED_RAGAS_SCORE


class GLMEmbedding3ForRagas:
    """把智谱 GLM embedding-3 包装成 LangChain Embeddings 接口，供 RAGAS 使用。"""
    def __init__(
        self,
        api_key_path: str,
        model: str = RAGAS_EMBEDDING_MODEL,
        batch_size: int = RAGAS_EMBEDDING_BATCH_SIZE,
        max_retries: int = RAGAS_EMBEDDING_MAX_RETRIES,
        retry_sleep_s: float = RAGAS_EMBEDDING_RETRY_SLEEP_S,
    ) -> None:
        self.api_key_path = api_key_path
        self.model = model
        self.batch_size = max(1, int(batch_size))
        self.max_retries = max(1, int(max_retries))
        self.retry_sleep_s = max(0.0, float(retry_sleep_s))
        self.client = NativeZhipuAI(api_key=load_api_key(api_key_path))

    @staticmethod
    def _get_attr_or_key(obj: Any, name: str, default: Any = None) -> Any:
        if isinstance(obj, dict):
            return obj.get(name, default)
        return getattr(obj, name, default)

    @classmethod
    def _extract_embedding(cls, item: Any) -> List[float]:
        emb = cls._get_attr_or_key(item, "embedding")
        if emb is None:
            raise ValueError(f"GLM embedding 响应缺少 embedding 字段: {item}")
        return [float(x) for x in emb]

    def _embed_batch_once(self, texts: Sequence[str]) -> List[List[float]]:
        safe_texts = [str(x or "") for x in texts]
        resp = self.client.embeddings.create(model=self.model, input=safe_texts)
        data = self._get_attr_or_key(resp, "data")
        if data is None:
            raise ValueError(f"GLM embedding 响应缺少 data 字段: {resp}")
        data_list = list(data)
        if data_list and self._get_attr_or_key(data_list[0], "index") is not None:
            data_list = sorted(data_list, key=lambda x: int(self._get_attr_or_key(x, "index", 0)))
        embeddings = [self._extract_embedding(item) for item in data_list]
        if len(embeddings) != len(safe_texts):
            raise ValueError(f"GLM embedding 返回数量不匹配: input={len(safe_texts)}, output={len(embeddings)}")
        return embeddings

    def _embed_batch_with_retry(self, texts: Sequence[str]) -> List[List[float]]:
        last_error: Optional[BaseException] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                return self._embed_batch_once(texts)
            except Exception as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    break
                sleep_s = self.retry_sleep_s * attempt
                print(f"[WARN] GLM embedding-3 调用失败，准备重试 {attempt}/{self.max_retries}: {exc}")
                if sleep_s > 0:
                    time.sleep(sleep_s)
        raise RuntimeError(f"GLM embedding-3 调用失败: {last_error}")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        all_embeddings: List[List[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]
            all_embeddings.extend(self._embed_batch_with_retry(batch))
        return all_embeddings

    def embed_query(self, text: str) -> List[float]:
        return self.embed_documents([text])[0]

    async def aembed_documents(self, texts: List[str]) -> List[List[float]]:
        return await asyncio.to_thread(self.embed_documents, texts)

    async def aembed_query(self, text: str) -> List[float]:
        return await asyncio.to_thread(self.embed_query, text)


def build_glm_ragas_embeddings() -> Any:
    try:
        from ragas.embeddings import LangchainEmbeddingsWrapper
    except Exception:
        try:
            from ragas.embeddings.base import LangchainEmbeddingsWrapper
        except Exception as exc:
            raise ImportError("当前 ragas 版本缺少 LangchainEmbeddingsWrapper，建议升级：pip install -U ragas") from exc

    return LangchainEmbeddingsWrapper(
        GLMEmbedding3ForRagas(
            api_key_path=RAGAS_EMBEDDING_API_KEY_PATH,
            model=RAGAS_EMBEDDING_MODEL,
            batch_size=RAGAS_EMBEDDING_BATCH_SIZE,
            max_retries=RAGAS_EMBEDDING_MAX_RETRIES,
            retry_sleep_s=RAGAS_EMBEDDING_RETRY_SLEEP_S,
        )
    )


def _merge_chat_results(results: List[Any]) -> Any:
    """把多次 n=1 的 ChatResult 安全合并成一个包含多 generations 的 ChatResult。"""
    if not results:
        raise ValueError("没有可合并的 ChatResult")

    generations: List[Any] = []
    llm_outputs: List[Any] = []
    for result in results:
        gens = list(getattr(result, "generations", []) or [])
        generations.extend(gens)
        llm_output = getattr(result, "llm_output", None)
        if llm_output:
            llm_outputs.append(llm_output)

    if not generations:
        raise ValueError("ChatResult 合并失败：没有获得任何 generation")

    merged_llm_output = {
        "emulated_n_call_count": len(results),
        "merged_generation_count": len(generations),
        "sequential_n_outputs": llm_outputs,
    }

    # LangChain 新版本通常在 langchain_core.outputs 中定义 ChatResult。
    try:
        from langchain_core.outputs import ChatResult
        return ChatResult(generations=generations, llm_output=merged_llm_output)
    except Exception:
        pass

    # 兼容部分旧版本 LangChain。
    # try:
    #     from langchain.schema import ChatResult
    #     return ChatResult(generations=generations, llm_output=merged_llm_output)
    # except Exception:
    #     pass

    # 兜底：尽量修改第一个结果对象。这个兜底不改变评分规则，只保证脚本不因版本差异直接崩溃。
    base = results[0]
    try:
        setattr(base, "generations", generations)
    except Exception:
        pass
    try:
        setattr(base, "llm_output", merged_llm_output)
    except Exception:
        pass
    return base

def build_deepseek_ragas_llm() -> Any:
    deepseek_api_key = load_api_key(DEEPSEEK_API_KEY_PATH)

    try:
        from langchain_openai import ChatOpenAI
    except Exception as exc:
        raise ImportError("缺少 langchain-openai，请先执行：pip install -U langchain-openai") from exc

    try:
        from ragas.llms import LangchainLLMWrapper
    except Exception as exc:
        raise ImportError("当前 ragas 版本缺少 LangchainLLMWrapper，建议升级：pip install -U ragas") from exc

    class DeepSeekSequentialNChatOpenAI(ChatOpenAI):
        """兼容 DeepSeek n=1 限制的 LangChain ChatOpenAI。"""
        @staticmethod
        def _normalize_n(raw_n: Any) -> int:
            try:
                return max(1, int(raw_n or 1))
            except Exception:
                return 1

        def _safe_requested_n(self, kwargs: Dict[str, Any]) -> int:
            raw_n = kwargs.pop("n", None)
            if raw_n is None:
                raw_n = _DEEPSEEK_REQUESTED_N_CTX.get()
            if raw_n is None:
                raw_n = getattr(self, "n", 1)
            return self._normalize_n(raw_n)

        def _requested_n_from_top_level_kwargs(self, kwargs: Dict[str, Any]) -> int:
            raw_n = kwargs.get("n", None)
            if raw_n is None:
                raw_n = _DEEPSEEK_REQUESTED_N_CTX.get()
            if raw_n is None:
                raw_n = getattr(self, "n", 1)
            return self._normalize_n(raw_n)

        def generate(self, *args: Any, **kwargs: Any) -> Any:  # type: ignore[override]
            requested_n = self._requested_n_from_top_level_kwargs(kwargs)
            token = _DEEPSEEK_REQUESTED_N_CTX.set(requested_n)
            try:
                return super().generate(*args, **kwargs)
            finally:
                _DEEPSEEK_REQUESTED_N_CTX.reset(token)

        async def agenerate(self, *args: Any, **kwargs: Any) -> Any:  # type: ignore[override]
            requested_n = self._requested_n_from_top_level_kwargs(kwargs)
            token = _DEEPSEEK_REQUESTED_N_CTX.set(requested_n)
            try:
                return await super().agenerate(*args, **kwargs)
            finally:
                _DEEPSEEK_REQUESTED_N_CTX.reset(token)

        def generate_prompt(self, *args: Any, **kwargs: Any) -> Any:  # type: ignore[override]
            requested_n = self._requested_n_from_top_level_kwargs(kwargs)
            token = _DEEPSEEK_REQUESTED_N_CTX.set(requested_n)
            try:
                return super().generate_prompt(*args, **kwargs)
            finally:
                _DEEPSEEK_REQUESTED_N_CTX.reset(token)

        async def agenerate_prompt(self, *args: Any, **kwargs: Any) -> Any:  # type: ignore[override]
            requested_n = self._requested_n_from_top_level_kwargs(kwargs)
            token = _DEEPSEEK_REQUESTED_N_CTX.set(requested_n)
            try:
                return await super().agenerate_prompt(*args, **kwargs)
            finally:
                _DEEPSEEK_REQUESTED_N_CTX.reset(token)

        @staticmethod
        def _per_request_concurrency(requested_n: int) -> int:
            limit = DEEPSEEK_EMULATED_N_PER_REQUEST_CONCURRENCY
            if limit is None or int(limit) <= 0:
                return requested_n
            return max(1, min(requested_n, int(limit)))

        def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any) -> Any:  # type: ignore[override]
            requested_n = self._safe_requested_n(kwargs)
            if requested_n <= 1 or not DEEPSEEK_EMULATE_N_WITH_SEQUENTIAL_CALLS:
                kwargs["n"] = 1
                return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

            from concurrent.futures import ThreadPoolExecutor

            max_workers = self._per_request_concurrency(requested_n)
            if DEEPSEEK_N_EMULATION_DEBUG:
                print(f"[DeepSeek n-emulation sync] requested_n={requested_n}, per_request_concurrency={max_workers}")

            def one_call() -> Any:
                call_kwargs = dict(kwargs)
                call_kwargs["n"] = 1
                return super(DeepSeekSequentialNChatOpenAI, self)._generate(
                    messages, stop=stop, run_manager=run_manager, **call_kwargs
                )

            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = [executor.submit(one_call) for _ in range(requested_n)]
                results = [fut.result() for fut in futures]
            return _merge_chat_results(results)

        async def _agenerate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any) -> Any:  # type: ignore[override]
            requested_n = self._safe_requested_n(kwargs)
            if requested_n <= 1 or not DEEPSEEK_EMULATE_N_WITH_SEQUENTIAL_CALLS:
                kwargs["n"] = 1
                return await super()._agenerate(messages, stop=stop, run_manager=run_manager, **kwargs)

            per_request_concurrency = self._per_request_concurrency(requested_n)
            if DEEPSEEK_N_EMULATION_DEBUG:
                print(f"[DeepSeek n-emulation async] requested_n={requested_n}, per_request_concurrency={per_request_concurrency}")
            semaphore = asyncio.Semaphore(per_request_concurrency)

            async def one_call() -> Any:
                async with semaphore:
                    call_kwargs = dict(kwargs)
                    call_kwargs["n"] = 1
                    return await super(DeepSeekSequentialNChatOpenAI, self)._agenerate(
                        messages, stop=stop, run_manager=run_manager, **call_kwargs
                    )

            results = await asyncio.gather(*(one_call() for _ in range(requested_n)))
            return _merge_chat_results(list(results))

        def _get_invocation_params(self, stop: Any = None, **kwargs: Any) -> Dict[str, Any]:  # type: ignore[override]
            kwargs.pop("n", None)
            params = super()._get_invocation_params(stop=stop, **kwargs)
            params["n"] = 1
            return params

    model_kwargs: Dict[str, Any] = {}
    if DEEPSEEK_JUDGE_FORCE_JSON_MODE:
        model_kwargs["response_format"] = {"type": "json_object"}
    if DEEPSEEK_JUDGE_SEND_THINKING_CONTROL:
        model_kwargs["extra_body"] = {
            "thinking": {"type": "enabled" if DEEPSEEK_JUDGE_THINKING_ENABLED else "disabled"}
        }

    constructors = [
        lambda: DeepSeekSequentialNChatOpenAI(
            model=DEEPSEEK_JUDGE_MODEL,
            api_key=deepseek_api_key,
            base_url=DEEPSEEK_BASE_URL,
            temperature=DEEPSEEK_JUDGE_TEMPERATURE,
            timeout=DEEPSEEK_JUDGE_TIMEOUT,
            max_retries=DEEPSEEK_JUDGE_MAX_RETRIES,
            max_tokens=DEEPSEEK_JUDGE_MAX_TOKENS,
            n=1,
            model_kwargs=model_kwargs,
        ),
        lambda: DeepSeekSequentialNChatOpenAI(
            model=DEEPSEEK_JUDGE_MODEL,
            api_key=deepseek_api_key,
            base_url=DEEPSEEK_BASE_URL,
            temperature=DEEPSEEK_JUDGE_TEMPERATURE,
            timeout=DEEPSEEK_JUDGE_TIMEOUT,
            max_retries=DEEPSEEK_JUDGE_MAX_RETRIES,
            max_tokens=DEEPSEEK_JUDGE_MAX_TOKENS,
            n=1,
        ),
        lambda: DeepSeekSequentialNChatOpenAI(
            model_name=DEEPSEEK_JUDGE_MODEL,
            openai_api_key=deepseek_api_key,
            openai_api_base=DEEPSEEK_BASE_URL,
            temperature=DEEPSEEK_JUDGE_TEMPERATURE,
            request_timeout=DEEPSEEK_JUDGE_TIMEOUT,
            max_retries=DEEPSEEK_JUDGE_MAX_RETRIES,
            n=1,
            model_kwargs=model_kwargs,
        ),
    ]

    last_error: Optional[BaseException] = None
    for create_llm in constructors:
        try:
            return LangchainLLMWrapper(create_llm())
        except Exception as exc:
            last_error = exc
    raise RuntimeError(f"DeepSeek RAGAS judge 初始化失败: {last_error}")


def get_ragas_version() -> str:
    try:
        import ragas
        return str(getattr(ragas, "__version__", "unknown"))
    except Exception:
        return "unknown"


def _metric_name(metric: Any) -> str:
    return str(getattr(metric, "name", type(metric).__name__)).lower()


def _filter_metrics_by_name(metrics: Sequence[Any]) -> List[Any]:
    wanted = {x.lower() for x in RAGAS_METRIC_NAMES}
    return [m for m in metrics if _metric_name(m) in wanted]


def load_ragas_metrics() -> List[Any]:
    """加载 RAGAS 官方指标对象，不修改 strictness，不替换指标定义。"""
    try:
        from ragas.metrics.collections import answer_relevancy, context_precision, context_recall, faithfulness
        metrics = [copy.deepcopy(x) for x in [faithfulness, answer_relevancy, context_precision, context_recall]]
    except Exception:
        try:
            from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness
            metrics = [copy.deepcopy(x) for x in [faithfulness, answer_relevancy, context_precision, context_recall]]
        except Exception:
            from ragas.metrics import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness
            metrics = [Faithfulness(), AnswerRelevancy(), ContextPrecision(), ContextRecall()]
    return _filter_metrics_by_name(metrics)


def describe_metrics(metrics: Sequence[Any]) -> List[Dict[str, Any]]:
    desc: List[Dict[str, Any]] = []
    for metric in metrics:
        desc.append({
            "name": str(getattr(metric, "name", type(metric).__name__)),
            "type": type(metric).__name__,
            "required_columns": str(getattr(metric, "required_columns", "")),
            "strictness": getattr(metric, "strictness", getattr(metric, "_strictness", None)),
        })
    return desc


def effective_ragas_evaluate_batch_size(num_samples: int, num_metrics: int) -> Optional[int]:
    """计算传给 ragas.evaluate(batch_size=...) 的内部 job 批大小。"""
    if RAGAS_EVALUATE_BATCH_SIZE is None:
        return None
    try:
        value = int(RAGAS_EVALUATE_BATCH_SIZE)
    except Exception:
        return None
    if value <= 0:
        return None
    return max(1, value)


def build_run_config() -> Optional[Any]:
    try:
        from ragas.run_config import RunConfig
    except Exception:
        return None
    return RunConfig(
        timeout=RAGAS_TIMEOUT_S,
        max_retries=RAGAS_MAX_RETRIES,
        max_wait=RAGAS_MAX_WAIT_S,
        max_workers=RAGAS_MAX_WORKERS,
    )


def _make_ragas_rows(batch_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    ragas_rows: List[Dict[str, Any]] = []
    for r in batch_rows:
        reference = r.get("ground_truth") or ""
        contexts = [str(x or "") for x in (r.get("contexts") or [])]
        # 同时写入 RAGAS v0.4+ 新字段和旧字段，避免版本差异导致 required_columns 缺失。
        ragas_rows.append({
            "user_input": r["question"],
            "response": r["answer"],
            "retrieved_contexts": contexts,
            "reference": reference,
            "question": r["question"],
            "answer": r["answer"],
            "contexts": contexts,
            "ground_truth": reference,
        })
    return ragas_rows


def extract_metrics_from_result(result: Any, batch_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """把 RAGAS result 转成每条样本的 metric dict。"""
    metric_rows: List[Dict[str, Any]] = []
    try:
        df = result.to_pandas()
        input_cols = {"question", "answer", "contexts", "ground_truth", "user_input", "response", "retrieved_contexts", "reference"}
        for i in range(len(batch_rows)):
            row_metrics: Dict[str, Any] = {}
            if i < len(df):
                for col in df.columns:
                    if col in input_cols:
                        continue
                    val = df.iloc[i][col]
                    try:
                        if isinstance(val, (int, float)) and not isinstance(val, bool):
                            f = float(val)
                            row_metrics[str(col)] = f if math.isfinite(f) else None
                        elif str(val).lower() == "nan":
                            row_metrics[str(col)] = None
                    except Exception:
                        pass
            metric_rows.append(row_metrics)
        return metric_rows
    except Exception:
        pass

    # 如果无法展开到逐样本结果，记为无有效指标；不使用任何非 RAGAS 兜底分。
    for _ in batch_rows:
        metric_rows.append({"__ragas_extract_error__": str(result)[:500]})
    return metric_rows


def _evaluate_batch_once(
    batch_rows: Sequence[Dict[str, Any]],
    judge_llm: Any,
    judge_embeddings: Any,
    metrics: Sequence[Any],
) -> List[Dict[str, Any]]:
    from datasets import Dataset
    from ragas import evaluate

    ds = Dataset.from_list(_make_ragas_rows(batch_rows))
    run_config = build_run_config()
    kwargs: Dict[str, Any] = {
        "metrics": list(metrics),
        "llm": judge_llm,
        "embeddings": judge_embeddings,
        "raise_exceptions": False,
        "show_progress": RAGAS_SHOW_PROGRESS,
    }
    evaluate_batch_size = effective_ragas_evaluate_batch_size(len(batch_rows), len(metrics))
    if evaluate_batch_size is not None:
        kwargs["batch_size"] = evaluate_batch_size
    if run_config is not None:
        kwargs["run_config"] = run_config

    result = evaluate(ds, **kwargs)
    return extract_metrics_from_result(result, batch_rows)


def evaluate_batch(
    batch_rows: Sequence[Dict[str, Any]],
    judge_llm: Any,
    judge_embeddings: Any,
    metrics: Sequence[Any],
) -> List[Dict[str, Any]]:
    if not RAGAS_EVALUATE_PER_METRIC:
        return _evaluate_batch_once(batch_rows, judge_llm, judge_embeddings, metrics)

    merged: List[Dict[str, Any]] = [{} for _ in batch_rows]
    for metric in metrics:
        metric_name = _metric_name(metric)
        try:
            one_metric_rows = _evaluate_batch_once(batch_rows, judge_llm, judge_embeddings, [metric])
            for i, metric_dict in enumerate(one_metric_rows):
                merged[i].update(metric_dict or {})
        except Exception as exc:
            for i in range(len(merged)):
                merged[i][f"__{metric_name}_ragas_error__"] = str(exc)
            print(f"[WARN] RAGAS 指标 {metric_name} 单独评分失败: {exc}")
    return merged


def finite_metric_names(metrics: Dict[str, Any]) -> List[str]:
    names: List[str] = []
    for name, val in (metrics or {}).items():
        if str(name).startswith("__"):
            continue
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            names.append(name)
    return names


def _is_all_zero_expected_metrics(metrics: Dict[str, Any]) -> bool:
    """判断四个核心 RAGAS 指标是否全部为 0.0。"""
    expected = set(EXPECTED_METRIC_NAMES)
    if not expected.issubset(set(finite_metric_names(metrics))):
        return False
    values: List[float] = []
    for name in EXPECTED_METRIC_NAMES:
        val = metrics.get(name)
        if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val)):
            return False
        values.append(float(val))
    return bool(values) and all(abs(v) <= RAGAS_ALL_ZERO_EPS for v in values)


def classify_metric_status(metrics: Dict[str, Any]) -> Tuple[str, str]:
    valid = set(finite_metric_names(metrics))
    expected = set(EXPECTED_METRIC_NAMES)
    missing = sorted(expected - valid)
    if expected and expected.issubset(valid):
        if RAGAS_MARK_ALL_ZERO_EXPECTED_METRICS_AS_FAILED and _is_all_zero_expected_metrics(metrics):
            return (
                "failed",
                "RAGAS 四个核心指标全部为 0.0，疑似 judge 输出解析失败/API 异常/中间步骤失败；"
                "已按 failed 记录以便 RETRY_FAILED_RAGAS_SCORE 自动重跑。"
                "若多次重跑仍全 0，请人工检查该样本的 answer、retrieved_contexts 和 ground_truth。",
            )
        return "success", ""
    if valid:
        return "partial_success", f"RAGAS 部分指标未返回有效数值: missing={missing}; valid={sorted(valid)}"
    return "failed", "RAGAS 没有返回任何有效指标；未使用 direct_judge/heuristic 兜底。请查看 error/traceback 或更换 judge 模型。"

def make_score_row(
    source_row: Dict[str, Any],
    metrics: Dict[str, Any],
    batch_elapsed_s: float,
    status: str,
    warning: str = "",
) -> Dict[str, Any]:
    row = {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "created_at": now_iso(),
        "eval_key": source_row["eval_key"],
        "sample_index": source_row.get("sample_index"),
        "question": source_row["question"],
        "ground_truth": source_row.get("ground_truth") or "",
        "metrics": metrics,
        "elapsed_s": round(batch_elapsed_s, 4),
        "scoring_backend": SCORING_BACKEND,
        "scoring_note": "official_ragas_evaluate_only; no direct_judge; no heuristic fallback",
        "judge_provider": "deepseek",
        "judge_model": DEEPSEEK_JUDGE_MODEL,
        "judge_base_url": DEEPSEEK_BASE_URL,
        "embedding_provider": "glm",
        "embedding_model": RAGAS_EMBEDDING_MODEL,
    }
    if warning:
        row["warning"] = warning
    return row


def make_score_failed_row(source_row: Dict[str, Any], error: BaseException, batch_elapsed_s: float) -> Dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "failed",
        "created_at": now_iso(),
        "eval_key": source_row["eval_key"],
        "sample_index": source_row.get("sample_index"),
        "question": source_row["question"],
        "ground_truth": source_row.get("ground_truth") or "",
        "metrics": {},
        "elapsed_s": round(batch_elapsed_s, 4),
        "scoring_backend": SCORING_BACKEND,
        "scoring_note": "official_ragas_evaluate_only; no direct_judge; no heuristic fallback",
        "judge_provider": "deepseek",
        "judge_model": DEEPSEEK_JUDGE_MODEL,
        "embedding_provider": "glm",
        "embedding_model": RAGAS_EMBEDDING_MODEL,
        "error": str(error),
        "traceback": traceback.format_exc(),
    }


def batched(rows: Sequence[Dict[str, Any]], batch_size: int) -> Sequence[List[Dict[str, Any]]]:
    safe_size = max(1, int(batch_size))
    for start in range(0, len(rows), safe_size):
        yield list(rows[start:start + safe_size])


def summarize_scores(score_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    latest_by_key, _ = build_latest_maps(score_rows)
    latest = list(latest_by_key.values())
    official_latest = [r for r in latest if r.get("scoring_backend") == SCORING_BACKEND]

    full_success = [r for r in official_latest if r.get("status") == "success"]
    partial_success = [r for r in official_latest if r.get("status") == "partial_success"]
    scored_rows = full_success + partial_success
    failed = [r for r in official_latest if r.get("status") not in {"success", "partial_success"}]

    metric_values: Dict[str, List[float]] = {}
    for row in scored_rows:
        metrics = row.get("metrics") or {}
        for name, val in metrics.items():
            if str(name).startswith("__"):
                continue
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                metric_values.setdefault(name, []).append(float(val))

    metric_means = {name: round(sum(vals) / len(vals), 6) for name, vals in sorted(metric_values.items()) if vals}
    metric_counts = {name: len(vals) for name, vals in sorted(metric_values.items())}

    all_zero_failed = [r for r in failed if _is_all_zero_expected_metrics(r.get("metrics") or {})]
    all_zero_success = [r for r in full_success if _is_all_zero_expected_metrics(r.get("metrics") or {})]

    diagnostics: Dict[str, Any] = {
        "official_ragas_only": True,
        "non_ragas_scores_excluded": len(latest) - len(official_latest),
        "all_zero_failed_count": len(all_zero_failed),
        "all_zero_success_count": len(all_zero_success),
        "all_zero_policy": "all four expected metrics equal 0.0 => failed/need_retry, not silently excluded",
    }
    zero_valid = [name for name in EXPECTED_METRIC_NAMES if metric_counts.get(name, 0) == 0]
    if zero_valid:
        diagnostics["zero_valid_metrics"] = zero_valid
        diagnostics["action"] = "若字段 schema 正确但仍为 0，优先更换 RAGAS judge 模型；不要用 direct_judge/heuristic 替代正式分数。"

    return {
        "latest_total": len(official_latest),
        "latest_full_success": len(full_success),
        "latest_partial_success": len(partial_success),
        "latest_failed": len(failed),
        "metric_means": metric_means,
        "metric_valid_counts": metric_counts,
        "diagnostics": diagnostics,
        "partial_examples": [
            {"eval_key": r.get("eval_key"), "question": r.get("question"), "warning": r.get("warning"), "metrics": r.get("metrics")}
            for r in partial_success[:10]
        ],
        "failed_examples": [
            {"eval_key": r.get("eval_key"), "question": r.get("question"), "warning": r.get("warning"), "error": r.get("error"), "metrics": r.get("metrics")}
            for r in failed[:10]
        ],
        "all_zero_failed_examples": [
            {"eval_key": r.get("eval_key"), "question": r.get("question"), "warning": r.get("warning"), "metrics": r.get("metrics")}
            for r in all_zero_failed[:10]
        ],
    }


def main() -> None:
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    limited_mode = is_limited_test_mode(RAGAS_SCORE_SAMPLE_LIMIT)
    test_generation_cache_path = output_dir / filename_with_suffix(GENERATION_CACHE_FILENAME, TEST_OUTPUT_SUFFIX)
    if limited_mode and test_generation_cache_path.exists():
        generation_cache_path = test_generation_cache_path
    else:
        generation_cache_path = output_dir / GENERATION_CACHE_FILENAME

    ragas_dataset_path = output_dir / (filename_with_suffix(RAGAS_DATASET_FILENAME, TEST_OUTPUT_SUFFIX) if limited_mode else RAGAS_DATASET_FILENAME)
    score_log_path = output_dir / (filename_with_suffix(RAGAS_SCORE_LOG_FILENAME, TEST_OUTPUT_SUFFIX) if limited_mode else RAGAS_SCORE_LOG_FILENAME)
    summary_path = output_dir / (filename_with_suffix(RAGAS_SCORE_SUMMARY_FILENAME, TEST_OUTPUT_SUFFIX) if limited_mode else RAGAS_SCORE_SUMMARY_FILENAME)

    generation_rows = load_jsonl_rows(generation_cache_path)
    usable_rows_all = normalize_generation_rows(generation_rows)
    usable_rows = usable_rows_all[: int(RAGAS_SCORE_SAMPLE_LIMIT)] if limited_mode else usable_rows_all

    write_jsonl(ragas_dataset_path, [
        {
            "eval_key": r["eval_key"],
            "user_input": r["question"],
            "response": r["answer"],
            "retrieved_contexts": r["contexts"],
            "reference": r.get("ground_truth") or "",
            "question": r["question"],
            "answer": r["answer"],
            "contexts": r["contexts"],
            "ground_truth": r.get("ground_truth") or "",
        }
        for r in usable_rows
    ])

    score_rows = load_jsonl_rows(score_log_path)
    score_by_key, _ = build_latest_maps(score_rows)
    pending_rows = [r for r in usable_rows if not should_skip_score(r["eval_key"], score_by_key)]

    print(f"生成缓存: {generation_cache_path}；读取行数: {len(generation_rows)}")
    print(f"可评分生成结果: {len(usable_rows_all)}；本次评分样本: {len(usable_rows)}；测试模式: {limited_mode}")
    print(f"评分日志: {score_log_path}；已有行数: {len(score_rows)}")
    print(f"本次待评分: {len(pending_rows)}")
    print(f"评分后端: {SCORING_BACKEND}（只使用正规 RAGAS evaluate；无 direct_judge；无 heuristic 兜底）")
    print(f"RAGAS judge LLM: {DEEPSEEK_JUDGE_MODEL}; embeddings: {RAGAS_EMBEDDING_MODEL}")

    if pending_rows:
        judge_llm = build_deepseek_ragas_llm()
        judge_embeddings = build_glm_ragas_embeddings()
        metrics = load_ragas_metrics()
        print(f"RAGAS version: {get_ragas_version()}")
        print("RAGAS metrics:", json.dumps(describe_metrics(metrics), ensure_ascii=False))
        effective_inner_batch = effective_ragas_evaluate_batch_size(
            min(len(pending_rows), RAGAS_SCORE_BATCH_SIZE), len(metrics)
        )
        print(
            "RAGAS concurrency config: "
            f"outer_score_batch_size={RAGAS_SCORE_BATCH_SIZE}, "
            f"evaluate_batch_size={effective_inner_batch}, "
            f"max_workers={RAGAS_MAX_WORKERS}, "
            f"show_progress={RAGAS_SHOW_PROGRESS}, "
            f"deepseek_n_per_request_concurrency={DEEPSEEK_EMULATED_N_PER_REQUEST_CONCURRENCY}"
        )
        if RAGAS_SCORE_BATCH_SIZE < RAGAS_MAX_WORKERS:
            print(
                "[WARN] RAGAS_SCORE_BATCH_SIZE 小于 RAGAS_MAX_WORKERS，"
                "外层样本批次会限制 RAGAS 内部并发；建议把 RAGAS_SCORE_BATCH_SIZE 调大到 20/50。"
            )
        if effective_inner_batch is not None and effective_inner_batch < RAGAS_MAX_WORKERS:
            print(
                "[WARN] RAGAS_EVALUATE_BATCH_SIZE 小于 RAGAS_MAX_WORKERS，"
                "RAGAS 内部 job 批次会限制并发；建议设为 None 或 >= RAGAS_MAX_WORKERS。"
            )
    else:
        judge_llm = None
        judge_embeddings = None
        metrics = []

    skipped = len(usable_rows) - len(pending_rows)
    scored = 0
    partial = 0
    failed = 0

    for batch_id, batch_rows in enumerate(batched(pending_rows, RAGAS_SCORE_BATCH_SIZE), 1):
        batch_keys = [r["eval_key"] for r in batch_rows]
        print(f"[Batch {batch_id}] 开始正规 RAGAS 评分 {len(batch_rows)} 条: {batch_keys}")
        t0 = time.perf_counter()
        try:
            metric_rows = evaluate_batch(batch_rows, judge_llm, judge_embeddings, metrics)
            elapsed = time.perf_counter() - t0
            for source_row, metric_dict in zip(batch_rows, metric_rows):
                status, warning = classify_metric_status(metric_dict)
                row = make_score_row(source_row, metric_dict, elapsed, status=status, warning=warning)
                if status == "success":
                    scored += 1
                    print(f"  [OK] {source_row['eval_key']} | {source_row['question']}")
                elif status == "partial_success":
                    partial += 1
                    print(f"  [PARTIAL] {source_row['eval_key']} | {warning}")
                else:
                    failed += 1
                    print(f"  [NO_VALID_METRIC] {source_row['eval_key']} | {warning}")
                append_jsonl(score_log_path, row)
                score_by_key[row["eval_key"]] = row
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            print(f"[ERROR] Batch {batch_id} 正规 RAGAS 评分失败: {exc}")
            if RAGAS_SPLIT_FAILED_BATCH and len(batch_rows) > 1:
                print(f"[Batch {batch_id}] 自动拆成单条重试")
                for source_row in batch_rows:
                    single_t0 = time.perf_counter()
                    try:
                        metric_rows = evaluate_batch([source_row], judge_llm, judge_embeddings, metrics)
                        single_elapsed = time.perf_counter() - single_t0
                        metric_dict = metric_rows[0] if metric_rows else {}
                        status, warning = classify_metric_status(metric_dict)
                        row = make_score_row(source_row, metric_dict, single_elapsed, status=status, warning=warning)
                        if status == "success":
                            scored += 1
                        elif status == "partial_success":
                            partial += 1
                        else:
                            failed += 1
                        print(f"  [{status.upper()}] {source_row['eval_key']} | {source_row['question']}")
                    except Exception as single_exc:
                        single_elapsed = time.perf_counter() - single_t0
                        row = make_score_failed_row(source_row, single_exc, single_elapsed)
                        failed += 1
                        print(f"  [ERROR] 单条正规 RAGAS 评分失败 {source_row['eval_key']}: {single_exc}")
                    append_jsonl(score_log_path, row)
                    score_by_key[row["eval_key"]] = row
            else:
                for source_row in batch_rows:
                    row = make_score_failed_row(source_row, exc, elapsed)
                    append_jsonl(score_log_path, row)
                    score_by_key[row["eval_key"]] = row
                    failed += 1

    all_score_rows = load_jsonl_rows(score_log_path)
    score_summary = summarize_scores(all_score_rows)

    summary = {
        "script": "evaluation/eval_ragas.py",
        "created_at": now_iso(),
        "generation_cache_path": str(generation_cache_path),
        "ragas_dataset_path": str(ragas_dataset_path),
        "score_log_path": str(score_log_path),
        "generation_cache_rows": len(generation_rows),
        "usable_generation_rows": len(usable_rows_all),
        "this_run_usable_generation_rows": len(usable_rows),
        "limited_test_mode": limited_mode,
        "ragas_score_sample_limit": RAGAS_SCORE_SAMPLE_LIMIT,
        "score_log_rows": len(all_score_rows),
        "this_run": {
            "skipped_success": skipped,
            "newly_scored_full_success": scored,
            "newly_scored_partial_success": partial,
            "newly_failed": failed,
        },
        "latest_status": score_summary,
        "config": {
            "scoring_backend": SCORING_BACKEND,
            "official_ragas_only": True,
            "direct_judge_enabled": False,
            "heuristic_fallback_enabled": False,
            "judge_provider": "deepseek",
            "judge_model": DEEPSEEK_JUDGE_MODEL,
            "judge_base_url": DEEPSEEK_BASE_URL,
            "judge_api_key_path": DEEPSEEK_API_KEY_PATH,
            "judge_timeout": DEEPSEEK_JUDGE_TIMEOUT,
            "judge_max_retries": DEEPSEEK_JUDGE_MAX_RETRIES,
            "judge_max_tokens": DEEPSEEK_JUDGE_MAX_TOKENS,
            "judge_temperature": DEEPSEEK_JUDGE_TEMPERATURE,
            "judge_force_json_mode": DEEPSEEK_JUDGE_FORCE_JSON_MODE,
            "judge_send_thinking_control": DEEPSEEK_JUDGE_SEND_THINKING_CONTROL,
            "deepseek_emulate_n_with_sequential_calls": DEEPSEEK_EMULATE_N_WITH_SEQUENTIAL_CALLS,
            "deepseek_emulated_n_per_request_concurrency": DEEPSEEK_EMULATED_N_PER_REQUEST_CONCURRENCY,
            "deepseek_n_emulation_debug": DEEPSEEK_N_EMULATION_DEBUG,
            "embedding_provider": "glm",
            "embedding_model": RAGAS_EMBEDDING_MODEL,
            "embedding_api_key_path": RAGAS_EMBEDDING_API_KEY_PATH,
            "embedding_batch_size": RAGAS_EMBEDDING_BATCH_SIZE,
            "ragas_timeout_s": RAGAS_TIMEOUT_S,
            "ragas_max_retries": RAGAS_MAX_RETRIES,
            "ragas_max_wait_s": RAGAS_MAX_WAIT_S,
            "ragas_max_workers": RAGAS_MAX_WORKERS,
            "ragas_score_batch_size": RAGAS_SCORE_BATCH_SIZE,
            "ragas_evaluate_batch_size": RAGAS_EVALUATE_BATCH_SIZE,
            "ragas_show_progress": RAGAS_SHOW_PROGRESS,
            "ragas_split_failed_batch": RAGAS_SPLIT_FAILED_BATCH,
            "ragas_evaluate_per_metric": RAGAS_EVALUATE_PER_METRIC,
            "ragas_metric_names": RAGAS_METRIC_NAMES,
            "expected_metric_names": EXPECTED_METRIC_NAMES,
            "ragas_version": get_ragas_version(),
            "retry_failed_ragas_score": RETRY_FAILED_RAGAS_SCORE,
            "retry_partial_ragas_score": RETRY_PARTIAL_RAGAS_SCORE,
            "ragas_mark_all_zero_expected_metrics_as_failed": RAGAS_MARK_ALL_ZERO_EXPECTED_METRICS_AS_FAILED,
            "ragas_all_zero_eps": RAGAS_ALL_ZERO_EPS,
        },
    }
    write_json(summary_path, summary)

    print("\n正规 RAGAS 评分阶段完成。")
    print(f"RAGAS 输入快照: {ragas_dataset_path}")
    print(f"评分日志: {score_log_path}")
    print(f"评分汇总: {summary_path}")
    print(json.dumps(summary["this_run"], ensure_ascii=False, indent=2))
    print(json.dumps(summary["latest_status"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
