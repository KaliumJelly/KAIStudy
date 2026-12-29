"""添加和删除资料，不用重启就能搜到。

上传的文件放在 data/raw/uploads，和原来的资料分开，只有这里的能删。处理时一直用旧的检索，全部做好后一次换成新的，
所以检索不会看到只更新了一半的内容。

写入磁盘的顺序是：日志 → 向量 → 原文件和 Markdown → chunks.jsonl。chunks.jsonl 换好才算成功；中途失败或者程序退出时，
按日志把前面几步退掉。几个进程共用一份资料时，用文件锁轮流写。
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import unicodedata
from collections import Counter, OrderedDict
from collections.abc import Callable, Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path, PureWindowsPath
from typing import Any

import portalocker

from kaistudy.config import Settings
from kaistudy.convert import Rejected
from kaistudy.corpus import Chunk, load_chunks, save_chunks
from kaistudy.ingest import SUFFIXES, split
from kaistudy.retriever import Retriever, build_retriever, open_retriever
from kaistudy.vectors import Embedder, VectorStore

logger = logging.getLogger(__name__)

UPLOADS = "uploads"
MAX_BYTES = 200_000_000
MAX_CHUNKS = 10_000  # 约八百万字，再多向量化要花不少钱，多半是传错了
MAX_NAME = 120
KEPT_JOBS = 50
CONVERT_S = 3 * 3600  # 转换一份资料最多用这么久，一页大约 3 秒
LOCK_S = 300  # 别的进程正在写索引时，最多等这么久
STALE_S = 3600  # 传到一半没有下文的，过这么久清掉
UPLOAD_ID = re.compile(r"[0-9a-f]{32}")


@dataclass
class Job:
    id: str
    name: str
    state: str = "queued"  # queued、converting、embedding、saving、done、failed
    pages: int = 0
    done: int = 0  # 向量化了几个片段
    total: int = 0
    error: str = ""
    hash: str = field(default="", repr=False)


@contextmanager
def writing(settings: Settings, timeout: float = LOCK_S) -> Generator[None, None, None]:
    """修改资料和索引时要拿着这把锁，命令行的 ingest 和 index 也一样。"""
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    try:
        with portalocker.Lock(settings.data_dir / ".write.lock", "a", timeout=timeout, check_interval=0.2):
            yield
    except (portalocker.LockException, portalocker.AlreadyLocked) as exc:
        raise Rejected("别的程序正在更新知识库，等它完成后再试") from exc


class Library:
    def __init__(self, settings: Settings, embedder: Callable[[Settings], Any] | None = None):
        self._settings = settings
        self._embedder = embedder or (lambda settings: Embedder(settings, timeout=30, max_retries=5))
        self._jobs: OrderedDict[str, Job] = OrderedDict()
        self._receiving: dict[str, portalocker.Lock] = {}
        self._worker = ThreadPoolExecutor(max_workers=1)  # 一次处理一份，其余的排队
        self._guard = threading.Lock()
        self._recover()
        self.retriever: Retriever = open_retriever(settings)

    # ---- 给管理接口用的操作

    def receive(self, upload: str, offset: int, data: bytes) -> int:
        """收下文件的一段，返回已经收到多少。同一段重复发送没有影响。"""
        if not UPLOAD_ID.fullmatch(upload):
            raise Rejected("上传编号不对")
        folder = self._incoming / upload
        with self._guard:
            if upload in self._jobs:
                raise Rejected("这次上传已经完成了")
            if upload not in self._receiving:
                self._drop_stale()
                folder.mkdir(parents=True, exist_ok=True)
                self._receiving[upload] = self._own(folder)
        part = folder / "part"
        size = part.stat().st_size if part.exists() else 0
        if offset > size:
            raise Rejected("上传的内容不连续")
        if offset + len(data) > MAX_BYTES:
            self._discard(upload)
            raise Rejected(f"文件超过 {MAX_BYTES // 1_000_000} MB")
        with part.open("r+b" if part.exists() else "wb") as file:
            file.seek(offset)
            file.write(data)
        return max(size, offset + len(data))

    def add(self, upload: str, name: str, sha256: str) -> dict[str, Any]:
        """文件收完了，开始处理。内容和已有资料一样时不重复添加。"""
        if upload in self._jobs:
            return asdict(self._jobs[upload])
        part = self._incoming / upload / "part"
        try:
            if upload not in self._receiving or not part.exists() or not part.stat().st_size:
                raise Rejected("文件是空的")
            name = clean_name(name)
            if _digest(part) != sha256:
                raise Rejected("文件没有传完整，请重新添加")
            if same := self._same(part, sha256):
                raise Rejected(f"知识库里已经有这份资料：{same}")
        except Rejected as exc:
            self._discard(upload)
            return asdict(Job(upload, name, "failed", error=str(exc)))
        source = part.with_name(name)
        part.rename(source)
        job = Job(upload, name, hash=sha256)
        with self._guard:
            self._jobs[upload] = job
            finished = [id for id, one in self._jobs.items() if one.state in ("done", "failed")]
            for id in finished[: max(len(self._jobs) - KEPT_JOBS, 0)]:
                del self._jobs[id]
        self._worker.submit(self._run, job, source)
        return asdict(job)

    def overview(self) -> dict[str, Any]:
        """自己上传的资料、总数和最近的处理进度。"""
        docs = Counter(chunk.doc for chunk in self.retriever.chunks)
        uploads = [
            {"name": doc.removeprefix(f"{UPLOADS}/"), "chunks": count, "bytes": _size(self._raw / doc)}
            for doc, count in sorted(docs.items())
            if doc.startswith(f"{UPLOADS}/")
        ]
        jobs = [{key: value for key, value in asdict(job).items() if key != "hash"} for job in [*self._jobs.values()]]
        return {"uploads": uploads, "documents": len(docs), "chunks": sum(docs.values()), "jobs": jobs}

    def remove(self, name: str) -> dict[str, Any]:
        """删除一份上传的资料。原来的资料不能删。"""
        doc = f"{UPLOADS}/{name.removeprefix(f'{UPLOADS}/')}"
        with writing(self._settings):
            self._settle()
            chunks = self._load()
            kept = [chunk for chunk in chunks if chunk.doc != doc]
            if len(kept) == len(chunks):
                raise Rejected(f"没有找到自己上传的资料：{name}。原来的资料不能在这里删除")
            with self._journal("remove", doc):
                save_chunks(kept, self._settings.chunks_file)
                self._clear(doc)
        self._reload()
        return {"removed": doc.removeprefix(f"{UPLOADS}/"), "chunks": len(chunks) - len(kept)}

    def close(self) -> None:
        self._worker.shutdown(wait=False, cancel_futures=True)

    # ---- 处理一份资料

    def _run(self, job: Job, source: Path) -> None:
        try:
            self._process(job, source)
            job.state = "done"
        except Rejected as exc:
            job.state, job.error = "failed", str(exc)
        except Exception as exc:
            logger.exception("没有添加成功：%s", job.name)
            job.state, job.error = "failed", f"{type(exc).__name__}: {exc}"[:300]
        finally:
            self._discard(job.id)

    def _process(self, job: Job, source: Path) -> None:
        try:
            embedder = self._embedder(self._settings)
        except RuntimeError as exc:
            raise Rejected(f"不能向量化：{exc}") from exc
        doc = f"{UPLOADS}/{self._free_name(job.name)}"
        job.name = doc.removeprefix(f"{UPLOADS}/")
        job.state = "converting"
        text = self._convert(job, source)
        chunks = split(doc, text)
        if not chunks:
            raise Rejected("没有取到能用的文字")
        if len(chunks) > MAX_CHUNKS:
            raise Rejected(f"内容太多，切出了 {len(chunks)} 个片段，最多 {MAX_CHUNKS} 个。可以拆成几份再添加")
        job.state, job.total = "embedding", len(chunks)
        try:
            vectors = self._embed(job, embedder, chunks)
        except Exception as exc:
            raise Rejected(f"向量化接口出错，没有入库：{type(exc).__name__}: {str(exc)[:200]}") from exc
        job.state = "saving"
        self._save(doc, source, text, chunks, vectors)
        self._reload()

    def _convert(self, job: Job, source: Path) -> str:
        output = source.with_name("converted")
        command = [sys.executable, "-X", "utf8", "-m", "kaistudy.convert", str(source), str(output)]
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        # 标准输出在 stdio 模式下是协议通道，所以子进程的输入输出都要接管。
        process = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=flags
        )
        timer = threading.Timer(CONVERT_S, process.kill)
        timer.start()
        error = ""
        try:
            for line in process.stdout:
                try:
                    said = json.loads(line)
                except ValueError:
                    continue
                if isinstance(said, dict):
                    job.pages, error = said.get("pages", job.pages), said.get("error", error)
            process.wait()
        finally:
            timer.cancel()
            process.stdout.close()
        if error:
            raise Rejected(error)
        if process.returncode or not output.exists():
            raise Rejected("解析失败，文件可能已经损坏，或者内容太多")
        return output.read_text(encoding="utf-8")

    def _embed(self, job: Job, embedder: Any, chunks: list[Chunk]) -> list[list[float]]:
        size = self._settings.embedding_batch_size
        batches = [chunks[at : at + size] for at in range(0, len(chunks), size)]
        vectors: list[list[float]] = []
        with ThreadPoolExecutor(max_workers=5) as pool:
            for found in pool.map(lambda batch: embedder.embed([chunk.search_text for chunk in batch]), batches):
                vectors += found
                job.done = len(vectors)
        return vectors

    def _save(self, doc: str, source: Path, text: str, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        with writing(self._settings):
            self._settle()
            existing = self._load()
            if (self._raw / doc).exists() or any(chunk.doc == doc for chunk in existing):
                raise Rejected("刚刚有同名的资料入库了，请重新添加")
            with self._journal("add", doc):
                store = VectorStore(self._settings)
                try:
                    if existing and not store.count():
                        raise Rejected("原有资料还没有向量索引，请先运行 kaistudy index")
                    store.add(chunks, vectors)
                finally:
                    store.close()
                _move(source, self._raw / doc)
                markdown = self._markdown(doc)
                markdown.parent.mkdir(parents=True, exist_ok=True)
                markdown.write_text(text, encoding="utf-8")
                save_chunks([*existing, *chunks], self._settings.chunks_file)

    def _reload(self) -> None:
        """全部准备好以后，一次换成新的。"""
        if not self._load():
            self.retriever = open_retriever(self._settings)
            return
        for attempt in range(3):
            try:
                self.retriever = build_retriever(self._settings)
                return
            except Exception as exc:
                logger.warning("重新载入索引失败：%s", exc)
                time.sleep(attempt)
        raise Rejected("已经存好，但是没能重新载入索引，重启知识库后生效")

    # ---- 中断后恢复

    @property
    def _journal_file(self) -> Path:
        return self._settings.data_dir / "journal.json"

    @contextmanager
    def _journal(self, action: str, doc: str) -> Generator[None, None, None]:
        """先记下要改什么，再动手。出错时马上退掉；程序中途退出时，日志留着，下次启动处理。"""
        _write(self._journal_file, json.dumps({"action": action, "doc": doc}, ensure_ascii=False))
        try:
            yield
        except BaseException:
            try:
                self._settle()
            except Exception as exc:
                logger.warning("没有退干净，下次修改或启动时再清理：%s", exc)
            raise
        self._journal_file.unlink()

    def _settle(self) -> None:
        """处理没做完的修改，要拿着写的锁。chunks.jsonl 里有这份资料：添加已经成功，或者删除还没生效，保留；
        没有：添加没成功，或者删除已经生效，把它的向量和文件清掉。"""
        if not self._journal_file.exists():
            return
        doc = json.loads(self._journal_file.read_text(encoding="utf-8"))["doc"]
        if doc.startswith(f"{UPLOADS}/") and not any(chunk.doc == doc for chunk in self._load()):
            self._clear(doc)
        self._journal_file.unlink()

    def _recover(self) -> None:
        """处理上次没做完的。拿不到锁说明别的进程正在写，由它自己负责。"""
        try:
            with writing(self._settings, timeout=1):
                self._settle()
        except Rejected:
            pass
        except Exception as exc:
            logger.warning("上次没做完的修改没有清理成：%s", exc)
        for folder in self._incoming.glob("*") if self._incoming.exists() else ():
            try:
                lock = self._own(folder)
            except (portalocker.LockException, portalocker.AlreadyLocked, OSError):
                continue  # 别的进程正在处理
            names = [path.name for path in folder.iterdir() if path.name not in ("part", "converted", "lock")]
            lock.release()
            shutil.rmtree(folder, ignore_errors=True)
            if names:
                self._jobs[folder.name] = Job(folder.name, names[0], "failed", error="处理时程序退出了，请重新添加")

    def _clear(self, doc: str) -> None:
        store = VectorStore(self._settings)
        try:
            store.remove(doc)
        finally:
            store.close()
        self._delete_files(doc)

    def _delete_files(self, doc: str) -> None:
        for path in (self._raw / doc, self._markdown(doc)):
            path.unlink(missing_ok=True)

    # ---- 小工具

    @property
    def _raw(self) -> Path:
        return self._settings.data_dir / "raw"

    @property
    def _incoming(self) -> Path:
        return self._settings.data_dir / "incoming"

    def _markdown(self, doc: str) -> Path:
        return self._settings.data_dir / "markdown" / f"{doc}.md"

    def _load(self) -> list[Chunk]:
        return load_chunks(self._settings.chunks_file) if self._settings.chunks_file.exists() else []

    def _own(self, folder: Path) -> portalocker.Lock:
        """占住一个上传的文件夹，进程退出时系统自动放开，这样下次启动就知道它没做完。"""
        lock = portalocker.Lock(folder / "lock", "a", timeout=0, fail_when_locked=True)
        lock.acquire()
        return lock

    def _discard(self, upload: str) -> None:
        if lock := self._receiving.pop(upload, None):
            lock.release()
        shutil.rmtree(self._incoming / upload, ignore_errors=True)

    def _drop_stale(self) -> None:
        for upload in [*self._receiving]:
            part = self._incoming / upload / "part"
            if part.exists() and time.time() - part.stat().st_mtime > STALE_S:
                self._discard(upload)

    def _same(self, path: Path, sha256: str) -> str | None:
        """内容完全一样的资料。大小不同的不用算。"""
        for job in self._jobs.values():
            if job.hash == sha256 and job.state not in ("done", "failed"):
                return f"{job.name}（正在处理）"
        size = path.stat().st_size
        for other in self._raw.rglob("*"):
            if other.suffix.lower() in SUFFIXES and other.is_file() and other.stat().st_size == size and _digest(other) == sha256:
                return other.relative_to(self._raw).as_posix()
        return None

    def _free_name(self, name: str) -> str:
        """同名但内容不同时，在后面加编号。"""
        folder = self._raw / UPLOADS
        taken = {path.name.casefold() for path in folder.iterdir()} if folder.exists() else set()
        taken |= {chunk.doc.removeprefix(f"{UPLOADS}/").casefold() for chunk in self.retriever.chunks if chunk.doc.startswith(f"{UPLOADS}/")}
        path, number, free = Path(name), 2, name
        while free.casefold() in taken:
            free, number = f"{path.stem} ({number}){path.suffix}", number + 1
        return free


def clean_name(name: str) -> str:
    """只留文件名，去掉不能用的字符。"""
    name = unicodedata.normalize("NFC", name.replace("\\", "/").rsplit("/", 1)[-1])
    name = "".join("_" if char in '<>:"|?*#' else char for char in name if char.isprintable()).strip(" .")
    stem, suffix = os.path.splitext(name)
    if suffix.lower() not in SUFFIXES or not stem.strip(" ."):
        raise Rejected(f"只支持 {'、'.join(sorted(one[1:] for one in SUFFIXES))} 文件")
    stem = stem.strip(" .")[:MAX_NAME]
    if PureWindowsPath(stem).is_reserved():
        stem = f"_{stem}"
    return stem + suffix.lower()


def _digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _size(path: Path) -> int:
    return path.stat().st_size if path.exists() else 0


def _write(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        file.write(text)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, path)


def _move(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(source, target)
