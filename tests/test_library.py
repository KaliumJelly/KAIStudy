"""添加和删除资料：马上能搜到，失败不留痕迹，中断后能恢复，原来的资料不受影响。"""
import asyncio
import base64
import hashlib
import json
import multiprocessing
import os
import threading
import time
import uuid

import portalocker
import pymupdf
import pytest
from mcp import Client

from kaistudy import library as module
from kaistudy.convert import Rejected, check_pdf, convert
from kaistudy.corpus import load_chunks
from kaistudy.ingest import ingest
from kaistudy.library import Library, clean_name, writing
from kaistudy.server import create_server
from kaistudy.vectors import VectorStore

TOPICS = ("学习率", "注意力", "柿子", "银杏")


class FakeEmbedder:
    def __init__(self, *args, **options):
        pass

    def embed(self, texts):
        return [[5.0 if topic in text else 0.1 for topic in TOPICS] for text in texts]


def read(self, job, source):
    return source.read_text(encoding="utf-8")


@pytest.fixture
def ready(settings, chunks, monkeypatch):
    """原有资料已经建好索引；不请求真实接口，也不用真的解析 PDF。"""
    monkeypatch.setattr("kaistudy.vectors.Embedder.embed", FakeEmbedder.embed)
    monkeypatch.setattr("kaistudy.rerank.Reranker.rerank", lambda self, query, chunks: chunks)
    monkeypatch.setattr(Library, "_convert", read)
    store = VectorStore(settings)
    store.sync(chunks, FakeEmbedder().embed, 2)
    store.close()
    return settings


def send(library, name, content, wait=True):
    data = content if isinstance(content, bytes) else content.encode()
    upload = uuid.uuid4().hex
    for at in range(0, len(data) or 1, 100_000):
        library.receive(upload, at, data[at : at + 100_000])
    job = library.add(upload, name, hashlib.sha256(data).hexdigest())
    while wait and job["state"] not in ("done", "failed"):
        time.sleep(0.01)
        job = next(one for one in library.overview()["jobs"] if one["id"] == upload)
    return job


def sources(library, query):
    return [chunk.doc for chunk in library.retriever.search(query, 3).chunks]


def snapshot(settings):
    """磁盘上的全部内容：片段、向量、文件和日志。"""
    store = VectorStore(settings)
    try:
        ids = sorted(point.payload["chunk_id"] for point in store._scroll(with_payload=True))
    finally:
        store.close()
    folders = [settings.data_dir / part for part in ("raw", "markdown", "incoming")]
    files = {path.relative_to(settings.data_dir).as_posix() for folder in folders for path in folder.rglob("*") if path.is_file()}
    return load_chunks(settings.chunks_file), ids, files, (settings.data_dir / "journal.json").exists()


def test_added_material_is_found_at_once_and_gone_after_removal(ready, chunks):
    library = Library(ready)
    before = snapshot(ready)
    job = send(library, "秋天.md", "# 秋天\n\n柿子红了")
    assert (job["state"], job["name"], job["done"], job["total"]) == ("done", "秋天.md", 1, 1)
    assert sources(library, "柿子")[0] == "uploads/秋天.md"
    assert load_chunks(ready.chunks_file)[: len(chunks)] == chunks  # 原有的片段和编号一点没变
    assert [(one["name"], one["chunks"]) for one in library.overview()["uploads"]] == [("秋天.md", 1)]
    assert sources(Library(ready), "柿子")[0] == "uploads/秋天.md"  # 重启后也在

    assert library.remove("秋天.md") == {"removed": "秋天.md", "chunks": 1}
    assert "uploads/秋天.md" not in sources(library, "柿子") and snapshot(ready) == before


def test_original_material_cannot_be_removed(ready):
    library = Library(ready)
    for name in ("LLM/transformer.md", "../LLM/transformer.md", "没有的.md", "uploads"):
        with pytest.raises(Rejected, match="没有找到自己上传的资料"):
            library.remove(name)
    assert len(load_chunks(ready.chunks_file)) == 5


def test_same_content_is_not_added_twice_and_same_names_do_not_overwrite(ready):
    original = ready.data_dir / "raw/LLM/transformer.md"
    original.parent.mkdir(parents=True)
    original.write_text("原来的资料", encoding="utf-8")
    library = Library(ready)
    assert "已经有这份资料：LLM/transformer.md" in send(library, "换个名字.md", "原来的资料")["error"]
    assert send(library, "a.md", "柿子一")["name"] == "a.md"
    assert "已经有这份资料：uploads/a.md" in send(library, "b.md", "柿子一")["error"]
    assert send(library, "A.md", "柿子二")["name"] == "A (2).md"
    assert (ready.data_dir / "raw/uploads/a.md").read_text(encoding="utf-8") == "柿子一"


@pytest.mark.parametrize("broken", ["_embed", "add", "_move", "save_chunks"])
def test_a_failure_at_any_step_leaves_nothing_behind(ready, monkeypatch, broken):
    def fail(*args, **options):
        raise OSError("磁盘满了")

    library = Library(ready)
    before = snapshot(ready)
    if broken == "add":
        real = VectorStore.add
        monkeypatch.setattr(VectorStore, "add", lambda *args: (real(*args), fail()))
    else:
        monkeypatch.setattr(Library if broken == "_embed" else module, broken, fail)
    job = send(library, "a.md", "柿子")
    assert job["state"] == "failed" and "磁盘满了" in job["error"]
    assert snapshot(ready) == before and sources(library, "注意力")[0] == "LLM/transformer.md"


def test_without_a_key_or_an_index_nothing_is_stored(settings, chunks, monkeypatch):
    monkeypatch.setattr(Library, "_convert", read)

    def no_key(settings):
        raise RuntimeError("没有找到环境变量 Qwen_API")

    assert "Qwen_API" in send(Library(settings, no_key), "a.md", "柿子")["error"]
    assert "先运行 kaistudy index" in send(Library(settings, FakeEmbedder), "a.md", "柿子")["error"]
    assert load_chunks(settings.chunks_file) == chunks and not (settings.data_dir / "raw/uploads").exists()


def test_the_first_material_in_an_empty_library(tmp_path, ready):
    empty = type(ready)(data_dir=tmp_path / "空的", embedding_api_key="test", embedding_dimensions=4)
    library = Library(empty)
    assert library.retriever.search("柿子", 3).chunks == []
    assert send(library, "a.md", "柿子")["state"] == "done" and sources(library, "柿子") == ["uploads/a.md"]
    library.remove("a.md")
    assert library.retriever.search("柿子", 3).chunks == []


def test_searching_goes_on_with_the_old_index_until_everything_is_ready(ready, monkeypatch):
    library, go, reached = Library(ready), threading.Event(), threading.Event()
    real = module.save_chunks

    def slow(*args):
        reached.set()
        go.wait(5)
        real(*args)

    monkeypatch.setattr(module, "save_chunks", slow)
    send(library, "a.md", "柿子", wait=False)
    send(library, "b.md", "银杏", wait=False)
    assert reached.wait(5)
    states = {job["name"]: job["state"] for job in library.overview()["jobs"]}
    assert states == {"a.md": "saving", "b.md": "queued"}
    assert not any(doc.startswith("uploads/") for doc in sources(library, "柿子"))
    go.set()
    while library.overview()["jobs"][-1]["state"] != "done":
        time.sleep(0.01)
    assert sources(library, "柿子")[0] == "uploads/a.md" and sources(library, "银杏")[0] == "uploads/b.md"


def dies(settings, where):
    """在另一个进程里添加，走到 where 时直接退出，来不及清理。"""
    Library._convert = read
    owner = VectorStore if where == "add" else module
    real = getattr(owner, where)

    def die(*args):
        if where != "save_chunks":
            real(*args)
        os._exit(9)

    library = Library(settings, FakeEmbedder)
    setattr(owner, where, die)
    send(library, "a.md", "柿子")


@pytest.mark.parametrize("where", ["add", "_move", "save_chunks"])
def test_dying_halfway_is_cleaned_up_at_the_next_start(ready, where):
    before = snapshot(ready)
    process = multiprocessing.get_context("spawn").Process(target=dies, args=(ready, where))
    process.start()
    process.join(40)
    assert process.exitcode == 9 and (ready.data_dir / "journal.json").exists()
    library = Library(ready)
    assert snapshot(ready) == before
    if where == "add":  # 原文件还在临时文件夹里，能说出是哪一份
        (job,) = library.overview()["jobs"]
        assert (job["name"], job["state"]) == ("a.md", "failed") and "程序退出" in job["error"]
    assert send(library, "a.md", "柿子")["state"] == "done"


def test_a_half_finished_removal_is_completed(ready, monkeypatch):
    library = Library(ready)
    before = snapshot(ready)
    send(library, "a.md", "柿子")

    def stop(self, doc):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(Library, "_clear", stop)
        with pytest.raises(KeyboardInterrupt):
            library.remove("a.md")
    Library(ready)
    assert snapshot(ready) == before


def test_writers_take_turns(ready):
    library = Library(ready)
    with portalocker.Lock(ready.data_dir / ".write.lock", "a"):
        with pytest.raises(Rejected, match="别的程序正在更新"), writing(ready, 0.3):
            pass
    assert send(library, "a.md", "柿子")["state"] == "done"


def test_uploads_must_arrive_whole(ready, monkeypatch):
    library, upload = Library(ready), uuid.uuid4().hex
    assert library.receive(upload, 0, b"abc") == 3 and library.receive(upload, 0, b"abc") == 3  # 重发没有影响
    with pytest.raises(Rejected, match="不连续"):
        library.receive(upload, 10, b"x")
    assert "没有传完整" in library.add(upload, "a.md", "0" * 64)["error"]
    with pytest.raises(Rejected, match="编号"):
        library.receive("../../x", 0, b"x")
    assert "空的" in send(library, "a.md", "")["error"]
    monkeypatch.setattr(module, "MAX_BYTES", 5)
    with pytest.raises(Rejected, match="超过"):
        library.receive(uuid.uuid4().hex, 0, b"123456")
    assert not [*(ready.data_dir / "incoming").iterdir()]


@pytest.mark.parametrize(
    ("name", "clean"),
    [
        (r"D:\资料\注意力.PDF", "注意力.pdf"),
        ("../../etc/a.md", "a.md"),
        ("a<b>:c#1.md", "a_b__c_1.md"),
        (" 空格 .md", "空格.md"),
        ("CON.md", "_CON.md"),
        ("长" * 300 + ".md", "长" * 120 + ".md"),
        ("a\n\u202eb.md", "ab.md"),
    ],
)
def test_names_are_cleaned(name, clean):
    assert clean_name(name) == clean


@pytest.mark.parametrize("name", ["a.exe", "a", ".pdf", "..md", ""])
def test_other_files_are_refused(name):
    with pytest.raises(Rejected, match="只支持"):
        clean_name(name)


def make_pdf(path, pages, **options):
    document = pymupdf.open()
    for text in pages:
        page = document.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(50, 50, 550, 800), text, fontname="china-s")
        else:
            page.draw_rect(pymupdf.Rect(50, 50, 500, 700), fill=(0.5, 0.5, 0.5))
    document.save(path, **options)
    return path


def test_scanned_locked_and_broken_files_are_explained(tmp_path):
    assert check_pdf(make_pdf(tmp_path / "好的.pdf", ["柿子红了，银杏黄了。" * 20, "", "第二页的正文。" * 30])) == 3
    locked = {"encryption": pymupdf.PDF_ENCRYPT_AES_256, "user_pw": "x"}
    for pages, options, reason in ((["", "", "第 3 页"], {}, "扫描件"), (["正文" * 100], locked, "密码")):
        with pytest.raises(Rejected, match=reason):
            check_pdf(make_pdf(tmp_path / "不行.pdf", pages, **options))
    for content in (b"", b"not a pdf", b"%PDF-1.7\nbroken"):
        (tmp_path / "坏的.pdf").write_bytes(content)
        with pytest.raises(Rejected, match="损坏|没有页面"):
            check_pdf(tmp_path / "坏的.pdf")
    (tmp_path / "a.md").write_bytes("中文".encode("gbk"))
    with pytest.raises(Rejected, match="UTF-8"):
        convert(tmp_path / "a.md", tmp_path / "out")
    (tmp_path / "a.ipynb").write_text("[]", encoding="utf-8")
    with pytest.raises(Rejected, match="格式不对"):
        convert(tmp_path / "a.ipynb", tmp_path / "out")


def test_a_real_pdf_goes_through_its_own_process(ready, monkeypatch, tmp_path):
    monkeypatch.setattr(Library, "_convert", REAL_CONVERT)
    library = Library(ready)
    good = make_pdf(tmp_path / "x.pdf", ["柿子红了，银杏黄了，秋天到了。" * 20])
    job = send(library, "秋天.pdf", good.read_bytes())
    assert (job["state"], job["pages"]) == ("done", 1), job
    assert "柿子红了" in library.retriever.search("柿子", 1).chunks[0].text
    assert "扫描件" in send(library, "扫描.pdf", make_pdf(tmp_path / "y.pdf", [""]).read_bytes())["error"]


REAL_CONVERT = Library._convert


def test_the_model_never_sees_the_admin_tools(ready):
    async def go():
        async with Client(create_server(library=Library(ready))) as client:
            tools = (await client.list_tools()).tools
            data, upload = "柿子红了".encode(), uuid.uuid4().hex

            async def call(tool, **arguments):
                result = await client.call_tool(tool, arguments)
                return result.is_error, result.content[0].text

            await call("admin_upload", upload=upload, offset=0, data=base64.b64encode(data).decode())
            await call("admin_add", upload=upload, name="a.md", sha256=hashlib.sha256(data).hexdigest())
            while json.loads((await call("admin_overview"))[1])["jobs"][-1]["state"] != "done":
                await asyncio.sleep(0.01)
            found = (await client.call_tool("search", {"query": "柿子"})).structured_content["results"][0]["source"]
            missing, removed = await call("admin_remove", name="没有.md"), await call("admin_remove", name="a.md")
            return tools, client.instructions, found, missing, removed

    async def plain():
        async with Client(create_server(Library(ready).retriever)) as client:
            return (await client.list_tools()).tools, client.instructions

    tools, instructions, found, missing, removed = asyncio.run(go())
    assert (tools, instructions) == asyncio.run(plain()) and [tool.name for tool in tools] == ["search", "read"]
    assert found == "uploads/a.md" and missing[0] and "没有找到" in missing[1] and not removed[0]


def test_ingest_keeps_uploaded_material(ready):
    folder = ready.data_dir / "raw/LLM"
    folder.mkdir(parents=True)
    (folder / "transformer.md").write_text("注意力", encoding="utf-8")
    send(Library(ready), "a.md", "# 秋天\n\n柿子")
    uploaded = [chunk for chunk in load_chunks(ready.chunks_file) if chunk.doc == "uploads/a.md"]
    assert uploaded and [chunk for chunk in ingest(ready) if chunk.doc == "uploads/a.md"] == uploaded
