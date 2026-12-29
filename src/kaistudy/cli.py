"""命令行入口：kaistudy ingest / index / search / serve。"""
from __future__ import annotations

import argparse
import logging
import sys

from kaistudy.config import Settings, load_settings
from kaistudy.corpus import load_chunks
from kaistudy.ingest import ingest
from kaistudy.library import Library, writing
from kaistudy.retriever import open_retriever
from kaistudy.server import create_server
from kaistudy.vectors import Embedder, VectorStore


def build_index(settings: Settings) -> None:
    chunks = load_chunks(settings.chunks_file)
    embedder = Embedder(settings, timeout=30, max_retries=5)
    store = VectorStore(settings)
    try:
        summary = store.sync(
            chunks,
            embedder.embed,
            settings.embedding_batch_size,
            lambda done, total: print(f"\r已写入 {done}/{total}", end="", file=sys.stderr),
        )
    finally:
        store.close()
    print(
        f"\n索引 {settings.collection}：新增 {summary['added']}，"
        f"删除 {summary['deleted']}，共 {summary['total']} 个片段"
    )


def print_search(settings: Settings, query: str, top_k: int) -> None:
    result = open_retriever(settings).search(query, top_k)
    if result.warning:
        print(f"[注意] {result.warning}\n")
    for chunk in result.chunks:
        print(f"{chunk.id}\n  {chunk.heading}\n  {chunk.text[:200]!r}\n")


def main() -> None:
    parser = argparse.ArgumentParser(prog="kaistudy", description="本地学习资料检索")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("ingest", help="把 data/raw 的资料转成 Markdown 并切分")
    commands.add_parser("index", help="建立或增量更新向量索引")
    search = commands.add_parser("search", help="在终端试一次检索")
    search.add_argument("query")
    search.add_argument("--top-k", type=int, default=5)
    serve = commands.add_parser("serve", help="启动 MCP 服务")
    serve.add_argument("--http", action="store_true", help="用 HTTP 提供服务，默认是 stdio")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--host", default="127.0.0.1", help="默认只对本机开放，在容器里运行时用 0.0.0.0")
    args = parser.parse_args()

    # stdio 模式下标准输出是协议通道，日志必须写到标准错误。
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    settings = load_settings()
    if args.command == "ingest":
        with writing(settings):  # 服务正在添加资料时等一等，免得互相覆盖
            print(f"共 {len(ingest(settings))} 个片段")
    elif args.command == "index":
        with writing(settings):
            build_index(settings)
    elif args.command == "search":
        print_search(settings, args.query, args.top_k)
    else:
        server = create_server(library=Library(settings))
        if args.http:
            # 工具都不依赖连接的状态，这样服务重启后，客户端不用重新连接。
            server.run(transport="streamable-http", host=args.host, port=args.port, stateless_http=True)
        else:
            server.run(transport="stdio")


if __name__ == "__main__":
    main()
