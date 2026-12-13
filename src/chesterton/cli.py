"""Minimal CLI for contextmax-kit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .corpus import load_code_archive, load_git_history
from .retrieval import FastEmbedBackend, HybridRetriever, TfidfDenseBackend


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="contextmax-kit")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ret = sub.add_parser("retrieve", help="Run local hybrid BM25 + semantic retrieval.")
    p_ret.add_argument("source", type=Path, help="Git repo or code directory.")
    p_ret.add_argument("--mode", choices=["git", "files"], default="git")
    p_ret.add_argument("--query", required=True)
    p_ret.add_argument("--budget", type=int, default=128_000)
    p_ret.add_argument("--top-k", type=int, default=10)
    p_ret.add_argument("--fastembed", action="store_true", help="Use ONNX FastEmbed dense vectors.")

    args = parser.parse_args(argv)
    if args.cmd == "retrieve":
        docs = (
            load_git_history(args.source) if args.mode == "git" else load_code_archive(args.source)
        )
        embedder = FastEmbedBackend() if args.fastembed else TfidfDenseBackend()
        retriever = HybridRetriever(docs, embedder=embedder)
        res = retriever.search(args.query, token_budget=args.budget, top_k=args.top_k)
        out = {
            "backend": res.backend,
            "indexed_docs": res.total_indexed_docs,
            "used_tokens": res.used_tokens,
            "hits": [
                {
                    "doc_id": h.doc.doc_id,
                    "title": h.doc.title,
                    "rrf": round(h.rrf_score, 6),
                    "bm25_rank": h.bm25_rank,
                    "dense_rank": h.dense_rank,
                }
                for h in res.hits
            ],
        }
        print(json.dumps(out, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
