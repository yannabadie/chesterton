"""Unit tests for the honest hybrid BM25 + semantic retrieval baseline."""

from __future__ import annotations

from contextmax_kit.corpus import CorpusDocument
from contextmax_kit.retrieval import HybridRetriever, TfidfDenseBackend, tokenize_code


def test_tokenize_code_splits_snake_and_camel_case() -> None:
    toks = tokenize_code("verifyAuthToken connection_pool_timeout HTTP2Retry")
    assert "verify" in toks
    assert "auth" in toks
    assert "token" in toks
    assert "connection" in toks
    assert "pool" in toks
    assert "timeout" in toks


def test_hybrid_retriever_ranks_relevant_code_and_respects_token_budget() -> None:
    docs = [
        CorpusDocument(
            doc_id="c0001",
            kind="commit",
            title="Fix TLS socket leak on redirect retry",
            content="def handle_tls_retry(pool, socket):\n    pool.release_conn(socket)\n",
        ),
        CorpusDocument(
            doc_id="c0002",
            kind="commit",
            title="Update README formatting",
            content="Documentation typo fix in installation guide and changelog notes.\n",
        ),
        CorpusDocument(
            doc_id="c0003",
            kind="commit",
            title="Add JSON serializer helper",
            content="def serialize_payload(obj):\n    return json.dumps(obj)\n",
        ),
    ]
    retriever = HybridRetriever(docs, embedder=TfidfDenseBackend(dims=256))
    res = retriever.search("socket leak during TLS redirect retry", token_budget=50, top_k=2)

    assert res.hits
    assert res.hits[0].doc.doc_id == "c0001"
    assert res.used_tokens <= 50
    assert res.total_indexed_docs == 3
