"""Honest local hybrid retrieval baseline (BM25 + dense semantic embeddings + RRF)."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from rank_bm25 import BM25Okapi

from .corpus import CorpusDocument, estimate_tokens

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+")


def tokenize_code(text: str) -> list[str]:
    """Code-aware tokenizer splitting snake_case and camelCase identifiers."""
    raw = _TOKEN_RE.findall(text)
    tokens: list[str] = []
    for tok in raw:
        lower = tok.lower()
        tokens.append(lower)
        # Also emit sub-tokens for camelCase and snake_case so lexical search is strong
        if "_" in tok:
            for part in tok.split("_"):
                if part and part.lower() != lower:
                    tokens.append(part.lower())
        camel_parts = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)|[0-9]+", tok)
        if len(camel_parts) > 1:
            for part in camel_parts:
                p = part.lower()
                if p != lower:
                    tokens.append(p)
    return tokens


class EmbeddingBackend(Protocol):
    """Pluggable local dense embedding backend."""

    name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, query: str) -> np.ndarray: ...


class FastEmbedBackend:
    """Local ONNX dense semantic embedder (BAAI/bge-small-en-v1.5 by default)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        from fastembed import TextEmbedding  # type: ignore[import-not-found]

        self.name = f"fastembed:{model_name}"
        self._model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        vecs = list(self._model.embed([t[:2000] for t in texts]))
        arr = np.asarray(vecs, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.maximum(norms, 1e-12)

    def embed_query(self, query: str) -> np.ndarray:
        vec = next(iter(self._model.embed([query[:2000]])))
        arr = np.asarray(vec, dtype=np.float32)
        return arr / max(float(np.linalg.norm(arr)), 1e-12)


class TfidfDenseBackend:
    """Deterministic local char/word n-gram TF-IDF cosine backend (zero network/weights).

    Used for fast offline CI tests and as a lightweight fallback when neural ONNX
    embeddings are not installed.
    """

    def __init__(self, dims: int = 1024) -> None:
        self.name = f"tfidf-hashed:{dims}"
        self.dims = dims
        self._idf: np.ndarray | None = None

    def _hash_bucket(self, key: str) -> int:
        digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "little") % self.dims

    def _ngrams(self, text: str) -> Counter[int]:
        counts: Counter[int] = Counter()
        words = tokenize_code(text[:6000])
        for w in words:
            counts[self._hash_bucket(f"w:{w}")] += 1
        for i in range(len(words) - 1):
            counts[self._hash_bucket(f"b:{words[i]}\x00{words[i + 1]}")] += 1
        return counts

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        n_docs = len(texts)
        df = np.zeros(self.dims, dtype=np.float32)
        raw_counts = [self._ngrams(t) for t in texts]
        for c in raw_counts:
            for idx in c:
                df[idx] += 1.0
        self._idf = np.log((1.0 + n_docs) / (1.0 + df)) + 1.0

        mat = np.zeros((n_docs, self.dims), dtype=np.float32)
        for row, c in enumerate(raw_counts):
            for idx, val in c.items():
                mat[row, idx] = (1.0 + math.log(val)) * self._idf[idx]
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        return mat / np.maximum(norms, 1e-12)

    def embed_query(self, query: str) -> np.ndarray:
        if self._idf is None:
            raise RuntimeError("embed_documents must be called before embed_query.")
        c = self._ngrams(query)
        vec = np.zeros(self.dims, dtype=np.float32)
        for idx, val in c.items():
            vec[idx] = (1.0 + math.log(val)) * self._idf[idx]
        return vec / max(float(np.linalg.norm(vec)), 1e-12)


@dataclass(frozen=True)
class RetrievalHit:
    doc: CorpusDocument
    rrf_score: float
    bm25_rank: int
    dense_rank: int
    bm25_score: float
    dense_score: float


@dataclass(frozen=True)
class RetrievalResult:
    query: str
    backend: str
    token_budget: int
    used_tokens: int
    total_indexed_docs: int
    hits: list[RetrievalHit]

    def render_context(self) -> str:
        return "\n\n".join(h.doc.content for h in self.hits)


class HybridRetriever:
    """Honest hybrid BM25 + dense semantic retriever with Reciprocal Rank Fusion."""

    def __init__(
        self,
        docs: list[CorpusDocument],
        *,
        embedder: EmbeddingBackend | None = None,
        rrf_k: int = 60,
    ) -> None:
        if not docs:
            raise ValueError("HybridRetriever requires at least one document.")
        self.docs = docs
        self.rrf_k = rrf_k
        self.embedder: EmbeddingBackend = embedder or TfidfDenseBackend()

        tokenized = [tokenize_code(d.content[:12000]) for d in docs]
        self._bm25 = BM25Okapi(tokenized)
        self._doc_vectors = self.embedder.embed_documents([d.content for d in docs])

    def search(
        self,
        query: str,
        *,
        token_budget: int = 128_000,
        top_k: int | None = None,
    ) -> RetrievalResult:
        """Retrieve highest-RRF documents strictly within `token_budget`."""
        q_tokens = tokenize_code(query)
        bm25_scores = np.asarray(self._bm25.get_scores(q_tokens), dtype=np.float64)
        q_vec = self.embedder.embed_query(query)
        dense_scores = np.asarray(self._doc_vectors @ q_vec, dtype=np.float64)

        bm25_order = np.argsort(-bm25_scores, kind="mergesort")
        dense_order = np.argsort(-dense_scores, kind="mergesort")

        bm25_ranks = np.empty(len(self.docs), dtype=np.int64)
        dense_ranks = np.empty(len(self.docs), dtype=np.int64)
        bm25_ranks[bm25_order] = np.arange(1, len(self.docs) + 1)
        dense_ranks[dense_order] = np.arange(1, len(self.docs) + 1)

        rrf_scores = 1.0 / (self.rrf_k + bm25_ranks) + 1.0 / (self.rrf_k + dense_ranks)
        fused_order = np.argsort(-rrf_scores, kind="mergesort")

        hits: list[RetrievalHit] = []
        used_tokens = 0
        for idx in fused_order:
            i = int(idx)
            doc = self.docs[i]
            toks = estimate_tokens(doc.content)
            if used_tokens + toks > token_budget:
                if hits:
                    continue
                # Even top-1 exceeds budget: skip only if nothing else fits later
                continue
            hits.append(
                RetrievalHit(
                    doc=doc,
                    rrf_score=float(rrf_scores[i]),
                    bm25_rank=int(bm25_ranks[i]),
                    dense_rank=int(dense_ranks[i]),
                    bm25_score=float(bm25_scores[i]),
                    dense_score=float(dense_scores[i]),
                )
            )
            used_tokens += toks
            if top_k is not None and len(hits) >= top_k:
                break

        return RetrievalResult(
            query=query,
            backend=self.embedder.name,
            token_budget=token_budget,
            used_tokens=used_tokens,
            total_indexed_docs=len(self.docs),
            hits=hits,
        )
