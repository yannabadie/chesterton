"""Clean-room SubQ Savant 4M client and honest hybrid retrieval baseline."""

from .corpus import (
    CorpusDocument,
    load_code_archive,
    load_git_history,
    load_snapshot_at_ref,
    render_corpus_text,
    scrub_leakage,
)
from .retrieval import (
    EmbeddingBackend,
    FastEmbedBackend,
    HybridRetriever,
    RetrievalResult,
    TfidfDenseBackend,
)
from .savant_client import (
    IncompleteResponseError,
    PaidCallBlockedError,
    SavantClient,
    SavantConfig,
    SavantResult,
)

__all__ = [
    "CorpusDocument",
    "EmbeddingBackend",
    "FastEmbedBackend",
    "HybridRetriever",
    "IncompleteResponseError",
    "PaidCallBlockedError",
    "RetrievalResult",
    "SavantClient",
    "SavantConfig",
    "SavantResult",
    "TfidfDenseBackend",
    "load_code_archive",
    "load_git_history",
    "load_snapshot_at_ref",
    "render_corpus_text",
    "scrub_leakage",
]
