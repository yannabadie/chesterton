"""Clean-room SubQ Savant 4M client and honest hybrid retrieval baseline."""

from .corpus import CorpusDocument, load_code_archive, load_git_history, render_corpus_text
from .retrieval import (
    EmbeddingBackend,
    FastEmbedBackend,
    HybridRetriever,
    RetrievalResult,
    TfidfDenseBackend,
)
from .savant_client import (
    IncompleteResponseError,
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
    "RetrievalResult",
    "SavantClient",
    "SavantConfig",
    "SavantResult",
    "TfidfDenseBackend",
    "load_code_archive",
    "load_git_history",
    "render_corpus_text",
]
