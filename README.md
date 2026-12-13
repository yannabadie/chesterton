# contextmax-kit

Clean-room foundation built with **SubQ Savant 1.4** (`subq-savant-1.4`, 4M-token context window) for long-context vs retrieval evaluation.

## What is included

- **SubQ Savant client (`contextmax_kit.savant_client`)**:
  - Cold 2M–4M token context loading and warm prefix-cached multi-turn queries via `prompt_cache_key` and `x-session-id` (Chat Completions API).
  - Server-managed stateful multi-turn calls via `POST /v1/responses` (`previous_response_id` / `conversation`).
  - Full latency (`TTFT`, total duration), cache hit ratio (`cached_tokens / prompt_tokens`), reasoning token breakdown, and explicit truncation protection.
- **Honest local retrieval baseline (`contextmax_kit.retrieval`)**:
  - Hybrid lexical (`BM25`) + local dense semantic embeddings (`fastembed` ONNX or OpenAI-compatible local embedder, with a deterministic hashed/TF-IDF dense fallback for offline unit tests) fused via Reciprocal Rank Fusion (RRF).
  - Works identically over both full Git commit histories (`git log -p`) and file-based code archives, with strict token-budget packing.
- **Corpus loaders (`contextmax_kit.corpus`)**:
  - Clean token-budgeted loaders for Git commit histories and code directories (excluding binaries/lockfiles).

## Quickstart

```bash
uv sync --extra dev
uv run ruff check src tests
uv run pytest
```

Set `SUBQ_API_KEY` in your environment to run live SubQ Savant calls.

## License

MIT
