# Third-Party Notices & Benchmark Credits

Chesterton itself is licensed under the MIT License (see [`LICENSE`](LICENSE)).

The benchmark manifests (`manifests/`), keyless replay receipts (`receipts/`), and local
retrieval baseline reference excerpts, scrubbed issue descriptions, diffs, or embeddings from
the following open-source projects. Full third-party repositories are not bundled; only
excerpted diffs, metadata, and verification snippets are included under their respective licenses:

1. **encode/httpx** — BSD 3-Clause License
   - Source: <https://github.com/encode/httpx>
   - Used for controlled synthetic PR review pairs (`manifests/review_pairs_manifest.json`),
     multi-commit lineage queries (`manifests/lineage_manifest.json`), the withdrawn
     `0.21.2` opening case (`manifests/opening_case_httpx.json`), and read-only live PR
     showcase receipts (`receipts/live_pr_showcase.json`).

2. **urllib3/urllib3** — MIT License
   - Source: <https://github.com/urllib3/urllib3>
   - Used for controlled synthetic PR review pairs, multi-commit lineage queries, and
     read-only live PR showcase receipts.

3. **django/django** — BSD 3-Clause License
   - Source: <https://github.com/django/django>
   - Used for Pilot G1 regression blame manifests (`manifests/pairs_manifest.json`, scrubbed
     public Trac bug reports and commit metadata).

4. **curl/curl** — curl License (MIT/X derivate)
   - Source: <https://github.com/curl/curl>
   - Used for Pilot G1 regression blame manifests (scrubbed public GitHub issue reports and
     commit metadata).

5. **Qdrant FastEmbed (`fastembed`)** — Apache License 2.0
   - Source: <https://github.com/qdrant/fastembed>
   - Local ONNX dense embedding runtime used by the `128k` hybrid retrieval baselines (`Arm B`
     and `Arm C`).

6. **BAAI/bge-small-en-v1.5** — MIT License
   - Source: <https://huggingface.co/BAAI/bge-small-en-v1.5>
   - Dense embedding model loaded locally via FastEmbed for the `128k` hybrid retrieval
     baselines.
