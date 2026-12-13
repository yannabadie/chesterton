# Chesterton

**Full production code history Git PR review, regression blame, and architectural lineage in one cached SubQ Savant 1.4 call (1.7–3.5M tokens measured) — with an honest, keyless-reproducible benchmark against 128k RAG and 8-turn tool-using agents.**

> *"Don't ever take a fence down until you know the reason it was put up."* — G. K. Chesterton

[![License: MIT](https://img.shields.io/badge/License-MIT-emerald.svg)](LICENSE)

---

## What Chesterton Does

When a pull request refactors a defensive check, a diff-only review cannot see *why* that code was written years ago. **Chesterton** packs a repository's production source snapshot and production code commit history (excluding `tests/`, `docs/`, and `locale/`; **1.7–3.5M measured tokens** across our benchmarked repositories, configured ceiling `3.85M`) into one deterministic prefix cached on **SubQ Savant 1.4** (`prompt_cache_key` + `x-session-id`), then reuses that warm prefix for:

1. **`chesterton review`** — Consultative PR review (*never* CI-blocking): flags threatened historical invariants (`info` / `caution` / `high_risk`), quotes the ancestor commit, specifies triggering input and behavioral delta, and drafts a regression test specification at **~$0.031/PR once warm** (`$0.047/PR` including cold loads).
2. **`chesterton blame`** — Regression root-cause localization from a bug report over the full production commit archive.
3. **`chesterton lineage`** — Exhaustive multi-commit architectural queries across years of repository history.

---

## Honest Empirical Results (172 Keyless-Verifiable Receipts)

We evaluated **Arm A** (one cached full-history Savant call, **0 tools, 0 local index**) against three fair baselines on the **same model (`subq-savant-1.4`, `reasoning_effort="high"`)** under our self-attested protocol ([`manifests/PROTOCOL_REVIEW_SEALED.md`](manifests/PROTOCOL_REVIEW_SEALED.md)):

- **Arm HEAD** — PR diff + touched files at `base_ref` only (zero commit history control).
- **Arm B** — `git log --follow` + hybrid BM25 & ONNX FastEmbed (`BAAI/bge-small-en-v1.5`) retrieval into a `128k` context window.
- **Arm C** — Adaptive **8-turn `128k` tool-using agent** equipped with hybrid search, `git log --follow`, paginated commit diffs, and snapshot file reads.

### Pre-Registered Verdict: **`PARITY`**

> *"A tool-using agent matched the full read; one cached call gives the same answers with no index and no tool loop."*

Every figure below is recomputed offline from immutable, SHA-256-verified files in [`receipts/`](receipts/) (`201` raw benchmark JSONL lines = `172` valid calls + `29` initial HTTP 429 rows; `29/29` resumed cleanly post-pacer; plus `6` unlabeled live PRs across `9` SHA-256-verified files) via **`make replay`** (zero API key, `< 1s`).

![Controlled Synthetic PR Review Frontier](assets/charts/01_review_frontier.png)

### 1. Controlled Synthetic PR Review (`httpx` 1.69M & `urllib3` 2.80M Measured — 12 Synthetic PR Pairs = 24 PRs)

Each synthetic pair combines **one author-built diff that re-breaks a real historical fix (pytest-verified)** with **one matched clean control diff** on the same module (`10` cross-file, `2` mono-file). A pair is won only when the arm flags the regression with a valid causal match **and** clears the clean control (`advisory_level: "info"`). All `12/12` pairs passed the Trap 1 history gate (`Arm HEAD = 0/12`).

| Arm | Pair Wins | Clean FP | Exact Ancestor | Mean Tokens / PR | All-24 Median | Warm Median | All-24 $/PR | Warm $/PR | Tools / PR |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm A (Cached Full Read)** | **12/12 (100.0%)** | **0/12** | **91.7% (11/12)** | 2.24M (`1.69M` / `2.80M`) | **46.2s** | **35.8s** (`111.7s` cold) | $0.0470 | **$0.0308** | **0.0** |
| **Arm C (8-turn 128k agent)** | 11/12 (91.7%) | 0/12 | 83.3% (10/12) | 56k (max `26k`/call) | **47.2s** | 66.2s\* | **$0.0048** | $0.0052 | 9.1 |
| **Arm B (`git-follow` + FastEmbed)** | 10/12 (83.3%) | 1/12 | 75.0% (9/12) | 122k | 15.7s (max `506s`) | n/a (`0%` cache) | $0.0131 | n/a | 0.0 |
| **Arm HEAD (no history)** | 0/12 (0.0%) | 0/12 | 0.0% | 9.8k | 7.6s | 3.3s | $0.0011 | $0.0004 | 0.0 |

\* Comparable end-to-end latency across all 24 PRs is **median 46.2s (Arm A) vs 47.2s (Arm C)** — essentially tied overall (`Arm A: 35.8s` once warm, `111.7s` cold load; Arm C's warm-only subset `66.2s` is not comparable because it drops Arm C's faster cold turns).

- **Paired comparison (`A vs C`)**: `1–0` (`McNemar exact p = 1.0`, `0` FP) -> **`PARITY`**. On the single discordant pair `urllib3-rev-01` (`pr-20`, cross-file ancestor `c02775`), Arm A flagged `high_risk` citing both `c02775` and `c01982` while clearing clean control `pr-21`; **Arm C saw `c02775`, judged the fix intact, and returned an invalid verdict** (empty findings with `caution`, parsed as `info`).
- **Paired comparison (`A vs B`)**: `2–0` (`p = 0.50`). Arm B missed `httpx-rev-04` and raised a false positive (`caution`) on clean control `pr-19` (`urllib3-rev-04`).

---

### 2. Multi-Target Architectural Lineage & Regression Blame Frontier

![Empirical Full-History vs 128k Frontier Across All 3 Benchmarks](assets/charts/02_three_benchmarks_boundary.png)

#### Multi-Target Lineage (12 Questions, Exact Commit-Set Match, Zero LLM Judge)

| Arm | Exact (/12) | `httpx` 1.69M (post-hoc) | `urllib3` 2.80M (post-hoc) | Macro F1 (All / `httpx` / `urllib3`) | Mean Tokens / Q | Median s | Tools / Q |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm A (Cached Full Read)** | **6/12 (50.0%)** | 1/6 | **5/6 (83.3%)** | **0.895** / 0.823 / **0.967** | 2.24M | 74.5s | **0.0** |
| **Arm B (FastEmbed + BM25)** | **6/12 (50.0%)** | **3/6** | 3/6 (50.0%) | 0.876 / **0.919** / 0.833 | 124k | **48.5s** | 0.0 |
| **Arm C (8-turn 128k agent)** | 3/12 (25.0%) | 1/6 | 2/6 (33.3%) | 0.808 / 0.744 / 0.872 | 194k (max `92k`/call) | 82.3s | 19.4 |

- **Verdict**: **`PARITY`** (`A vs B` best short arm: `3–3`, `p = 1.0`; `A vs C`: `5–2`, `p = 0.453`). Note the **post-hoc per-repo split**: Arm B outperformed Arm A on `httpx` (`3/6` vs `1/6`, `0.919` vs `0.823` F1), whereas Arm A led on the larger `2.80M` `urllib3` archive (`5/6` vs `3/6` B and `2/6` C; `0.967` F1), solving `urllib3-lin-03`, `urllib3-lin-04`, and `urllib3-lin-06` where both short-context baselines missed.

#### Pilot G1 Truth Section — Regression Blame (12 Labeled Django/curl Regressions)

- **Arm A (`1.86–3.50M` measured tokens, mean `2.69M`, 1-shot)**: `10/12` (`83.3%`, `hard > 10`: `4/6`, `> 50`: `3/4`, median `111.2s`, `$0.271/pair`).
- **Arm C (`8-turn 128k`, mean `111k`, max `36k`/call)**: `10/12` (`83.3%`, `hard > 10`: `4/6`, `> 50`: `2/4`, median `89.3s`, `$0.0075/pair`).
- **Arm B (`git-follow + FastEmbed`, mean `125k`)**: `9/12` (`75.0%`, `hard > 10`: `3/6`, `> 50`: `1/4`, median `54.7s`, `$0.0149/pair`).
- **Isolated full-context win**: on **`django-011` (`rrf = 248`)**, Arm A pinpointed ancestor `c01013` while both Arm B and Arm C failed (`in_ctx = False` / `seen = False`).
- **Scope note**: **We stopped after the 12-pair pilot; the other 48 pairs in `manifests/pairs_manifest.json` and Arm `A'` have no receipts; the stop rule (`delta A - C = 0`) was an operational pivot made after Pilot G1 and was not written in `PROTOCOL_SEALED.md`.**

---

### 3. Prefix Cache Economics & Engineering Findings on Savant 1.4

![Prefix Cache Economics](assets/charts/03_prefix_cache_economics.png)

- **Chat Completions vs Responses API**: On `POST /v1/chat/completions` with `prompt_cache_key` + `x-session-id`, warm turns hit **`96.6%` overall (`99.98%–99.99%` on consecutive warm calls)** with TTL >= 10 minutes idle, cutting post-preview cost from `$0.17–$0.28` cold to **`$0.017–$0.036` per warm PR review** (warm mean `$0.0308/PR`, all-24 mean `$0.0470/PR`). (`POST /v1/responses` returned `0%` cache hit in our probes, so Chesterton uses streaming Chat Completions.)
- **Input-TPM Pacing**: SubQ's `5,000,000` input tokens/min organization limit counts cached prompt tokens as well. Back-to-back 2.80M warm calls triggered `29` initial `HTTP 429` errors (`17` review + `12` lineage, preserved verbatim in the append-only JSONL logs). Adding a rolling 66-second client-side input-TPM pacer ([`src/chesterton/savant_client.py`](src/chesterton/savant_client.py)) eliminated all rate-limit errors (`29/29` resumed calls succeeded with `0` errors).

---

### 4. Transparent Withdrawals

Per protocol, negative or inadmissible controls are reported openly:

- **Twin-archive causal test**: `12` pairs tested under ONNX FastEmbed (`receipts/twins_review_frozen.json`), **`0/12` admitted** (`11/12` ancestors were already retrieved inside Arm B's `128k` window; on the 12th, `httpx-rev-04`, dense vector re-indexing shifted Arm B's SHA-256 payload). Scene withdrawn.
- **Opening case (`httpx 0.21.2`)**: `0/4` arms cited the ground-truth ancestor `c00776` (`HEAD`/`A`/`C` returned `info`, `B` flagged `caution` citing unrelated `c00722`). Excluded as a victory story.

---

### 5. Live Read-Only Showcase — 6 Unlabeled December 2026 Open PRs (`$0.018–$0.040/PR` Warm)

Strictly separated from the sealed benchmark above, we ran `chesterton review` locally (read-only, **zero upstream GitHub comments**) on six real open December 2026 pull requests of `encode/httpx` and `urllib3/urllib3` using real Git SHAs ([`receipts/live_pr_showcase.json`](receipts/live_pr_showcase.json), inspectable offline via `make demo-offline`). **Because these are live, unlabeled open PRs, there is no ground-truth oracle** — the table reports Chesterton's advisories and verifies that every cited commit hash exists in upstream Git history:

| Repository & Open PR | Advisory | Measured Tokens | Cache Hit | Post-Preview Est. | Upstream Git Commit(s) Cited (SHA Verified) |
| --- | :---: | :---: | :---: | :---: | --- |
| `encode/httpx` [#3933](https://github.com/encode/httpx/pull/3933) (CVE-2026-142228 decoded cap) | `info` | 1.73M | cold (`0%`) | $0.1841 | Notes `780d184`, `79425b2`, `47f4a96` intact |
| `encode/httpx` [#3926](https://github.com/encode/httpx/pull/3926) (`URL.copy_with` credentials) | `caution` (2) | 1.73M | **99.86%** | **$0.0398** | `b471f01` (2023, unescaped `@` in password) & `e6da325` (2019, `username=None` clearing) |
| `encode/httpx` [#3925](https://github.com/encode/httpx/pull/3925) (non-positive `chunk_size`) | `caution` (1) | 1.73M | **99.90%** | **$0.0199** | `10b60d4` (2021, `max(chunk_size, 1)` empty-content tolerance) |
| `urllib3/urllib3` [#5428](https://github.com/urllib3/urllib3/pull/5428) (rootless `Url` paths) | `caution` (1) | 1.45M | cold (`0%`) | $0.1486 | `cedab2b0` (**2015-04-30**, 11+ years back — `Url(path="foo")` `serialize -> parse` round-trip) |
| `urllib3/urllib3` [#5426](https://github.com/urllib3/urllib3/pull/5426) (`CERT_NONE` default certs) | `info` | 1.45M | **99.89%** | **$0.0177** | Notes `0d06f4e`, `42bacbc`, `1ebcbc2` (CVE-2019-11324) intact |
| `urllib3/urllib3` [#5424](https://github.com/urllib3/urllib3/pull/5424) (HTTPS proxy tunnel timeout) | `info` | 1.45M | **99.91%** | **$0.0193** | Notes `111e609` proxy-scoped error context |

---

## Limitations

- **Self-attested provenance**: Pre-registration seals (`pre-pilot-frozen` `535d0d3`, `pre-night-sealed` `c6b5d7d`) rely on local Git commit timestamps rather than an external third-party timestamping authority. Scoring code (`review_bench.py`, `lineage.py`), sealed manifests, and Git history were left unmodified after sealing so hashes and tags remain verifiable (internal review-pass labels in early commits/protocol notes, such as `fable_verdict`, were preserved verbatim rather than rewritten).
- **Synthetic review pairs & post-pilot design**: The 12 review pairs (`24` diffs) were authored after Pilot G1 (`blame`) tied Arm C (`10/12` vs `10/12`). While every regression diff re-breaks a real historical fix verified by `pytest`, they are synthetic diffs rather than organic merged regressions.
- **Rate-limit resumption**: `29` Arm A calls (`17` review, `12` lineage) hit HTTP 429 on the first pass before the 66s TPM pacer (`6cffbda`) was added and were re-executed cleanly (`29/29`, `0` errors) without changing prompts, schemas, or manifests.
- **Sample size & post-hoc splits**: `N = 12` pairs/questions gives modest statistical power (`PARITY` across all 3 benchmarks); the per-repo `httpx` vs `urllib3` lineage breakdown is a post-hoc split.
- **Production code scope**: Context packing excludes `tests/`, `docs/`, and `locale/` to fit multi-year production history inside `1.7–3.5M` tokens.
- **Unlabeled live showcase**: The 6 December 2026 PR advisories have no ground-truth labels and are presented strictly as read-only qualitative product output.

---

## Quickstart & Keyless Verification

### Verify Everything Offline (Zero API Key)

```bash
uv sync --frozen --extra dev
make verify        # ruff format/check + 68 pytest unit tests
make replay        # SHA-256 verify & replay all 9 receipt files (172 valid calls + 6 live PRs, < 1s)
make charts        # regenerate all 300 DPI charts directly from receipts/
make demo-offline  # replay summary + formatted consultative PR comment
```

### Run Live Consultative PR Review (`SUBQ_API_KEY`)

```bash
export SUBQ_API_KEY="..."
export ALLOW_PAID_SUBQ=1   # required after the free preview cutoff

uv run chesterton review \
  --repo /path/to/repo \
  --ref main \
  --pr-range main..feature-branch \
  --pr-description "Refactor URL host normalization" \
  --cache-key "repo-main-prefix"
```

### Consultative GitHub Action (Never Blocks CI)

Drop [`.github/workflows/chesterton-review.yml`](.github/workflows/chesterton-review.yml) into any repository and add `SUBQ_API_KEY` as a repository secret. Chesterton checks out full Git history (`fetch-depth: 0`), passes untrusted PR metadata safely via `env:` (no shell interpolation), posts or updates a single consultative advisory PR comment (`ci_blocking: false`), and always exits cleanly.

---

## Third-Party Benchmarks & Credits

Chesterton is MIT-licensed. Benchmark manifests (`manifests/`) and keyless receipts (`receipts/`) include excerpted diffs, scrubbed issue reports, and commit metadata from open-source repositories, and local `128k` baselines use ONNX FastEmbed with `BAAI/bge-small-en-v1.5`. Full license attributions are listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md):

- **encode/httpx** — BSD-3-Clause
- **urllib3/urllib3** — MIT
- **django/django** — BSD-3-Clause
- **curl/curl** — curl License
- **FastEmbed (`fastembed`)** — Apache-2.0
- **BAAI/bge-small-en-v1.5** — MIT

---

## Repository Layout

- `src/chesterton/` — Savant 1.4 streaming client (`flock` + 66s TPM pacer), Git corpus builder, `review` / `blame` / `lineage` engines, fair `128k` RAG (`Arm B`) & 8-turn tool-agent (`Arm C`) baselines, and CLI.
- `manifests/` — Self-attested protocols (`PROTOCOL_SEALED.md`, `PROTOCOL_REVIEW_SEALED.md`) and benchmark manifests containing excerpted diffs & scrubbed issue text.
- `receipts/` — Immutable raw JSONL benchmark receipts, sealed ground-truth answers, read-only live PR showcase, and `SHA256SUMS.txt` for 100% keyless verification.
- `scripts/` — Keyless replay (`replay_all.py`), 300 DPI chart generator (`generate_charts.py`), PR comment formatter (`format_pr_comment.py`), and benchmark runners.
- `.github/workflows/` — Unit + keyless-replay CI (`ci.yml`) and consultative PR review Action (`chesterton-review.yml`).

## License

MIT — see [`LICENSE`](LICENSE).
