# Chesterton

**Full-history Git PR review, regression blame, and architectural lineage in one cached 4M-token SubQ Savant call — with an honest, keyless-reproducible benchmark against 128k RAG and 8-turn tool-using agents.**

> *"Don't ever take a fence down until you know the reason it was put up."* — G. K. Chesterton

[![License: MIT](https://img.shields.io/badge/License-MIT-emerald.svg)](LICENSE)

---

## What Chesterton Does

When a pull request refactors a defensive check, standard diff-only review cannot see *why* that code existed three years ago. **Chesterton** packs a repository's entire Git history and source snapshot (up to **3.85M tokens**) into a single deterministic prefix cached on **SubQ Savant 1.4** (`prompt_cache_key` + `x-session-id`), then reuses that warm prefix for:

1. **`chesterton review`** — Consultative PR review (*never* CI-blocking): flags threatened historical invariants (`info` / `caution` / `high_risk`), quotes the ancestor commit, specifies the triggering input and behavioral delta, and drafts a regression test specification at **~$0.03/PR warm**.
2. **`chesterton blame`** — Regression root-cause localization from a bug report over the full commit archive.
3. **`chesterton lineage`** — Exhaustive multi-commit architectural queries across years of repository history.

---

## Honest Empirical Results (172 Keyless-Verifiable Receipts)

Before building hype, we pre-registered a strict evaluation protocol ([`manifests/PROTOCOL_REVIEW_SEALED.md`](manifests/PROTOCOL_REVIEW_SEALED.md)) comparing **Arm A** (one cached 4M-token Savant call, **0 tools, 0 local index**) against three fair baselines on the **same model (`subq-savant-1.4`, `reasoning_effort="high"`)**:

- **Arm HEAD** — Diff + touched files at `base_ref` only (zero commit history control).
- **Arm B** — `git log --follow` + hybrid BM25 & ONNX FastEmbed (`BAAI/bge-small-en-v1.5`) retrieval into a `128k` context window.
- **Arm C** — Adaptive **8-turn `128k` tool-using agent** equipped with hybrid search, `git log --follow`, paginated commit diffs, and snapshot file reads.

### Pre-Registered Verdict: **`PARITY`**

> *"A tool-using agent matched the full read; one cached call gives the same answers with no index and no tool loop."*

Every number below is computed directly from immutable, SHA-256-verified JSONL receipts in [`receipts/`](receipts/) via **`make replay`** (zero API key, `< 1s`).

![Controlled PR Review Frontier](assets/charts/01_review_frontier.png)

### 1. Controlled PR Review (`httpx` 1.76M & `urllib3` 2.88M — 12 Paired PRs = 24 PRs)

Each pair consists of one real regression-inducing PR and one matched clean control PR on the same area (`10` cross-file, `2` mono-file). A pair counts as won only if the arm flags the regression with a valid causal match **and** clears the clean control (`advisory_level: "info"`). All `12/12` pairs passed the Trap 1 history gate (`Arm HEAD = 0/12`).

| Arm | Pair Wins | Clean FP | Exact Ancestor | Causal Match | Warm Cache Hit | Warm $/PR | Warm Median | Tools / PR |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm A (Savant 4M 1-shot cache)** | **12/12 (100.0%)** | **0/12** | **91.7% (11/12)** | **100.0%** | **96.6%** (`99.98%` steady) | **$0.0308** | **35.8s** (`28.1s` steady) | **0.0** |
| **Arm C (8-turn 128k tool agent)** | 11/12 (91.7%) | 0/12 | 83.3% (10/12) | 91.7% | 66.8% | $0.0052 | 66.2s (`47.2s` all) | 9.1 |
| **Arm B (`git-follow` + FastEmbed 128k)** | 10/12 (83.3%) | 1/12 | 75.0% (9/12) | 91.7% | 0.0% | $0.0131\* | 15.7s\* (max `506s`) | 0.0 |
| **Arm HEAD (zero history control)** | 0/12 (0.0%) | 0/12 | 0.0% | 0.0% | 97.6% | $0.0004 | 3.3s | 0.0 |

\* Arm B builds a fresh `128k` retrieved prompt per PR (`0%` prefix cache reuse).

- **Paired comparison (`A vs C`)**: `1–0` (`McNemar exact p = 1.0`, `0` FP) -> **`PARITY`**. Arm A caught `urllib3-rev-01` (cross-file, ancestor `c02775`) which Arm C missed (`info`), while eliminating the `9.1`-tool-call loop and running **1.8× faster at warm median latency** (`35.8s` vs `66.2s`).
- **Paired comparison (`A vs B`)**: `2–0` (`p = 0.50`). Arm B missed `httpx-rev-04` and raised a false positive on clean control `pr-19` (`urllib3-rev-04`).

---

### 2. Multi-Target Architectural Lineage & Regression Blame Frontier

![Empirical 4M vs 128k Frontier Across All 3 Benchmarks](assets/charts/02_three_benchmarks_boundary.png)

#### Multi-Target Lineage (12 Questions, Exact Commit-Set Match, Zero LLM Judge)

| Arm | Exact Set (/12) | `httpx` 1.76M (/6) | `urllib3` 2.88M (/6) | Macro F1 (All / `urllib3`) | Warm Cache | Median s | Tools / Q |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm A (4M 1-shot cache)** | **6/12 (50.0%)** | 1/6 | **5/6 (83.3%)** | **0.895** / **0.967** | **99.996%** | **74.5s** | **0.0** |
| **Arm B (FastEmbed + BM25 128k)** | **6/12 (50.0%)** | 3/6 | 3/6 (50.0%) | 0.876 / 0.833 | 0.0% | 48.5s | 0.0 |
| **Arm C (8-turn 128k agent)** | 3/12 (25.0%) | 1/6 | 2/6 (33.3%) | 0.808 / 0.872 | 69.4% | 82.3s | 19.4 |

- **Verdict**: **`PARITY`** (`A vs B` best short arm: `3–3`, `p = 1.0`; `A vs C`: `5–2`, `p = 0.453`). On the larger `2.88M`-token `urllib3` repository, Arm A achieved `5/6` exact-set matches (`0.967` macro F1), winning three multi-commit questions (`urllib3-lin-03`, `urllib3-lin-04`, `urllib3-lin-06`) that **both** Arm B and Arm C missed.

#### Pilot G1 Truth Section — Regression Blame (12 Labeled Django/curl Regressions)

- **Arm A (`2.66–3.50M` 1-shot)**: `10/12` (`83.3%`, `hard > 10`: `4/6`, `> 50`: `3/4`, median `111.2s`, `$0.271/pair`).
- **Arm C (`8-turn 128k`)**: `10/12` (`83.3%`, `hard > 10`: `4/6`, `> 50`: `2/4`, median `89.3s`, `$0.0075/pair`).
- **Arm B (`git-follow + FastEmbed 128k`)**: `9/12` (`75.0%`, `hard > 10`: `3/6`, `> 50`: `1/4`, median `54.7s`, `$0.0149/pair`).
- **Isolated full-context win**: on **`django-011` (`rrf = 248`)**, Arm A pinpointed ancestor `c01013` while both Arm B and Arm C failed (`in_ctx = False` / `seen = False`). Because `delta(A - C) = 0 < +2`, Pilot G1 triggered the pre-registered pivot from `blame` to `review`.

---

### 3. Prefix Cache Economics & Engineering Findings on Savant 1.4

![Prefix Cache Economics](assets/charts/03_prefix_cache_economics.png)

- **Chat Completions vs Responses API**: On `POST /v1/chat/completions` with `prompt_cache_key` + `x-session-id`, warm turns hit **`99.98%–99.998%`** prefix cache with TTL >= 10 minutes idle, cutting post-preview cost from `~$0.17–$0.28` cold to **`~$0.02–$0.03` per warm PR review**. (`POST /v1/responses` returned `0%` cache hit in our probes, so Chesterton uses streaming Chat Completions.)
- **Input-TPM Pacing**: SubQ's `5,000,000` input tokens/min organization limit counts cached prompt tokens as well. Back-to-back 2.88M warm calls triggered `HTTP 429` during our first overnight pass (transparently preserved in the raw JSONL receipts). Adding a rolling 66-second client-side input-TPM pacer ([`src/chesterton/savant_client.py`](src/chesterton/savant_client.py)) eliminated all rate-limit errors (`29/29` resumed calls succeeded with `0` errors).

---

### 4. Transparent Withdrawals

Per our pre-registered protocol, negative or inadmissible controls are reported openly:

- **Twin-archive causal test**: `12` pairs tested under ONNX FastEmbed (`receipts/twins_review_frozen.json`), **`0/12` admitted** (`11/12` ancestors were already retrieved inside Arm B's `128k` window; on the 12th, `httpx-rev-04`, dense vector re-indexing shifted Arm B's SHA-256 payload). Scene withdrawn.
- **Opening case (`httpx 0.21.2`)**: `0/4` arms cited the ground-truth ancestor `c00776` (`HEAD`/`A`/`C` returned `info`, `B` flagged `caution` citing unrelated `c00722`). Excluded as a victory story.

---

### 5. Live Read-Only Showcase — Real December 2026 Open PRs (`$0.018–$0.040/PR` Warm)

Strictly separated from the sealed benchmark above, we ran `chesterton review` locally (read-only, **zero upstream GitHub comments**) on six real open December 2026 pull requests of `encode/httpx` and `urllib3/urllib3` using their real Git commit SHAs ([`receipts/live_pr_showcase.json`](receipts/live_pr_showcase.json), inspectable offline via `make demo-offline`):

| Repository & Open PR | Advisory | Cache Hit | Post-Preview Est. | Verified Historical Commit(s) Cited |
| --- | :---: | :---: | :---: | --- |
| `encode/httpx` [#3933](https://github.com/encode/httpx/pull/3933) (CVE-2026-142228 decoded cap) | `info` | cold (`0%`) | $0.1841 | Verified `780d184`, `79425b2`, `47f4a96` intact (0 false alarms) |
| `encode/httpx` [#3926](https://github.com/encode/httpx/pull/3926) (`URL.copy_with` credentials) | `caution` (2) | **99.86%** | **$0.0398** | `b471f01` (2023, unescaped `@` in password) & `e6da325` (2019, `username=None` clearing) |
| `encode/httpx` [#3925](https://github.com/encode/httpx/pull/3925) (non-positive `chunk_size`) | `caution` (1) | **99.90%** | **$0.0199** | `10b60d4` (2021, `max(chunk_size, 1)` empty-content tolerance) |
| `urllib3/urllib3` [#5428](https://github.com/urllib3/urllib3/pull/5428) (rootless `Url` paths) | `caution` (1) | cold (`0%`) | $0.1486 | `cedab2b0` (**2015-04-30**, 11+ years back — `Url(path="foo")` `serialize -> parse` round-trip) |
| `urllib3/urllib3` [#5426](https://github.com/urllib3/urllib3/pull/5426) (`CERT_NONE` default certs) | `info` | **99.89%** | **$0.0177** | Verified `0d06f4e`, `42bacbc`, `1ebcbc2` (CVE-2019-11324) intact (0 false alarms) |
| `urllib3/urllib3` [#5424](https://github.com/urllib3/urllib3/pull/5424) (HTTPS proxy tunnel timeout) | `info` | **99.91%** | **$0.0193** | Noted `111e609` proxy-scoped error context |

Every cited commit hash was verified against the upstream Git history. On `urllib3 #5428`, Chesterton reached back **11 years** to commit `cedab2b0` (2015) and surfaced a genuine `Url(path="foo")` serialization round-trip edge case; on `httpx #3933` and `urllib3 #5426`, it verified six prior security fixes and stayed quiet (`info`).

---

## Quickstart & Keyless Verification

### Verify Everything Offline (Zero API Key)

```bash
uv sync --frozen --extra dev
make verify        # ruff format/check + 68 pytest unit tests
make replay        # SHA-256 verify & replay all 172 frozen benchmark receipts (< 1s)
make charts        # regenerate all 300 DPI charts directly from receipts/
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

Drop [`.github/workflows/chesterton-review.yml`](.github/workflows/chesterton-review.yml) into any repository and add `SUBQ_API_KEY` as a repository secret. Chesterton checks out full Git history (`fetch-depth: 0`), warms the base-branch prefix once, posts or updates a single consultative advisory PR comment (`ci_blocking: false`), and always exits cleanly.

---

## Repository Layout

- `src/chesterton/` — Savant 1.4 streaming client (with `flock` + 66s TPM pacer), Git corpus builder, `review` / `blame` / `lineage` engines, fair `128k` RAG (`Arm B`) & 8-turn tool-agent (`Arm C`) baselines, and CLI.
- `manifests/` — Pre-registered protocols (`PROTOCOL_SEALED.md`, `PROTOCOL_REVIEW_SEALED.md`) and anonymized benchmark manifests (no third-party repositories redistributed).
- `receipts/` — Immutable raw JSONL benchmark receipts, sealed ground-truth answers, and `SHA256SUMS.txt` for 100% keyless verification.
- `scripts/` — Keyless replay (`replay_all.py`), 300 DPI chart generator (`generate_charts.py`), PR comment formatter (`format_pr_comment.py`), and benchmark runners.
- `.github/workflows/` — Unit CI (`ci.yml`) and consultative PR review Action (`chesterton-review.yml`).

## License

MIT — see [`LICENSE`](LICENSE).
