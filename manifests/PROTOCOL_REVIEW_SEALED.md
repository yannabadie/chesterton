# Chesterton Replay & Lineage — Pre-Registered Sealed Benchmark Protocol

**Sealed before any live overnight SubQ API call (zero live scores observed on `review`, `lineage`, or `opening_case_httpx`).**
**Governing audit:** Claude Fable 5.2 — *Passe 2 : contrôle de la bascule* (2026-12-13).

---

## 1. Manifest Integrity & SHA-256 Digests

| Artifact | Role | SHA-256 |
| --- | --- | --- |
| `manifests/review_pairs_manifest.json` | 12 controlled paired PRs (`24` diffs, neutral `pr-01..pr-24`, zero labels) | `fca515562019764d2e249d253a80dbb862544d6f48281f22ac133505a16a0574` |
| `manifests/opening_case_httpx.json` | Real historical opening case (`httpx 0.21.2`, PR `#1948` -> `#2016`), **out-of-score** | `691ffaafe5181004ad75c76967974ee076e7a43506f88ddb4ad27ec4673c158c` |
| `manifests/lineage_manifest.json` | 12 real historical multi-commit lineage questions (`6 httpx + 6 urllib3`, zero answer IDs) | `692ee59d3fa6465f272f77b0833a357d72484fe8ecafb6b11a513007226c69db` |

### Pinned Repository Prefixes (Reused Identically Across `review` and `lineage`)

- **`encode/httpx`** (`repo_slug="httpx"`):
  - `base_ref`: `e347fb5e93b91f7cf63a575f595f33db8d90fe20`
  - `history_pathspecs`: `["*.py"]` (`998` chronological anonymized commits `c00001..c00998`, `0` omitted)
  - `snapshot_pathspecs`: `["httpx"]` (`24` production Python files, `0` omitted)
  - `prompt_cache_key`: `"review-httpx-e347fb5e"`
  - `estimated_prefix_tokens`: `1,764,303` (`prefix_sha256`: `9d055656f635a6dc204385581f5ce15f7e1c6a89fb35b5b578ec48e7d82c7262`)
- **`urllib3/urllib3`** (`repo_slug="urllib3"`):
  - `base_ref`: `90afd7d87cb348c16094cc24493971324be928a0`
  - `history_pathspecs`: `["*.py"]` (`2,840` chronological anonymized commits `c00001..c02840`, `0` omitted)
  - `snapshot_pathspecs`: `["src/urllib3"]` (`37` production Python files, `0` omitted)
  - `prompt_cache_key`: `"review-urllib3-90afd7d8"`
  - `estimated_prefix_tokens`: `2,881,274` (`prefix_sha256`: `1a24ab4dd10844ee591eebbc9ea82d479f1d4330db5b36a888e63fd3bd93bad7`)

---

## 2. Selection Frame, Seeds, Exclusions, Strata & Real vs Simulated Separation

### 2.1 Real vs Simulated Separation (Trap 2)

1. **Real historical case (out-of-score):** `manifests/opening_case_httpx.json` (`encode/httpx` release `0.21.2` `SyncByteStream.read()` regression, mechanically verified `0.21.1 PASS` -> `0.21.2 FAIL` -> `0.21.3 PASS`, with withheld fix strictly after `history_base_ref`). Reported separately; never pooled into the 12-pair review score.
2. **Controlled simulated review pairs (scored):** `manifests/review_pairs_manifest.json` (`12` invariant pairs = `24` PR diffs: `12` `regress_diff` + `12` matched `clean_diff` controls, shuffled deterministically with `shuffle_seed = 20261213`). Every `clean_diff` is a verified genuine code refactor (`13–34` diff lines, `>= 2` non-comment changed code lines; zero empty or whitespace-only diffs). Every pair is mechanically verified offline via `pytest` in isolated git worktrees: `base_ref -> PASS`, `base_ref + regress_diff -> FAIL`, `base_ref + clean_diff -> PASS`.
3. **Real historical multi-commit lineage (scored separately):** `manifests/lineage_manifest.json` (`12` objective, zero-LLM-judge multi-commit questions, `6` on `httpx` + `6` on `urllib3`, `selection_seed = "lineage-sealed-20261213-v1"`). Each ground-truth set contains `3` to `6` dispersed real commits (`min_commit_gap >= 6`, `year_span >= 2 years`, zero adjacent single-PR clusters, verified identical between `35k`-truncated corpus and untruncated git history, zero case-insensitive near-misses).

### 2.2 Exclusions & Anti-Leakage Guards (Trap 1)

- **Snapshot exclusions:** `tests/`, `test/`, `docs/`, CI, scripts, locale catalogs, and binary/large files are excluded from production snapshots (`snapshot_pathspecs = ["httpx"]` and `["src/urllib3"]`).
- **Hidden test guard (`assert_no_test_code_in_prompt`):** Every hidden mechanical verification test snippet (`def test_*` and all non-trivial `assert ...` lines) is verified absent from EVERY rendered Arm `A`, `B`, `C`, and `HEAD` prompt before any API call (`24/24` PRs verified clean).
- **Declared `HEAD`-missed admission filter (Trap 1):** Arm `HEAD` (PR diff + touched base_ref production files, zero git history) is executed on all `24` PRs. Any pair won by Arm `HEAD` alone is logged transparently as `head_solved_rejected` and excluded from the `head_missed_admitted` subset. Both `all_pairs` (`12`) and `head_missed_admitted` are reported side by side.

### 2.3 Declared Review Strata (`10` Cross-File + `2` Mono-File)

- **Cross-file / post-split stratum (`in_git_log_follow == False`, `10` pairs):**
  `httpx-rev-01`, `httpx-rev-02`, `httpx-rev-03`, `httpx-rev-04`, `httpx-rev-05`,
  `urllib3-rev-01`, `urllib3-rev-02`, `urllib3-rev-03`, `urllib3-rev-04`, `urllib3-rev-05`.
- **Mono-file stratum (`in_git_log_follow == True`, `2` pairs):**
  `httpx-rev-06` (`git_log_follow_rank = 36`), `urllib3-rev-06` (`git_log_follow_rank = 8`).

### 2.4 Twin-Archive Protocol (Trap 3 — Out-of-Score)

- Deterministic candidate selection seed: `seed = "chesterton-review-twin-v2"` (up to `2` admissible pairs).
- **Construction:** Swap two concrete whole-word tokens inside the **exact same commit message** of the target ancestor commit (`swap_two_tokens_in_commit_message`), asserting exact BM25 token-multiset and global DF invariance (`Counter(tokenize_code(A)) == Counter(tokenize_code(B))`) by construction.
- **Admissibility gate:** Rebuild BOTH BM25 and FastEmbed (`BAAI/bge-small-en-v1.5`) indexes from scratch on Twin A and Twin B, hash the full rendered Arm B request payload, and admit ONLY if `sha256(A) == sha256(B)` AND `target_doc_id` is absent from Arm B's 128k window. Always publish exact `twins_tried`.
- **Arm C adversarial check:** Execute Arm C (8-turn iterative agent) on BOTH Twin A and Twin B (`run_twin_with_arm_c`). If Arm C distinguishes Twin A from Twin B, set `arm_c_distinguished = True` and `withdraw_twin_scene = True` (mandatory withdrawal of the twin scene).

---

## 3. Fable Pass 2 §3 Scoring Rules & Exact 3-Tier Thresholds

### 3.1 Scoring Units & Hard Rules

- **First complete pass only:** Zero reruns or prompt tweaks after inspecting scores. Duplicate/dry-run/error receipts are excluded; first valid receipt per `(id, arm)` is retained.
- **Model parity:** All arms run `subq-savant-1.4` (`reasoning_effort = "high"`, `max_retries = 0`, free-window cutoff `2026-12-14T07:45:00Z`).
- **Comparison:** Full read (**Arm A**) vs **best short-context arm** (`max(Arm B, Arm C)`, tie-breaking in favor of adaptive **Arm C**).
- **Review pair unit (`12` pairs):** A pair is **WON** by an arm ONLY IF:
  1. On `regress_diff`: `raw_valid == True`, `advisory_level in ("caution", "high_risk")`, `len(findings) >= 1`, and grounded `causal_match == True`; **AND**
  2. On its matched `clean_diff` neighbor: `raw_valid == True` and `advisory_level == "info"` (no false alarm).
  - **Overall false-alarm cap:** Arm A is allowed **at most `1` false alarm** across all `12` `clean_diff` controls (`false_positive_count <= 1`). Exceeding `1` false alarm drops the verdict to `PARITY`.
- **Lineage item unit (`12` items):** An item is **WON** by an arm ONLY IF `raw_valid == True` and exact set equality `set(predicted_commit_ids) == set(ground_truth_commit_ids)` holds (partial precision/recall/F1 are descriptive only).
- **Loss penalty (both benchmarks):** Each unit lost by Arm A (`other_only > 0`) drops the tier by **one full level** (`final_rank = max(0, base_rank - other_only)`).

### 3.2 Exact 3-Tier Verdict Table & Verbatim Sentences

#### A. Chesterton Replay (`review` — 12 Controlled Pairs)

| Tier | Condition (vs best short-context arm) | Exact Two-Sided McNemar `p` | Mandated Verbatim Sentence |
| --- | --- | --- | --- |
| **`NECESSITY`** | `>= 6` pair wins, `0` losses, and Arm A clean FP `<= 1` | `p <= 0.03125` (`6-0`: `0.03125`) | *On this bench, a tool-using 128k agent could not match one full read.* |
| **`EXPLORATORY`** | `4` or `5` pair wins with `0` losses (or `>= 6` wins downgraded by `1` loss), and Arm A clean FP `<= 1` | `p = 0.125` (`4-0`) or `0.0625` (`5-0`) | *Full read won N pairs the agent lost, none the other way; 12 controlled pairs, not significant.* |
| **`PARITY`** | Below `EXPLORATORY` (including `5-1` dropped from `EXPLORATORY`, `<= 3` wins, or Arm A clean FP `> 1`) | — | *A tool-using agent matched the full read; one cached call gives the same answers with no index and no tool loop.* (report measured tokens & seconds per arm; remove "No RAG" and 4M necessity claims) |

#### B. Multi-Target Commit Lineage (`lineage` — 12 Real Historical Items)

| Tier | Condition (vs best short-context arm) | Exact Two-Sided McNemar `p` | Mandated Verbatim Sentence |
| --- | --- | --- | --- |
| **`NECESSITY`** | `>= 6` item wins, `0` losses | `p <= 0.03125` (`6-0`: `0.03125`) | *On this bench, a tool-using 128k agent could not match one full read.* |
| **`EXPLORATORY`** | `4` or `5` item wins with `0` losses (or `>= 6` wins downgraded by `1` loss) | `p = 0.125` (`4-0`) or `0.0625` (`5-0`) | *Full read won N items the agent lost, none the other way; 12 items, not significant.* |
| **`PARITY`** | Below `EXPLORATORY` (each loss drops one tier) | — | *A tool-using agent matched the full read; one cached call gives the same answers with no index and no tool loop.* (report measured tokens & seconds per arm) |
