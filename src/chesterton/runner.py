"""Crash-resilient benchmark runner and 100% keyless score replayer."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .baselines import (
    DEFAULT_ARM_C_MAX_TURNS,
    DEFAULT_FULL_CONTEXT_MAX_TOKENS,
    DEFAULT_SHORT_CONTEXT_BUDGET,
    ArmRunResult,
    run_arm_commits_only,
    run_arm_full_context,
    run_arm_git_follow_hybrid_128k,
    run_arm_head_only,
    run_arm_iterative_128k,
)
from .corpus import CorpusDocument, load_git_history, load_snapshot_at_ref
from .retrieval import EmbeddingBackend, FastEmbedBackend, TfidfDenseBackend
from .savant_client import (
    FREE_PREVIEW_CUTOFF_UTC,
    PaidCallBlockedError,
    ReasoningEffort,
    SavantClient,
    _enforce_free_window_guard,
)

VALID_ARMS: tuple[str, ...] = ("A", "B", "C", "A_prime", "HEAD")
HARD_STRATUM_RRF_THRESHOLD = 10
DESCRIPTIVE_STRATUM_RRF_THRESHOLD = 50


def compute_config_fingerprint(
    *,
    model: str,
    reasoning_effort: str,
    retriever_backend: str,
    max_window_tokens: int,
    short_context_budget: int,
    arm_c_max_turns: int,
    use_response_format: bool,
    subset: str,
) -> str:
    """Compute deterministic config fingerprint to isolate receipts across benchmark configs."""
    payload = {
        "arm_c_max_turns": arm_c_max_turns,
        "max_window_tokens": max_window_tokens,
        "model": model,
        "reasoning_effort": reasoning_effort,
        "retriever_backend": retriever_backend,
        "short_context_budget": short_context_budget,
        "subset": subset,
        "use_response_format": use_response_format,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def load_pairs_manifest(
    manifest_path: str | Path,
    *,
    subset: str = "full",
) -> list[dict[str, Any]]:
    """Load benchmark pairs from `pairs_manifest.json` and filter by subset."""
    raw = json.loads(Path(manifest_path).read_text(encoding="utf-8"))

    subset_ids: set[str] | None = None
    if isinstance(raw, list):
        pairs: list[dict[str, Any]] = [p for p in raw if isinstance(p, dict)]
    elif isinstance(raw, dict):
        raw_pairs = raw.get("pairs") or raw.get("items") or []
        pairs = [p for p in raw_pairs if isinstance(p, dict)]
        subsets = raw.get("subsets")
        if isinstance(subsets, dict) and subset in subsets and isinstance(subsets[subset], list):
            subset_ids = {str(x) for x in subsets[subset]}
    else:
        raise ValueError(f"Unsupported manifest structure in {manifest_path}")

    if subset == "full":
        return pairs

    if subset_ids is not None:
        return [p for p in pairs if _pair_id(p) in subset_ids]

    filtered: list[dict[str, Any]] = []
    for p in pairs:
        if p.get(subset) is True:
            filtered.append(p)
        elif str(p.get("subset", "")).strip() == subset:
            filtered.append(p)
        elif str(p.get("split", "")).strip() == subset:
            filtered.append(p)
        elif isinstance(p.get("tags"), list) and subset in p["tags"]:
            filtered.append(p)
    return filtered


def load_sealed_answers(sealed_answers_path: str | Path) -> dict[str, dict[str, Any]]:
    """Load sealed ground-truth answers keyed by `pair_id`."""
    raw = json.loads(Path(sealed_answers_path).read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        if "answers" in raw and isinstance(raw["answers"], dict):
            return {str(k): dict(v) for k, v in raw["answers"].items() if isinstance(v, dict)}
        if "answers" in raw and isinstance(raw["answers"], list):
            return {
                _pair_id(item): dict(item)
                for item in raw["answers"]
                if isinstance(item, dict) and _pair_id(item)
            }
        return {str(k): dict(v) for k, v in raw.items() if isinstance(v, dict)}
    if isinstance(raw, list):
        return {
            _pair_id(item): dict(item) for item in raw if isinstance(item, dict) and _pair_id(item)
        }
    raise ValueError(f"Unsupported sealed answers structure in {sealed_answers_path}")


def _pair_id(pair: dict[str, Any]) -> str:
    return str(pair.get("pair_id") or pair.get("id") or "").strip()


def _pair_bug_report(pair: dict[str, Any]) -> str:
    for key in (
        "bug_report_scrubbed",
        "bug_report",
        "problem_statement",
        "prompt",
        "issue_text",
        "description",
    ):
        val = pair.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _build_exact_sha_map(
    repo_path: Path,
    rev_range: str,
    commits: list[CorpusDocument],
    pathspecs: list[str] | None = None,
) -> dict[str, str]:
    """Map exact git SHAs in `rev_range` (filtered by `pathspecs`) to anonymized doc_ids."""
    if not commits:
        return {}
    cmd = ["git", "-C", str(repo_path), "rev-list", f"--max-count={len(commits)}", rev_range]
    if pathspecs:
        cmd.append("--")
        cmd.extend(pathspecs)
    try:
        out = subprocess.check_output(cmd, text=True, errors="replace", stderr=subprocess.DEVNULL)
    except (subprocess.CalledProcessError, OSError):
        return {}
    shas = [ln.strip() for ln in out.splitlines() if ln.strip()]
    shas.reverse()  # oldest-first, matching load_git_history
    mapping: dict[str, str] = {}
    for sha, doc in zip(shas, commits, strict=False):
        mapping[sha] = doc.doc_id
        if len(sha) >= 12:
            mapping[sha[:12]] = doc.doc_id
    return mapping


def _load_pair_corpus(
    pair: dict[str, Any],
    *,
    repos_root: str | Path | None = None,
    max_window_tokens: int = DEFAULT_FULL_CONTEXT_MAX_TOKENS,
) -> tuple[list[CorpusDocument], list[CorpusDocument], Path | None, str, dict[str, str] | None]:
    """Load commit window and pre-fix snapshot for a benchmark pair.

    Enforces strict anti-leakage chronology guard:
    - `pair["snapshot_ref"]` MUST be non-empty.
    - `pair["rev_range"]` MUST end with `".." + snapshot_ref`.
    """
    pid = _pair_id(pair)
    snapshot_ref = str(pair.get("snapshot_ref") or "").strip()
    if not snapshot_ref:
        raise ValueError(f"Pair {pid!r} missing required non-empty `snapshot_ref`.")

    rev_range = str(pair.get("rev_range") or "").strip()
    if not rev_range or not rev_range.endswith(".." + snapshot_ref):
        raise ValueError(
            f"Pair {pid!r} violates anti-leakage chronology guard: "
            f"rev_range={rev_range!r} must end with '..' + snapshot_ref ({snapshot_ref!r})."
        )

    base_ref = snapshot_ref
    window_path = pair.get("window_path") or pair.get("corpus_path")

    repo_path: Path | None = None
    if pair.get("repo_path"):
        repo_path = Path(str(pair["repo_path"]))
    elif repos_root is not None:
        for repo_key in ("repo_slug", "repo"):
            val = pair.get(repo_key)
            if not val:
                continue
            for rel_name in (str(val), str(val).split("/")[-1]):
                candidate = Path(repos_root) / rel_name
                if candidate.exists():
                    repo_path = candidate
                    break
            if repo_path is not None:
                break

    if window_path:
        data = json.loads(Path(str(window_path)).read_text(encoding="utf-8"))
        commits = [
            CorpusDocument(
                doc_id=str(d["doc_id"]),
                kind=str(d.get("kind", "commit")),
                title=str(d.get("title", "")),
                content=str(d["content"]),
                metadata={str(k): str(v) for k, v in (d.get("metadata") or {}).items()},
            )
            for d in data.get("commits", [])
        ]
        snaps = [
            CorpusDocument(
                doc_id=str(d["doc_id"]),
                kind=str(d.get("kind", "file")),
                title=str(d.get("title", "")),
                content=str(d["content"]),
                metadata={str(k): str(v) for k, v in (d.get("metadata") or {}).items()},
            )
            for d in data.get("snapshot", [])
        ]
        sha_map = data.get("sha_to_doc_id")
        return commits, snaps, repo_path, base_ref, sha_map if isinstance(sha_map, dict) else None

    if repo_path is None:
        raise ValueError(
            f"Pair {_pair_id(pair)!r} has neither `window_path` nor resolvable `repo_path`."
        )

    pathspecs = pair.get("pathspecs") if isinstance(pair.get("pathspecs"), list) else None
    max_commit_chars = int(pair.get("max_commit_chars") or 35_000)

    if pair.get("rev_range"):
        # Deterministic reconstruction matching dataset.reconstruct_pair_corpus
        commits = load_git_history(
            repo_path,
            rev_range=rev_range,
            pathspecs=pathspecs,
            max_tokens=None,
            max_commit_chars=max_commit_chars,
            anonymize=True,
            scrub_messages=True,
        )
        snaps = load_snapshot_at_ref(repo_path, base_ref, pathspecs=pathspecs, scrub_comments=True)
        sha_map = _build_exact_sha_map(repo_path, rev_range, commits, pathspecs=pathspecs)
        return commits, snaps, repo_path, base_ref, sha_map

    window_budget = int(pair.get("max_window_tokens") or max_window_tokens)
    # Reserve up to 35% for snapshot and 65% for commits when loading dynamically
    commit_budget = int(window_budget * 0.65)
    snap_budget = int(window_budget * 0.35)

    commits = load_git_history(
        repo_path,
        rev_range=rev_range,
        pathspecs=pathspecs,
        max_tokens=commit_budget,
        max_commit_chars=max_commit_chars,
        anonymize=True,
        scrub_messages=True,
    )
    snaps = load_snapshot_at_ref(
        repo_path,
        base_ref,
        pathspecs=pathspecs,
        max_tokens=snap_budget,
        scrub_comments=True,
    )
    sha_map = _build_exact_sha_map(repo_path, rev_range, commits, pathspecs=pathspecs)
    return commits, snaps, repo_path, base_ref, sha_map


def _load_completed_keys(
    receipts_path: Path,
    *,
    expected_config_fingerprint: str | None = None,
) -> set[tuple[str, str]]:
    """Read existing JSONL receipts to resume cleanly after crashes while isolating configs."""
    completed: set[tuple[str, str]] = set()
    if not receipts_path.exists():
        return completed
    for line in receipts_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(rec, dict) or rec.get("dry_run") is True:
            continue
        rec_fp = rec.get("config_fingerprint")
        if (
            expected_config_fingerprint is not None
            and isinstance(rec_fp, str)
            and rec_fp
            and rec_fp != expected_config_fingerprint
        ):
            raise ValueError(
                f"Receipts file {receipts_path} contains config_fingerprint={rec_fp!r}, "
                f"which conflicts with current config_fingerprint={expected_config_fingerprint!r}. "
                "Use a fresh --run-id to isolate receipts across configurations."
            )
        if rec.get("error") is None:
            pid = str(rec.get("pair_id", "")).strip()
            arm = str(rec.get("arm", "")).strip()
            if pid and arm:
                completed.add((pid, arm))
    return completed


def _append_receipt(receipts_path: Path, receipt: dict[str, Any]) -> None:
    receipts_path.parent.mkdir(parents=True, exist_ok=True)
    with receipts_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(receipt, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


@dataclass(frozen=True)
class BenchmarkRunSummary:
    run_id: str
    receipts_path: Path
    subset: str
    arms: list[str]
    total_pairs: int
    executed_calls: int
    skipped_resumed: int
    errors: int
    stopped_by_cutoff: bool = False


def run_benchmark(
    client: SavantClient,
    *,
    manifest_path: str | Path,
    run_id: str,
    receipts_dir: str | Path = Path("artifacts/receipts"),
    sealed_answers_path: str | Path | None = None,
    subset: str = "full",
    arms: list[str] | None = None,
    repos_root: str | Path | None = None,
    reasoning_effort: ReasoningEffort = "high",
    embedder: EmbeddingBackend | None = None,
    allow_tfidf_test: bool = False,
    max_window_tokens: int = DEFAULT_FULL_CONTEXT_MAX_TOKENS,
    short_context_budget: int = DEFAULT_SHORT_CONTEXT_BUDGET,
    arm_c_max_turns: int = DEFAULT_ARM_C_MAX_TURNS,
    use_response_format: bool = True,
) -> BenchmarkRunSummary:
    """Execute selected benchmark arms over manifest pairs with crash-resilient JSONL receipts."""
    selected_arms = arms or ["A", "B", "C"]
    for a in selected_arms:
        if a not in VALID_ARMS:
            raise ValueError(f"Unknown arm {a!r}; expected one of {VALID_ARMS}")

    if embedder is not None:
        dense_backend: EmbeddingBackend = embedder
    elif allow_tfidf_test:
        dense_backend = TfidfDenseBackend()
    else:
        dense_backend = FastEmbedBackend()

    config_fp = compute_config_fingerprint(
        model=client.config.model,
        reasoning_effort=reasoning_effort,
        retriever_backend=dense_backend.name,
        max_window_tokens=max_window_tokens,
        short_context_budget=short_context_budget,
        arm_c_max_turns=arm_c_max_turns,
        use_response_format=use_response_format,
        subset=subset,
    )

    pairs = load_pairs_manifest(manifest_path, subset=subset)
    sealed: dict[str, dict[str, Any]] = (
        load_sealed_answers(sealed_answers_path)
        if sealed_answers_path is not None and Path(sealed_answers_path).exists()
        else {}
    )

    receipts_path = Path(receipts_dir) / f"{run_id}.jsonl"
    completed = _load_completed_keys(receipts_path, expected_config_fingerprint=config_fp)

    executed = 0
    skipped = 0
    errors = 0
    stopped_by_cutoff = False

    for pair in pairs:
        pid = _pair_id(pair)
        bug_report = _pair_bug_report(pair)
        if not pid or not bug_report:
            continue

        # Check if all requested arms for this pair are already completed
        pending_arms = [arm for arm in selected_arms if (pid, arm) not in completed]
        skipped += len(selected_arms) - len(pending_arms)
        if not pending_arms:
            continue

        commits, snaps, repo_path, base_ref, sha_map = _load_pair_corpus(
            pair, repos_root=repos_root, max_window_tokens=max_window_tokens
        )
        ans = sealed.get(pid, {})
        target_doc_id = str(ans.get("bad_doc_id", "")).strip() or None
        rrf_rank = pair.get("rrf_rank")
        if rrf_rank is None:
            rrf_rank = ans.get("rrf_rank")

        for arm in pending_arms:
            if not client._is_mock_openai:
                try:
                    _enforce_free_window_guard()
                except PaidCallBlockedError:
                    stopped_by_cutoff = True
                    raise

            cache_key = f"chesterton-{run_id}-{pid}-{arm}"
            ts = dt.datetime.now(dt.UTC).isoformat()

            try:
                arm_res: ArmRunResult
                if arm == "A":
                    arm_res = run_arm_full_context(
                        client,
                        bug_report=bug_report,
                        commit_docs=commits,
                        snapshot_docs=snaps,
                        cache_key=cache_key,
                        max_context_tokens=max_window_tokens,
                        reasoning_effort=reasoning_effort,
                        use_response_format=use_response_format,
                        target_doc_id=target_doc_id,
                    )
                elif arm == "A_prime":
                    arm_res = run_arm_commits_only(
                        client,
                        bug_report=bug_report,
                        commit_docs=commits,
                        cache_key=cache_key,
                        max_context_tokens=max_window_tokens,
                        reasoning_effort=reasoning_effort,
                        use_response_format=use_response_format,
                        target_doc_id=target_doc_id,
                    )
                elif arm == "B":
                    arm_res = run_arm_git_follow_hybrid_128k(
                        client,
                        bug_report=bug_report,
                        commit_docs=commits,
                        snapshot_docs=snaps,
                        repo_path=repo_path,
                        base_ref=base_ref,
                        sha_to_doc_id=sha_map,
                        token_budget=short_context_budget,
                        embedder=dense_backend,
                        cache_key=cache_key,
                        reasoning_effort=reasoning_effort,
                        use_response_format=use_response_format,
                        target_doc_id=target_doc_id,
                    )
                elif arm == "C":
                    arm_res = run_arm_iterative_128k(
                        client,
                        bug_report=bug_report,
                        commit_docs=commits,
                        snapshot_docs=snaps,
                        repo_path=repo_path,
                        base_ref=base_ref,
                        sha_to_doc_id=sha_map,
                        turn_token_budget=short_context_budget,
                        max_turns=arm_c_max_turns,
                        embedder=dense_backend,
                        cache_key=cache_key,
                        reasoning_effort=reasoning_effort,
                        target_doc_id=target_doc_id,
                    )
                elif arm == "HEAD":
                    arm_res = run_arm_head_only(
                        client,
                        bug_report=bug_report,
                        snapshot_docs=snaps,
                        token_budget=short_context_budget,
                        cache_key=cache_key,
                        reasoning_effort=reasoning_effort,
                        use_response_format=use_response_format,
                    )
                else:
                    raise ValueError(f"Unsupported arm: {arm!r}")

                receipt: dict[str, Any] = {
                    "run_id": run_id,
                    "timestamp_utc": ts,
                    "pair_id": pid,
                    "repo": pair.get("repo") or pair.get("repo_name") or "",
                    "subset": subset,
                    "rrf_rank": rrf_rank,
                    "retriever_backend": dense_backend.name,
                    "config_fingerprint": config_fp,
                    "free_cutoff_utc": FREE_PREVIEW_CUTOFF_UTC.isoformat(),
                    "error": None,
                    **arm_res.to_dict(),
                }
                _append_receipt(receipts_path, receipt)
                completed.add((pid, arm))
                executed += 1
            except PaidCallBlockedError:
                stopped_by_cutoff = True
                raise
            except Exception as exc:  # noqa: BLE001
                err_receipt = {
                    "run_id": run_id,
                    "timestamp_utc": ts,
                    "pair_id": pid,
                    "arm": arm,
                    "repo": pair.get("repo") or pair.get("repo_name") or "",
                    "subset": subset,
                    "rrf_rank": rrf_rank,
                    "retriever_backend": dense_backend.name,
                    "config_fingerprint": config_fp,
                    "error": f"{type(exc).__name__}: {exc}",
                }
                _append_receipt(receipts_path, err_receipt)
                errors += 1

    return BenchmarkRunSummary(
        run_id=run_id,
        receipts_path=receipts_path,
        subset=subset,
        arms=list(selected_arms),
        total_pairs=len(pairs),
        executed_calls=executed,
        skipped_resumed=skipped,
        errors=errors,
        stopped_by_cutoff=stopped_by_cutoff,
    )


def _extract_ranked_slots(receipt: dict[str, Any]) -> tuple[bool, str, list[str | None]]:
    """Return `(raw_valid, status, ranked_slots)` preserving raw slot positions.

    Invalid raw JSON (`raw_valid is False` or `parse_error is not None`) returns
    `(False, "invalid", [])` and scores 0 everywhere. Disallowed suspects
    (`valid_in_window is False`) stay as `None` at their original rank slot so
    rank #2 is never promoted to rank #1.
    """
    pred = receipt.get("prediction")
    if not isinstance(pred, dict):
        return False, "invalid", []
    if pred.get("raw_valid") is False or pred.get("parse_error") is not None:
        return False, "invalid", []
    status = str(pred.get("status", "out_of_window")).strip().lower()
    suspects = pred.get("suspects")
    if not isinstance(suspects, list):
        return False, "invalid", []
    slots: list[str | None] = []
    for item in suspects:
        if not isinstance(item, dict):
            slots.append(None)
            continue
        if item.get("valid_in_window") is False:
            slots.append(None)
            continue
        cid = str(item.get("commit_id") or "").strip()
        slots.append(cid or None)
    return True, status, slots


def _frozen_initial_rrf_rank(ans: dict[str, Any], rec: dict[str, Any]) -> int | None:
    """Resolve frozen initial RRF rank from sealed_answers (fallback to rrf_rank)."""
    for candidate in (
        ans.get("initial_rrf_rank"),
        ans.get("rrf_rank"),
        rec.get("initial_rrf_rank"),
        rec.get("rrf_rank"),
    ):
        if candidate is not None:
            try:
                return int(candidate)
            except (TypeError, ValueError):
                continue
    return None


def exact_mcnemar_two_sided_p(b_wins: int, c_wins: int) -> float:
    """Exact two-sided McNemar binomial p-value for discordant pairs `(b_wins, c_wins)`."""
    n = b_wins + c_wins
    if n <= 0:
        return 1.0
    k = min(b_wins, c_wins)
    tail = sum(math.comb(n, i) for i in range(0, k + 1))
    return min(1.0, (2.0 * tail) / (2**n))


def _paired_summary(
    pair_ids: list[str],
    x_hits: dict[str, bool],
    y_hits: dict[str, bool],
    *,
    x_label: str = "a",
    y_label: str = "c",
) -> dict[str, Any]:
    both_hit = 0
    x_only = 0
    y_only = 0
    both_miss = 0
    n_paired = 0
    for pid in pair_ids:
        if pid not in x_hits or pid not in y_hits:
            continue
        n_paired += 1
        hx = x_hits[pid]
        hy = y_hits[pid]
        if hx and hy:
            both_hit += 1
        elif hx and not hy:
            x_only += 1
        elif not hx and hy:
            y_only += 1
        else:
            both_miss += 1
    p_val = exact_mcnemar_two_sided_p(x_only, y_only)
    return {
        "n_paired": n_paired,
        "both_hit": both_hit,
        f"{x_label}_only": x_only,
        f"{y_label}_only": y_only,
        "both_miss": both_miss,
        f"delta_{x_label}_minus_{y_label}": x_only - y_only,
        "mcnemar_exact_p": round(p_val, 8),
    }


def _stratum_metrics(
    pair_ids: list[str],
    hit1_map: dict[str, bool],
    hit3_map: dict[str, bool],
) -> dict[str, Any]:
    n = len(pair_ids)
    h1 = sum(1 for pid in pair_ids if hit1_map.get(pid, False))
    h3 = sum(1 for pid in pair_ids if hit3_map.get(pid, False))
    return {
        "n": n,
        "rank1_hits": h1,
        "rank1_rate": round(h1 / n, 6) if n else 0.0,
        "rank3_hits": h3,
        "rank3_rate": round(h3 / n, 6) if n else 0.0,
    }


def _latency_summary(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"min": None, "median": None, "p90": None, "max": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "min": round(float(np.min(arr)), 4),
        "median": round(float(np.median(arr)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def replay_scores(
    receipts_path: str | Path,
    sealed_answers_path: str | Path,
    *,
    hard_stratum_threshold: int = HARD_STRATUM_RRF_THRESHOLD,
    config_fingerprint: str | None = None,
    expected_pair_ids: set[str] | None = None,
    expected_arms: list[str] | None = None,
) -> dict[str, Any]:
    """100% keyless deterministic score replay from raw JSONL receipts + sealed answers.

    Audit guarantees:
    - Excludes dry-run and error receipts.
    - Retains the FIRST complete receipt per `(pair_id, arm)` via `setdefault` (never overwrites).
    - Isolates receipts by `config_fingerprint`; mixed configs suspend G2.
    - Requires identical pair sets across compared arms; missing calls suspend G2 with exact list.
    - Scores invalid raw JSON as 0 everywhere and preserves raw suspect slot positions.
    - Stratifies by frozen `initial_rrf_rank > hard_stratum_threshold` (default 10), descriptive
      `> 50`, `pilot_g1` (12), and `non_pilot` (48), with paired wins/losses & exact McNemar p.
    """
    sealed = load_sealed_answers(sealed_answers_path)

    first_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    error_counts: dict[str, int] = {}
    duplicate_receipts_ignored = 0
    dry_run_receipts_ignored = 0
    config_fingerprints: set[str] = set()
    retriever_backends: set[str] = set()
    observed_subsets: set[str] = set()

    for line in Path(receipts_path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        if not isinstance(rec, dict):
            continue
        if rec.get("dry_run") is True:
            dry_run_receipts_ignored += 1
            continue
        if config_fingerprint is not None and rec.get("config_fingerprint") != config_fingerprint:
            continue
        pid = str(rec.get("pair_id", "")).strip()
        arm = str(rec.get("arm", "")).strip()
        if not pid or not arm:
            continue
        if rec.get("error") is not None:
            error_counts[arm] = error_counts.get(arm, 0) + 1
            continue
        key = (pid, arm)
        if key in first_by_key:
            duplicate_receipts_ignored += 1
            continue
        first_by_key.setdefault(key, rec)
        fp = str(rec.get("config_fingerprint") or "").strip()
        if fp:
            config_fingerprints.add(fp)
        rb = str(rec.get("retriever_backend") or "").strip()
        if rb:
            retriever_backends.add(rb)
        sub = str(rec.get("subset") or "").strip()
        if sub:
            observed_subsets.add(sub)

    by_arm_records: dict[str, list[dict[str, Any]]] = {}
    for (_pid, arm), rec in sorted(first_by_key.items()):
        by_arm_records.setdefault(arm, []).append(rec)

    arms_report: dict[str, Any] = {}
    pair_breakdown: dict[str, dict[str, Any]] = {}
    arm_hit1_by_pair: dict[str, dict[str, bool]] = {}
    arm_hit3_by_pair: dict[str, dict[str, bool]] = {}
    arm_pair_sets: dict[str, set[str]] = {}
    pair_meta: dict[str, dict[str, Any]] = {}

    for arm, records in sorted(by_arm_records.items()):
        n_scored = 0
        rank1_hits = 0
        rank3_hits = 0
        rank5_hits = 0
        invalid_json_count = 0
        hard_n = 0
        hard_rank1 = 0
        hard_rank3 = 0
        desc50_n = 0
        desc50_rank1 = 0
        desc50_rank3 = 0
        bad_in_ctx_known = 0
        bad_in_ctx_hits = 0
        bad_seen_tools_known = 0
        bad_seen_tools_hits = 0
        tool_counts: list[int] = []
        latencies: list[float] = []
        prompt_tokens_total = 0
        cached_tokens_total = 0
        completion_tokens_total = 0
        cost_total = 0.0

        hit1_map: dict[str, bool] = {}
        hit3_map: dict[str, bool] = {}
        scored_pids: list[str] = []
        pilot_pids: list[str] = []
        non_pilot_pids: list[str] = []
        hard_pids: list[str] = []
        desc50_pids: list[str] = []

        for rec in records:
            pid = str(rec["pair_id"])
            ans = sealed.get(pid)
            if ans is None:
                continue
            bad_doc_id = str(ans.get("bad_doc_id", "")).strip()
            if not bad_doc_id:
                continue

            n_scored += 1
            scored_pids.append(pid)
            raw_valid, status, ranked_slots = _extract_ranked_slots(rec)
            if not raw_valid:
                invalid_json_count += 1

            rank: int | None = None
            if raw_valid and status == "found":
                for idx, cid in enumerate(ranked_slots, start=1):
                    if cid is not None and cid == bad_doc_id:
                        rank = idx
                        break

            hit1 = raw_valid and rank == 1
            hit3 = raw_valid and rank is not None and rank <= 3
            hit5 = raw_valid and rank is not None and rank <= 5
            hit1_map[pid] = hit1
            hit3_map[pid] = hit3
            if hit1:
                rank1_hits += 1
            if hit3:
                rank3_hits += 1
            if hit5:
                rank5_hits += 1

            rrf_rank = _frozen_initial_rrf_rank(ans, rec)
            is_hard = rrf_rank is not None and rrf_rank > hard_stratum_threshold
            is_desc50 = rrf_rank is not None and rrf_rank > DESCRIPTIVE_STRATUM_RRF_THRESHOLD
            is_pilot = (
                bool(ans["pilot_g1"])
                if "pilot_g1" in ans
                else (str(rec.get("subset", "")).strip() == "pilot_g1")
            )

            pair_meta[pid] = {
                "initial_rrf_rank": rrf_rank,
                "is_hard": is_hard,
                "is_desc50": is_desc50,
                "pilot_g1": is_pilot,
            }

            if is_pilot:
                pilot_pids.append(pid)
            else:
                non_pilot_pids.append(pid)

            if is_hard:
                hard_n += 1
                hard_pids.append(pid)
                if hit1:
                    hard_rank1 += 1
                if hit3:
                    hard_rank3 += 1

            if is_desc50:
                desc50_n += 1
                desc50_pids.append(pid)
                if hit1:
                    desc50_rank1 += 1
                if hit3:
                    desc50_rank3 += 1

            bad_in_ctx = rec.get("bad_in_retrieved_context")
            if bad_in_ctx is None and isinstance(rec.get("retrieved_doc_ids"), list):
                bad_in_ctx = bad_doc_id in rec["retrieved_doc_ids"]
            if isinstance(bad_in_ctx, bool):
                bad_in_ctx_known += 1
                if bad_in_ctx:
                    bad_in_ctx_hits += 1

            bad_seen = rec.get("bad_seen_in_tools")
            if isinstance(bad_seen, bool):
                bad_seen_tools_known += 1
                if bad_seen:
                    bad_seen_tools_hits += 1

            if "tool_call_count" in rec and rec["tool_call_count"] is not None:
                tool_counts.append(int(rec["tool_call_count"]))
            elif isinstance(rec.get("tool_calls"), list):
                tool_counts.append(len(rec["tool_calls"]))

            if rec.get("total_s") is not None:
                latencies.append(float(rec["total_s"]))

            prompt_tokens_total += int(rec.get("prompt_tokens") or 0)
            cached_tokens_total += int(rec.get("cached_tokens") or 0)
            completion_tokens_total += int(rec.get("completion_tokens") or 0)
            cost_total += float(rec.get("estimated_cost_usd") or 0.0)

            pair_breakdown.setdefault(pid, {})[arm] = {
                "bad_doc_id": bad_doc_id,
                "raw_valid": raw_valid,
                "status": status,
                "top_commit_id": ranked_slots[0] if ranked_slots else None,
                "rank": rank,
                "hit_at_1": hit1,
                "hit_at_3": hit3,
                "initial_rrf_rank": rrf_rank,
                "is_hard_stratum": is_hard,
                "is_descriptive_gt50": is_desc50,
                "pilot_g1": is_pilot,
                "bad_in_retrieved_context": bad_in_ctx,
            }

        arm_hit1_by_pair[arm] = hit1_map
        arm_hit3_by_pair[arm] = hit3_map
        arm_pair_sets[arm] = set(scored_pids)

        arms_report[arm] = {
            "n_pairs": n_scored,
            "n_errors": error_counts.get(arm, 0),
            "invalid_json_count": invalid_json_count,
            "rank1_hits": rank1_hits,
            "rank1_rate": round(rank1_hits / n_scored, 6) if n_scored else 0.0,
            "rank3_hits": rank3_hits,
            "rank3_rate": round(rank3_hits / n_scored, 6) if n_scored else 0.0,
            "rank5_hits": rank5_hits,
            "rank5_rate": round(rank5_hits / n_scored, 6) if n_scored else 0.0,
            "hard_stratum_threshold": hard_stratum_threshold,
            "hard_stratum_n": hard_n,
            "hard_stratum_rank1_hits": hard_rank1,
            "hard_stratum_rank1_rate": round(hard_rank1 / hard_n, 6) if hard_n else 0.0,
            "hard_stratum_rank3_hits": hard_rank3,
            "hard_stratum_rank3_rate": round(hard_rank3 / hard_n, 6) if hard_n else 0.0,
            "descriptive_gt50_n": desc50_n,
            "descriptive_gt50_rank1_hits": desc50_rank1,
            "descriptive_gt50_rank1_rate": round(desc50_rank1 / desc50_n, 6) if desc50_n else 0.0,
            "descriptive_gt50_rank3_hits": desc50_rank3,
            "descriptive_gt50_rank3_rate": round(desc50_rank3 / desc50_n, 6) if desc50_n else 0.0,
            "strata": {
                "all": _stratum_metrics(scored_pids, hit1_map, hit3_map),
                "pilot_g1": _stratum_metrics(pilot_pids, hit1_map, hit3_map),
                "non_pilot": _stratum_metrics(non_pilot_pids, hit1_map, hit3_map),
                f"hard_gt_{hard_stratum_threshold}": _stratum_metrics(
                    hard_pids, hit1_map, hit3_map
                ),
                "descriptive_gt_50": _stratum_metrics(desc50_pids, hit1_map, hit3_map),
            },
            "bad_in_context_count": bad_in_ctx_hits,
            "bad_in_context_rate": (
                round(bad_in_ctx_hits / bad_in_ctx_known, 6) if bad_in_ctx_known else None
            ),
            "bad_seen_in_tools_count": bad_seen_tools_hits,
            "bad_seen_in_tools_rate": (
                round(bad_seen_tools_hits / bad_seen_tools_known, 6)
                if bad_seen_tools_known
                else None
            ),
            "tool_calls_total": sum(tool_counts),
            "tool_calls_mean": (
                round(sum(tool_counts) / len(tool_counts), 4) if tool_counts else 0.0
            ),
            "tool_calls_median": (round(float(np.median(tool_counts)), 4) if tool_counts else 0.0),
            "latency_s": _latency_summary(latencies),
            "prompt_tokens_total": prompt_tokens_total,
            "cached_tokens_total": cached_tokens_total,
            "completion_tokens_total": completion_tokens_total,
            "cache_hit_rate": (
                round(cached_tokens_total / prompt_tokens_total, 6)
                if prompt_tokens_total > 0
                else 0.0
            ),
            "estimated_cost_usd_total": round(cost_total, 6),
            "estimated_cost_usd_mean": (round(cost_total / n_scored, 6) if n_scored else 0.0),
        }

    # Determine expected pair set & verify completeness / identical pair sets across arms
    if expected_pair_ids is not None:
        target_pairs = set(expected_pair_ids)
    elif observed_subsets == {"pilot_g1"} and any(
        ans.get("pilot_g1") is True for ans in sealed.values()
    ):
        target_pairs = {pid for pid, ans in sealed.items() if ans.get("pilot_g1") is True}
    else:
        target_pairs = set(sealed.keys())

    observed_arms = sorted(arm_pair_sets.keys())
    check_arms = sorted(set(observed_arms) | set(expected_arms or []))
    if not check_arms:
        check_arms = ["A", "C"]

    missing_calls: list[dict[str, str]] = [
        {"pair_id": pid, "arm": arm}
        for arm in check_arms
        for pid in sorted(target_pairs)
        if pid not in arm_pair_sets.get(arm, set())
    ]
    pair_sets_identical = len({frozenset(s) for s in arm_pair_sets.values()}) <= 1

    # Paired comparisons (A vs C, plus A vs B if present)
    all_pids_sorted = sorted(pair_meta.keys())
    hard_pids_sorted = [pid for pid in all_pids_sorted if pair_meta[pid]["is_hard"]]
    desc50_pids_sorted = [pid for pid in all_pids_sorted if pair_meta[pid]["is_desc50"]]
    pilot_pids_sorted = [pid for pid in all_pids_sorted if pair_meta[pid]["pilot_g1"]]
    non_pilot_pids_sorted = [pid for pid in all_pids_sorted if not pair_meta[pid]["pilot_g1"]]

    paired_comparisons: dict[str, Any] = {}
    if "A" in arm_hit1_by_pair and "C" in arm_hit1_by_pair:
        paired_comparisons["A_vs_C"] = {
            "all": _paired_summary(
                all_pids_sorted,
                arm_hit1_by_pair["A"],
                arm_hit1_by_pair["C"],
                x_label="A",
                y_label="C",
            ),
            f"hard_gt_{hard_stratum_threshold}": _paired_summary(
                hard_pids_sorted,
                arm_hit1_by_pair["A"],
                arm_hit1_by_pair["C"],
                x_label="A",
                y_label="C",
            ),
            "descriptive_gt_50": _paired_summary(
                desc50_pids_sorted,
                arm_hit1_by_pair["A"],
                arm_hit1_by_pair["C"],
                x_label="A",
                y_label="C",
            ),
            "pilot_g1": _paired_summary(
                pilot_pids_sorted,
                arm_hit1_by_pair["A"],
                arm_hit1_by_pair["C"],
                x_label="A",
                y_label="C",
            ),
            "non_pilot": _paired_summary(
                non_pilot_pids_sorted,
                arm_hit1_by_pair["A"],
                arm_hit1_by_pair["C"],
                x_label="A",
                y_label="C",
            ),
        }
    if "A" in arm_hit1_by_pair and "B" in arm_hit1_by_pair:
        paired_comparisons["A_vs_B"] = {
            "all": _paired_summary(
                all_pids_sorted,
                arm_hit1_by_pair["A"],
                arm_hit1_by_pair["B"],
                x_label="A",
                y_label="B",
            ),
            f"hard_gt_{hard_stratum_threshold}": _paired_summary(
                hard_pids_sorted,
                arm_hit1_by_pair["A"],
                arm_hit1_by_pair["B"],
                x_label="A",
                y_label="B",
            ),
        }

    # Explicit G2 verdict (editorial: A >= 21/60 AND (A - C >= 6 on 60 OR A - C >= 3 on 15))
    a_rep = arms_report.get("A")
    c_rep = arms_report.get("C")
    a_hits = int(a_rep["rank1_hits"]) if a_rep else None
    c_hits = int(c_rep["rank1_hits"]) if c_rep else None
    a_hard_hits = int(a_rep["hard_stratum_rank1_hits"]) if a_rep else None
    c_hard_hits = int(c_rep["hard_stratum_rank1_hits"]) if c_rep else None
    delta_all = (a_hits - c_hits) if (a_hits is not None and c_hits is not None) else None
    delta_hard = (
        (a_hard_hits - c_hard_hits)
        if (a_hard_hits is not None and c_hard_hits is not None)
        else None
    )

    if len(config_fingerprints) > 1:
        g2_status = "SUSPENDED_MIXED_CONFIG"
    elif (
        missing_calls
        or not pair_sets_identical
        or a_rep is None
        or c_rep is None
        or len(target_pairs) == 0
    ):
        g2_status = "SUSPENDED_INCOMPLETE"
    else:
        assert a_hits is not None and delta_all is not None and delta_hard is not None
        g2_passed = (a_hits >= 21) and ((delta_all >= 6) or (delta_hard >= 3))
        g2_status = "PASS" if g2_passed else "FAIL"

    g2_block: dict[str, Any] = {
        "status": g2_status,
        "editorial_thresholds_note": (
            "Editorial thresholds (not statistical significance): "
            "A >= 21/60 AND (A - C >= 6 on 60 OR A - C >= 3 on hard stratum > 10). "
            "Twins and dry-runs excluded; pilot pairs counted once."
        ),
        "hard_stratum_threshold": hard_stratum_threshold,
        "expected_pair_count": len(target_pairs),
        "pair_sets_identical": pair_sets_identical,
        "missing_calls": missing_calls,
        "config_fingerprints": sorted(config_fingerprints),
        "retriever_backends": sorted(retriever_backends),
        "duplicate_receipts_ignored": duplicate_receipts_ignored,
        "dry_run_receipts_ignored": dry_run_receipts_ignored,
        "a_rank1_hits": a_hits,
        "c_rank1_hits": c_hits,
        "delta_a_minus_c_all": delta_all,
        "a_hard_rank1_hits": a_hard_hits,
        "c_hard_rank1_hits": c_hard_hits,
        "delta_a_minus_c_hard": delta_hard,
        "paired_a_vs_c": paired_comparisons.get("A_vs_C", {}).get("all"),
        "paired_a_vs_c_hard": paired_comparisons.get("A_vs_C", {}).get(
            f"hard_gt_{hard_stratum_threshold}"
        ),
    }

    return {
        "receipts_path": str(receipts_path),
        "sealed_answers_path": str(sealed_answers_path),
        "hard_stratum_threshold": hard_stratum_threshold,
        "g2_status": g2_status,
        "g2": g2_block,
        "paired": paired_comparisons,
        "arms": arms_report,
        "by_pair": pair_breakdown,
    }
