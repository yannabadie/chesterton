"""Crash-resilient benchmark runner and 100% keyless score replayer."""

from __future__ import annotations

import datetime as dt
import json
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
from .retrieval import EmbeddingBackend, TfidfDenseBackend
from .savant_client import (
    FREE_PREVIEW_CUTOFF_UTC,
    PaidCallBlockedError,
    ReasoningEffort,
    SavantClient,
    _enforce_free_window_guard,
)

VALID_ARMS: tuple[str, ...] = ("A", "B", "C", "A_prime", "HEAD")
HARD_STRATUM_RRF_THRESHOLD = 50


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
    """Load commit window and pre-fix snapshot for a benchmark pair."""
    window_path = pair.get("window_path") or pair.get("corpus_path")
    base_ref = str(
        pair.get("snapshot_ref") or pair.get("parent_ref") or pair.get("base_ref") or ""
    ).strip()
    if not base_ref and pair.get("fix_sha"):
        base_ref = f"{pair['fix_sha']}~1"
    if not base_ref:
        base_ref = "HEAD"

    rev_range = str(pair.get("rev_range") or "").strip() or base_ref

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
        snaps = load_snapshot_at_ref(repo_path, base_ref, pathspecs=pathspecs)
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
    )
    sha_map = _build_exact_sha_map(repo_path, rev_range, commits, pathspecs=pathspecs)
    return commits, snaps, repo_path, base_ref, sha_map


def _load_completed_keys(receipts_path: Path) -> set[tuple[str, str]]:
    """Read existing JSONL receipts to resume cleanly after crashes."""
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
        if isinstance(rec, dict) and rec.get("error") is None:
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

    pairs = load_pairs_manifest(manifest_path, subset=subset)
    sealed: dict[str, dict[str, Any]] = (
        load_sealed_answers(sealed_answers_path)
        if sealed_answers_path is not None and Path(sealed_answers_path).exists()
        else {}
    )

    receipts_path = Path(receipts_dir) / f"{run_id}.jsonl"
    completed = _load_completed_keys(receipts_path)

    executed = 0
    skipped = 0
    errors = 0
    stopped_by_cutoff = False
    dense_backend = embedder or TfidfDenseBackend()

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


def _extract_ranked_ids(receipt: dict[str, Any]) -> tuple[str, list[str]]:
    pred = receipt.get("prediction")
    if not isinstance(pred, dict):
        return "out_of_window", []
    status = str(pred.get("status", "out_of_window")).strip().lower()
    suspects = pred.get("suspects")
    if not isinstance(suspects, list):
        return status, []
    ids: list[str] = []
    for item in suspects:
        if isinstance(item, dict) and item.get("commit_id"):
            ids.append(str(item["commit_id"]).strip())
    return status, ids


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
) -> dict[str, Any]:
    """100% keyless deterministic score replay from raw JSONL receipts + sealed answers."""
    sealed = load_sealed_answers(sealed_answers_path)

    latest_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    error_counts: dict[str, int] = {}

    for line in Path(receipts_path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        if not isinstance(rec, dict):
            continue
        pid = str(rec.get("pair_id", "")).strip()
        arm = str(rec.get("arm", "")).strip()
        if not pid or not arm:
            continue
        if rec.get("error") is not None:
            error_counts[arm] = error_counts.get(arm, 0) + 1
            continue
        latest_by_key[(pid, arm)] = rec

    by_arm_records: dict[str, list[dict[str, Any]]] = {}
    for (_pid, arm), rec in sorted(latest_by_key.items()):
        by_arm_records.setdefault(arm, []).append(rec)

    arms_report: dict[str, Any] = {}
    pair_breakdown: dict[str, dict[str, Any]] = {}

    for arm, records in sorted(by_arm_records.items()):
        n_scored = 0
        rank1_hits = 0
        rank3_hits = 0
        rank5_hits = 0
        hard_n = 0
        hard_rank1 = 0
        hard_rank3 = 0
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

        for rec in records:
            pid = str(rec["pair_id"])
            ans = sealed.get(pid)
            if ans is None:
                continue
            bad_doc_id = str(ans.get("bad_doc_id", "")).strip()
            if not bad_doc_id:
                continue

            n_scored += 1
            status, ranked_ids = _extract_ranked_ids(rec)
            rank: int | None = None
            if status == "found" and bad_doc_id in ranked_ids:
                rank = ranked_ids.index(bad_doc_id) + 1

            hit1 = rank == 1
            hit3 = rank is not None and rank <= 3
            hit5 = rank is not None and rank <= 5
            if hit1:
                rank1_hits += 1
            if hit3:
                rank3_hits += 1
            if hit5:
                rank5_hits += 1

            rrf_rank_raw = ans.get("rrf_rank")
            if rrf_rank_raw is None:
                rrf_rank_raw = rec.get("rrf_rank")
            is_hard = False
            if rrf_rank_raw is not None:
                try:
                    is_hard = int(rrf_rank_raw) > hard_stratum_threshold
                except (TypeError, ValueError):
                    is_hard = False
            if is_hard:
                hard_n += 1
                if hit1:
                    hard_rank1 += 1
                if hit3:
                    hard_rank3 += 1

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
                "status": status,
                "top_commit_id": ranked_ids[0] if ranked_ids else None,
                "rank": rank,
                "hit_at_1": hit1,
                "hit_at_3": hit3,
                "is_hard_stratum": is_hard,
                "bad_in_retrieved_context": bad_in_ctx,
            }

        arms_report[arm] = {
            "n_pairs": n_scored,
            "n_errors": error_counts.get(arm, 0),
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

    return {
        "receipts_path": str(receipts_path),
        "sealed_answers_path": str(sealed_answers_path),
        "arms": arms_report,
        "by_pair": pair_breakdown,
    }
