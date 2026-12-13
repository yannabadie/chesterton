# ruff: noqa: E501
"""Unified pre-midnight overnight benchmark suite for Chesterton Replay & Lineage.

Executes cleanly in crash-resilient sequence using `SavantClient` (`subq-savant-1.4`,
`reasoning_effort="high"`, `max_retries=0`, `flock` serialization, `FREE_PREVIEW_CUTOFF_UTC`
hard guard at 07:45 UTC / 08:45 Paris):

  1. `opening_case_httpx` (`httpx 0.21.2`, Arms `HEAD, A, B, C`)
     -> `artifacts/receipts/opening_httpx_frozen.jsonl`
  2. `review` Arm `HEAD` (24 PRs)
     -> `artifacts/receipts/review_12pairs_frozen.jsonl`
  3. Per repo (`httpx`, then `urllib3`), back-to-back on the SAME warm prefix & `prompt_cache_key`:
     - `review` Arm `A` (12 PRs) -> `artifacts/receipts/review_12pairs_frozen.jsonl`
     - `lineage` Arm `A` (6 questions) -> `artifacts/receipts/lineage_12q_frozen.jsonl`
  4. `review` Arms `B`, then `C` (24 PRs each)
     -> `artifacts/receipts/review_12pairs_frozen.jsonl`
  5. `lineage` Arms `B`, then `C` (12 questions each)
     -> `artifacts/receipts/lineage_12q_frozen.jsonl`
  6. `twins` (Fable Trap 3 token-multiset-constant swap on up to 2 admissible pairs:
     blind `A-B-B-A` on Arm A + adversarial `A-B` on Arm C)
     -> `artifacts/receipts/twins_review_frozen.json`
  7. Live combined JSON summary via 100% keyless `replay_review_scores` + `replay_lineage_scores`
     -> stdout + `artifacts/receipts/overnight_summary_frozen.json`
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from chesterton.baselines import DEFAULT_ARM_C_MAX_TURNS, DEFAULT_SHORT_CONTEXT_BUDGET  # noqa: E402
from chesterton.lineage import (  # noqa: E402
    load_lineage_manifest,
    replay_lineage_scores,
    run_lineage_benchmark,
)
from chesterton.retrieval import EmbeddingBackend, FastEmbedBackend, TfidfDenseBackend  # noqa: E402
from chesterton.review_bench import (  # noqa: E402
    DEFAULT_REVIEW_FULL_CONTEXT_MAX_TOKENS,
    RepoReviewCorpus,
    _resolve_repo_path,
    build_repo_review_corpus,
    load_review_manifest,
    load_review_sealed_answers,
    replay_review_scores,
    run_review_arm_a,
    run_review_arm_b,
    run_review_arm_c,
    run_review_arm_head,
    run_review_benchmark,
)
from chesterton.runner import _append_receipt, compute_config_fingerprint  # noqa: E402
from chesterton.savant_client import (  # noqa: E402
    DEFAULT_BIG_CALL_LOCK,
    FREE_PREVIEW_CUTOFF_UTC,
    PaidCallBlockedError,
    ReasoningEffort,
    SavantClient,
    SavantConfig,
    _enforce_free_window_guard,
)
from chesterton.twins import (  # noqa: E402
    run_review_twin_abba,
    run_twin_with_arm_c,
    select_admissible_multiset_twins,
)

OPENING_MANIFEST_PATH = REPO_ROOT / "manifests" / "opening_case_httpx.json"
REVIEW_MANIFEST_PATH = REPO_ROOT / "manifests" / "review_pairs_manifest.json"
REVIEW_SEALED_PATH = REPO_ROOT / "artifacts" / "review_sealed_answers.json"
LINEAGE_MANIFEST_PATH = REPO_ROOT / "manifests" / "lineage_manifest.json"
LINEAGE_SEALED_PATH = REPO_ROOT / "artifacts" / "lineage_sealed_answers.json"
DEFAULT_RECEIPTS_DIR = REPO_ROOT / "artifacts" / "receipts"


def _load_completed_opening_arms(receipts_path: Path, case_id: str) -> set[str]:
    done: set[str] = set()
    if not receipts_path.exists():
        return done
    for line in receipts_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (
            isinstance(rec, dict)
            and rec.get("error") is None
            and rec.get("case_id") == case_id
            and isinstance(rec.get("arm"), str)
        ):
            done.add(rec["arm"])
    return done


def run_opening_case_httpx(
    client: SavantClient,
    *,
    manifest_path: Path = OPENING_MANIFEST_PATH,
    receipts_path: Path = DEFAULT_RECEIPTS_DIR / "opening_httpx_frozen.jsonl",
    repos_root: Path | None = None,
    embedder: EmbeddingBackend,
    reasoning_effort: ReasoningEffort = "high",
    max_window_tokens: int = DEFAULT_REVIEW_FULL_CONTEXT_MAX_TOKENS,
    short_context_budget: int = DEFAULT_SHORT_CONTEXT_BUDGET,
    arm_c_max_turns: int = DEFAULT_ARM_C_MAX_TURNS,
) -> dict[str, Any]:
    """Stage 1: Run `opening_case_httpx` (httpx 0.21.2) across Arms HEAD, A, B, C."""
    opening = json.loads(manifest_path.read_text(encoding="utf-8"))
    case_id = str(opening["case_id"])
    slug = str(opening["repo_slug"])
    base_ref = str(opening["history_base_ref"])
    hist_sp = list(opening.get("history_pathspecs") or ["*.py"])
    snap_sp = list(opening.get("snapshot_pathspecs") or ["httpx"])
    pr_diff = str(opening.get("pr_diff_prod_only") or opening["pr_diff"])
    pr_desc = str(opening.get("pr_description") or opening.get("title") or "")
    touched = [
        p
        for p in (opening.get("breaking_commit", {}).get("touched_files") or [])
        if not str(p).startswith("tests/")
    ]
    ancestor_doc_id = str(opening.get("ancestor_invariant_commit", {}).get("doc_id") or "") or None
    hidden_test = str(opening.get("mechanical_verification", {}).get("test_code") or "") or None

    config_fp = compute_config_fingerprint(
        model=client.config.model,
        reasoning_effort=reasoning_effort,
        retriever_backend=embedder.name,
        max_window_tokens=max_window_tokens,
        short_context_budget=short_context_budget,
        arm_c_max_turns=arm_c_max_turns,
        use_response_format=True,
        subset="opening_httpx",
    )

    completed = _load_completed_opening_arms(receipts_path, case_id)
    arms = ("HEAD", "A", "B", "C")
    executed = 0
    skipped = 0
    errors = 0
    stopped_by_cutoff = False

    if all(a in completed for a in arms):
        return {
            "case_id": case_id,
            "receipts_path": str(receipts_path),
            "executed_calls": 0,
            "skipped_resumed": len(arms),
            "errors": 0,
            "stopped_by_cutoff": False,
        }

    rpath = _resolve_repo_path(slug, repos_root)
    corpus = build_repo_review_corpus(
        repo_slug=slug,
        repo_path=rpath,
        base_ref=base_ref,
        history_pathspecs=hist_sp,
        snapshot_pathspecs=snap_sp,
        prompt_cache_key=f"opening-{slug}-{base_ref[:8]}",
        max_context_tokens=max_window_tokens,
        embedder=embedder,
        build_retriever=True,
    )

    for arm in arms:
        if arm in completed:
            skipped += 1
            continue
        if not client._is_mock_openai:
            try:
                _enforce_free_window_guard()
            except PaidCallBlockedError:
                stopped_by_cutoff = True
                break
        ts = dt.datetime.now(dt.UTC).isoformat()
        try:
            if arm == "HEAD":
                res = run_review_arm_head(
                    client,
                    corpus=corpus,
                    pr_diff=pr_diff,
                    pr_description=pr_desc,
                    touched_files=touched,
                    token_budget=short_context_budget,
                    reasoning_effort=reasoning_effort,
                    hidden_test_snippet=hidden_test,
                )
            elif arm == "A":
                res = run_review_arm_a(
                    client,
                    corpus=corpus,
                    pr_diff=pr_diff,
                    pr_description=pr_desc,
                    reasoning_effort=reasoning_effort,
                    ancestor_doc_id=ancestor_doc_id,
                    hidden_test_snippet=hidden_test,
                )
            elif arm == "B":
                res = run_review_arm_b(
                    client,
                    corpus=corpus,
                    pr_diff=pr_diff,
                    pr_description=pr_desc,
                    touched_files=touched,
                    token_budget=short_context_budget,
                    reasoning_effort=reasoning_effort,
                    ancestor_doc_id=ancestor_doc_id,
                    hidden_test_snippet=hidden_test,
                )
            else:
                res = run_review_arm_c(
                    client,
                    corpus=corpus,
                    pr_diff=pr_diff,
                    pr_description=pr_desc,
                    turn_token_budget=short_context_budget,
                    max_turns=arm_c_max_turns,
                    reasoning_effort=reasoning_effort,
                    ancestor_doc_id=ancestor_doc_id,
                    hidden_test_snippet=hidden_test,
                )

            _append_receipt(
                receipts_path,
                {
                    "run_id": "opening_httpx_frozen",
                    "timestamp_utc": ts,
                    "case_id": case_id,
                    "repo_slug": slug,
                    "base_ref": base_ref,
                    "arm": arm,
                    "config_fingerprint": config_fp,
                    "retriever_backend": embedder.name,
                    "reasoning_effort": reasoning_effort,
                    "free_cutoff_utc": FREE_PREVIEW_CUTOFF_UTC.isoformat(),
                    "error": None,
                    **res.to_dict(),
                },
            )
            executed += 1
        except PaidCallBlockedError:
            stopped_by_cutoff = True
            break
        except Exception as exc:  # noqa: BLE001
            errors += 1
            _append_receipt(
                receipts_path,
                {
                    "run_id": "opening_httpx_frozen",
                    "timestamp_utc": ts,
                    "case_id": case_id,
                    "repo_slug": slug,
                    "base_ref": base_ref,
                    "arm": arm,
                    "config_fingerprint": config_fp,
                    "retriever_backend": embedder.name,
                    "reasoning_effort": reasoning_effort,
                    "error": f"{type(exc).__name__}: {exc}",
                },
            )

    return {
        "case_id": case_id,
        "receipts_path": str(receipts_path),
        "executed_calls": executed,
        "skipped_resumed": skipped,
        "errors": errors,
        "stopped_by_cutoff": stopped_by_cutoff,
    }


def _preload_shared_corpora(
    manifest: dict[str, Any],
    *,
    repos_root: Path | None,
    embedder: EmbeddingBackend,
    max_window_tokens: int,
) -> dict[str, RepoReviewCorpus]:
    """Build the two shared anonymized corpora ONCE for review, lineage, and twins."""
    corpora: dict[str, RepoReviewCorpus] = {}
    for slug, rmeta in (manifest.get("repos") or {}).items():
        rpath = _resolve_repo_path(slug, repos_root)
        corpora[slug] = build_repo_review_corpus(
            repo_slug=slug,
            repo_path=rpath,
            base_ref=str(rmeta["base_ref"]),
            history_pathspecs=list(rmeta.get("history_pathspecs") or ["*.py"]),
            snapshot_pathspecs=rmeta.get("snapshot_pathspecs"),
            prompt_cache_key=str(rmeta.get("prompt_cache_key") or f"review-{slug}"),
            max_context_tokens=max_window_tokens,
            embedder=embedder,
            build_retriever=True,
        )
    return corpora


def run_twins_stage(
    client: SavantClient,
    *,
    corpora: dict[str, RepoReviewCorpus],
    review_manifest_path: Path = REVIEW_MANIFEST_PATH,
    review_sealed_path: Path = REVIEW_SEALED_PATH,
    out_path: Path = DEFAULT_RECEIPTS_DIR / "twins_review_frozen.json",
    embedder: EmbeddingBackend,
    max_twins: int = 2,
    reasoning_effort: ReasoningEffort = "high",
    max_window_tokens: int = DEFAULT_REVIEW_FULL_CONTEXT_MAX_TOKENS,
    short_context_budget: int = DEFAULT_SHORT_CONTEXT_BUDGET,
    arm_c_max_turns: int = DEFAULT_ARM_C_MAX_TURNS,
) -> dict[str, Any]:
    """Stage 4: Token-multiset-constant twins (A-B-B-A on Arm A + A-B on Arm C)."""
    if out_path.exists():
        return json.loads(out_path.read_text(encoding="utf-8"))

    manifest = load_review_manifest(review_manifest_path)
    sealed = load_review_sealed_answers(review_sealed_path)
    candidates: list[dict[str, Any]] = []
    for pr in manifest["prs"]:
        pid = str(pr["pr_id"])
        ans = sealed.get(pid) or {}
        if ans.get("is_regression") is True:
            candidates.append(
                {
                    "case_id": str(ans["case_id"]),
                    "pr_id": pid,
                    "repo_slug": str(pr["repo_slug"]),
                    "ancestor_doc_id": str(ans["ancestor_doc_id"]),
                    "pr_diff": str(pr["pr_diff"]),
                    "pr_description": str(pr.get("pr_description") or ""),
                    "touched_files": list(pr.get("touched_files") or []),
                }
            )

    admitted, twins_tried, trial_log = select_admissible_multiset_twins(
        candidates,
        corpora_by_slug=corpora,
        count=max_twins,
        arm_b_token_budget=short_context_budget,
        embedder=embedder,
    )

    twin_runs: list[dict[str, Any]] = []
    stopped_by_cutoff = False
    for twin in admitted:
        if not client._is_mock_openai:
            try:
                _enforce_free_window_guard()
            except PaidCallBlockedError:
                stopped_by_cutoff = True
                break
        abba_report = run_review_twin_abba(
            client,
            twin,
            reasoning_effort=reasoning_effort,
            max_context_tokens=max_window_tokens,
        )
        arm_c_report = run_twin_with_arm_c(
            client,
            twin,
            embedder=embedder,
            turn_token_budget=short_context_budget,
            max_turns=arm_c_max_turns,
            reasoning_effort=reasoning_effort,
        )
        twin_runs.append(
            {
                "twin": twin.to_summary_dict(),
                "arm_a_abba": abba_report,
                "arm_c_check": arm_c_report.to_dict(),
                "withdraw_twin_scene": arm_c_report.withdraw_twin_scene,
            }
        )

    payload: dict[str, Any] = {
        "timestamp_utc": dt.datetime.now(dt.UTC).isoformat(),
        "retriever_backend": embedder.name,
        "free_cutoff_utc": FREE_PREVIEW_CUTOFF_UTC.isoformat(),
        "twins_tried": twins_tried,
        "admitted_count": len(admitted),
        "trial_log": trial_log,
        "stopped_by_cutoff": stopped_by_cutoff,
        "runs": twin_runs,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def run_overnight_suite(
    client: SavantClient,
    *,
    receipts_dir: Path = DEFAULT_RECEIPTS_DIR,
    repos_root: Path | None = None,
    embedder: EmbeddingBackend | None = None,
    allow_tfidf_test: bool = False,
    reasoning_effort: ReasoningEffort = "high",
    max_window_tokens: int = DEFAULT_REVIEW_FULL_CONTEXT_MAX_TOKENS,
    short_context_budget: int = DEFAULT_SHORT_CONTEXT_BUDGET,
    arm_c_max_turns: int = DEFAULT_ARM_C_MAX_TURNS,
    max_twins: int = 2,
) -> dict[str, Any]:
    """Run all 4 stages in hot-cache order and emit combined keyless replay summary."""
    receipts_dir.mkdir(parents=True, exist_ok=True)
    dense_backend: EmbeddingBackend = (
        embedder
        if embedder is not None
        else (TfidfDenseBackend() if allow_tfidf_test else FastEmbedBackend())
    )

    # 1. opening_case_httpx (HEAD, A, B, C)
    opening_summary = run_opening_case_httpx(
        client,
        receipts_path=receipts_dir / "opening_httpx_frozen.jsonl",
        repos_root=repos_root,
        embedder=dense_backend,
        reasoning_effort=reasoning_effort,
        max_window_tokens=max_window_tokens,
        short_context_budget=short_context_budget,
        arm_c_max_turns=arm_c_max_turns,
    )

    # Preload the EXACT two shared corpora once (`httpx` + `urllib3`)
    review_manifest = load_review_manifest(REVIEW_MANIFEST_PATH)
    lineage_manifest = load_lineage_manifest(LINEAGE_MANIFEST_PATH)
    corpora = _preload_shared_corpora(
        review_manifest,
        repos_root=repos_root,
        embedder=dense_backend,
        max_window_tokens=max_window_tokens,
    )

    # 2a. review Arm HEAD first (all 24 PRs)
    review_head_summary = run_review_benchmark(
        client,
        manifest_path=REVIEW_MANIFEST_PATH,
        run_id="review_12pairs_frozen",
        receipts_dir=receipts_dir,
        sealed_answers_path=REVIEW_SEALED_PATH,
        arms=["HEAD"],
        repos_root=repos_root,
        preloaded_corpora=corpora,
        reasoning_effort=reasoning_effort,
        embedder=dense_backend,
        allow_tfidf_test=allow_tfidf_test,
        max_window_tokens=max_window_tokens,
        short_context_budget=short_context_budget,
        arm_c_max_turns=arm_c_max_turns,
    )

    # 2b + 3a. Hot-cache interleaved Arm A per repo:
    # Run review Arm A on `slug`, then IMMEDIATELY lineage Arm A on the SAME warm prefix!
    repo_order = list((review_manifest.get("repos") or {}).keys())
    hot_arm_a_summaries: dict[str, Any] = {}
    for slug in repo_order:
        # Filter manifests in-memory via temporary per-repo manifest? Better: run_review_benchmark
        # already iterates `repo_order`; to interleave review-A and lineage-A per repo cleanly
        # while reusing identical config_fingerprint, we write a tiny repo-scoped slice or pass
        # full manifests when only 1 repo remains. Even cleaner: run review-A for `slug` using
        # a repo-filtered manifest in receipts_dir (identical config_fp!), then lineage-A for `slug`!
        rev_slug_manifest = {
            **review_manifest,
            "repos": {slug: review_manifest["repos"][slug]},
            "prs": [p for p in review_manifest["prs"] if p["repo_slug"] == slug],
        }
        lin_slug_manifest = {
            **lineage_manifest,
            "repos": {slug: lineage_manifest["repos"][slug]},
            "questions": [q for q in lineage_manifest["questions"] if q["repo_slug"] == slug],
        }
        tmp_rev_path = receipts_dir / f".tmp_review_{slug}.json"
        tmp_lin_path = receipts_dir / f".tmp_lineage_{slug}.json"
        tmp_rev_path.write_text(json.dumps(rev_slug_manifest), encoding="utf-8")
        tmp_lin_path.write_text(json.dumps(lin_slug_manifest), encoding="utf-8")
        try:
            r_a = run_review_benchmark(
                client,
                manifest_path=tmp_rev_path,
                run_id="review_12pairs_frozen",
                receipts_dir=receipts_dir,
                sealed_answers_path=REVIEW_SEALED_PATH,
                arms=["A"],
                repos_root=repos_root,
                preloaded_corpora={slug: corpora[slug]},
                reasoning_effort=reasoning_effort,
                embedder=dense_backend,
                allow_tfidf_test=allow_tfidf_test,
                max_window_tokens=max_window_tokens,
                short_context_budget=short_context_budget,
                arm_c_max_turns=arm_c_max_turns,
            )
            l_a = run_lineage_benchmark(
                client,
                manifest_path=tmp_lin_path,
                run_id="lineage_12q_frozen",
                receipts_dir=receipts_dir,
                sealed_answers_path=LINEAGE_SEALED_PATH,
                arms=["A"],
                repos_root=repos_root,
                preloaded_corpora={slug: corpora[slug]},
                reasoning_effort=reasoning_effort,
                embedder=dense_backend,
                allow_tfidf_test=allow_tfidf_test,
                max_window_tokens=max_window_tokens,
                short_context_budget=short_context_budget,
                arm_c_max_turns=arm_c_max_turns,
            )
            hot_arm_a_summaries[slug] = {
                "review_arm_a_executed": r_a.executed_calls,
                "review_arm_a_errors": r_a.errors,
                "lineage_arm_a_executed": l_a.executed_calls,
                "lineage_arm_a_errors": l_a.errors,
                "stopped_by_cutoff": r_a.stopped_by_cutoff or l_a.stopped_by_cutoff,
            }
        finally:
            tmp_rev_path.unlink(missing_ok=True)
            tmp_lin_path.unlink(missing_ok=True)

    # 2c. review Arms B, then C (all 24 PRs)
    review_bc_summary = run_review_benchmark(
        client,
        manifest_path=REVIEW_MANIFEST_PATH,
        run_id="review_12pairs_frozen",
        receipts_dir=receipts_dir,
        sealed_answers_path=REVIEW_SEALED_PATH,
        arms=["B", "C"],
        repos_root=repos_root,
        preloaded_corpora=corpora,
        reasoning_effort=reasoning_effort,
        embedder=dense_backend,
        allow_tfidf_test=allow_tfidf_test,
        max_window_tokens=max_window_tokens,
        short_context_budget=short_context_budget,
        arm_c_max_turns=arm_c_max_turns,
    )

    # 3b. lineage Arms B, then C (all 12 questions)
    lineage_bc_summary = run_lineage_benchmark(
        client,
        manifest_path=LINEAGE_MANIFEST_PATH,
        run_id="lineage_12q_frozen",
        receipts_dir=receipts_dir,
        sealed_answers_path=LINEAGE_SEALED_PATH,
        arms=["B", "C"],
        repos_root=repos_root,
        preloaded_corpora=corpora,
        reasoning_effort=reasoning_effort,
        embedder=dense_backend,
        allow_tfidf_test=allow_tfidf_test,
        max_window_tokens=max_window_tokens,
        short_context_budget=short_context_budget,
        arm_c_max_turns=arm_c_max_turns,
    )

    # 4. twins (multiset-constant swap: A-B-B-A on Arm A + A-B on Arm C)
    twins_summary = run_twins_stage(
        client,
        corpora=corpora,
        review_manifest_path=REVIEW_MANIFEST_PATH,
        review_sealed_path=REVIEW_SEALED_PATH,
        out_path=receipts_dir / "twins_review_frozen.json",
        embedder=dense_backend,
        max_twins=max_twins,
        reasoning_effort=reasoning_effort,
        max_window_tokens=max_window_tokens,
        short_context_budget=short_context_budget,
        arm_c_max_turns=arm_c_max_turns,
    )

    # 5. Live combined keyless score replay
    review_receipts = receipts_dir / "review_12pairs_frozen.jsonl"
    lineage_receipts = receipts_dir / "lineage_12q_frozen.jsonl"
    review_scores = (
        replay_review_scores(review_receipts, REVIEW_SEALED_PATH)
        if review_receipts.exists()
        else None
    )
    lineage_scores = (
        replay_lineage_scores(lineage_receipts, LINEAGE_SEALED_PATH)
        if lineage_receipts.exists()
        else None
    )

    combined = {
        "suite": "chesterton_overnight_sealed_suite",
        "timestamp_utc": dt.datetime.now(dt.UTC).isoformat(),
        "free_cutoff_utc": FREE_PREVIEW_CUTOFF_UTC.isoformat(),
        "stages": {
            "opening_case_httpx": opening_summary,
            "review_head": {
                "executed_calls": review_head_summary.executed_calls,
                "skipped_resumed": review_head_summary.skipped_resumed,
                "errors": review_head_summary.errors,
                "stopped_by_cutoff": review_head_summary.stopped_by_cutoff,
            },
            "hot_arm_a_by_repo": hot_arm_a_summaries,
            "review_b_c": {
                "executed_calls": review_bc_summary.executed_calls,
                "skipped_resumed": review_bc_summary.skipped_resumed,
                "errors": review_bc_summary.errors,
                "stopped_by_cutoff": review_bc_summary.stopped_by_cutoff,
            },
            "lineage_b_c": {
                "executed_calls": lineage_bc_summary.executed_calls,
                "skipped_resumed": lineage_bc_summary.skipped_resumed,
                "errors": lineage_bc_summary.errors,
                "stopped_by_cutoff": lineage_bc_summary.stopped_by_cutoff,
            },
            "twins": {
                "twins_tried": twins_summary.get("twins_tried"),
                "admitted_count": twins_summary.get("admitted_count"),
                "runs_executed": len(twins_summary.get("runs") or []),
                "any_withdrawn_by_arm_c": any(
                    bool(r.get("withdraw_twin_scene")) for r in (twins_summary.get("runs") or [])
                ),
            },
        },
        "review_replay": review_scores,
        "lineage_replay": lineage_scores,
    }
    summary_path = receipts_dir / "overnight_summary_frozen.json"
    summary_path.write_text(
        json.dumps(combined, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return combined


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the unified sealed overnight Chesterton benchmark suite."
    )
    parser.add_argument("--receipts-dir", type=Path, default=DEFAULT_RECEIPTS_DIR)
    parser.add_argument("--repos-root", type=Path, default=None)
    parser.add_argument("--effort", choices=["low", "high", "max"], default="high")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_REVIEW_FULL_CONTEXT_MAX_TOKENS)
    parser.add_argument("--short-budget", type=int, default=DEFAULT_SHORT_CONTEXT_BUDGET)
    parser.add_argument("--max-turns", type=int, default=DEFAULT_ARM_C_MAX_TURNS)
    parser.add_argument("--max-twins", type=int, default=2)
    parser.add_argument(
        "--allow-tfidf-test",
        action="store_true",
        help="Offline test fallback only (never for live overnight runs).",
    )
    args = parser.parse_args(argv)

    cfg = SavantConfig.from_env()
    # Enforce max_retries=0 and big-call flock explicitly
    locked_cfg = SavantConfig(
        api_key=cfg.api_key,
        base_url=cfg.base_url,
        model=cfg.model,
        timeout_s=cfg.timeout_s,
        max_retries=0,
        big_call_lock=DEFAULT_BIG_CALL_LOCK,
    )
    client = SavantClient(locked_cfg)
    combined = run_overnight_suite(
        client,
        receipts_dir=args.receipts_dir,
        repos_root=args.repos_root,
        allow_tfidf_test=args.allow_tfidf_test,
        reasoning_effort=args.effort,
        max_window_tokens=args.max_tokens,
        short_context_budget=args.short_budget,
        arm_c_max_turns=args.max_turns,
        max_twins=args.max_twins,
    )
    print(json.dumps(combined, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
