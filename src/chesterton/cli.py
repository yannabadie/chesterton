"""CLI for Chesterton: full-history Git regression blame, consultative PR review, and benchmarks."""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
from typing import Any

from .baselines import (
    DEFAULT_ARM_C_MAX_TURNS,
    DEFAULT_FULL_CONTEXT_MAX_TOKENS,
    DEFAULT_SHORT_CONTEXT_BUDGET,
    run_arm_commits_only,
    run_arm_full_context,
    run_arm_git_follow_hybrid_128k,
    run_arm_head_only,
    run_arm_iterative_128k,
)
from .corpus import load_code_archive, load_git_history, load_snapshot_at_ref
from .retrieval import EmbeddingBackend, FastEmbedBackend, HybridRetriever, TfidfDenseBackend
from .review import load_pr_diff, run_consultative_review
from .review_bench import (
    DEFAULT_REVIEW_FULL_CONTEXT_MAX_TOKENS,
    replay_review_scores,
    run_review_benchmark,
)
from .runner import HARD_STRATUM_RRF_THRESHOLD, VALID_ARMS, replay_scores, run_benchmark
from .savant_client import SavantClient, SavantConfig
from .verifier import DEFAULT_VERIFY_TIMEOUT_S, verify_regression_commit


def _emit_json(payload: dict[str, Any], out_path: Path | None = None) -> None:
    rendered = json.dumps(payload, indent=2, ensure_ascii=False)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


def _read_text_arg(inline: str | None, file_path: Path | None, label: str) -> str:
    if inline:
        return inline
    if file_path is not None:
        return file_path.read_text(encoding="utf-8")
    raise SystemExit(f"Error: provide either --{label} or --{label}-file.")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="chesterton",
        description=(
            "Full-history Git regression blame & consultative PR review on SubQ Savant 4M."
        ),
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # 1. retrieve (local hybrid baseline)
    p_ret = sub.add_parser("retrieve", help="Run local hybrid BM25 + semantic retrieval.")
    p_ret.add_argument("source", type=Path, help="Git repo or code directory.")
    p_ret.add_argument("--mode", choices=["git", "files"], default="git")
    p_ret.add_argument("--query", required=True)
    p_ret.add_argument("--budget", type=int, default=DEFAULT_SHORT_CONTEXT_BUDGET)
    p_ret.add_argument("--top-k", type=int, default=10)
    p_ret.add_argument("--fastembed", action="store_true", help="Use ONNX FastEmbed dense vectors.")

    # 2. blame (Verb 1)
    p_blame = sub.add_parser("blame", help="Locate regression-introducing commit from bug report.")
    p_blame.add_argument("--repo", type=Path, required=True, help="Local Git repository path.")
    p_blame.add_argument("--ref", default="HEAD", help="Base ref (e.g. fix_sha~1 or HEAD).")
    p_blame.add_argument("--bug-report", default=None, help="Inline bug report text.")
    p_blame.add_argument("--bug-report-file", type=Path, default=None, help="Bug report file path.")
    p_blame.add_argument("--arm", choices=list(VALID_ARMS), default="A")
    p_blame.add_argument("--pathspec", action="append", default=None, help="Optional git pathspec.")
    p_blame.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_FULL_CONTEXT_MAX_TOKENS,
        help="Full-context window budget.",
    )
    p_blame.add_argument("--short-budget", type=int, default=DEFAULT_SHORT_CONTEXT_BUDGET)
    p_blame.add_argument("--max-turns", type=int, default=DEFAULT_ARM_C_MAX_TURNS)
    p_blame.add_argument("--effort", choices=["low", "high", "max"], default="high")
    p_blame.add_argument("--cache-key", default=None, help="Prefix cache key / session ID.")
    p_blame.add_argument("--anonymize", action="store_true", help="Anonymize & scrub commits.")
    p_blame.add_argument("--fastembed", action="store_true")
    p_blame.add_argument("--out", type=Path, default=None)

    # 3. review (Verb 2)
    p_rev = sub.add_parser(
        "review",
        help="Consultative full-history PR review (reuses cached prefix, never CI-blocking).",
    )
    p_rev.add_argument("--repo", type=Path, required=True, help="Local Git repository path.")
    p_rev.add_argument("--ref", default="HEAD", help="History base ref.")
    p_rev.add_argument("--pr-diff-file", type=Path, default=None, help="Unified diff file.")
    p_rev.add_argument("--pr-range", default=None, help="Git diff range (e.g. main..feature).")
    p_rev.add_argument("--pr-description", default="", help="Optional PR title/body.")
    p_rev.add_argument("--pathspec", action="append", default=None)
    p_rev.add_argument("--max-tokens", type=int, default=DEFAULT_FULL_CONTEXT_MAX_TOKENS)
    p_rev.add_argument("--effort", choices=["low", "high", "max"], default="high")
    p_rev.add_argument("--cache-key", default=None, help="Shared prefix cache key.")
    p_rev.add_argument("--anonymize", action="store_true")
    p_rev.add_argument("--out", type=Path, default=None)

    # 4. bench (Benchmark runner)
    p_bench = sub.add_parser(
        "bench", help="Run benchmark arms over pairs manifest with crash-resilient receipts."
    )
    p_bench.add_argument(
        "--manifest",
        type=Path,
        default=Path("manifests/pairs_manifest.json"),
        help="Path to pairs_manifest.json.",
    )
    p_bench.add_argument(
        "--sealed-answers",
        type=Path,
        default=Path("artifacts/sealed_answers.json"),
        help="Optional sealed_answers.json path.",
    )
    p_bench.add_argument("--subset", choices=["pilot_g1", "full"], default="pilot_g1")
    p_bench.add_argument(
        "--arms",
        default="A,B,C",
        help="Comma-separated arms from: A,B,C,A_prime,HEAD.",
    )
    p_bench.add_argument("--run-id", default=None, help="Run ID for receipt filename.")
    p_bench.add_argument("--receipts-dir", type=Path, default=Path("artifacts/receipts"))
    p_bench.add_argument("--repos-root", type=Path, default=None)
    p_bench.add_argument("--effort", choices=["low", "high", "max"], default="high")
    p_bench.add_argument("--max-tokens", type=int, default=DEFAULT_FULL_CONTEXT_MAX_TOKENS)
    p_bench.add_argument("--short-budget", type=int, default=DEFAULT_SHORT_CONTEXT_BUDGET)
    p_bench.add_argument("--max-turns", type=int, default=DEFAULT_ARM_C_MAX_TURNS)
    p_bench.add_argument(
        "--fastembed",
        action="store_true",
        help="Use ONNX FastEmbed (BAAI/bge-small-en-v1.5); mandatory default for bench.",
    )
    p_bench.add_argument(
        "--allow-tfidf-test",
        action="store_true",
        help="Allow TF-IDF fallback ONLY for offline unit tests (never for real benchmark runs).",
    )

    # 5. replay (Keyless score replay)
    p_replay = sub.add_parser(
        "replay", help="Keyless score replay from JSONL receipts and sealed answers."
    )
    p_replay.add_argument("--receipts", type=Path, required=True, help="JSONL receipts file.")
    p_replay.add_argument(
        "--sealed-answers",
        type=Path,
        default=Path("artifacts/sealed_answers.json"),
        help="Sealed answers JSON file.",
    )
    p_replay.add_argument("--hard-threshold", type=int, default=HARD_STRATUM_RRF_THRESHOLD)
    p_replay.add_argument(
        "--config-fingerprint",
        default=None,
        help="Optional config fingerprint filter to isolate receipts.",
    )
    p_replay.add_argument("--out", type=Path, default=None)

    # 6. verify (Mechanical 2-build git verifier)
    p_ver = sub.add_parser(
        "verify",
        help="Verify suspect_sha~1 (pass) vs suspect_sha (fail) in isolated git worktrees.",
    )
    p_ver.add_argument("--repo", type=Path, required=True)
    p_ver.add_argument("--suspect-sha", required=True)
    p_ver.add_argument("--test-cmd", required=True)
    p_ver.add_argument("--fix-sha", default=None, help="Extract test-only patch from fix_sha.")
    p_ver.add_argument("--timeout", type=float, default=DEFAULT_VERIFY_TIMEOUT_S)
    p_ver.add_argument("--out", type=Path, default=None)

    # 7. review-bench (Controlled PR regression-review benchmark)
    p_rb = sub.add_parser(
        "review-bench",
        help="Run controlled Chesterton Replay PR-review benchmark (Arms A, B, C, HEAD).",
    )
    p_rb.add_argument(
        "--manifest",
        type=Path,
        default=Path("manifests/review_pairs_manifest.json"),
        help="Path to review_pairs_manifest.json.",
    )
    p_rb.add_argument(
        "--sealed-answers",
        type=Path,
        default=Path("artifacts/review_sealed_answers.json"),
        help="Optional review_sealed_answers.json path.",
    )
    p_rb.add_argument(
        "--arms",
        default="A,B,C,HEAD",
        help="Comma-separated arms from: A,B,C,HEAD.",
    )
    p_rb.add_argument("--run-id", default=None, help="Run ID for receipt filename.")
    p_rb.add_argument("--receipts-dir", type=Path, default=Path("artifacts/receipts"))
    p_rb.add_argument("--repos-root", type=Path, default=None)
    p_rb.add_argument("--effort", choices=["low", "high", "max"], default="high")
    p_rb.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_REVIEW_FULL_CONTEXT_MAX_TOKENS,
        help="Full-context window budget (default 3.75M).",
    )
    p_rb.add_argument("--short-budget", type=int, default=DEFAULT_SHORT_CONTEXT_BUDGET)
    p_rb.add_argument("--max-turns", type=int, default=DEFAULT_ARM_C_MAX_TURNS)
    p_rb.add_argument(
        "--fastembed",
        action="store_true",
        help="Use ONNX FastEmbed (BAAI/bge-small-en-v1.5); default for review-bench.",
    )
    p_rb.add_argument(
        "--allow-tfidf-test",
        action="store_true",
        help="Allow TF-IDF fallback ONLY for offline unit tests.",
    )

    # 8. review-replay (100% keyless score replay for review-bench receipts)
    p_rr = sub.add_parser(
        "review-replay",
        help="Keyless score replay from review-bench JSONL receipts and sealed answers.",
    )
    p_rr.add_argument("--receipts", type=Path, required=True, help="JSONL receipts file.")
    p_rr.add_argument(
        "--sealed-answers",
        type=Path,
        default=Path("artifacts/review_sealed_answers.json"),
        help="Sealed review answers JSON file.",
    )
    p_rr.add_argument(
        "--config-fingerprint",
        default=None,
        help="Optional config fingerprint filter to isolate receipts.",
    )
    p_rr.add_argument("--out", type=Path, default=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.cmd == "retrieve":
        docs = (
            load_git_history(args.source) if args.mode == "git" else load_code_archive(args.source)
        )
        embedder = FastEmbedBackend() if args.fastembed else TfidfDenseBackend()
        retriever = HybridRetriever(docs, embedder=embedder)
        res = retriever.search(args.query, token_budget=args.budget, top_k=args.top_k)
        out = {
            "backend": res.backend,
            "indexed_docs": res.total_indexed_docs,
            "used_tokens": res.used_tokens,
            "hits": [
                {
                    "doc_id": h.doc.doc_id,
                    "title": h.doc.title,
                    "rrf": round(h.rrf_score, 6),
                    "bm25_rank": h.bm25_rank,
                    "dense_rank": h.dense_rank,
                }
                for h in res.hits
            ],
        }
        _emit_json(out)
        return 0

    if args.cmd == "replay":
        scores = replay_scores(
            args.receipts,
            args.sealed_answers,
            hard_stratum_threshold=args.hard_threshold,
            config_fingerprint=args.config_fingerprint,
        )
        _emit_json(scores, args.out)
        return 0

    if args.cmd == "verify":
        verdict = verify_regression_commit(
            args.repo,
            args.suspect_sha,
            args.test_cmd,
            fix_sha=args.fix_sha,
            timeout_s=args.timeout,
        )
        _emit_json(verdict.to_dict(), args.out)
        return 0 if verdict.proven_regression else 2

    if args.cmd == "blame":
        bug_report = _read_text_arg(args.bug_report, args.bug_report_file, "bug-report")
        client = SavantClient(SavantConfig.from_env())
        commit_budget = int(args.max_tokens * 0.65)
        snap_budget = int(args.max_tokens * 0.35)
        commits = load_git_history(
            args.repo,
            rev_range=args.ref,
            pathspecs=args.pathspec,
            max_tokens=commit_budget,
            anonymize=args.anonymize,
            scrub_messages=args.anonymize,
        )
        snaps = load_snapshot_at_ref(
            args.repo,
            args.ref,
            pathspecs=args.pathspec,
            max_tokens=snap_budget,
        )
        embedder = FastEmbedBackend() if args.fastembed else TfidfDenseBackend()

        if args.arm == "A":
            arm_res = run_arm_full_context(
                client,
                bug_report=bug_report,
                commit_docs=commits,
                snapshot_docs=snaps,
                cache_key=args.cache_key,
                max_context_tokens=args.max_tokens,
                reasoning_effort=args.effort,
            )
        elif args.arm == "A_prime":
            arm_res = run_arm_commits_only(
                client,
                bug_report=bug_report,
                commit_docs=commits,
                cache_key=args.cache_key,
                max_context_tokens=args.max_tokens,
                reasoning_effort=args.effort,
            )
        elif args.arm == "B":
            arm_res = run_arm_git_follow_hybrid_128k(
                client,
                bug_report=bug_report,
                commit_docs=commits,
                snapshot_docs=snaps,
                repo_path=args.repo,
                base_ref=args.ref,
                token_budget=args.short_budget,
                embedder=embedder,
                cache_key=args.cache_key,
                reasoning_effort=args.effort,
            )
        elif args.arm == "C":
            arm_res = run_arm_iterative_128k(
                client,
                bug_report=bug_report,
                commit_docs=commits,
                snapshot_docs=snaps,
                repo_path=args.repo,
                base_ref=args.ref,
                turn_token_budget=args.short_budget,
                max_turns=args.max_turns,
                embedder=embedder,
                cache_key=args.cache_key,
                reasoning_effort=args.effort,
            )
        else:
            arm_res = run_arm_head_only(
                client,
                bug_report=bug_report,
                snapshot_docs=snaps,
                token_budget=args.short_budget,
                cache_key=args.cache_key,
                reasoning_effort=args.effort,
            )

        _emit_json(arm_res.to_dict(), args.out)
        return 0

    if args.cmd == "review":
        pr_diff = load_pr_diff(
            args.repo,
            pr_range=args.pr_range,
            diff_file=args.pr_diff_file,
        )
        client = SavantClient(SavantConfig.from_env())
        commit_budget = int(args.max_tokens * 0.65)
        snap_budget = int(args.max_tokens * 0.35)
        commits = load_git_history(
            args.repo,
            rev_range=args.ref,
            pathspecs=args.pathspec,
            max_tokens=commit_budget,
            anonymize=args.anonymize,
            scrub_messages=args.anonymize,
        )
        snaps = load_snapshot_at_ref(
            args.repo,
            args.ref,
            pathspecs=args.pathspec,
            max_tokens=snap_budget,
        )
        rev_res = run_consultative_review(
            client,
            pr_diff=pr_diff,
            commit_docs=commits,
            snapshot_docs=snaps,
            pr_description=args.pr_description,
            cache_key=args.cache_key,
            max_context_tokens=args.max_tokens,
            reasoning_effort=args.effort,
        )
        _emit_json(rev_res.to_dict(), args.out)
        return 0

    if args.cmd == "bench":
        if args.fastembed and args.allow_tfidf_test:
            raise SystemExit("Error: cannot combine --fastembed and --allow-tfidf-test.")
        arms = [a.strip() for a in args.arms.split(",") if a.strip()]
        run_id = args.run_id or dt.datetime.now(dt.UTC).strftime("run-%Y%m%d-%H%M%S")
        client = SavantClient(SavantConfig.from_env())
        bench_embedder: EmbeddingBackend = (
            TfidfDenseBackend() if args.allow_tfidf_test else FastEmbedBackend()
        )
        summary = run_benchmark(
            client,
            manifest_path=args.manifest,
            run_id=run_id,
            receipts_dir=args.receipts_dir,
            sealed_answers_path=args.sealed_answers,
            subset=args.subset,
            arms=arms,
            repos_root=args.repos_root,
            reasoning_effort=args.effort,
            embedder=bench_embedder,
            allow_tfidf_test=args.allow_tfidf_test,
            max_window_tokens=args.max_tokens,
            short_context_budget=args.short_budget,
            arm_c_max_turns=args.max_turns,
        )
        _emit_json(
            {
                "run_id": summary.run_id,
                "receipts_path": str(summary.receipts_path),
                "subset": summary.subset,
                "arms": summary.arms,
                "total_pairs": summary.total_pairs,
                "executed_calls": summary.executed_calls,
                "skipped_resumed": summary.skipped_resumed,
                "errors": summary.errors,
                "stopped_by_cutoff": summary.stopped_by_cutoff,
            }
        )
        return 0

    if args.cmd == "review-bench":
        if args.fastembed and args.allow_tfidf_test:
            raise SystemExit("Error: cannot combine --fastembed and --allow-tfidf-test.")
        arms = [a.strip() for a in args.arms.split(",") if a.strip()]
        run_id = args.run_id or dt.datetime.now(dt.UTC).strftime("review-%Y%m%d-%H%M%S")
        client = SavantClient(SavantConfig.from_env())
        rev_embedder: EmbeddingBackend = (
            TfidfDenseBackend() if args.allow_tfidf_test else FastEmbedBackend()
        )
        rb_summary = run_review_benchmark(
            client,
            manifest_path=args.manifest,
            run_id=run_id,
            receipts_dir=args.receipts_dir,
            sealed_answers_path=args.sealed_answers,
            arms=arms,
            repos_root=args.repos_root,
            reasoning_effort=args.effort,
            embedder=rev_embedder,
            allow_tfidf_test=args.allow_tfidf_test,
            max_window_tokens=args.max_tokens,
            short_context_budget=args.short_budget,
            arm_c_max_turns=args.max_turns,
        )
        _emit_json(
            {
                "run_id": rb_summary.run_id,
                "receipts_path": str(rb_summary.receipts_path),
                "arms": rb_summary.arms,
                "total_prs": rb_summary.total_prs,
                "executed_calls": rb_summary.executed_calls,
                "skipped_resumed": rb_summary.skipped_resumed,
                "errors": rb_summary.errors,
                "stopped_by_cutoff": rb_summary.stopped_by_cutoff,
            }
        )
        return 0

    if args.cmd == "review-replay":
        rev_scores = replay_review_scores(
            args.receipts,
            args.sealed_answers,
            config_fingerprint=args.config_fingerprint,
        )
        _emit_json(rev_scores, args.out)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
