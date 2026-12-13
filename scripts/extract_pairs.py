#!/usr/bin/env python3
"""Extract 60 strictly blind, zero-leakage regression pairs from curl and django.

Outputs:
  - manifests/pairs_manifest.json    (public-safe reconstructor manifest, zero ground-truth answers)
  - manifests/extraction_audit.json  (transparent funnel, rejection counts, strata, token ranges)
  - artifacts/sealed_answers.json    (gitignored ground-truth bad_sha_real, bad_doc_id, ranks)
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from chesterton.corpus import load_snapshot_at_ref
from chesterton.dataset import (
    CHARS_PER_TOKEN,
    CURL_PATHSPECS,
    DEFAULT_MAX_COMMIT_CHARS,
    DJANGO_MIN_TOTAL_TOKENS,
    DJANGO_PATHSPECS,
    MAX_TOTAL_TOKENS,
    ExtractionStats,
    PublicPairEntry,
    RawCandidate,
    SealedAnswerEntry,
    WindowBuildResult,
    build_blind_bug_report,
    build_curl_window,
    build_django_window,
    check_report_leakage,
    commit_touches_pathspecs,
    compute_retrieval_ranks,
    estimate_docs_tokens,
    extract_commit_ticket_numbers,
    fetch_curl_github_issue,
    fetch_django_trac_ticket,
    get_commit_message,
    is_ancestor,
    resolve_commit_sha,
    scan_regression_candidates,
    select_pilot_g1,
    verify_manifest_public_safe,
    verify_scrubbed_report_clean,
)
from chesterton.retrieval import FastEmbedBackend

FASTEMBED_MODEL = "BAAI/bge-small-en-v1.5"

_WORKER_EMBEDDER: FastEmbedBackend | None = None


def _init_rank_worker(model_name: str, threads_per_worker: int | None) -> None:
    global _WORKER_EMBEDDER
    embedder = FastEmbedBackend(model_name=model_name)
    if threads_per_worker is not None:
        from fastembed import TextEmbedding  # type: ignore[import-not-found]

        embedder._model = TextEmbedding(model_name=model_name, threads=threads_per_worker)
    _WORKER_EMBEDDER = embedder


def _rank_worker_job(
    payload: tuple[str, str, str, list[str], str, str, int],
) -> tuple[str, dict[str, Any]]:
    """Reconstruct anonymized commit docs and compute exact BM25/Dense/RRF ranks."""
    pair_id, repo_path, rev_range, pathspecs, query, bad_doc_id, max_commit_chars = payload
    from chesterton.corpus import load_git_history

    assert _WORKER_EMBEDDER is not None
    docs = load_git_history(
        repo_path,
        rev_range=rev_range,
        pathspecs=pathspecs,
        max_tokens=None,
        max_commit_chars=max_commit_chars,
        anonymize=True,
        scrub_messages=True,
    )
    ranks = compute_retrieval_ranks(docs, query, bad_doc_id, embedder=_WORKER_EMBEDDER)
    return pair_id, ranks


def _load_json_cache(path: Path) -> dict[str, dict[str, Any]]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _save_json_cache(path: Path, data: dict[str, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def _extract_repo_pairs(
    *,
    repo_slug: str,
    repo_path: Path,
    target_count: int,
    min_year: int,
    cache_path: Path,
    http_client: httpx.Client | None = None,
) -> tuple[list[dict[str, Any]], ExtractionStats]:
    """Extract up to ``target_count`` validated blind regression pairs for one repository."""
    stats = ExtractionStats()
    pathspecs = CURL_PATHSPECS if repo_slug == "curl" else DJANGO_PATHSPECS
    issue_source = "github_issue" if repo_slug == "curl" else "django_trac"
    cache = _load_json_cache(cache_path)

    candidates: list[RawCandidate] = scan_regression_candidates(
        repo_path,
        repo_slug=repo_slug,
        min_year=min_year,
    )

    seen_bad_shas: set[str] = set()
    seen_tickets: set[str] = set()
    accepted: list[dict[str, Any]] = []

    try:
        for cand in candidates:
            if len(accepted) >= target_count:
                break
            stats.scanned += 1

            if not cand.issue_candidates:
                stats.reject("no_issue_or_ticket_ref")
                continue

            bad_sha = resolve_commit_sha(repo_path, cand.bad_ref)
            if bad_sha is None:
                stats.reject("bad_sha_unresolvable")
                continue

            snapshot_ref = resolve_commit_sha(repo_path, f"{cand.fix_sha}~1")
            if snapshot_ref is None:
                stats.reject("snapshot_ref_unresolvable")
                continue

            if not is_ancestor(repo_path, bad_sha, snapshot_ref):
                stats.reject("bad_sha_not_ancestor")
                continue

            if not commit_touches_pathspecs(repo_path, bad_sha, pathspecs):
                stats.reject("bad_sha_not_in_pathspecs")
                continue

            if not commit_touches_pathspecs(repo_path, cand.fix_sha, pathspecs):
                stats.reject("fix_sha_not_in_pathspecs")
                continue

            if bad_sha in seen_bad_shas:
                stats.reject("duplicate_bad_sha")
                continue

            # Fetch opening bug report ONLY (never comments, never PRs)
            chosen_ticket: str | None = None
            report_data: dict[str, Any] | None = None

            if repo_slug == "curl":
                had_pr = False
                for num in cand.issue_candidates:
                    fetched = fetch_curl_github_issue(num, cache=cache)
                    if fetched.get("error"):
                        continue
                    if fetched.get("is_pr"):
                        had_pr = True
                        continue
                    chosen_ticket = num
                    report_data = fetched
                    break
                if chosen_ticket is None or report_data is None:
                    stats.reject("pr_only_no_github_issue" if had_pr else "fetch_failed")
                    continue
            else:
                primary_ticket = cand.issue_candidates[0]
                fetched = fetch_django_trac_ticket(primary_ticket, client=http_client, cache=cache)
                if fetched.get("error"):
                    stats.reject("fetch_failed")
                    continue
                chosen_ticket = primary_ticket
                report_data = fetched

            if chosen_ticket in seen_tickets:
                stats.reject("duplicate_ticket")
                continue

            bad_commit_msg = get_commit_message(repo_path, bad_sha)
            bad_commit_tickets = extract_commit_ticket_numbers(bad_commit_msg)
            if chosen_ticket in bad_commit_tickets:
                stats.reject("ticket_matches_bad_commit_ticket")
                continue

            title = str(report_data.get("title") or "")
            body = str(report_data.get("body") or "")

            leak_reason = check_report_leakage(
                title,
                body,
                bad_sha=bad_sha,
                fix_sha=cand.fix_sha,
                bad_commit_tickets=bad_commit_tickets,
            )
            if leak_reason is not None:
                stats.reject(leak_reason)
                continue

            scrubbed_report = build_blind_bug_report(title, body)
            if len(scrubbed_report) < 80:
                stats.reject("empty_or_tiny_description")
                continue

            residual = verify_scrubbed_report_clean(
                scrubbed_report,
                bad_sha=bad_sha,
                fix_sha=cand.fix_sha,
            )
            if residual:
                stats.reject(f"residual_leak_after_scrub:{residual[0]}")
                continue

            # Load production snapshot at fix_sha~1 and build unbiased chronological commit window
            snapshot_docs = load_snapshot_at_ref(repo_path, snapshot_ref, pathspecs=list(pathspecs))
            snapshot_est_tokens = estimate_docs_tokens(
                snapshot_docs, chars_per_token=CHARS_PER_TOKEN
            )

            win: WindowBuildResult | None
            win_err: str | None
            if repo_slug == "curl":
                win, win_err = build_curl_window(
                    repo_path,
                    bad_sha=bad_sha,
                    snapshot_ref=snapshot_ref,
                    snapshot_est_tokens=snapshot_est_tokens,
                    max_total_tokens=MAX_TOTAL_TOKENS,
                    max_commit_chars=DEFAULT_MAX_COMMIT_CHARS,
                )
            else:
                win, win_err = build_django_window(
                    repo_path,
                    bad_sha=bad_sha,
                    snapshot_ref=snapshot_ref,
                    snapshot_est_tokens=snapshot_est_tokens,
                    max_total_tokens=MAX_TOTAL_TOKENS,
                    min_total_tokens=DJANGO_MIN_TOTAL_TOKENS,
                    max_commit_chars=DEFAULT_MAX_COMMIT_CHARS,
                )

            if win is None:
                stats.reject(win_err or "window_build_failed")
                continue

            seen_bad_shas.add(bad_sha)
            seen_tickets.add(chosen_ticket)
            stats.accepted += 1

            pair_index = len(accepted) + 1
            pair_id = f"{repo_slug}-{pair_index:03d}"
            accepted.append(
                {
                    "pair_id": pair_id,
                    "repo": cand.repo,
                    "repo_slug": repo_slug,
                    "repo_path": str(repo_path),
                    "year": cand.year,
                    "issue_id": chosen_ticket,
                    "issue_source": issue_source,
                    "fix_sha": cand.fix_sha,
                    "fix_date": cand.fix_date,
                    "bad_sha_real": bad_sha,
                    "snapshot_ref": snapshot_ref,
                    "window_start_ref": win.window_start_ref,
                    "rev_range": win.rev_range,
                    "pathspecs": list(pathspecs),
                    "snapshot_file_count": len(snapshot_docs),
                    "snapshot_est_tokens": snapshot_est_tokens,
                    "commit_count": len(win.docs_anon),
                    "diffs_est_tokens": win.diffs_est_tokens,
                    "total_est_tokens": snapshot_est_tokens + win.diffs_est_tokens,
                    "bad_doc_id": win.bad_doc_id,
                    "bad_commit_index_1based": win.bad_commit_index_1based,
                    "bug_report_scrubbed": scrubbed_report,
                }
            )
            print(
                f"[{repo_slug}] accepted {pair_id} ({cand.fix_date}, #{chosen_ticket}) "
                f"commits={len(win.docs_anon)} bad_idx={win.bad_commit_index_1based} "
                f"tokens={snapshot_est_tokens + win.diffs_est_tokens:,}",
                flush=True,
            )
    finally:
        _save_json_cache(cache_path, cache)

    return accepted, stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract 60 strictly blind zero-leakage regression pairs from curl and django."
    )
    parser.add_argument("--django-repo", type=Path, default=Path("/tmp/chesterton_repos/django"))
    parser.add_argument("--curl-repo", type=Path, default=Path("/tmp/chesterton_repos/curl"))
    parser.add_argument("--target-total", type=int, default=60)
    parser.add_argument("--target-django", type=int, default=40)
    parser.add_argument("--target-curl", type=int, default=20)
    parser.add_argument("--min-year", type=int, default=2022)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--threads-per-worker", type=int, default=2)
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/chesterton_cache"))
    parser.add_argument(
        "--out-manifest",
        type=Path,
        default=Path("manifests/pairs_manifest.json"),
    )
    parser.add_argument(
        "--out-audit",
        type=Path,
        default=Path("manifests/extraction_audit.json"),
    )
    parser.add_argument(
        "--out-sealed",
        type=Path,
        default=Path("artifacts/sealed_answers.json"),
    )
    args = parser.parse_args(argv)

    t0 = time.time()
    print("=== Phase 1: Extracting curl/curl pairs ===", flush=True)
    curl_records, curl_stats = _extract_repo_pairs(
        repo_slug="curl",
        repo_path=args.curl_repo,
        target_count=args.target_curl,
        min_year=args.min_year,
        cache_path=args.cache_dir / "curl_issues.json",
    )

    django_needed = max(args.target_django, args.target_total - len(curl_records))
    print(
        f"=== Phase 2: Extracting django/django pairs (target={django_needed}, "
        f"curl yielded {len(curl_records)}) ===",
        flush=True,
    )
    with httpx.Client(timeout=20.0, follow_redirects=True) as http_client:
        django_records, django_stats = _extract_repo_pairs(
            repo_slug="django",
            repo_path=args.django_repo,
            target_count=django_needed,
            min_year=args.min_year,
            cache_path=args.cache_dir / "django_tickets.json",
            http_client=http_client,
        )

    all_records = django_records + curl_records
    if len(all_records) != args.target_total:
        raise RuntimeError(
            f"Expected {args.target_total} total pairs, got {len(all_records)} "
            f"(django={len(django_records)}, curl={len(curl_records)})."
        )

    print(
        f"=== Phase 3: Computing honest BM25 + FastEmbed ({FASTEMBED_MODEL}) ranks "
        f"across {len(all_records)} pairs using {args.workers} workers ===",
        flush=True,
    )
    jobs = [
        (
            rec["pair_id"],
            rec["repo_path"],
            rec["rev_range"],
            rec["pathspecs"],
            rec["bug_report_scrubbed"],
            rec["bad_doc_id"],
            DEFAULT_MAX_COMMIT_CHARS,
        )
        for rec in all_records
    ]

    ranks_by_id: dict[str, dict[str, Any]] = {}
    if args.workers <= 1:
        _init_rank_worker(FASTEMBED_MODEL, None)
        for job in jobs:
            pid, rank_info = _rank_worker_job(job)
            ranks_by_id[pid] = rank_info
            print(
                f"  ranked {pid}: rrf={rank_info['rrf_rank']} "
                f"(bm25={rank_info['bm25_rank']}, dense={rank_info['dense_rank']})",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_rank_worker,
            initargs=(FASTEMBED_MODEL, args.threads_per_worker),
        ) as pool:
            futs = [pool.submit(_rank_worker_job, job) for job in jobs]
            for fut in as_completed(futs):
                pid, rank_info = fut.result()
                ranks_by_id[pid] = rank_info
                print(
                    f"  ranked {pid}: rrf={rank_info['rrf_rank']} "
                    f"(bm25={rank_info['bm25_rank']}, dense={rank_info['dense_rank']})",
                    flush=True,
                )

    paired: list[tuple[PublicPairEntry, SealedAnswerEntry]] = []
    for rec in all_records:
        pid = rec["pair_id"]
        rinfo = ranks_by_id[pid]
        pub = PublicPairEntry(
            pair_id=pid,
            repo=rec["repo"],
            repo_slug=rec["repo_slug"],
            year=rec["year"],
            snapshot_ref=rec["snapshot_ref"],
            window_start_ref=rec["window_start_ref"],
            rev_range=rec["rev_range"],
            pathspecs=rec["pathspecs"],
            snapshot_file_count=rec["snapshot_file_count"],
            snapshot_est_tokens=rec["snapshot_est_tokens"],
            commit_count=rec["commit_count"],
            diffs_est_tokens=rec["diffs_est_tokens"],
            total_est_tokens=rec["total_est_tokens"],
            chars_per_token=CHARS_PER_TOKEN,
            max_commit_chars=DEFAULT_MAX_COMMIT_CHARS,
            pilot_g1=False,
            bug_report_scrubbed=rec["bug_report_scrubbed"],
        )
        sealed = SealedAnswerEntry(
            pair_id=pid,
            repo=rec["repo"],
            repo_slug=rec["repo_slug"],
            year=rec["year"],
            issue_id=rec["issue_id"],
            issue_source=rec["issue_source"],
            fix_sha=rec["fix_sha"],
            fix_date=rec["fix_date"],
            bad_sha_real=rec["bad_sha_real"],
            bad_doc_id=rec["bad_doc_id"],
            bad_commit_index_1based=rec["bad_commit_index_1based"],
            commit_count=rec["commit_count"],
            bm25_rank=rinfo["bm25_rank"],
            dense_rank=rinfo["dense_rank"],
            rrf_rank=rinfo["rrf_rank"],
            bm25_score=rinfo["bm25_score"],
            dense_score=rinfo["dense_score"],
            rrf_score=rinfo["rrf_score"],
            retrieval_stratum=rinfo["retrieval_stratum"],
            retrieval_backend=rinfo["retrieval_backend"],
            pilot_g1=False,
        )
        paired.append((pub, sealed))

    pilot_ids = select_pilot_g1(paired, django_count=8, curl_count=4, min_hard_stratum=4)
    public_entries: list[PublicPairEntry] = []
    sealed_entries: list[SealedAnswerEntry] = []
    for pub, sealed in paired:
        is_pilot = pub.pair_id in pilot_ids
        public_entries.append(replace(pub, pilot_g1=is_pilot))
        sealed_entries.append(replace(sealed, pilot_g1=is_pilot))

    # Strict final public-safety verification before writing any file
    verify_manifest_public_safe(public_entries, sealed_entries)

    # Build transparent audit summary
    accepted_by_repo = Counter(p.repo for p in public_entries)
    accepted_by_year = Counter(str(p.year) for p in public_entries)
    accepted_by_repo_year: dict[str, dict[str, int]] = {}
    for slug in ("django", "curl"):
        yr_counts = Counter(str(p.year) for p in public_entries if p.repo_slug == slug)
        accepted_by_repo_year[slug] = dict(sorted(yr_counts.items(), reverse=True))

    strata_overall = Counter(s.retrieval_stratum for s in sealed_entries)
    strata_by_repo: dict[str, dict[str, int]] = {}
    for slug in ("django", "curl"):
        sc = Counter(s.retrieval_stratum for s in sealed_entries if s.repo_slug == slug)
        strata_by_repo[slug] = {k: sc.get(k, 0) for k in ("<=10", "11-50", ">50")}

    pilot_sealed = [s for s in sealed_entries if s.pilot_g1]
    pilot_by_repo = Counter(s.repo_slug for s in pilot_sealed)
    pilot_by_year = Counter(str(s.year) for s in pilot_sealed)
    pilot_by_stratum = Counter(s.retrieval_stratum for s in pilot_sealed)

    totals = [p.total_est_tokens for p in public_entries]
    django_totals = [p.total_est_tokens for p in public_entries if p.repo_slug == "django"]
    curl_totals = [p.total_est_tokens for p in public_entries if p.repo_slug == "curl"]

    generated_at = datetime.now(UTC).isoformat()

    manifest_payload = {
        "schema_version": "1.0",
        "generated_at": generated_at,
        "chars_per_token": CHARS_PER_TOKEN,
        "max_total_tokens": MAX_TOTAL_TOKENS,
        "pair_count": len(public_entries),
        "pilot_g1_count": len(pilot_ids),
        "pairs": [asdict(p) for p in public_entries],
    }
    sealed_payload = {
        "schema_version": "1.0",
        "generated_at": generated_at,
        "retrieval_backend": f"fastembed:{FASTEMBED_MODEL}",
        "pair_count": len(sealed_entries),
        "answers": [asdict(s) for s in sealed_entries],
    }
    audit_payload = {
        "schema_version": "1.0",
        "generated_at": generated_at,
        "elapsed_seconds": round(time.time() - t0, 2),
        "parameters": {
            "target_total": args.target_total,
            "target_django": args.target_django,
            "target_curl": args.target_curl,
            "min_year": args.min_year,
            "chars_per_token": CHARS_PER_TOKEN,
            "max_total_tokens": MAX_TOTAL_TOKENS,
            "django_min_total_tokens": DJANGO_MIN_TOTAL_TOKENS,
            "retrieval_backend": f"fastembed:{FASTEMBED_MODEL}",
        },
        "funnel": {
            "total_scanned": django_stats.scanned + curl_stats.scanned,
            "total_accepted": len(public_entries),
            "total_rejected": (
                sum(django_stats.rejections.values()) + sum(curl_stats.rejections.values())
            ),
            "django": django_stats.to_dict(),
            "curl": curl_stats.to_dict(),
        },
        "accepted_breakdown": {
            "by_repo": dict(sorted(accepted_by_repo.items())),
            "by_year": dict(sorted(accepted_by_year.items(), reverse=True)),
            "by_repo_and_year": accepted_by_repo_year,
        },
        "retrieval_strata": {
            "overall": {k: strata_overall.get(k, 0) for k in ("<=10", "11-50", ">50")},
            "by_repo": strata_by_repo,
            "rrf_rank_summary": {
                "min": min(s.rrf_rank for s in sealed_entries),
                "median": statistics.median(s.rrf_rank for s in sealed_entries),
                "max": max(s.rrf_rank for s in sealed_entries),
            },
            "bm25_rank_summary": {
                "min": min(s.bm25_rank for s in sealed_entries),
                "median": statistics.median(s.bm25_rank for s in sealed_entries),
                "max": max(s.bm25_rank for s in sealed_entries),
            },
            "dense_rank_summary": {
                "min": min(s.dense_rank for s in sealed_entries),
                "median": statistics.median(s.dense_rank for s in sealed_entries),
                "max": max(s.dense_rank for s in sealed_entries),
            },
        },
        "pilot_g1": {
            "count": len(pilot_sealed),
            "pair_ids": sorted(pilot_ids),
            "by_repo": dict(sorted(pilot_by_repo.items())),
            "by_year": dict(sorted(pilot_by_year.items(), reverse=True)),
            "by_stratum": {k: pilot_by_stratum.get(k, 0) for k in ("<=10", "11-50", ">50")},
        },
        "token_stats": {
            "overall": {
                "min": min(totals),
                "median": int(statistics.median(totals)),
                "max": max(totals),
            },
            "django": {
                "min": min(django_totals),
                "median": int(statistics.median(django_totals)),
                "max": max(django_totals),
            },
            "curl": {
                "min": min(curl_totals),
                "median": int(statistics.median(curl_totals)),
                "max": max(curl_totals),
            },
        },
    }

    for out_path, payload in (
        (args.out_manifest, manifest_payload),
        (args.out_audit, audit_payload),
        (args.out_sealed, sealed_payload),
    ):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(
        f"=== DONE in {audit_payload['elapsed_seconds']}s: "
        f"wrote {args.out_manifest}, {args.out_audit}, {args.out_sealed} ===",
        flush=True,
    )
    print(json.dumps(audit_payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
