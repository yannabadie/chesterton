"""Read-only product showcase: run `chesterton review` on live public Dec 2026 PRs.

Strictly read-only (fetches PR metadata & diffs via `gh`, NEVER comments or mutates
upstream repos). Uses the warm cached full-history prefix on SubQ Savant 1.4 with
real Git commit SHAs so reviewers can inspect every cited historical commit directly.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from chesterton.corpus import load_git_history, load_snapshot_at_ref  # noqa: E402
from chesterton.review import run_consultative_review  # noqa: E402
from chesterton.savant_client import (  # noqa: E402
    DEFAULT_BIG_CALL_LOCK,
    FREE_PREVIEW_CUTOFF_UTC,
    SavantClient,
    SavantConfig,
)

SHOWCASE_TARGETS: list[dict[str, Any]] = [
    {
        "repo": "encode/httpx",
        "repo_slug": "httpx",
        "history_pathspecs": ["*.py"],
        "snapshot_pathspecs": ["httpx"],
        "pr_numbers": [3933, 3926, 3925],
    },
    {
        "repo": "urllib3/urllib3",
        "repo_slug": "urllib3",
        "history_pathspecs": ["src/urllib3/*.py", "src/urllib3/**/*.py", "urllib3/*.py"],
        "snapshot_pathspecs": ["src/urllib3"],
        "pr_numbers": [5428, 5426, 5424],
    },
]


def _gh_pr_meta(repo: str, number: int) -> dict[str, Any]:
    out = subprocess.check_output(
        [
            "gh",
            "pr",
            "view",
            str(number),
            "-R",
            repo,
            "--json",
            "number,title,url,headRefOid,baseRefName,updatedAt,body",
        ],
        text=True,
    )
    return json.loads(out)


def _gh_pr_diff(repo: str, number: int) -> str:
    return subprocess.check_output(["gh", "pr", "diff", str(number), "-R", repo], text=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run read-only Chesterton live PR showcase.")
    parser.add_argument("--repos-root", type=Path, default=Path("/tmp/chesterton_repos"))
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "receipts" / "live_pr_showcase.json",
    )
    parser.add_argument("--max-tokens", type=int, default=3_850_000)
    args = parser.parse_args()

    cfg = SavantConfig.from_env()
    client = SavantClient(
        SavantConfig(
            api_key=cfg.api_key,
            base_url=cfg.base_url,
            model=cfg.model,
            timeout_s=cfg.timeout_s,
            max_retries=0,
            big_call_lock=DEFAULT_BIG_CALL_LOCK,
        )
    )

    results: list[dict[str, Any]] = []
    for target in SHOWCASE_TARGETS:
        repo = str(target["repo"])
        slug = str(target["repo_slug"])
        rpath = args.repos_root / slug
        head_sha = subprocess.check_output(
            ["git", "-C", str(rpath), "rev-parse", "HEAD"], text=True
        ).strip()
        commit_budget = int(args.max_tokens * 0.65)
        snap_budget = int(args.max_tokens * 0.35)
        commits = load_git_history(
            rpath,
            rev_range=head_sha,
            pathspecs=list(target["history_pathspecs"]),
            max_tokens=commit_budget,
            anonymize=False,
            scrub_messages=False,
        )
        snaps = load_snapshot_at_ref(
            rpath,
            head_sha,
            pathspecs=list(target["snapshot_pathspecs"]),
            max_tokens=snap_budget,
        )
        cache_key = f"chesterton-showcase-{slug}-{head_sha[:10]}"

        for idx, pr_num in enumerate(target["pr_numbers"]):
            meta = _gh_pr_meta(repo, int(pr_num))
            diff = _gh_pr_diff(repo, int(pr_num))
            desc = f"PR #{pr_num}: {meta.get('title', '')}\n\n{(meta.get('body') or '')[:1200]}"
            res = run_consultative_review(
                client,
                pr_diff=diff,
                commit_docs=commits,
                snapshot_docs=snaps,
                pr_description=desc,
                cache_key=cache_key,
                max_context_tokens=args.max_tokens,
                reasoning_effort="high",
            )
            results.append(
                {
                    "repo": repo,
                    "repo_slug": slug,
                    "base_head_sha": head_sha,
                    "repo_call_index": idx,
                    "pr_number": int(pr_num),
                    "pr_title": meta.get("title", ""),
                    "pr_url": meta.get("url", ""),
                    "pr_updated_at": meta.get("updatedAt", ""),
                    "diff_chars": len(diff),
                    "commits_loaded": len(commits),
                    "snapshot_files_loaded": len(snaps),
                    "timestamp_utc": dt.datetime.now(dt.UTC).isoformat(),
                    **res.to_dict(),
                }
            )
            print(
                f"[{slug} #{pr_num}] level={res.verdict.advisory_level} "
                f"findings={len(res.verdict.findings)} hit={res.cache_hit_rate:.5f} "
                f"lat={res.total_s:.1f}s cost=${res.estimated_cost_usd:.4f}",
                flush=True,
            )

    payload = {
        "showcase": "chesterton_live_pr_review_dec2026",
        "read_only_no_upstream_comments": True,
        "generated_at_utc": dt.datetime.now(dt.UTC).isoformat(),
        "free_cutoff_utc": FREE_PREVIEW_CUTOFF_UTC.isoformat(),
        "total_prs": len(results),
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
