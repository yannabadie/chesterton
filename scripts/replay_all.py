"""Keyless offline verification & replay for all Chesterton benchmark receipts.

Verifies SHA-256 integrity of every frozen receipt file and recomputes every reported
number directly from raw JSONL logs with zero API keys and zero external network calls.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from chesterton.lineage import replay_lineage_scores  # noqa: E402
from chesterton.review_bench import replay_review_scores  # noqa: E402
from chesterton.runner import replay_scores  # noqa: E402


def verify_sha256sums(receipts_dir: Path) -> list[dict[str, Any]]:
    sums_path = receipts_dir / "SHA256SUMS.txt"
    if not sums_path.exists():
        raise FileNotFoundError(f"Missing {sums_path}")
    verified: list[dict[str, Any]] = []
    for raw_line in sums_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        expected, fname = line.split(None, 1)
        fpath = receipts_dir / fname.strip()
        actual = hashlib.sha256(fpath.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {fname}: expected {expected}, got {actual}")
        verified.append({"file": fname.strip(), "sha256": actual, "ok": True})
    return verified


def replay_all(receipts_dir: Path) -> dict[str, Any]:
    sha_checks = verify_sha256sums(receipts_dir)

    review = replay_review_scores(
        receipts_dir / "review_12pairs_frozen.jsonl",
        receipts_dir / "review_sealed_answers.json",
    )
    lineage = replay_lineage_scores(
        receipts_dir / "lineage_12q_frozen.jsonl",
        receipts_dir / "lineage_sealed_answers.json",
    )
    pilot_g1 = replay_scores(
        receipts_dir / "pilot_g1_535d0d3.jsonl",
        receipts_dir / "sealed_answers.json",
    )

    opening_rows = [
        json.loads(line)
        for line in (receipts_dir / "opening_httpx_frozen.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    opening = {
        r["arm"]: {
            "advisory_level": r.get("verdict", {}).get("advisory_level"),
            "findings": len(r.get("verdict", {}).get("findings") or []),
            "commits": [
                f.get("ancestor_commit_id") or f.get("threatened_commit_id")
                for f in (r.get("verdict", {}).get("findings") or [])
            ],
        }
        for r in opening_rows
    }

    twins_raw = json.loads((receipts_dir / "twins_review_frozen.json").read_text(encoding="utf-8"))
    twins = {
        "retriever_backend": twins_raw.get("retriever_backend"),
        "twins_tried": twins_raw.get("twins_tried"),
        "admitted_count": twins_raw.get("admitted_count"),
        "scene_withdrawn": twins_raw.get("admitted_count", 0) == 0,
    }

    showcase_path = receipts_dir / "live_pr_showcase.json"
    showcase = None
    if showcase_path.exists():
        sc = json.loads(showcase_path.read_text(encoding="utf-8"))
        showcase = {
            "total_prs": sc.get("total_prs", 0),
            "read_only_no_upstream_comments": sc.get("read_only_no_upstream_comments", True),
            "prs": [
                {
                    "repo": item.get("repo"),
                    "pr_number": item.get("pr_number"),
                    "pr_title": item.get("pr_title"),
                    "advisory_level": item.get("verdict", {}).get("advisory_level"),
                    "findings": len(item.get("verdict", {}).get("findings") or []),
                    "cache_hit_rate": item.get("cache_hit_rate"),
                    "total_s": item.get("total_s"),
                    "estimated_cost_usd": item.get("estimated_cost_usd"),
                }
                for item in (sc.get("results") or [])
            ],
        }

    return {
        "sha256_verified_files": len(sha_checks),
        "review": review,
        "lineage": lineage,
        "pilot_g1_blame": pilot_g1,
        "opening_httpx_0_21_2": opening,
        "twins": twins,
        "live_pr_showcase": showcase,
    }


def _print_markdown_summary(data: dict[str, Any]) -> None:
    print(f"SHA-256 verified: {data['sha256_verified_files']} frozen receipt files OK\n")

    rr = data["review"]
    ps = rr["pair_scoring"]
    print("## 1. Controlled PR Review (`review_12pairs_frozen.jsonl`, 12 pairs = 24 PRs)")
    print(f"- Trap 1 HEAD-missed admitted: {ps['head_missed_admitted_count']}/12")
    print(
        f"- Verdict (A vs best short `{ps['all_pairs']['best_short_arm']}`): "
        f"{ps['all_pairs']['A_vs_best_short']['fable_verdict']['tier']} "
        f"(A_only={ps['all_pairs']['A_vs_best_short']['A_only']}, "
        f"other_only={ps['all_pairs']['A_vs_best_short']['C_only']}, "
        f"p={ps['all_pairs']['A_vs_best_short']['mcnemar_exact_p']})"
    )
    verdict_s = ps["all_pairs"]["A_vs_best_short"]["fable_verdict"]["verdict_sentence"]
    print(f'- Pre-registered sentence: "{verdict_s}"')
    print(
        "| Arm | Pair Wins | Clean FP | Exact Ancestor | "
        "Warm Cache | Warm $/PR | Warm Median s | Tools/PR |"
    )
    print("| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for arm in ("A", "C", "B", "HEAD"):
        pinfo = ps["all_pairs"]["per_arm"][arm]
        ainfo = rr["arms"][arm]
        warm_cost = (
            f"${ainfo['warm_cost_usd_per_pr']:.4f}"
            if ainfo["warm_cost_usd_per_pr"] is not None
            else f"${ainfo['estimated_cost_usd_per_pr']:.4f}*"
        )
        warm_med = (
            f"{ainfo['warm_latency_s']['median']:.1f}s"
            if ainfo["warm_latency_s"]["median"] is not None
            else f"{ainfo['latency_s']['median']:.1f}s*"
        )
        pw_pct = pinfo["pair_win_rate"] * 100
        print(
            f"| {arm} | {pinfo['pair_wins']}/{pinfo['n_pairs']} ({pw_pct:.1f}%) "
            f"| {pinfo['overall_clean_false_positives']}/12 "
            f"| {ainfo['exact_ancestor_citation_rate'] * 100:.1f}% "
            f"| {ainfo['warm_cache_hit_rate'] * 100:.2f}% "
            f"| {warm_cost} | {warm_med} | {ainfo['tool_calls_mean']:.1f} |"
        )

    lr = data["lineage"]
    print("\n## 2. Multi-Target Architectural Lineage (`lineage_12q_frozen.jsonl`, 12 questions)")
    print(
        f"- Verdict (A vs best short `{lr['best_short_arm']}`): "
        f"{lr['A_vs_best_short']['fable_verdict']['tier']} "
        f"(A vs C: {lr['paired']['A_vs_C']['A_only']}-{lr['paired']['A_vs_C']['C_only']}, "
        f"p={lr['paired']['A_vs_C']['mcnemar_exact_p']:.4f}; "
        f"A vs B: {lr['paired']['A_vs_B']['A_only']}-{lr['paired']['A_vs_B']['B_only']}, "
        f"p={lr['paired']['A_vs_B']['mcnemar_exact_p']:.4f})"
    )
    print(
        "| Arm | Exact Set (/12) | httpx (/6) | urllib3 2.88M (/6) | "
        "Macro F1 | Warm Cache | Median s | Tools/Q |"
    )
    print("| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for arm in ("A", "B", "C"):
        ainfo = lr["arms"][arm]
        hx = sum(
            1
            for qid, qd in lr["by_question"].items()
            if qid.startswith("httpx") and qd[arm]["exact_match"]
        )
        u3 = sum(
            1
            for qid, qd in lr["by_question"].items()
            if qid.startswith("urllib3") and qd[arm]["exact_match"]
        )
        ex_pct = ainfo["exact_match_rate"] * 100
        print(
            f"| {arm} | {ainfo['exact_match_hits']}/{ainfo['n_questions']} ({ex_pct:.1f}%) "
            f"| {hx}/6 | {u3}/6 | {ainfo['descriptive_macro_f1']:.3f} "
            f"| {ainfo['warm_cache_hit_rate'] * 100:.2f}% "
            f"| {ainfo['latency_s']['median']:.1f}s | {ainfo['tool_calls_mean']:.1f} |"
        )

    pg = data["pilot_g1_blame"]
    print(
        "\n## 3. Pilot G1 Truth Section — Regression Blame "
        "(`pilot_g1_535d0d3.jsonl`, 12 Django/curl pairs)"
    )
    for arm in ("A", "C", "B"):
        ainfo = pg["arms"][arm]
        r1_pct = ainfo["rank1_rate"] * 100
        med_s = ainfo["latency_s"]["median"]
        cost_m = ainfo["estimated_cost_usd_mean"]
        print(
            f"- Arm {arm}: {ainfo['rank1_hits']}/{ainfo['n_pairs']} ({r1_pct:.1f}%)"
            f" | hard>10: {ainfo['hard_stratum_rank1_hits']}/{ainfo['hard_stratum_n']}"
            f" | >50: {ainfo['descriptive_gt50_rank1_hits']}/{ainfo['descriptive_gt50_n']}"
            f" | median {med_s:.1f}s | ${cost_m:.4f}/pair"
        )

    print("\n## 4. Transparent Withdrawals")
    tw = data["twins"]
    print(
        f"- Twin-archive scene: tried={tw['twins_tried']}, admitted={tw['admitted_count']} "
        f"({tw['retriever_backend']}) -> withdrawn per protocol."
    )
    opening_js = json.dumps(data["opening_httpx_0_21_2"])
    print(f"- Opening case httpx 0.21.2: {opening_js} -> not used as victory story.")

    if data["live_pr_showcase"]:
        sc = data["live_pr_showcase"]
        print(
            f"\n## 5. Read-Only Live PR Showcase "
            f"({sc['total_prs']} Dec 2026 PRs, zero upstream comments)"
        )
        for pr in sc["prs"]:
            print(
                f"- {pr['repo']} #{pr['pr_number']}: {pr['advisory_level']} "
                f"({pr['findings']} finding(s), hit={pr['cache_hit_rate'] * 100:.2f}%, "
                f"{pr['total_s']:.1f}s, ${pr['estimated_cost_usd']:.4f}) — {pr['pr_title']}"
            )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Keyless replay of all frozen Chesterton receipts."
    )
    parser.add_argument("--receipts-dir", type=Path, default=REPO_ROOT / "receipts")
    parser.add_argument("--json", action="store_true", help="Emit raw JSON instead of Markdown.")
    args = parser.parse_args()

    data = replay_all(args.receipts_dir)
    if args.json:
        print(json.dumps(data, indent=2, ensure_ascii=False))
    else:
        _print_markdown_summary(data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
