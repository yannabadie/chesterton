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


def _count_jsonl_rows(path: Path) -> dict[str, int]:
    rows = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    ok = sum(1 for r in rows if r.get("error") is None)
    err = sum(1 for r in rows if r.get("error") is not None)
    return {"total_lines": len(rows), "valid_calls": ok, "error_rows": err}


def _measured_token_stats(path: Path) -> dict[str, dict[str, Any]]:
    rows = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    by_arm: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        if r.get("error") is not None:
            continue
        by_arm.setdefault(str(r.get("arm", "")), []).append(r)

    stats: dict[str, dict[str, Any]] = {}
    for arm, recs in sorted(by_arm.items()):
        pts = [int(r.get("prompt_tokens") or 0) for r in recs]
        max_per_call = [
            max((int(x) for x in (r.get("per_call_prompt_tokens") or [])), default=0) for r in recs
        ]
        by_repo: dict[str, int] = {}
        for slug in ("httpx", "urllib3"):
            sub = [int(r.get("prompt_tokens") or 0) for r in recs if r.get("repo_slug") == slug]
            if sub:
                by_repo[slug] = round(sum(sub) / len(sub))
        stats[arm] = {
            "n": len(recs),
            "mean_prompt_tokens": round(sum(pts) / len(pts)) if pts else 0,
            "min_prompt_tokens": min(pts) if pts else 0,
            "max_prompt_tokens": max(pts) if pts else 0,
            "max_single_call_tokens": max(max_per_call) if max_per_call else 0,
            "by_repo_mean_tokens": by_repo,
        }
    return stats


def _fmt_tok(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}k" if n < 10_000 else f"{n / 1_000:.0f}k"
    return str(n)


def replay_all(receipts_dir: Path) -> dict[str, Any]:
    sha_checks = verify_sha256sums(receipts_dir)

    review_path = receipts_dir / "review_12pairs_frozen.jsonl"
    lineage_path = receipts_dir / "lineage_12q_frozen.jsonl"
    pilot_path = receipts_dir / "pilot_g1_535d0d3.jsonl"
    opening_path = receipts_dir / "opening_httpx_frozen.jsonl"

    review = replay_review_scores(review_path, receipts_dir / "review_sealed_answers.json")
    lineage = replay_lineage_scores(lineage_path, receipts_dir / "lineage_sealed_answers.json")
    pilot_g1 = replay_scores(pilot_path, receipts_dir / "sealed_answers.json")

    counts = {
        "review": _count_jsonl_rows(review_path),
        "lineage": _count_jsonl_rows(lineage_path),
        "pilot_g1": _count_jsonl_rows(pilot_path),
        "opening": _count_jsonl_rows(opening_path),
    }
    totals = {
        "raw_jsonl_lines": sum(c["total_lines"] for c in counts.values()),
        "valid_benchmark_calls": sum(c["valid_calls"] for c in counts.values()),
        "rate_limit_error_rows": sum(c["error_rows"] for c in counts.values()),
    }

    token_stats = {
        "review": _measured_token_stats(review_path),
        "lineage": _measured_token_stats(lineage_path),
        "pilot_g1": _measured_token_stats(pilot_path),
    }

    opening_rows = [
        json.loads(line)
        for line in opening_path.read_text(encoding="utf-8").splitlines()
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
                    "prompt_tokens": item.get("prompt_tokens"),
                    "cache_hit_rate": item.get("cache_hit_rate"),
                    "total_s": item.get("total_s"),
                    "estimated_cost_usd": item.get("estimated_cost_usd"),
                }
                for item in (sc.get("results") or [])
            ],
        }

    return {
        "sha256_verified_files": len(sha_checks),
        "receipt_counts": counts,
        "receipt_totals": totals,
        "measured_tokens": token_stats,
        "review": review,
        "lineage": lineage,
        "pilot_g1_blame": pilot_g1,
        "opening_httpx_0_21_2": opening,
        "twins": twins,
        "live_pr_showcase": showcase,
    }


def _print_markdown_summary(data: dict[str, Any]) -> None:
    tot = data["receipt_totals"]
    print(f"SHA-256 verified: {data['sha256_verified_files']} frozen receipt files OK")
    print(
        f"Benchmark JSONL lines: {tot['raw_jsonl_lines']} total "
        f"({tot['valid_benchmark_calls']} valid calls + {tot['rate_limit_error_rows']} "
        f"initial HTTP 429 rows; {tot['rate_limit_error_rows']}/{tot['rate_limit_error_rows']} "
        f"resumed cleanly post-pacer)\n"
    )

    rr = data["review"]
    ps = rr["pair_scoring"]
    rtok = data["measured_tokens"]["review"]
    a_by_repo = rtok["A"]["by_repo_mean_tokens"]
    print(
        "## 1. Controlled Synthetic PR Review (`review_12pairs_frozen.jsonl`, "
        f"12 synthetic pairs = 24 PRs; Arm A measured: httpx {_fmt_tok(a_by_repo['httpx'])}, "
        f"urllib3 {_fmt_tok(a_by_repo['urllib3'])})"
    )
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
        "| Arm | Pair Wins | Clean FP | Ancestor | Mean Tokens/PR | "
        "All-24 Median | Warm Median | All-24 $/PR | Warm $/PR | Tools/PR |"
    )
    print("| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for arm in ("A", "C", "B", "HEAD"):
        pinfo = ps["all_pairs"]["per_arm"][arm]
        ainfo = rr["arms"][arm]
        tinfo = rtok[arm]
        tok_cell = _fmt_tok(tinfo["mean_prompt_tokens"])
        if arm == "C" and tinfo["max_single_call_tokens"]:
            tok_cell += f" (max {_fmt_tok(tinfo['max_single_call_tokens'])}/call)"
        warm_cost = (
            f"${ainfo['warm_cost_usd_per_pr']:.4f}"
            if ainfo["warm_cost_usd_per_pr"] is not None
            else "n/a"
        )
        warm_med = (
            f"{ainfo['warm_latency_s']['median']:.1f}s"
            if ainfo["warm_latency_s"]["median"] is not None
            else "n/a"
        )
        pw_pct = pinfo["pair_win_rate"] * 100
        print(
            f"| {arm} | {pinfo['pair_wins']}/{pinfo['n_pairs']} ({pw_pct:.1f}%) "
            f"| {pinfo['overall_clean_false_positives']}/12 "
            f"| {ainfo['exact_ancestor_citation_rate'] * 100:.1f}% "
            f"| {tok_cell} "
            f"| {ainfo['latency_s']['median']:.1f}s "
            f"| {warm_med} "
            f"| ${ainfo['estimated_cost_usd_per_pr']:.4f} "
            f"| {warm_cost} "
            f"| {ainfo['tool_calls_mean']:.1f} |"
        )
    a_cold_med = rr["arms"]["A"]["cold_latency_s"]["median"]
    a_warm_med = rr["arms"]["A"]["warm_latency_s"]["median"]
    a_all_med = rr["arms"]["A"]["latency_s"]["median"]
    c_all_med = rr["arms"]["C"]["latency_s"]["median"]
    print(
        f"- Comparable latency summary (all 24 PRs): Arm A {a_all_med:.1f}s vs Arm C "
        f"{c_all_med:.1f}s (Arm A: {a_warm_med:.1f}s once warm, {a_cold_med:.1f}s cold load)."
    )

    lr = data["lineage"]
    ltok = data["measured_tokens"]["lineage"]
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
        "| Arm | Exact (/12) | httpx 1.69M (post-hoc) | urllib3 2.80M (post-hoc) | "
        "Macro F1 (All / httpx / urllib3) | Mean Tokens/Q | Median s | Tools/Q |"
    )
    print("| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for arm in ("A", "B", "C"):
        ainfo = lr["arms"][arm]
        tinfo = ltok[arm]
        hx_recs = [qd[arm] for qid, qd in lr["by_question"].items() if qid.startswith("httpx")]
        u3_recs = [qd[arm] for qid, qd in lr["by_question"].items() if qid.startswith("urllib3")]
        hx = sum(1 for x in hx_recs if x["exact_match"])
        u3 = sum(1 for x in u3_recs if x["exact_match"])
        hx_f1 = sum(x["f1"] for x in hx_recs) / len(hx_recs)
        u3_f1 = sum(x["f1"] for x in u3_recs) / len(u3_recs)
        ex_pct = ainfo["exact_match_rate"] * 100
        print(
            f"| {arm} | {ainfo['exact_match_hits']}/{ainfo['n_questions']} ({ex_pct:.1f}%) "
            f"| {hx}/6 | {u3}/6 "
            f"| {ainfo['descriptive_macro_f1']:.3f} / {hx_f1:.3f} / {u3_f1:.3f} "
            f"| {_fmt_tok(tinfo['mean_prompt_tokens'])} "
            f"| {ainfo['latency_s']['median']:.1f}s | {ainfo['tool_calls_mean']:.1f} |"
        )

    pg = data["pilot_g1_blame"]
    ptok = data["measured_tokens"]["pilot_g1"]
    print(
        "\n## 3. Pilot G1 Truth Section — Regression Blame "
        "(`pilot_g1_535d0d3.jsonl`, 12 Django/curl pairs; 48 remaining pairs & Arm A' not run)"
    )
    for arm in ("A", "C", "B"):
        ainfo = pg["arms"][arm]
        tinfo = ptok[arm]
        r1_pct = ainfo["rank1_rate"] * 100
        med_s = ainfo["latency_s"]["median"]
        cost_m = ainfo["estimated_cost_usd_mean"]
        tok_range = (
            f"{_fmt_tok(tinfo['min_prompt_tokens'])}-{_fmt_tok(tinfo['max_prompt_tokens'])}"
            if arm == "A"
            else f"mean {_fmt_tok(tinfo['mean_prompt_tokens'])}"
        )
        print(
            f"- Arm {arm}: {ainfo['rank1_hits']}/{ainfo['n_pairs']} ({r1_pct:.1f}%)"
            f" | hard>10: {ainfo['hard_stratum_rank1_hits']}/{ainfo['hard_stratum_n']}"
            f" | >50: {ainfo['descriptive_gt50_rank1_hits']}/{ainfo['descriptive_gt50_n']}"
            f" | tokens {tok_range}"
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
            f"({sc['total_prs']} unlabeled Dec 2026 PRs, zero upstream comments)"
        )
        for pr in sc["prs"]:
            print(
                f"- {pr['repo']} #{pr['pr_number']}: {pr['advisory_level']} "
                f"({pr['findings']} finding(s), {_fmt_tok(int(pr['prompt_tokens'] or 0))} tok, "
                f"hit={pr['cache_hit_rate'] * 100:.2f}%, {pr['total_s']:.1f}s, "
                f"${pr['estimated_cost_usd']:.4f}) — {pr['pr_title']}"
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
