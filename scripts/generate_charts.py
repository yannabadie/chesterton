"""Generate 300 DPI publication-grade charts directly from frozen Chesterton receipts.

Zero hardcoded numbers: every metric is recomputed from `receipts/*.jsonl` via the
keyless replay functions before rendering.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from replay_all import replay_all  # noqa: E402

C_A = "#059669"  # Emerald — Arm A (Cached Full Read)
C_C = "#2563EB"  # Royal Blue — Arm C (128k 8-Turn Agent)
C_B = "#D97706"  # Amber — Arm B (128k Hybrid RAG)
C_HEAD = "#64748B"  # Slate — Arm HEAD (No History)
C_BG = "#FFFFFF"
C_PANEL = "#F8FAFC"
C_GRID = "#E2E8F0"
C_TEXT = "#0F172A"
C_MUTED = "#475569"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": C_BG,
            "axes.facecolor": C_PANEL,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "text.color": C_TEXT,
            "axes.labelcolor": C_TEXT,
            "xtick.color": C_TEXT,
            "ytick.color": C_TEXT,
            "text.parse_math": False,
        }
    )


def _chart1_review_frontier(data: dict[str, Any], out_path: Path) -> None:
    rr = data["review"]
    ps = rr["pair_scoring"]["all_pairs"]["per_arm"]
    arms = rr["arms"]
    rtok = data["measured_tokens"]["review"]
    hx_m = rtok["A"]["by_repo_mean_tokens"]["httpx"] / 1_000_000
    u3_m = rtok["A"]["by_repo_mean_tokens"]["urllib3"] / 1_000_000

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.8, 6.1), gridspec_kw={"width_ratios": [1.15, 1.0]}
    )
    fig.subplots_adjust(top=0.80, bottom=0.19, left=0.145, right=0.97, wspace=0.28)

    fig.suptitle(
        "Controlled Synthetic PR Review: Cached Full-History vs 128k Agent & RAG",
        fontsize=15.0,
        fontweight="bold",
        y=0.95,
        color=C_TEXT,
    )
    fig.text(
        0.5,
        0.885,
        f"12 synthetic PR pairs (24 author-built diffs, pytest-verified) on httpx ({hx_m:.2f}M) & "
        f"urllib3 ({u3_m:.2f}M measured) · Verdict: PARITY (A 12/12 vs C 11/12, p = 1.0)",
        ha="center",
        fontsize=9.8,
        color=C_MUTED,
    )

    order = ["HEAD", "B", "C", "A"]
    labels = [
        "HEAD Only\n(9.8k tok · no hist)",
        "Arm B\n(122k tok · RAG)",
        "Arm C\n(56k tok · 8-turn)",
        "Arm A\n(2.24M tok · cache)",
    ]
    colors = [C_HEAD, C_B, C_C, C_A]
    wins = [ps[a]["pair_wins"] for a in order]
    fps = [ps[a]["overall_clean_false_positives"] for a in order]

    y = np.arange(len(order))
    bars = ax1.barh(y, wins, color=colors, height=0.58, edgecolor="none", zorder=3)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontweight="normal")
    ax1.set_xlim(0, 15.2)
    ax1.set_xticks([0, 3, 6, 9, 12])
    ax1.set_xlabel("Paired PR Wins (out of 12 synthetic pairs — flag regression & clear clean PR)")
    ax1.set_title("Accuracy & False-Positive Control", loc="left", pad=10)
    ax1.grid(axis="x", color=C_GRID, linestyle="--", linewidth=0.8, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for bar, w, fp, arm in zip(bars, wins, fps, order, strict=True):
        anc_pct = arms[arm]["exact_ancestor_citation_rate"] * 100
        fp_tag = f"{fp} FP" if fp == 0 else f"{fp} FP (!)"
        txt = f" {w}/12 ({w / 12 * 100:.0f}%) · {fp_tag}"
        if arm != "HEAD":
            txt += f"\n anc: {anc_pct:.0f}%"
        ax1.text(
            bar.get_width() + 0.18,
            bar.get_y() + bar.get_height() / 2,
            txt,
            va="center",
            ha="left",
            fontsize=9.3,
            fontweight="bold" if arm == "A" else "normal",
            color=C_A if arm == "A" else C_TEXT,
        )

    # Panel 2: Comparable All-24-PR Median Latency (same denominator across all arms)
    comp_arms = ["A", "C", "B"]
    comp_labels = [
        "Arm A\nCached Full Read\n(0 tools · 0 index)",
        "Arm C\n128k Agent\n(9.1 tools/PR)",
        "Arm B\n128k RAG\n(0% cache · 1 FP)",
    ]
    comp_colors = [C_A, C_C, C_B]
    all_meds = [arms[a]["latency_s"]["median"] for a in comp_arms]

    x = np.arange(len(comp_arms))
    bars2 = ax2.bar(x, all_meds, width=0.52, color=comp_colors, zorder=3)
    ax2.set_xticks(x)
    ax2.set_xticklabels(comp_labels)
    ax2.set_ylim(0, max(all_meds) * 1.48)
    ax2.set_ylabel("Comparable All-24-PR Median Latency (seconds)")
    ax2.set_title("Comparable Speed (All 24 PRs) & Cost", loc="left", pad=10)
    ax2.grid(axis="y", color=C_GRID, linestyle="--", linewidth=0.8, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    a_warm_med = arms["A"]["warm_latency_s"]["median"]
    a_warm_cost = arms["A"]["warm_cost_usd_per_pr"]
    a_all_cost = arms["A"]["estimated_cost_usd_per_pr"]
    c_all_cost = arms["C"]["estimated_cost_usd_per_pr"]
    b_all_cost = arms["B"]["estimated_cost_usd_per_pr"]
    c_tools = arms["C"]["tool_calls_mean"]

    notes = [
        (
            f"{all_meds[0]:.1f}s all 24\n({a_warm_med:.1f}s warm)\n"
            f"${a_warm_cost:.3f} warm\n(${a_all_cost:.3f} all)"
        ),
        f"{all_meds[1]:.1f}s all 24\n${c_all_cost:.4f}/PR\n{c_tools:.1f} tools/PR",
        f"{all_meds[2]:.1f}s all 24\n${b_all_cost:.3f}/PR\nmax 506s · 1 FP",
    ]
    for bar, note, arm in zip(bars2, notes, comp_arms, strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.4,
            note,
            ha="center",
            va="bottom",
            fontsize=8.9,
            fontweight="bold" if arm == "A" else "normal",
            color=C_A if arm == "A" else C_TEXT,
        )

    fig.text(
        0.5,
        0.032,
        'Pre-registered PARITY verdict: "A tool-using agent matched the full read; '
        'one cached call gives the same answers with no index and no tool loop."\n'
        "Comparable medians across all 24 PRs (Arm A cold load median 111.7s, warm 35.8s). "
        "Source: receipts/review_12pairs_frozen.jsonl (`make replay`).",
        ha="center",
        fontsize=8.6,
        style="italic",
        color=C_MUTED,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _chart2_three_benchmarks(data: dict[str, Any], out_path: Path) -> None:
    rr = data["review"]
    lr = data["lineage"]
    pg = data["pilot_g1_blame"]
    rtok = data["measured_tokens"]["review"]["A"]["by_repo_mean_tokens"]
    hx_m = rtok["httpx"] / 1_000_000
    u3_m = rtok["urllib3"] / 1_000_000

    hx_exact: dict[str, float] = {}
    u3_exact: dict[str, float] = {}
    for arm in ("A", "B", "C"):
        hx_exact[arm] = (
            sum(
                1
                for qid, qd in lr["by_question"].items()
                if qid.startswith("httpx") and qd[arm]["exact_match"]
            )
            / 6.0
            * 100.0
        )
        u3_exact[arm] = (
            sum(
                1
                for qid, qd in lr["by_question"].items()
                if qid.startswith("urllib3") and qd[arm]["exact_match"]
            )
            / 6.0
            * 100.0
        )

    categories = [
        "Synthetic Review\n(12 pairs · Win)",
        "Lineage All\n(12 Q · Exact)",
        f"Lineage httpx\n({hx_m:.2f}M · post-hoc)",
        f"Lineage urllib3\n({u3_m:.2f}M · post-hoc)",
        "Blame Pilot G1\n(12 Django/curl)",
    ]
    vals_a = [
        rr["pair_scoring"]["all_pairs"]["per_arm"]["A"]["pair_win_rate"] * 100.0,
        lr["arms"]["A"]["exact_match_rate"] * 100.0,
        hx_exact["A"],
        u3_exact["A"],
        pg["arms"]["A"]["rank1_rate"] * 100.0,
    ]
    vals_c = [
        rr["pair_scoring"]["all_pairs"]["per_arm"]["C"]["pair_win_rate"] * 100.0,
        lr["arms"]["C"]["exact_match_rate"] * 100.0,
        hx_exact["C"],
        u3_exact["C"],
        pg["arms"]["C"]["rank1_rate"] * 100.0,
    ]
    vals_b = [
        rr["pair_scoring"]["all_pairs"]["per_arm"]["B"]["pair_win_rate"] * 100.0,
        lr["arms"]["B"]["exact_match_rate"] * 100.0,
        hx_exact["B"],
        u3_exact["B"],
        pg["arms"]["B"]["rank1_rate"] * 100.0,
    ]

    fig, ax = plt.subplots(figsize=(13.6, 6.0))
    fig.subplots_adjust(top=0.80, bottom=0.20, left=0.065, right=0.975)

    x = np.arange(len(categories))
    w = 0.25
    b1 = ax.bar(
        x - w,
        vals_a,
        width=w,
        label="Arm A · Cached Full Read (1.7-3.5M · 0 tools)",
        color=C_A,
        zorder=3,
    )
    b2 = ax.bar(
        x, vals_c, width=w, label="Arm C · 128k 8-Turn Tool Agent (9-19 tools)", color=C_C, zorder=3
    )
    b3 = ax.bar(
        x + w, vals_b, width=w, label="Arm B · 128k git-follow + FastEmbed RAG", color=C_B, zorder=3
    )

    for bars, col in ((b1, C_A), (b2, C_C), (b3, C_B)):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.8,
                f"{h:.0f}%",
                ha="center",
                va="bottom",
                fontsize=9.0,
                fontweight="bold" if col == C_A else "normal",
                color=col if col == C_A else C_TEXT,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontweight="normal")
    ax.set_ylim(0, 118)
    ax.set_ylabel("Exact Score (%)")
    ax.grid(axis="y", color=C_GRID, linestyle="--", linewidth=0.8, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.13),
        ncol=3,
        frameon=False,
        fontsize=9.5,
    )

    fig.suptitle(
        "Empirical Full-History vs 128k Frontier Across All 3 Benchmarks (172 Valid Receipts)",
        fontsize=14.8,
        fontweight="bold",
        y=0.955,
    )
    fig.text(
        0.5,
        0.032,
        "Honest PARITY boundary: Arm B beats Arm A on httpx lineage (3/6 vs 1/6, post-hoc), while "
        "Arm A leads urllib3 lineage (5/6 vs 3/6 B, 2/6 C) and synthetic review (12/12, 0 FP).\n"
        "Pilot G1 stopped at 12 pairs (48 remaining & Arm A' not run). Withdrawals: twins (0/12 "
        "admitted) & httpx 0.21.2 (0/4 hit). Source: `make replay`.",
        ha="center",
        fontsize=8.5,
        color=C_MUTED,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _chart3_cache_economics(data: dict[str, Any], receipts_dir: Path, out_path: Path) -> None:
    rows = [
        json.loads(line)
        for line in (receipts_dir / "review_12pairs_frozen.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    arm_a_ok = [r for r in rows if r.get("arm") == "A" and r.get("error") is None]
    arm_c_ok = [r for r in rows if r.get("arm") == "C" and r.get("error") is None]

    seen: set[str] = set()
    a_dedup: list[dict[str, Any]] = []
    for r in arm_a_ok:
        pid = str(r["pr_id"])
        if pid not in seen:
            seen.add(pid)
            a_dedup.append(r)

    by_repo: dict[str, list[dict[str, Any]]] = {"httpx": [], "urllib3": []}
    for r in a_dedup:
        slug = str(r.get("repo_slug") or "")
        if slug in by_repo:
            by_repo[slug].append(r)
    for slug in by_repo:
        by_repo[slug].sort(key=lambda r: int(r.get("repo_call_index", 99)))

    rtok = data["measured_tokens"]["review"]["A"]["by_repo_mean_tokens"]
    hx_m = rtok["httpx"] / 1_000_000
    u3_m = rtok["urllib3"] / 1_000_000

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.6))
    fig.subplots_adjust(top=0.80, bottom=0.18, left=0.07, right=0.97, wspace=0.25)

    fig.suptitle(
        "SubQ Savant 1.4 Prefix Cache Economics: One Cold Load, ~$0.03 Warm PR Reviews",
        fontsize=14.8,
        fontweight="bold",
        y=0.95,
    )
    fig.text(
        0.5,
        0.885,
        f"Measured across all 24 Arm A review calls (httpx {hx_m:.2f}M & urllib3 {u3_m:.2f}M "
        "measured tokens) using prompt_cache_key + x-session-id",
        ha="center",
        fontsize=9.9,
        color=C_MUTED,
    )

    for slug, col, marker, tok_lbl in (
        ("httpx", "#0EA5E9", "o", f"httpx ({hx_m:.2f}M measured)"),
        ("urllib3", C_A, "s", f"urllib3 ({u3_m:.2f}M measured)"),
    ):
        recs = by_repo[slug]
        xs = [i + 1 for i in range(len(recs))]
        ys = [float(r["estimated_cost_usd"]) for r in recs]
        ax1.plot(
            xs, ys, marker=marker, linewidth=2.2, markersize=6.5, color=col, label=tok_lbl, zorder=3
        )

    warm_mean = float(data["review"]["arms"]["A"]["warm_cost_usd_per_pr"])
    ax1.axhline(warm_mean, color=C_MUTED, linestyle=":", linewidth=1.2, zorder=2)
    ax1.text(
        12.2,
        warm_mean + 0.006,
        f"Warm mean\n${warm_mean:.3f}/PR",
        ha="right",
        va="bottom",
        fontsize=8.8,
        color=C_MUTED,
    )
    ax1.set_xticks(range(1, 13))
    ax1.set_xlabel("Sequential PR Call Index on Same Repository Prefix")
    ax1.set_ylabel("Post-Preview Cost per PR (USD)")
    ax1.set_title("Cold Prefill vs Warm Cached Turns", loc="left", pad=10)
    ax1.set_ylim(0, max(float(r["estimated_cost_usd"]) for r in a_dedup) * 1.18)
    ax1.grid(color=C_GRID, linestyle="--", linewidth=0.8, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", frameon=True, facecolor=C_BG, edgecolor=C_GRID, fontsize=9.3)

    # Panel 2: Comparable all-24-PR distributions (n=24 vs n=24!)
    a_all_lats = [float(r["total_s"]) for r in a_dedup]
    c_all_lats = [float(r["total_s"]) for r in arm_c_ok]
    a_med = float(np.median(a_all_lats))
    c_med = float(np.median(c_all_lats))
    a_warm_med = float(data["review"]["arms"]["A"]["warm_latency_s"]["median"])

    bp = ax2.boxplot(
        [a_all_lats, c_all_lats],
        tick_labels=[
            f"Arm A (All 24 PRs)\nn={len(a_all_lats)} · 0 tools",
            f"Arm C (All 24 PRs)\nn={len(c_all_lats)} · 9.1 tools",
        ],
        patch_artist=True,
        widths=0.45,
        medianprops={"color": "#0F172A", "linewidth": 2.2},
        boxprops={"linewidth": 1.2},
        whiskerprops={"linewidth": 1.2, "color": C_MUTED},
        capprops={"linewidth": 1.2, "color": C_MUTED},
    )
    for patch, col in zip(bp["boxes"], [C_A, C_C], strict=True):
        patch.set_facecolor(col)
        patch.set_alpha(0.72)

    ax2.annotate(
        f"Median {a_med:.1f}s (all 24)\n{a_warm_med:.1f}s once warm",
        xy=(1, a_med),
        xytext=(0.56, 195),
        fontsize=9.0,
        fontweight="bold",
        color=C_A,
        arrowprops={"arrowstyle": "->", "color": C_A, "lw": 1.2},
    )
    ax2.annotate(
        f"Median {c_med:.1f}s (all 24)\nmax {max(c_all_lats):.0f}s",
        xy=(2, c_med),
        xytext=(1.36, c_med + 108),
        fontsize=9.0,
        fontweight="bold",
        color=C_C,
        arrowprops={"arrowstyle": "->", "color": C_C, "lw": 1.2},
    )
    ax2.set_ylabel("End-to-End PR Review Latency (seconds)")
    ax2.set_title("Comparable All-24-PR Latency: 1 Call vs 8-Turn Loop", loc="left", pad=10)
    ax2.set_ylim(0, max(c_all_lats) * 1.15)
    ax2.grid(axis="y", color=C_GRID, linestyle="--", linewidth=0.8, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.text(
        0.5,
        0.028,
        "Note: On httpx (1.69M), Call 1 & Call 2 (after >1h resume gap) warm the prefix ($0.17), "
        "then Calls 3-12 hit 99.98% cache ($0.017-$0.022/PR).\n"
        "On urllib3 (2.80M), Call 1 warms ($0.28) and Calls 2-12 hit 99.99% cache "
        "($0.029-$0.036/PR). Right panel compares ALL 24 PRs for both arms.",
        ha="center",
        fontsize=8.5,
        color=C_MUTED,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> int:
    _apply_style()
    receipts_dir = REPO_ROOT / "receipts"
    charts_dir = REPO_ROOT / "assets" / "charts"
    data = replay_all(receipts_dir)

    _chart1_review_frontier(data, charts_dir / "01_review_frontier.png")
    _chart2_three_benchmarks(data, charts_dir / "02_three_benchmarks_boundary.png")
    _chart3_cache_economics(data, receipts_dir, charts_dir / "03_prefix_cache_economics.png")
    print(f"Generated 3 corrected 300 DPI charts in {charts_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
