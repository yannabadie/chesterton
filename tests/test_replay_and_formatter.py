"""Tests for keyless offline replay verification and consultative PR comment formatter."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from format_pr_comment import render_comment  # noqa: E402
from replay_all import replay_all, verify_sha256sums  # noqa: E402


def test_frozen_receipts_sha256_and_keyless_replay() -> None:
    receipts_dir = REPO_ROOT / "receipts"
    checks = verify_sha256sums(receipts_dir)
    assert len(checks) >= 8
    assert all(c["ok"] for c in checks)

    data = replay_all(receipts_dir)
    rr = data["review"]
    assert rr["pair_scoring"]["head_missed_admitted_count"] == 12
    assert rr["pair_scoring"]["all_pairs"]["per_arm"]["A"]["pair_wins"] == 12
    assert rr["pair_scoring"]["all_pairs"]["per_arm"]["A"]["overall_clean_false_positives"] == 0
    assert rr["pair_scoring"]["all_pairs"]["per_arm"]["C"]["pair_wins"] == 11
    assert rr["pair_scoring"]["all_pairs"]["per_arm"]["B"]["pair_wins"] == 10
    assert rr["pair_scoring"]["all_pairs"]["per_arm"]["HEAD"]["pair_wins"] == 0
    assert rr["pair_scoring"]["all_pairs"]["A_vs_best_short"]["fable_verdict"]["tier"] == "PARITY"

    lr = data["lineage"]
    assert lr["arms"]["A"]["exact_match_hits"] == 6
    assert lr["arms"]["B"]["exact_match_hits"] == 6
    assert lr["arms"]["C"]["exact_match_hits"] == 3
    assert lr["A_vs_best_short"]["fable_verdict"]["tier"] == "PARITY"

    assert data["twins"]["admitted_count"] == 0
    assert data["twins"]["scene_withdrawn"] is True


def test_render_comment_is_consultative_and_formats_findings() -> None:
    sample = {
        "verdict": {
            "advisory_level": "high_risk",
            "summary": "Removes host normalization guard added for bracketed IPv6.",
            "findings": [
                {
                    "threatened_commit_id": "abc1234",
                    "affected_file": "src/urllib3/connectionpool.py",
                    "causal_quote": "Reject invalid IPv6 host literals",
                    "input": "http://[2001:db8::1]:8080/",
                    "base_result": "Normalized safely",
                    "proposed_result": "Skips validation on ASCII fast path",
                    "rationale": "Bypasses ancestor guard abc1234.",
                    "regression_test_spec": "pytest test/test_connectionpool.py -k ipv6",
                }
            ],
        },
        "prompt_tokens": 2_880_000,
        "cache_hit_rate": 0.99985,
        "total_s": 28.4,
        "estimated_cost_usd": 0.0308,
    }
    md = render_comment(sample)
    assert "<!-- chesterton-consultative-review -->" in md
    assert "never blocks merges" in md
    assert "abc1234" in md
    assert "99.98%" in md or "99.99%" in md
    assert "$0.0308" in md
