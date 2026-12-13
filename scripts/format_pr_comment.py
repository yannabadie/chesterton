"""Format a `chesterton review` JSON output into a consultative PR comment in Markdown.

Always exits 0 (strictly consultative; never blocks CI merges).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

BADGES = {
    "info": "INFO (no historical invariant threatened)",
    "caution": "CAUTION (touches fragile historical behavior — human review suggested)",
    "high_risk": (
        "HIGH RISK (appears to undermine a historical fix — human review strongly suggested)"
    ),
}


def render_comment(payload: dict[str, Any]) -> str:
    verdict = payload.get("verdict") or {}
    level = str(verdict.get("advisory_level") or "info")
    summary = str(verdict.get("summary") or "").strip()
    findings = verdict.get("findings") or []

    hit_pct = float(payload.get("cache_hit_rate") or 0.0) * 100.0
    cost_usd = float(payload.get("estimated_cost_usd") or 0.0)
    total_s = float(payload.get("total_s") or 0.0)
    prompt_tokens = int(payload.get("prompt_tokens") or 0)

    lines = [
        "<!-- chesterton-consultative-review -->",
        f"### Chesterton Full-History Advisory — `{BADGES.get(level, level)}`",
        "",
        "> Consultative notice only — this check never blocks merges (`ci_blocking: false`).",
        "",
        f"**Summary:** {summary or 'No historical regressions identified.'}",
        "",
    ]

    if findings:
        lines.append("#### Cited Historical Invariants")
        for idx, f in enumerate(findings, start=1):
            cid = f.get("threatened_commit_id") or f.get("ancestor_commit_id") or "unknown"
            afile = f.get("affected_file") or "unknown"
            quote = str(f.get("causal_quote") or "").strip()
            inp = str(f.get("input") or "").strip()
            base_res = str(f.get("base_result") or "").strip()
            prop_res = str(f.get("proposed_result") or "").strip()
            rationale = str(f.get("rationale") or "").strip()
            test_spec = f.get("regression_test_spec")
            lines.extend(
                [
                    f"{idx}. **Commit `{cid}`** (`{afile}`)",
                    f"   - **Historical quote:** `{quote}`",
                    f"   - **Triggering input:** {inp}",
                    f"   - **Base vs proposed:** `{base_res}` -> `{prop_res}`",
                    f"   - **Why it matters:** {rationale}",
                ]
            )
            if test_spec:
                lines.append(f"   - **Suggested check:** {test_spec}")
            lines.append("")

    lines.append(
        f"<sub>SubQ Savant 1.4 (`{prompt_tokens:,}` prompt tokens, "
        f"`{hit_pct:.2f}%` prefix cache hit, "
        f"`{total_s:.1f}s`, est. `${cost_usd:.4f}` post-preview).</sub>"
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Format Chesterton review JSON as PR Markdown.")
    parser.add_argument("input_json", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    payload = json.loads(args.input_json.read_text(encoding="utf-8"))
    md = render_comment(payload)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    else:
        print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
