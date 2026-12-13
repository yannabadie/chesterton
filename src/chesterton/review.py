"""Consultative full-history PR review (Verb 2: `chesterton review`).

Reuses the exact same cached full-history prefix (`build_full_context_prefix` +
`prompt_cache_key`) as regression blame, providing human-facing historical risk
advisories (`info` | `caution` | `high_risk`) that NEVER act as an automatic CI blocker.
"""

from __future__ import annotations

import hashlib
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from .baselines import (
    DEFAULT_FULL_CONTEXT_MAX_TOKENS,
    build_full_context_prefix,
    extract_json_object,
)
from .corpus import CorpusDocument
from .savant_client import ReasoningEffort, SavantClient

AdvisoryLevel = Literal["info", "caution", "high_risk"]

REVIEW_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["advisory_level", "summary", "findings"],
    "properties": {
        "advisory_level": {
            "type": "string",
            "enum": ["info", "caution", "high_risk"],
        },
        "summary": {"type": "string"},
        "findings": {
            "type": "array",
            "maxItems": 5,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "threatened_commit_id",
                    "affected_file",
                    "causal_quote",
                    "rationale",
                    "regression_test_spec",
                ],
                "properties": {
                    "threatened_commit_id": {"type": "string"},
                    "affected_file": {"type": "string"},
                    "causal_quote": {"type": "string"},
                    "rationale": {"type": "string"},
                    "regression_test_spec": {"type": ["string", "null"]},
                },
            },
        },
    },
}

REVIEW_SCHEMA: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "chesterton_consultative_review",
        "strict": True,
        "schema": REVIEW_JSON_SCHEMA,
    },
}

REVIEW_SYSTEM_PROMPT = (
    "You are Chesterton, a consultative historical code reviewer (Chesterton's Fence analyst). "
    "Given a repository's full commit history and a proposed Pull Request diff, determine whether "
    "the PR threatens any historical bug fix, invariant, or defensive workaround.\n"
    "Rules:\n"
    "1. Your review is strictly consultative (never an automatic CI merge blocker). "
    "Assign `advisory_level`: `info` (no historical invariant threatened), `caution` "
    "(touches fragile historical behavior worth human double-check), or `high_risk` "
    "(directly undermines a documented historical fix or invariant).\n"
    "2. Cite ONLY exact commit IDs present in the provided history (e.g. c00042).\n"
    "3. For each finding, include an exact causal quote from that historical commit and, "
    "when helpful, an optional reproducible regression test specification.\n"
    "4. Return strictly valid JSON matching:\n"
    '{"advisory_level": "info" | "caution" | "high_risk", "summary": "...", "findings": ['
    '{"threatened_commit_id": "c00042", "affected_file": "path/to/file.py", '
    '"causal_quote": "exact quote from ancestor commit", "rationale": "...", '
    '"regression_test_spec": "optional concrete test case or null"}'
    "]}"
)


@dataclass(frozen=True)
class ReviewFinding:
    threatened_commit_id: str
    affected_file: str
    causal_quote: str
    rationale: str
    regression_test_spec: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "threatened_commit_id": self.threatened_commit_id,
            "affected_file": self.affected_file,
            "causal_quote": self.causal_quote,
            "rationale": self.rationale,
            "regression_test_spec": self.regression_test_spec,
        }


@dataclass(frozen=True)
class ReviewVerdict:
    advisory_level: AdvisoryLevel
    summary: str
    findings: list[ReviewFinding]
    consultative_only: bool = True
    ci_blocking: bool = False
    raw_text: str = ""
    parse_error: str | None = None
    dropped_commit_ids: list[str] = field(default_factory=list)

    @property
    def threatened_commit_id(self) -> str | None:
        return self.findings[0].threatened_commit_id if self.findings else None

    @property
    def causal_quote(self) -> str | None:
        return self.findings[0].causal_quote if self.findings else None

    @property
    def regression_test_spec(self) -> str | None:
        return self.findings[0].regression_test_spec if self.findings else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "advisory_level": self.advisory_level,
            "consultative_only": True,
            "ci_blocking": False,
            "summary": self.summary,
            "threatened_commit_id": self.threatened_commit_id,
            "causal_quote": self.causal_quote,
            "regression_test_spec": self.regression_test_spec,
            "findings": [f.to_dict() for f in self.findings],
            "parse_error": self.parse_error,
            "dropped_commit_ids": list(self.dropped_commit_ids),
        }


@dataclass(frozen=True)
class ReviewRunResult:
    verdict: ReviewVerdict
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    total_s: float
    ttft_s: float | None
    estimated_cost_usd: float
    cache_hit_rate: float
    model: str
    cache_key: str | None
    context_sha256: str
    response_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict.to_dict(),
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "total_s": round(self.total_s, 4),
            "ttft_s": round(self.ttft_s, 4) if self.ttft_s is not None else None,
            "estimated_cost_usd": round(self.estimated_cost_usd, 6),
            "cache_hit_rate": round(self.cache_hit_rate, 6),
            "model": self.model,
            "cache_key": self.cache_key,
            "context_sha256": self.context_sha256,
            "response_id": self.response_id,
        }


def parse_review_response(
    raw_text: str,
    *,
    allowed_commit_ids: set[str] | None = None,
) -> ReviewVerdict:
    """Parse and validate a consultative PR review response."""
    try:
        payload = extract_json_object(raw_text)
    except ValueError as exc:
        return ReviewVerdict(
            advisory_level="info",
            summary="",
            findings=[],
            raw_text=raw_text,
            parse_error=str(exc),
        )

    raw_level = str(payload.get("advisory_level", "info")).strip().lower()
    level: AdvisoryLevel
    if raw_level in ("info", "caution", "high_risk"):
        level = raw_level  # type: ignore[assignment]
    else:
        level = "info"

    summary = str(payload.get("summary", "")).strip()
    raw_findings = payload.get("findings")
    if not isinstance(raw_findings, list):
        # Also tolerate flat single-finding payloads
        if payload.get("threatened_commit_id") or payload.get("commit_id"):
            raw_findings = [payload]
        else:
            raw_findings = []

    findings: list[ReviewFinding] = []
    dropped: list[str] = []
    for item in raw_findings:
        if not isinstance(item, dict):
            continue
        cid = str(item.get("threatened_commit_id") or item.get("commit_id") or "").strip()
        if not cid:
            continue
        if allowed_commit_ids is not None and cid not in allowed_commit_ids:
            dropped.append(cid)
            continue
        spec_val = item.get("regression_test_spec")
        spec_str = str(spec_val).strip() if isinstance(spec_val, str) and spec_val.strip() else None
        findings.append(
            ReviewFinding(
                threatened_commit_id=cid,
                affected_file=str(item.get("affected_file", "")).strip(),
                causal_quote=str(item.get("causal_quote", "")).strip(),
                rationale=str(item.get("rationale", "")).strip(),
                regression_test_spec=spec_str,
            )
        )
        if len(findings) >= 5:
            break

    return ReviewVerdict(
        advisory_level=level,
        summary=summary,
        findings=findings,
        consultative_only=True,
        ci_blocking=False,
        raw_text=raw_text,
        parse_error=None,
        dropped_commit_ids=dropped,
    )


def load_pr_diff(
    repo_path: str | Path | None = None,
    *,
    pr_range: str | None = None,
    diff_file: str | Path | None = None,
) -> str:
    """Load a PR diff either from a patch file or from `git diff <pr_range>`."""
    if diff_file is not None:
        return Path(diff_file).read_text(encoding="utf-8", errors="replace")
    if repo_path is not None and pr_range:
        return subprocess.check_output(
            ["git", "-C", str(repo_path), "diff", "--no-color", pr_range],
            text=True,
            errors="replace",
        )
    raise ValueError("Either `diff_file` or both `repo_path` and `pr_range` must be provided.")


def run_consultative_review(
    client: SavantClient,
    *,
    pr_diff: str,
    commit_docs: list[CorpusDocument],
    snapshot_docs: list[CorpusDocument] | None = None,
    pr_description: str = "",
    cache_key: str | None = None,
    max_context_tokens: int = DEFAULT_FULL_CONTEXT_MAX_TOKENS,
    reasoning_effort: ReasoningEffort = "high",
    use_response_format: bool = True,
) -> ReviewRunResult:
    """Run Verb 2 consultative PR review reusing the exact cached full-history prefix."""
    prefix, _est_tokens, included_ids = build_full_context_prefix(
        commit_docs, snapshot_docs, max_tokens=max_context_tokens
    )
    allowed_ids = set(included_ids)

    question_parts = [
        "Review the following proposed Pull Request against the repository's historical commits.",
        "Identify any threatened historical invariant, quote the ancestor commit, and classify "
        "the consultative advisory level (`info`, `caution`, or `high_risk`).",
        "Return ONLY valid JSON matching the review schema.",
    ]
    if pr_description.strip():
        question_parts.append(f"\nPR DESCRIPTION:\n{pr_description.strip()}")
    question_parts.append(f"\nPROPOSED PR DIFF:\n{pr_diff.strip()}")
    question = "\n".join(question_parts)

    res = client.chat_stream(
        system_prompt=REVIEW_SYSTEM_PROMPT,
        corpus_prefix=prefix,
        question=question,
        cache_key=cache_key,
        reasoning_effort=reasoning_effort,
        max_tokens=None,
        response_format=REVIEW_SCHEMA if use_response_format else None,
    )
    verdict = parse_review_response(res.content, allowed_commit_ids=allowed_ids)
    return ReviewRunResult(
        verdict=verdict,
        prompt_tokens=res.prompt_tokens,
        cached_tokens=res.cached_tokens,
        completion_tokens=res.completion_tokens,
        reasoning_tokens=res.reasoning_tokens,
        total_s=res.total_s,
        ttft_s=res.ttft_s,
        estimated_cost_usd=res.estimated_standard_cost_usd,
        cache_hit_rate=res.cache_hit_rate,
        model=res.model,
        cache_key=cache_key,
        context_sha256=hashlib.sha256(prefix.encode("utf-8")).hexdigest(),
        response_id=res.response_id,
    )
