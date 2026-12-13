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
                    "input",
                    "base_result",
                    "proposed_result",
                    "rationale",
                    "regression_test_spec",
                ],
                "properties": {
                    "threatened_commit_id": {"type": "string"},
                    "affected_file": {"type": "string"},
                    "causal_quote": {"type": "string"},
                    "input": {"type": "string"},
                    "base_result": {"type": "string"},
                    "proposed_result": {"type": "string"},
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
    "Verify the invariant still applies. Quote its commit and specify input, base result and "
    "proposed result. Otherwise return info with empty findings.\n"
    "Rules:\n"
    "1. Your review is strictly consultative (never an automatic CI merge blocker). "
    "Assign `advisory_level`: `info` (no historical invariant threatened), `caution` "
    "(touches fragile historical behavior worth human double-check), or `high_risk` "
    "(directly undermines a documented historical fix or invariant).\n"
    "2. Cite ONLY exact commit IDs present in the provided history.\n"
    "3. For each finding, include an exact causal quote from that historical commit, specify "
    "`input`, `base_result`, and `proposed_result`, and optionally include a reproducible "
    "regression test specification.\n"
    "4. Return strictly valid JSON matching:\n"
    '{"advisory_level": "info" | "caution" | "high_risk", "summary": "...", "findings": ['
    '{"threatened_commit_id": "<commit_id>", "affected_file": "path/to/file", '
    '"causal_quote": "exact quote from ancestor commit", "input": "concrete triggering input", '
    '"base_result": "behavior before PR", "proposed_result": "behavior after PR", '
    '"rationale": "...", "regression_test_spec": "optional concrete test case or null"}'
    "]}"
)


@dataclass(frozen=True)
class ReviewFinding:
    threatened_commit_id: str
    affected_file: str
    causal_quote: str
    rationale: str
    input: str = ""
    base_result: str = ""
    proposed_result: str = ""
    regression_test_spec: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "threatened_commit_id": self.threatened_commit_id,
            "affected_file": self.affected_file,
            "causal_quote": self.causal_quote,
            "input": self.input,
            "base_result": self.base_result,
            "proposed_result": self.proposed_result,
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
    raw_valid: bool = True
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
            "raw_valid": self.raw_valid,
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


def _invalid_review(
    raw_text: str,
    error: str,
    *,
    summary: str = "",
    dropped: list[str] | None = None,
) -> ReviewVerdict:
    return ReviewVerdict(
        advisory_level="info",
        summary=summary,
        findings=[],
        consultative_only=True,
        ci_blocking=False,
        raw_valid=False,
        raw_text=raw_text,
        parse_error=error,
        dropped_commit_ids=list(dropped or []),
    )


def parse_review_response(
    raw_text: str,
    *,
    allowed_commit_ids: set[str] | None = None,
) -> ReviewVerdict:
    """Strictly parse and validate a consultative PR review response.

    Every finding must cite a valid `commit_id` (within `allowed_commit_ids` when supplied)
    and provide non-empty `causal_quote`, `input`, `base_result`, `proposed_result`,
    `affected_file`, and `rationale`. Any invalid finding fails raw validation.
    """
    try:
        payload = extract_json_object(raw_text)
    except ValueError as exc:
        return _invalid_review(raw_text, str(exc))

    raw_level = payload.get("advisory_level")
    if not isinstance(raw_level, str) or raw_level not in ("info", "caution", "high_risk"):
        return _invalid_review(
            raw_text,
            f"Invalid advisory_level {raw_level!r}; expected 'info', 'caution', or 'high_risk'.",
        )
    level: AdvisoryLevel = raw_level  # type: ignore[assignment]

    raw_summary = payload.get("summary")
    if not isinstance(raw_summary, str):
        return _invalid_review(raw_text, "Field 'summary' must be a string.")
    summary = raw_summary.strip()

    raw_findings = payload.get("findings")
    if not isinstance(raw_findings, list):
        return _invalid_review(raw_text, "Field 'findings' must be a JSON array.", summary=summary)
    if len(raw_findings) > 5:
        return _invalid_review(
            raw_text,
            f"Field 'findings' exceeds maxItems=5 (got {len(raw_findings)}).",
            summary=summary,
        )
    if level == "info" and len(raw_findings) > 0:
        return _invalid_review(
            raw_text,
            "advisory_level='info' requires empty findings [].",
            summary=summary,
        )
    if level in ("caution", "high_risk") and len(raw_findings) == 0:
        return _invalid_review(
            raw_text,
            f"advisory_level={level!r} requires at least one finding.",
            summary=summary,
        )

    findings: list[ReviewFinding] = []
    dropped: list[str] = []
    for idx, item in enumerate(raw_findings):
        if not isinstance(item, dict):
            return _invalid_review(
                raw_text, f"findings[{idx}] must be an object.", summary=summary, dropped=dropped
            )
        raw_cid = item.get("threatened_commit_id")
        if raw_cid is None:
            raw_cid = item.get("commit_id")
        if not isinstance(raw_cid, str) or not raw_cid.strip():
            return _invalid_review(
                raw_text,
                f"findings[{idx}] missing non-empty threatened_commit_id.",
                summary=summary,
                dropped=dropped,
            )
        cid = raw_cid.strip()
        if allowed_commit_ids is not None and cid not in allowed_commit_ids:
            dropped.append(cid)
            return _invalid_review(
                raw_text,
                f"findings[{idx}] cites commit_id {cid!r} outside allowed window.",
                summary=summary,
                dropped=dropped,
            )

        required_fields = (
            "affected_file",
            "causal_quote",
            "input",
            "base_result",
            "proposed_result",
            "rationale",
        )
        extracted: dict[str, str] = {}
        for fname in required_fields:
            val = item.get(fname)
            if not isinstance(val, str) or not val.strip():
                return _invalid_review(
                    raw_text,
                    f"findings[{idx}].{fname} must be a non-empty string.",
                    summary=summary,
                    dropped=dropped,
                )
            extracted[fname] = val.strip()

        spec_val = item.get("regression_test_spec")
        if spec_val is not None and not isinstance(spec_val, str):
            return _invalid_review(
                raw_text,
                f"findings[{idx}].regression_test_spec must be a string or null.",
                summary=summary,
                dropped=dropped,
            )
        spec_str = spec_val.strip() if isinstance(spec_val, str) and spec_val.strip() else None

        findings.append(
            ReviewFinding(
                threatened_commit_id=cid,
                affected_file=extracted["affected_file"],
                causal_quote=extracted["causal_quote"],
                input=extracted["input"],
                base_result=extracted["base_result"],
                proposed_result=extracted["proposed_result"],
                rationale=extracted["rationale"],
                regression_test_spec=spec_str,
            )
        )

    return ReviewVerdict(
        advisory_level=level,
        summary=summary,
        findings=findings,
        consultative_only=True,
        ci_blocking=False,
        raw_valid=True,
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
    prefix, _est_tokens, included_ids, _omitted_files = build_full_context_prefix(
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
