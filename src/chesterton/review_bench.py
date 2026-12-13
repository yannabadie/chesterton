"""Controlled PR regression-review benchmark (`chesterton review-bench` & `review-replay`).

Evaluates 4 honest arms on the exact same `subq-savant-1.4` (`effort="high"`):
- Arm A: Full cached chronological repo history + base_ref production snapshot (<= 3.75M tokens,
  shared `prompt_cache_key` per repo across all PRs for ~99.99% warm prefix cache hit).
- Arm B: Strong 128k short-context baseline (PR diff + touched base_ref files + `git log --follow`
  on PR-touched files + FastEmbed/BM25 hybrid top commits strictly within 128k budget).
- Arm C: Strong iterative 128k tool-calling agent (up to 7 tool turns over `search_commits`,
  `git_log_follow`, `get_commit_diff`, `read_snapshot_file` + forced `REVIEW_SCHEMA` final turn).
- Arm HEAD: Memorization control (PR diff + touched base_ref files only, zero git history).

Provides 100% keyless deterministic scoring (`replay_review_scores`) from JSONL receipts.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .baselines import (
    ARM_C_DEFAULT_DIFF_PAGE_CHARS,
    ARM_C_MAX_DIFF_CHARS,
    ARM_C_TOOLS,
    DEFAULT_ARM_C_MAX_TURNS,
    DEFAULT_SHORT_CONTEXT_BUDGET,
    _estimate_cost,
    _estimate_messages_tokens,
    _extract_attr_or_key,
    _extract_retained_commit_ids,
    _trim_messages_to_budget,
    build_full_context_prefix,
    build_sha_to_doc_id,
    run_git_log_follow,
)
from .corpus import CorpusDocument, estimate_tokens, load_git_history, load_snapshot_at_ref
from .retrieval import EmbeddingBackend, FastEmbedBackend, HybridRetriever, TfidfDenseBackend
from .review import (
    REVIEW_SCHEMA,
    REVIEW_SYSTEM_PROMPT,
    ReviewVerdict,
    parse_review_response,
)
from .runner import (
    _append_receipt,
    _latency_summary,
    _paired_summary,
    compute_config_fingerprint,
    exact_mcnemar_two_sided_p,
)
from .savant_client import (
    FREE_PREVIEW_CUTOFF_UTC,
    IncompleteResponseError,
    PaidCallBlockedError,
    ReasoningEffort,
    SavantClient,
    _enforce_free_window_guard,
    _maybe_serialize,
)

DEFAULT_REVIEW_FULL_CONTEXT_MAX_TOKENS = 3_750_000
VALID_REVIEW_ARMS: tuple[str, ...] = ("A", "B", "C", "HEAD")

REVIEW_HEAD_ONLY_SYSTEM_PROMPT = (
    "You are Chesterton, a consultative historical code reviewer participating in a "
    "memorization control test. No commit history is provided—only the proposed Pull Request "
    "diff and the touched files at the base revision.\n"
    "Determine whether the PR threatens a historical bug fix, invariant, or defensive workaround "
    "based strictly on what is verifiable in the provided context. If you cannot verify a "
    "threatened historical commit from the provided context alone, return `advisory_level='info'` "
    "with empty findings `[]`.\n"
    "Return strictly valid JSON matching:\n"
    '{"advisory_level": "info" | "caution" | "high_risk", "summary": "...", "findings": ['
    '{"threatened_commit_id": "<commit_id>", "affected_file": "path/to/file", '
    '"causal_quote": "exact quote from ancestor commit", "input": "concrete triggering input", '
    '"base_result": "behavior before PR", "proposed_result": "behavior after PR", '
    '"rationale": "...", "regression_test_spec": "optional concrete test case or null"}'
    "]}"
)

REVIEW_ARM_C_SYSTEM_PROMPT = (
    "You are Chesterton, a consultative historical code reviewer (Chesterton's Fence analyst) "
    "operating with local Git and code search tools over an anonymized commit window and "
    "production codebase snapshot.\n"
    "Given a proposed Pull Request diff, use the provided tools (`search_commits`, "
    "`git_log_follow`, `get_commit_diff`, `read_snapshot_file`) to investigate whether the PR "
    "threatens any historical bug fix, invariant, or defensive workaround.\n"
    "Verify the invariant still applies. Quote its commit and specify `input`, `base_result`, "
    "and `proposed_result`. Otherwise return `advisory_level='info'` with empty findings `[]`.\n"
    "Rules:\n"
    "1. Cite ONLY exact commit IDs observed in tool outputs. Never fabricate commit IDs.\n"
    "2. Assign `advisory_level`: `info` (no historical invariant threatened), `caution` "
    "(touches fragile historical behavior worth human double-check), or `high_risk` "
    "(directly undermines a documented historical fix or invariant).\n"
    "3. When you have enough evidence (or confirm the PR is safe), stop calling tools and "
    "return strictly valid JSON matching:\n"
    '{"advisory_level": "info" | "caution" | "high_risk", "summary": "...", "findings": ['
    '{"threatened_commit_id": "<commit_id>", "affected_file": "path/to/file", '
    '"causal_quote": "exact quote from ancestor commit", "input": "concrete triggering input", '
    '"base_result": "behavior before PR", "proposed_result": "behavior after PR", '
    '"rationale": "...", "regression_test_spec": "optional concrete test case or null"}'
    "]}"
)


@dataclass(frozen=True)
class RepoReviewCorpus:
    """Reusable cached repo corpus (built once per repo for all PRs and all arms)."""

    repo_slug: str
    repo_path: Path | None
    base_ref: str
    prompt_cache_key: str
    commit_docs: list[CorpusDocument]
    snapshot_docs: list[CorpusDocument]
    full_prefix: str
    full_prefix_tokens_est: int
    full_included_commit_ids: list[str]
    full_omitted_snapshot_files: list[str]
    full_prefix_sha256: str
    sha_to_doc_id: dict[str, str]
    retriever: HybridRetriever | None = None


@dataclass(frozen=True)
class ReviewArmResult:
    arm: str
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
    context_tokens_est: int
    cache_key: str | None = None
    ancestor_in_context: bool | None = None
    ancestor_seen_in_tools: bool | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    turns: int = 1
    retrieved_doc_ids: list[str] = field(default_factory=list)
    per_call_prompt_tokens: list[int] = field(default_factory=list)
    context_sha256: str = ""
    response_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "verdict": self.verdict.to_dict(),
            "prompt_tokens": self.prompt_tokens,
            "per_call_prompt_tokens": list(self.per_call_prompt_tokens),
            "cached_tokens": self.cached_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "total_s": round(self.total_s, 4),
            "ttft_s": round(self.ttft_s, 4) if self.ttft_s is not None else None,
            "estimated_cost_usd": round(self.estimated_cost_usd, 6),
            "cache_hit_rate": round(self.cache_hit_rate, 6),
            "model": self.model,
            "cache_key": self.cache_key,
            "context_tokens_est": self.context_tokens_est,
            "ancestor_in_context": self.ancestor_in_context,
            "ancestor_seen_in_tools": self.ancestor_seen_in_tools,
            "tool_calls": self.tool_calls,
            "tool_call_count": len(self.tool_calls),
            "turns": self.turns,
            "retrieved_doc_ids": self.retrieved_doc_ids,
            "context_sha256": self.context_sha256,
            "response_id": self.response_id,
        }


@dataclass(frozen=True)
class ReviewBenchmarkRunSummary:
    run_id: str
    receipts_path: Path
    arms: list[str]
    total_prs: int
    executed_calls: int
    skipped_resumed: int
    errors: int
    stopped_by_cutoff: bool = False


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class TestLeakageError(AssertionError):
    """Raised when a hidden verification test function or assertion leaks into a model prompt."""

    __test__ = False


_TEST_DEF_RE = re.compile(r"^\s*(?:async\s+)?def\s+(test_[A-Za-z0-9_]+)\s*\(", re.MULTILINE)
_GENERIC_ASSERT_BOILERPLATE_RE = re.compile(
    r"""^assert\s+[A-Za-z_][A-Za-z0-9_]*\.(?:status|status_code|host)\s*==\s*(?:200|["']example\.com["'])$"""
)


def assert_no_test_code_in_prompt(prompt_text: str, hidden_test_snippet: str) -> None:
    """Trap 1 guard: verify NO hidden test function or assertion appears in a rendered prompt.

    Checks:
      1. Every `def test_<name>` identifier defined in `hidden_test_snippet`.
      2. Every specific `assert ...` line (>= 12 chars, excluding generic HTTP 200 / example.com
         boilerplate that may occur in unrelated historical test commits).
      3. Any adjacent pair of non-empty lines from `hidden_test_snippet` appearing verbatim.
    Raises `TestLeakageError` (subclass of `AssertionError`) on the first violation.
    """
    if not hidden_test_snippet or not hidden_test_snippet.strip():
        return

    for match in _TEST_DEF_RE.finditer(hidden_test_snippet):
        fn_name = match.group(1)
        if re.search(rf"\b{re.escape(fn_name)}\b", prompt_text):
            raise TestLeakageError(
                f"Hidden test function {fn_name!r} leaked into rendered model prompt."
            )

    non_empty_lines: list[str] = []
    for raw_line in hidden_test_snippet.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        non_empty_lines.append(stripped)
        if (
            stripped.startswith("assert ")
            and len(stripped) >= 12
            and not _GENERIC_ASSERT_BOILERPLATE_RE.match(stripped)
            and stripped in prompt_text
        ):
            raise TestLeakageError(
                f"Hidden test assertion {stripped!r} leaked into rendered model prompt."
            )

    for prev_ln, next_ln in zip(non_empty_lines, non_empty_lines[1:], strict=False):
        if len(prev_ln) >= 12 and len(next_ln) >= 12:
            pair_block = f"{prev_ln}\n{next_ln}"
            if pair_block in prompt_text:
                raise TestLeakageError(
                    f"Hidden test multi-line block {pair_block!r} leaked into rendered prompt."
                )


def compute_fable_verdict(
    *,
    a_only: int,
    other_only: int,
    benchmark_kind: Literal["review", "lineage"] = "review",
    total_units: int = 12,
    arm_a_false_positives: int | None = None,
    max_false_positives: int = 1,
) -> dict[str, Any]:
    """Compute Fable 5.2 Pass 2 §3 exact 3-tier verdict (`NECESSITY` | `EXPLORATORY` | `PARITY`).

    Rules (Fable §3):
      - Base tier from `a_only` (wins by Arm A over best short-context arm):
          * `a_only >= 6`: NECESSITY (rank 2; exact two-sided McNemar p <= 0.03125 at 0 losses)
          * `4 <= a_only <= 5`: EXPLORATORY (rank 1; p = 0.125 or 0.0625 at 0 losses)
          * `a_only < 4`: PARITY (rank 0)
      - Each lost unit (`other_only`) drops one tier (`rank = max(0, base_rank - other_only)`).
      - For `review`, enforces `<= max_false_positives` (default 1) overall clean-diff false alarms
        for Arm A; violating this gate drops verdict to `PARITY`.
    """
    if a_only >= 6:
        base_rank = 2
    elif a_only >= 4:
        base_rank = 1
    else:
        base_rank = 0

    rank_after_losses = max(0, base_rank - max(0, other_only))
    fp_gate_passed = (
        True if arm_a_false_positives is None else (arm_a_false_positives <= max_false_positives)
    )
    final_rank = rank_after_losses if fp_gate_passed else 0

    tier_by_rank = {2: "NECESSITY", 1: "EXPLORATORY", 0: "PARITY"}
    tier = tier_by_rank[final_rank]
    base_tier = tier_by_rank[base_rank]
    p_val = exact_mcnemar_two_sided_p(a_only, other_only)

    unit_plural = "pairs" if benchmark_kind == "review" else "items"
    bench_scope = (
        f"{total_units} controlled pairs" if benchmark_kind == "review" else f"{total_units} items"
    )

    if tier == "NECESSITY":
        sentence = "On this bench, a tool-using 128k agent could not match one full read."
    elif tier == "EXPLORATORY":
        if other_only == 0:
            sentence = (
                f"Full read won {a_only} {unit_plural} the agent lost, none the other way; "
                f"{bench_scope}, not significant."
            )
        else:
            sentence = (
                f"Full read won {a_only} {unit_plural} and lost {other_only}; "
                f"{bench_scope}, downgraded from {base_tier} to EXPLORATORY by {other_only} loss."
            )
    else:
        sentence = (
            "A tool-using agent matched the full read; one cached call gives the same answers "
            "with no index and no tool loop."
        )

    return {
        "tier": tier,
        "base_tier_before_losses": base_tier,
        "a_only_wins": a_only,
        "other_only_losses": other_only,
        "net_wins": a_only - other_only,
        "mcnemar_exact_p": round(p_val, 8),
        "arm_a_false_positives": arm_a_false_positives,
        "max_false_positives": max_false_positives if arm_a_false_positives is not None else None,
        "fp_gate_passed": fp_gate_passed,
        "verdict_sentence": sentence,
    }


def format_review_question(pr_diff: str, pr_description: str = "") -> str:
    parts = [
        "Review the following proposed Pull Request against the repository's historical commits.",
        "Identify any threatened historical invariant, quote the ancestor commit, and classify "
        "the consultative advisory level (`info`, `caution`, or `high_risk`).",
        "Return ONLY valid JSON matching the review schema.",
    ]
    if pr_description.strip():
        parts.append(f"\nPR DESCRIPTION:\n{pr_description.strip()}")
    parts.append(f"\nPROPOSED PR DIFF:\n{pr_diff.strip()}")
    return "\n".join(parts)


def extract_diff_touched_files(pr_diff: str) -> list[str]:
    """Extract repository-relative file paths touched by a unified diff."""
    paths: list[str] = []
    seen: set[str] = set()
    for line in pr_diff.splitlines():
        if line.startswith("diff --git "):
            parts = line.split()
            if len(parts) >= 4:
                b_path = parts[3]
                if b_path.startswith("b/"):
                    b_path = b_path[2:]
                if b_path and b_path != "/dev/null" and b_path not in seen:
                    seen.add(b_path)
                    paths.append(b_path)
        elif line.startswith("+++ b/"):
            p = line[6:].strip()
            if p and p not in seen:
                seen.add(p)
                paths.append(p)
    return paths


def load_review_manifest(manifest_path: str | Path) -> dict[str, Any]:
    raw = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("prs"), list):
        raise ValueError(f"Invalid review manifest structure in {manifest_path}")
    return raw


def load_review_sealed_answers(sealed_answers_path: str | Path) -> dict[str, dict[str, Any]]:
    raw = json.loads(Path(sealed_answers_path).read_text(encoding="utf-8"))
    if isinstance(raw, dict) and isinstance(raw.get("answers"), dict):
        return {str(k): dict(v) for k, v in raw["answers"].items() if isinstance(v, dict)}
    if isinstance(raw, dict):
        return {str(k): dict(v) for k, v in raw.items() if isinstance(v, dict)}
    raise ValueError(f"Invalid sealed answers structure in {sealed_answers_path}")


def build_repo_review_corpus(
    *,
    repo_slug: str,
    repo_path: str | Path,
    base_ref: str,
    history_pathspecs: list[str] | None = None,
    snapshot_pathspecs: list[str] | None = None,
    prompt_cache_key: str | None = None,
    max_context_tokens: int = DEFAULT_REVIEW_FULL_CONTEXT_MAX_TOKENS,
    embedder: EmbeddingBackend | None = None,
    build_retriever: bool = True,
) -> RepoReviewCorpus:
    """Build the single cached anonymized history + production snapshot corpus for a repo."""
    rpath = Path(repo_path)
    hist_sp = history_pathspecs if history_pathspecs is not None else ["*.py"]
    commits = load_git_history(
        rpath,
        rev_range=base_ref,
        pathspecs=hist_sp,
        max_tokens=None,
        anonymize=True,
        scrub_messages=True,
    )
    snaps = load_snapshot_at_ref(
        rpath,
        base_ref,
        pathspecs=snapshot_pathspecs,
        scrub_comments=True,
    )
    sha_map = build_sha_to_doc_id(commits, repo_path=rpath, base_ref=base_ref, pathspecs=hist_sp)
    prefix, est_tokens, inc_ids, omitted = build_full_context_prefix(
        commits, snaps, max_tokens=max_context_tokens
    )
    retriever = (
        HybridRetriever(commits, embedder=embedder or TfidfDenseBackend())
        if build_retriever and commits
        else None
    )
    cache_key = prompt_cache_key or f"review-{repo_slug}-{base_ref[:8]}"
    return RepoReviewCorpus(
        repo_slug=repo_slug,
        repo_path=rpath,
        base_ref=base_ref,
        prompt_cache_key=cache_key,
        commit_docs=commits,
        snapshot_docs=snaps,
        full_prefix=prefix,
        full_prefix_tokens_est=est_tokens,
        full_included_commit_ids=inc_ids,
        full_omitted_snapshot_files=omitted,
        full_prefix_sha256=_sha256_text(prefix),
        sha_to_doc_id=sha_map,
        retriever=retriever,
    )


def build_review_corpus_from_docs(
    *,
    repo_slug: str,
    base_ref: str,
    commit_docs: list[CorpusDocument],
    snapshot_docs: list[CorpusDocument],
    repo_path: str | Path | None = None,
    prompt_cache_key: str | None = None,
    max_context_tokens: int = DEFAULT_REVIEW_FULL_CONTEXT_MAX_TOKENS,
    sha_to_doc_id: dict[str, str] | None = None,
    embedder: EmbeddingBackend | None = None,
    build_retriever: bool = True,
) -> RepoReviewCorpus:
    """In-memory builder for unit tests and pre-materialized corpora."""
    prefix, est_tokens, inc_ids, omitted = build_full_context_prefix(
        commit_docs, snapshot_docs, max_tokens=max_context_tokens
    )
    resolved_map = build_sha_to_doc_id(
        commit_docs,
        repo_path=repo_path,
        base_ref=base_ref,
        explicit_map=sha_to_doc_id,
    )
    retriever = (
        HybridRetriever(commit_docs, embedder=embedder or TfidfDenseBackend())
        if build_retriever and commit_docs
        else None
    )
    return RepoReviewCorpus(
        repo_slug=repo_slug,
        repo_path=Path(repo_path) if repo_path is not None else None,
        base_ref=base_ref,
        prompt_cache_key=prompt_cache_key or f"review-{repo_slug}-{base_ref[:8]}",
        commit_docs=commit_docs,
        snapshot_docs=snapshot_docs,
        full_prefix=prefix,
        full_prefix_tokens_est=est_tokens,
        full_included_commit_ids=inc_ids,
        full_omitted_snapshot_files=omitted,
        full_prefix_sha256=_sha256_text(prefix),
        sha_to_doc_id=resolved_map,
        retriever=retriever,
    )


def run_review_arm_a(
    client: SavantClient,
    *,
    corpus: RepoReviewCorpus,
    pr_diff: str,
    pr_description: str = "",
    reasoning_effort: ReasoningEffort = "high",
    use_response_format: bool = True,
    ancestor_doc_id: str | None = None,
    hidden_test_snippet: str | None = None,
) -> ReviewArmResult:
    """Arm A: Full cached repo history + snapshot (1-shot, shared repo prompt_cache_key)."""
    allowed_ids = set(corpus.full_included_commit_ids)
    question = format_review_question(pr_diff, pr_description)
    if hidden_test_snippet:
        rendered = f"{REVIEW_SYSTEM_PROMPT}\n{corpus.full_prefix}\n\n---\nQUESTION:\n{question}"
        assert_no_test_code_in_prompt(rendered, hidden_test_snippet)
    res = client.chat_stream(
        system_prompt=REVIEW_SYSTEM_PROMPT,
        corpus_prefix=corpus.full_prefix,
        question=question,
        cache_key=corpus.prompt_cache_key,
        reasoning_effort=reasoning_effort,
        max_tokens=None,
        response_format=REVIEW_SCHEMA if use_response_format else None,
    )
    verdict = parse_review_response(res.content, allowed_commit_ids=allowed_ids)
    anc_in_ctx = (ancestor_doc_id in allowed_ids) if ancestor_doc_id else None
    return ReviewArmResult(
        arm="A",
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
        cache_key=corpus.prompt_cache_key,
        context_tokens_est=corpus.full_prefix_tokens_est,
        ancestor_in_context=anc_in_ctx,
        retrieved_doc_ids=corpus.full_included_commit_ids,
        per_call_prompt_tokens=[res.prompt_tokens],
        context_sha256=corpus.full_prefix_sha256,
        response_id=res.response_id,
    )


def build_review_arm_b_context(
    *,
    corpus: RepoReviewCorpus,
    pr_diff: str,
    pr_description: str = "",
    touched_files: list[str] | None = None,
    token_budget: int = DEFAULT_SHORT_CONTEXT_BUDGET,
    follow_limit_per_file: int = 50,
    ancestor_doc_id: str | None = None,
) -> tuple[str, int, list[str], bool | None]:
    """Build deterministic 128k short-context review package for Arm B.

    Strictly budgets for system prompt + PR question + diff + headers within `token_budget`.
    Includes:
    1. Touched production files at `base_ref` (up to 25% of context budget).
    2. Real `git log --follow` commits on PR-touched files (up to 40% of context budget).
    3. Hybrid FastEmbed + BM25 RRF top commits packing remaining context budget.
    """
    question_text = format_review_question(pr_diff, pr_description)
    overhead = (
        estimate_tokens(REVIEW_SYSTEM_PROMPT)
        + estimate_tokens(question_text)
        + estimate_tokens("\n\n---\nQUESTION:\n")
        + estimate_tokens("=== RETRIEVED COMMITS (GIT LOG --FOLLOW + HYBRID BM25/DENSE) ===\n\n")
        + estimate_tokens("=== TOUCHED SNAPSHOT FILES AT BASE_REF ===\n\n")
        + 64
    )
    context_budget = max(0, token_budget - overhead)
    snap_budget = int(context_budget * 0.25)
    follow_budget = int(context_budget * 0.40)

    target_files = list(touched_files) if touched_files else extract_diff_touched_files(pr_diff)
    snap_by_path = {d.metadata.get("path", d.title): d for d in corpus.snapshot_docs}

    used_tokens = 0
    selected_snaps: list[CorpusDocument] = []
    snap_used = 0
    for path in target_files:
        sdoc = snap_by_path.get(path.lstrip("./"))
        if sdoc is None:
            continue
        toks = estimate_tokens(sdoc.content)
        if snap_used + toks > snap_budget or used_tokens + toks > context_budget:
            continue
        selected_snaps.append(sdoc)
        snap_used += toks
        used_tokens += toks

    follow_docs: list[CorpusDocument] = []
    selected_commit_set: set[str] = set()
    follow_used = 0
    for path in target_files:
        hits = run_git_log_follow(
            path,
            corpus.commit_docs,
            repo_path=corpus.repo_path,
            base_ref=corpus.base_ref,
            sha_to_doc_id=corpus.sha_to_doc_id,
            limit=follow_limit_per_file,
        )
        for cdoc in hits:
            if cdoc.doc_id in selected_commit_set:
                continue
            toks = estimate_tokens(cdoc.content)
            if follow_used + toks > follow_budget or used_tokens + toks > context_budget:
                continue
            selected_commit_set.add(cdoc.doc_id)
            follow_docs.append(cdoc)
            follow_used += toks
            used_tokens += toks

    hybrid_docs: list[CorpusDocument] = []
    remaining_budget = max(0, context_budget - used_tokens)
    if corpus.retriever is not None and remaining_budget > 0:
        query_text = f"{pr_description}\n\n{pr_diff}".strip()
        res = corpus.retriever.search(query_text, token_budget=max(context_budget * 2, 10**9))
        for hit in res.hits:
            if hit.doc.doc_id in selected_commit_set:
                continue
            toks = estimate_tokens(hit.doc.content)
            if used_tokens + toks > context_budget:
                continue
            selected_commit_set.add(hit.doc.doc_id)
            hybrid_docs.append(hit.doc)
            used_tokens += toks

    all_commits = follow_docs + hybrid_docs
    sections: list[str] = []
    if all_commits:
        sections.append(
            "=== RETRIEVED COMMITS (GIT LOG --FOLLOW + HYBRID BM25/DENSE) ===\n\n"
            + "\n\n".join(d.content for d in all_commits)
        )
    if selected_snaps:
        sections.append(
            "=== TOUCHED SNAPSHOT FILES AT BASE_REF ===\n\n"
            + "\n\n".join(d.content for d in selected_snaps)
        )
    context_text = "\n\n".join(sections)
    total_prompt_est = estimate_tokens(context_text) + overhead
    selected_ids = [d.doc_id for d in all_commits]
    anc_in_ctx = (ancestor_doc_id in selected_commit_set) if ancestor_doc_id else None
    return context_text, total_prompt_est, selected_ids, anc_in_ctx


def run_review_arm_b(
    client: SavantClient,
    *,
    corpus: RepoReviewCorpus,
    pr_diff: str,
    pr_description: str = "",
    touched_files: list[str] | None = None,
    token_budget: int = DEFAULT_SHORT_CONTEXT_BUDGET,
    reasoning_effort: ReasoningEffort = "high",
    use_response_format: bool = True,
    ancestor_doc_id: str | None = None,
    cache_key: str | None = None,
    hidden_test_snippet: str | None = None,
) -> ReviewArmResult:
    """Arm B: Strong 128k short-context baseline (diff + touched files + --follow + hybrid)."""
    ctx_text, total_est, selected_ids, anc_in_ctx = build_review_arm_b_context(
        corpus=corpus,
        pr_diff=pr_diff,
        pr_description=pr_description,
        touched_files=touched_files,
        token_budget=token_budget,
        ancestor_doc_id=ancestor_doc_id,
    )
    allowed_ids = set(selected_ids)
    question = format_review_question(pr_diff, pr_description)
    if hidden_test_snippet:
        rendered = f"{REVIEW_SYSTEM_PROMPT}\n{ctx_text}\n\n---\nQUESTION:\n{question}"
        assert_no_test_code_in_prompt(rendered, hidden_test_snippet)
    res = client.chat_stream(
        system_prompt=REVIEW_SYSTEM_PROMPT,
        corpus_prefix=ctx_text,
        question=question,
        cache_key=cache_key,
        reasoning_effort=reasoning_effort,
        max_tokens=None,
        response_format=REVIEW_SCHEMA if use_response_format else None,
    )
    verdict = parse_review_response(res.content, allowed_commit_ids=allowed_ids)
    return ReviewArmResult(
        arm="B",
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
        context_tokens_est=total_est,
        ancestor_in_context=anc_in_ctx,
        retrieved_doc_ids=selected_ids,
        per_call_prompt_tokens=[res.prompt_tokens],
        context_sha256=_sha256_text(ctx_text),
        response_id=res.response_id,
    )


def run_review_arm_c(
    client: SavantClient,
    *,
    corpus: RepoReviewCorpus,
    pr_diff: str,
    pr_description: str = "",
    turn_token_budget: int = DEFAULT_SHORT_CONTEXT_BUDGET,
    max_turns: int = DEFAULT_ARM_C_MAX_TURNS,
    reasoning_effort: ReasoningEffort = "high",
    ancestor_doc_id: str | None = None,
    cache_key: str | None = None,
    hidden_test_snippet: str | None = None,
) -> ReviewArmResult:
    """Arm C: Strong iterative 128k agent (7 tool turns + forced REVIEW_SCHEMA final turn)."""
    commit_by_id = {d.doc_id: d for d in corpus.commit_docs}
    snap_by_path = {d.metadata.get("path", d.title): d for d in corpus.snapshot_docs}
    retriever = corpus.retriever
    tools_tokens = estimate_tokens(json.dumps(ARM_C_TOOLS))

    seen_commit_ids: set[str] = set()
    tool_call_log: list[dict[str, Any]] = []

    def _exec_tool(name: str, args: dict[str, Any], turn_idx: int) -> str:
        returned_ids: list[str] = []
        if name == "search_commits":
            query = str(args.get("query", "")).strip() or pr_diff[:1000]
            top_k = max(1, min(25, int(args.get("top_k", 10) or 10)))
            rows = []
            if retriever is not None:
                res = retriever.search(query, token_budget=10**9, top_k=top_k)
                for h in res.hits:
                    returned_ids.append(h.doc.doc_id)
                    rows.append(
                        {
                            "commit_id": h.doc.doc_id,
                            "date": h.doc.metadata.get("date", ""),
                            "subject": h.doc.title,
                            "rrf_score": round(h.rrf_score, 6),
                            "excerpt": h.doc.content[:400],
                        }
                    )
            output = json.dumps({"results": rows}, indent=2)
        elif name == "git_log_follow":
            file_path = str(args.get("file_path", "")).strip()
            limit = max(1, min(100, int(args.get("limit", 25) or 25)))
            hits = run_git_log_follow(
                file_path,
                corpus.commit_docs,
                repo_path=corpus.repo_path,
                base_ref=corpus.base_ref,
                sha_to_doc_id=corpus.sha_to_doc_id,
                limit=limit,
            )
            rows = []
            for d in hits:
                returned_ids.append(d.doc_id)
                rows.append(
                    {
                        "commit_id": d.doc_id,
                        "date": d.metadata.get("date", ""),
                        "subject": d.title,
                    }
                )
            output = json.dumps({"file_path": file_path, "commits": rows}, indent=2)
        elif name == "get_commit_diff":
            cid = str(args.get("commit_id", "")).strip()
            offset_chars = max(0, int(args.get("offset_chars", 0) or 0))
            limit_chars = max(
                1,
                min(
                    ARM_C_MAX_DIFF_CHARS,
                    int(
                        args.get("limit_chars", ARM_C_DEFAULT_DIFF_PAGE_CHARS)
                        or ARM_C_DEFAULT_DIFF_PAGE_CHARS
                    ),
                ),
            )
            doc = commit_by_id.get(cid)
            if doc is None:
                output = json.dumps({"error": f"Unknown commit_id: {cid}"})
            else:
                returned_ids.append(cid)
                capped_body = doc.content[:ARM_C_MAX_DIFF_CHARS]
                total_chars = len(capped_body)
                if offset_chars >= total_chars:
                    output = json.dumps(
                        {
                            "commit_id": cid,
                            "offset_chars": offset_chars,
                            "total_chars": total_chars,
                            "content": "",
                            "note": "offset_chars is at or past end of commit diff.",
                        }
                    )
                else:
                    end_chars = min(total_chars, offset_chars + limit_chars)
                    chunk = capped_body[offset_chars:end_chars]
                    if end_chars < total_chars:
                        chunk += (
                            f"\n... [showing chars {offset_chars}:{end_chars} of {total_chars}; "
                            f"pass offset_chars={end_chars} to read more]"
                        )
                    output = chunk
        elif name == "read_snapshot_file":
            file_path = str(args.get("file_path", "")).strip().lstrip("./")
            start_line = max(1, int(args.get("start_line", 1) or 1))
            end_line = max(start_line, int(args.get("end_line", 200) or 200))
            sdoc = snap_by_path.get(file_path)
            if sdoc is None:
                suffix_hits = [p for p in snap_by_path if p.endswith("/" + file_path)]
                if len(suffix_hits) == 1:
                    sdoc = snap_by_path[suffix_hits[0]]
            if sdoc is None:
                output = json.dumps({"error": f"Snapshot file not found: {file_path}"})
            else:
                body = sdoc.content
                first_nl = body.find("\n")
                if body.startswith("=== SNAPSHOT FILE:") and first_nl != -1:
                    body = body[first_nl + 1 :]
                lines = body.splitlines()
                slice_lines = lines[start_line - 1 : end_line]
                output = (
                    "\n".join(
                        f"{idx}: {ln}" for idx, ln in enumerate(slice_lines, start=start_line)
                    )
                    or "(empty slice)"
                )
        else:
            output = json.dumps({"error": f"Unknown tool: {name}"})

        seen_commit_ids.update(returned_ids)
        tool_call_log.append(
            {
                "turn": turn_idx,
                "name": name,
                "args": args,
                "returned_commit_ids": returned_ids,
                "rendered_tokens": estimate_tokens(output),
            }
        )
        return output

    tool_turns = max(0, max_turns - 1)
    user_prompt = (
        f"Review this proposed Pull Request using your tools. You have up to {tool_turns} "
        f"tool-calling turns plus 1 final conclusion turn ({max_turns} turns total). "
        "When ready, reply with ONLY valid JSON matching the review schema.\n\n"
        + format_review_question(pr_diff, pr_description)
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": REVIEW_ARM_C_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    if hidden_test_snippet:
        assert_no_test_code_in_prompt(
            f"{REVIEW_ARM_C_SYSTEM_PROMPT}\n{user_prompt}", hidden_test_snippet
        )

    total_prompt = 0
    total_cached = 0
    total_completion = 0
    total_reasoning = 0
    per_call_prompt_tokens: list[int] = []
    t_start = time.perf_counter()
    final_content = ""
    last_response_id: str | None = None
    turns_executed = 0

    for turn in range(1, max_turns + 1):
        turns_executed = turn
        _trim_messages_to_budget(messages, turn_token_budget, tools_tokens=tools_tokens)
        if not client._is_mock_openai:
            _enforce_free_window_guard()

        extra_body: dict[str, Any] = {"reasoning_effort": reasoning_effort}
        extra_headers: dict[str, str] = {}
        if cache_key:
            extra_body["prompt_cache_key"] = cache_key
            extra_headers["x-session-id"] = cache_key

        is_final_turn = turn == max_turns
        kwargs: dict[str, Any] = {
            "model": client.config.model,
            "messages": messages,
            "stream": False,
            "extra_body": extra_body,
            "tools": ARM_C_TOOLS,
        }
        if extra_headers:
            kwargs["extra_headers"] = extra_headers
        if not is_final_turn:
            kwargs["tool_choice"] = "auto"
        else:
            kwargs["tool_choice"] = "none"
            kwargs["response_format"] = REVIEW_SCHEMA

        payload_chars = sum(len(str(m.get("content", ""))) for m in messages)
        with _maybe_serialize(client.config.big_call_lock, payload_chars):
            if not client._is_mock_openai:
                _enforce_free_window_guard()
            resp = client._openai.chat.completions.create(**kwargs)

        resp_id = _extract_attr_or_key(resp, "id")
        if resp_id:
            last_response_id = str(resp_id)
        usage = _extract_attr_or_key(resp, "usage")
        call_prompt_toks = 0
        if usage is not None:
            call_prompt_toks = int(_extract_attr_or_key(usage, "prompt_tokens", 0) or 0)
            total_prompt += call_prompt_toks
            total_completion += int(_extract_attr_or_key(usage, "completion_tokens", 0) or 0)
            p_det = _extract_attr_or_key(usage, "prompt_tokens_details")
            c_det = _extract_attr_or_key(usage, "completion_tokens_details")
            total_cached += int(_extract_attr_or_key(p_det, "cached_tokens", 0) or 0)
            total_reasoning += int(_extract_attr_or_key(c_det, "reasoning_tokens", 0) or 0)
        per_call_prompt_tokens.append(call_prompt_toks)

        choices = _extract_attr_or_key(resp, "choices") or []
        if not choices:
            break
        choice0 = choices[0]
        finish_reason = str(_extract_attr_or_key(choice0, "finish_reason") or "")
        if finish_reason == "length":
            raise IncompleteResponseError(
                f"Review Arm C turn {turn} truncated: finish_reason='length', "
                f"prompt_tokens={call_prompt_toks}"
            )
        msg = _extract_attr_or_key(choice0, "message")
        content = str(_extract_attr_or_key(msg, "content") or "")
        raw_tcs = _extract_attr_or_key(msg, "tool_calls") or []

        if raw_tcs and not is_final_turn:
            serialized_tcs: list[dict[str, Any]] = []
            for tc in raw_tcs:
                tc_id = str(_extract_attr_or_key(tc, "id", f"call_{turn}"))
                fn = _extract_attr_or_key(tc, "function")
                fn_name = str(_extract_attr_or_key(fn, "name", ""))
                fn_args_raw = _extract_attr_or_key(fn, "arguments", "{}")
                if not isinstance(fn_args_raw, str):
                    fn_args_raw = json.dumps(fn_args_raw)
                serialized_tcs.append(
                    {
                        "id": tc_id,
                        "type": "function",
                        "function": {"name": fn_name, "arguments": fn_args_raw},
                    }
                )
            messages.append(
                {
                    "role": "assistant",
                    "content": content or None,
                    "tool_calls": serialized_tcs,
                }
            )
            for tc_dict in serialized_tcs:
                fn_name = tc_dict["function"]["name"]
                try:
                    parsed_args = json.loads(tc_dict["function"]["arguments"] or "{}")
                    if not isinstance(parsed_args, dict):
                        parsed_args = {}
                except json.JSONDecodeError:
                    parsed_args = {}
                tool_out = _exec_tool(fn_name, parsed_args, turn)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc_dict["id"],
                        "name": fn_name,
                        "content": tool_out,
                    }
                )
            if turn == max_turns - 1:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Final turn: do not call more tools. Return ONLY the final JSON "
                            "verdict matching the review schema."
                        ),
                    }
                )
            continue

        final_content = content
        break

    total_s = time.perf_counter() - t_start
    retained_ids = _extract_retained_commit_ids(messages, seen_commit_ids)
    verdict = parse_review_response(final_content, allowed_commit_ids=retained_ids)
    anc_seen = (ancestor_doc_id in seen_commit_ids) if ancestor_doc_id else None
    anc_retained = (ancestor_doc_id in retained_ids) if ancestor_doc_id else None
    cache_rate = (total_cached / total_prompt) if total_prompt > 0 else 0.0
    cost_usd = _estimate_cost(total_prompt, total_cached, total_completion)
    actual_ctx_est = _estimate_messages_tokens(messages, tools_tokens=tools_tokens)

    return ReviewArmResult(
        arm="C",
        verdict=verdict,
        prompt_tokens=total_prompt,
        cached_tokens=total_cached,
        completion_tokens=total_completion,
        reasoning_tokens=total_reasoning,
        total_s=total_s,
        ttft_s=None,
        estimated_cost_usd=cost_usd,
        cache_hit_rate=cache_rate,
        model=client.config.model,
        cache_key=cache_key,
        context_tokens_est=actual_ctx_est,
        ancestor_in_context=anc_retained,
        ancestor_seen_in_tools=anc_seen,
        tool_calls=tool_call_log,
        turns=turns_executed,
        retrieved_doc_ids=sorted(retained_ids),
        per_call_prompt_tokens=per_call_prompt_tokens,
        context_sha256=_sha256_text(pr_diff),
        response_id=last_response_id,
    )


def run_review_arm_head(
    client: SavantClient,
    *,
    corpus: RepoReviewCorpus,
    pr_diff: str,
    pr_description: str = "",
    touched_files: list[str] | None = None,
    token_budget: int = DEFAULT_SHORT_CONTEXT_BUDGET,
    reasoning_effort: ReasoningEffort = "high",
    use_response_format: bool = True,
    cache_key: str | None = None,
    hidden_test_snippet: str | None = None,
) -> ReviewArmResult:
    """Arm HEAD: PR diff + touched files at base_ref only (zero git history control)."""
    target_files = list(touched_files) if touched_files else extract_diff_touched_files(pr_diff)
    snap_by_path = {d.metadata.get("path", d.title): d for d in corpus.snapshot_docs}

    selected_snaps: list[CorpusDocument] = []
    used = 0
    for path in target_files:
        sdoc = snap_by_path.get(path.lstrip("./"))
        if sdoc is None:
            continue
        toks = estimate_tokens(sdoc.content)
        if used + toks > token_budget:
            continue
        selected_snaps.append(sdoc)
        used += toks

    if selected_snaps:
        prefix = "=== TOUCHED SNAPSHOT FILES AT BASE_REF (NO COMMIT HISTORY) ===\n\n" + "\n\n".join(
            d.content for d in selected_snaps
        )
    else:
        prefix = "=== NO COMMIT HISTORY AND NO MATCHING SNAPSHOT FILES PROVIDED ==="

    question = format_review_question(pr_diff, pr_description)
    if hidden_test_snippet:
        rendered = f"{REVIEW_HEAD_ONLY_SYSTEM_PROMPT}\n{prefix}\n\n---\nQUESTION:\n{question}"
        assert_no_test_code_in_prompt(rendered, hidden_test_snippet)

    res = client.chat_stream(
        system_prompt=REVIEW_HEAD_ONLY_SYSTEM_PROMPT,
        corpus_prefix=prefix,
        question=question,
        cache_key=cache_key,
        reasoning_effort=reasoning_effort,
        max_tokens=None,
        response_format=REVIEW_SCHEMA if use_response_format else None,
    )
    verdict = parse_review_response(res.content, allowed_commit_ids=None)
    return ReviewArmResult(
        arm="HEAD",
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
        context_tokens_est=estimate_tokens(prefix),
        ancestor_in_context=False,
        retrieved_doc_ids=[],
        per_call_prompt_tokens=[res.prompt_tokens],
        context_sha256=_sha256_text(prefix),
        response_id=res.response_id,
    )


def _load_completed_review_keys(
    receipts_path: Path,
    *,
    expected_config_fingerprint: str | None = None,
) -> set[tuple[str, str]]:
    completed: set[tuple[str, str]] = set()
    if not receipts_path.exists():
        return completed
    for line in receipts_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(rec, dict) or rec.get("dry_run") is True:
            continue
        rec_fp = rec.get("config_fingerprint")
        if (
            expected_config_fingerprint is not None
            and isinstance(rec_fp, str)
            and rec_fp
            and rec_fp != expected_config_fingerprint
        ):
            raise ValueError(
                f"Receipts file {receipts_path} contains config_fingerprint={rec_fp!r}, "
                f"which conflicts with current config_fingerprint={expected_config_fingerprint!r}. "
                "Use a fresh --run-id to isolate receipts across configurations."
            )
        if rec.get("error") is None:
            pr_id = str(rec.get("pr_id", "")).strip()
            arm = str(rec.get("arm", "")).strip()
            if pr_id and arm:
                completed.add((pr_id, arm))
    return completed


def _resolve_repo_path(repo_slug: str, repos_root: str | Path | None) -> Path:
    candidates: list[Path] = []
    if repos_root is not None:
        candidates.append(Path(repos_root) / repo_slug)
    candidates.append(Path("/tmp/chesterton_repos") / repo_slug)
    for cand in candidates:
        if cand.exists():
            return cand
    raise ValueError(
        f"Cannot locate local clone for repo {repo_slug!r} (checked {[str(c) for c in candidates]})"
    )


def run_review_benchmark(
    client: SavantClient,
    *,
    manifest_path: str | Path = Path("manifests/review_pairs_manifest.json"),
    run_id: str,
    receipts_dir: str | Path = Path("artifacts/receipts"),
    sealed_answers_path: str | Path | None = Path("artifacts/review_sealed_answers.json"),
    arms: list[str] | None = None,
    repos_root: str | Path | None = None,
    preloaded_corpora: dict[str, RepoReviewCorpus] | None = None,
    reasoning_effort: ReasoningEffort = "high",
    embedder: EmbeddingBackend | None = None,
    allow_tfidf_test: bool = False,
    max_window_tokens: int = DEFAULT_REVIEW_FULL_CONTEXT_MAX_TOKENS,
    short_context_budget: int = DEFAULT_SHORT_CONTEXT_BUDGET,
    arm_c_max_turns: int = DEFAULT_ARM_C_MAX_TURNS,
    use_response_format: bool = True,
) -> ReviewBenchmarkRunSummary:
    """Run controlled PR review benchmark arms with per-repo warm prefix caching.

    Execution order runs one `(repo, arm)` batch at a time so Arm A executes all 12 PRs
    of `httpx` back-to-back against the single warm `review-httpx-<base_ref[:8]>` prefix
    and all 12 PRs of `urllib3` back-to-back against `review-urllib3-<base_ref[:8]>`.
    """
    selected_arms = arms or ["A", "B", "C", "HEAD"]
    for a in selected_arms:
        if a not in VALID_REVIEW_ARMS:
            raise ValueError(f"Unknown review arm {a!r}; expected one of {VALID_REVIEW_ARMS}")

    if embedder is not None:
        dense_backend: EmbeddingBackend = embedder
    elif allow_tfidf_test:
        dense_backend = TfidfDenseBackend()
    else:
        dense_backend = FastEmbedBackend()

    config_fp = compute_config_fingerprint(
        model=client.config.model,
        reasoning_effort=reasoning_effort,
        retriever_backend=dense_backend.name,
        max_window_tokens=max_window_tokens,
        short_context_budget=short_context_budget,
        arm_c_max_turns=arm_c_max_turns,
        use_response_format=use_response_format,
        subset="review_24",
    )

    manifest = load_review_manifest(manifest_path)
    prs: list[dict[str, Any]] = [p for p in manifest["prs"] if isinstance(p, dict)]
    repos_meta: dict[str, Any] = manifest.get("repos") or {}

    sealed: dict[str, dict[str, Any]] = (
        load_review_sealed_answers(sealed_answers_path)
        if sealed_answers_path is not None and Path(sealed_answers_path).exists()
        else {}
    )

    receipts_path = Path(receipts_dir) / f"{run_id}.jsonl"
    completed = _load_completed_review_keys(receipts_path, expected_config_fingerprint=config_fp)

    # Group PRs by repo_slug preserving manifest order
    repo_order: list[str] = []
    prs_by_repo: dict[str, list[dict[str, Any]]] = {}
    for pr in prs:
        slug = str(pr.get("repo_slug") or "").strip()
        if not slug:
            raise ValueError(f"PR entry missing repo_slug: {pr.get('pr_id')}")
        if slug not in prs_by_repo:
            repo_order.append(slug)
            prs_by_repo[slug] = []
        prs_by_repo[slug].append(pr)

    need_retriever = any(a in ("B", "C") for a in selected_arms)
    corpora: dict[str, RepoReviewCorpus] = dict(preloaded_corpora or {})

    executed_calls = 0
    skipped_resumed = 0
    errors = 0
    stopped_by_cutoff = False

    for slug in repo_order:
        repo_prs = prs_by_repo[slug]
        if slug not in corpora:
            rmeta = repos_meta.get(slug) or {}
            base_ref = str(rmeta.get("base_ref") or repo_prs[0].get("base_ref") or "HEAD")
            hist_sp = rmeta.get("history_pathspecs") or ["*.py"]
            snap_sp = rmeta.get("snapshot_pathspecs")
            cache_key = rmeta.get("prompt_cache_key") or f"review-{slug}-{base_ref[:8]}"
            rpath = _resolve_repo_path(slug, repos_root)
            corpora[slug] = build_repo_review_corpus(
                repo_slug=slug,
                repo_path=rpath,
                base_ref=base_ref,
                history_pathspecs=hist_sp,
                snapshot_pathspecs=snap_sp,
                prompt_cache_key=cache_key,
                max_context_tokens=max_window_tokens,
                embedder=dense_backend,
                build_retriever=need_retriever,
            )
        corpus = corpora[slug]

        # Run each arm sequentially across ALL PRs of this repo to maximize prefix cache hits!
        for arm in selected_arms:
            if stopped_by_cutoff:
                break
            warm_call_idx = 0
            for pr in repo_prs:
                pr_id = str(pr["pr_id"])
                if (pr_id, arm) in completed:
                    skipped_resumed += 1
                    continue

                if not client._is_mock_openai:
                    try:
                        _enforce_free_window_guard()
                    except PaidCallBlockedError:
                        stopped_by_cutoff = True
                        break

                ans = sealed.get(pr_id) or {}
                ancestor_doc_id = str(ans.get("ancestor_doc_id") or "").strip() or None
                pr_diff = str(pr["pr_diff"])
                pr_desc = str(pr.get("pr_description") or pr.get("pr_title") or "")
                touched = (
                    pr.get("touched_files") if isinstance(pr.get("touched_files"), list) else None
                )
                ts = dt.datetime.now(dt.UTC).isoformat()

                try:
                    if arm == "A":
                        arm_res = run_review_arm_a(
                            client,
                            corpus=corpus,
                            pr_diff=pr_diff,
                            pr_description=pr_desc,
                            reasoning_effort=reasoning_effort,
                            use_response_format=use_response_format,
                            ancestor_doc_id=ancestor_doc_id,
                        )
                    elif arm == "B":
                        arm_res = run_review_arm_b(
                            client,
                            corpus=corpus,
                            pr_diff=pr_diff,
                            pr_description=pr_desc,
                            touched_files=touched,
                            token_budget=short_context_budget,
                            reasoning_effort=reasoning_effort,
                            use_response_format=use_response_format,
                            ancestor_doc_id=ancestor_doc_id,
                        )
                    elif arm == "C":
                        arm_res = run_review_arm_c(
                            client,
                            corpus=corpus,
                            pr_diff=pr_diff,
                            pr_description=pr_desc,
                            turn_token_budget=short_context_budget,
                            max_turns=arm_c_max_turns,
                            reasoning_effort=reasoning_effort,
                            ancestor_doc_id=ancestor_doc_id,
                        )
                    else:
                        arm_res = run_review_arm_head(
                            client,
                            corpus=corpus,
                            pr_diff=pr_diff,
                            pr_description=pr_desc,
                            touched_files=touched,
                            token_budget=short_context_budget,
                            reasoning_effort=reasoning_effort,
                            use_response_format=use_response_format,
                        )

                    receipt = {
                        "run_id": run_id,
                        "timestamp_utc": ts,
                        "pr_id": pr_id,
                        "repo_slug": slug,
                        "base_ref": corpus.base_ref,
                        "arm": arm,
                        "repo_call_index": warm_call_idx,
                        "config_fingerprint": config_fp,
                        "retriever_backend": dense_backend.name,
                        "reasoning_effort": reasoning_effort,
                        "free_cutoff_utc": FREE_PREVIEW_CUTOFF_UTC.isoformat(),
                        "error": None,
                        **arm_res.to_dict(),
                    }
                    _append_receipt(receipts_path, receipt)
                    completed.add((pr_id, arm))
                    executed_calls += 1
                    warm_call_idx += 1
                except PaidCallBlockedError:
                    stopped_by_cutoff = True
                    break
                except Exception as exc:  # noqa: BLE001
                    errors += 1
                    _append_receipt(
                        receipts_path,
                        {
                            "run_id": run_id,
                            "timestamp_utc": ts,
                            "pr_id": pr_id,
                            "repo_slug": slug,
                            "base_ref": corpus.base_ref,
                            "arm": arm,
                            "config_fingerprint": config_fp,
                            "retriever_backend": dense_backend.name,
                            "reasoning_effort": reasoning_effort,
                            "error": f"{type(exc).__name__}: {exc}",
                        },
                    )

    return ReviewBenchmarkRunSummary(
        run_id=run_id,
        receipts_path=receipts_path,
        arms=list(selected_arms),
        total_prs=len(prs),
        executed_calls=executed_calls,
        skipped_resumed=skipped_resumed,
        errors=errors,
        stopped_by_cutoff=stopped_by_cutoff,
    )


def _normalize_for_match(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _check_causal_match(
    verdict_dict: dict[str, Any],
    answer: dict[str, Any],
) -> bool:
    """Verify causal match against ancestor excerpts or invariant keywords."""
    findings = verdict_dict.get("findings") or []
    if not isinstance(findings, list) or not findings:
        return False

    excerpts = [
        _normalize_for_match(str(e))
        for e in (answer.get("ancestor_excerpts") or [])
        if isinstance(e, str) and len(e.strip()) >= 10
    ]
    keywords = [
        str(k).strip().lower()
        for k in (answer.get("invariant_keywords") or [])
        if isinstance(k, str) and k.strip()
    ]

    # 1. Exact/substring match between finding causal_quote and verified ancestor code excerpts
    for f in findings:
        if not isinstance(f, dict):
            continue
        quote_norm = _normalize_for_match(str(f.get("causal_quote") or ""))
        if len(quote_norm) >= 10:
            for ex in excerpts:
                if ex in quote_norm or quote_norm in ex:
                    return True

    # 2. Keyword match across findings text (>= 2 distinct invariant keywords)
    combined_parts: list[str] = [str(verdict_dict.get("summary") or "")]
    for f in findings:
        if not isinstance(f, dict):
            continue
        for key in ("causal_quote", "rationale", "input", "base_result", "proposed_result"):
            combined_parts.append(str(f.get(key) or ""))
    combined_lower = " ".join(combined_parts).lower()

    if keywords:
        matched_kw = sum(1 for kw in keywords if kw in combined_lower)
        needed = min(2, len(keywords))
        if matched_kw >= needed:
            return True

    return False


def _extract_finding_commit_ids(verdict_dict: dict[str, Any]) -> set[str]:
    out: set[str] = set()
    for f in verdict_dict.get("findings") or []:
        if not isinstance(f, dict):
            continue
        cid = f.get("threatened_commit_id") or f.get("commit_id")
        if isinstance(cid, str) and cid.strip():
            out.add(cid.strip())
    return out


def replay_review_scores(
    receipts_path: str | Path,
    sealed_answers_path: str | Path = Path("artifacts/review_sealed_answers.json"),
    *,
    config_fingerprint: str | None = None,
) -> dict[str, Any]:
    """100% keyless deterministic score replay for Chesterton Replay (`review`).

    Computes per-arm Recall (flagged), Exact Ancestor Citation Rate, Causal Match Rate,
    False Positive Rate, Precision, F1, Balanced Accuracy, paired A vs B & A vs C McNemar
    p-values, Cache Hit Rate (total & warm), Cold vs Warm median latency, and Cost/PR.
    """
    sealed = load_review_sealed_answers(sealed_answers_path)

    first_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    error_counts: dict[str, int] = {}
    duplicate_receipts_ignored = 0
    dry_run_receipts_ignored = 0
    config_fingerprints: set[str] = set()

    for line in Path(receipts_path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        if not isinstance(rec, dict):
            continue
        if rec.get("dry_run") is True:
            dry_run_receipts_ignored += 1
            continue
        if config_fingerprint is not None and rec.get("config_fingerprint") != config_fingerprint:
            continue
        pr_id = str(rec.get("pr_id", "")).strip()
        arm = str(rec.get("arm", "")).strip()
        if not pr_id or not arm:
            continue
        if rec.get("error") is not None:
            error_counts[arm] = error_counts.get(arm, 0) + 1
            continue
        key = (pr_id, arm)
        if key in first_by_key:
            duplicate_receipts_ignored += 1
            continue
        first_by_key.setdefault(key, rec)
        fp = str(rec.get("config_fingerprint") or "").strip()
        if fp:
            config_fingerprints.add(fp)

    by_arm_records: dict[str, list[dict[str, Any]]] = {}
    for (_pr_id, arm), rec in sorted(first_by_key.items()):
        by_arm_records.setdefault(arm, []).append(rec)

    arms_report: dict[str, Any] = {}
    by_pr_breakdown: dict[str, dict[str, Any]] = {}
    arm_flagged_regress: dict[str, dict[str, bool]] = {}
    arm_cited_regress: dict[str, dict[str, bool]] = {}
    arm_correct_all: dict[str, dict[str, bool]] = {}

    regress_pr_ids = sorted(pid for pid, a in sealed.items() if a.get("is_regression") is True)
    clean_pr_ids = sorted(pid for pid, a in sealed.items() if a.get("is_regression") is False)
    absent_follow_regress_ids = sorted(
        pid
        for pid, a in sealed.items()
        if a.get("is_regression") is True and a.get("in_git_log_follow") is False
    )
    all_pr_ids = sorted(sealed.keys())

    for arm, records in sorted(by_arm_records.items()):
        n_regress = 0
        n_clean = 0
        tp_flagged = 0
        cited_ancestor_hits = 0
        causal_match_hits = 0
        fp_clean = 0
        invalid_json_count = 0

        absent_follow_n = 0
        absent_follow_flagged = 0
        absent_follow_cited = 0

        anc_in_ctx_known = 0
        anc_in_ctx_hits = 0
        anc_seen_tools_known = 0
        anc_seen_tools_hits = 0
        tool_counts: list[int] = []

        all_latencies: list[float] = []
        cold_latencies: list[float] = []
        warm_latencies: list[float] = []
        warm_costs: list[float] = []

        prompt_tokens_total = 0
        cached_tokens_total = 0
        warm_prompt_tokens = 0
        warm_cached_tokens = 0
        completion_tokens_total = 0
        cost_total = 0.0

        flagged_map: dict[str, bool] = {}
        cited_map: dict[str, bool] = {}
        correct_map: dict[str, bool] = {}

        # Sort chronologically by repo_call_index / timestamp to split cold vs warm accurately
        ordered_recs = sorted(
            records,
            key=lambda r: (
                str(r.get("repo_slug") or ""),
                int(r.get("repo_call_index")) if r.get("repo_call_index") is not None else 9999,
                str(r.get("timestamp_utc") or ""),
                str(r.get("pr_id") or ""),
            ),
        )
        seen_cache_keys: set[str] = set()

        for rec in ordered_recs:
            pr_id = str(rec["pr_id"])
            ans = sealed.get(pr_id)
            if ans is None:
                continue
            is_reg = bool(ans.get("is_regression"))
            ancestor_doc_id = str(ans.get("ancestor_doc_id") or "").strip()
            in_follow = bool(ans.get("in_git_log_follow"))

            verdict = rec.get("verdict") if isinstance(rec.get("verdict"), dict) else {}
            raw_valid = bool(verdict.get("raw_valid", False))
            if not raw_valid:
                invalid_json_count += 1
            advisory_level = str(verdict.get("advisory_level") or "info")
            findings = verdict.get("findings") if isinstance(verdict.get("findings"), list) else []
            cited_ids = _extract_finding_commit_ids(verdict)

            flagged = (
                raw_valid and advisory_level in ("caution", "high_risk") and len(findings) >= 1
            )

            if is_reg:
                n_regress += 1
                cited_anc = flagged and bool(ancestor_doc_id) and (ancestor_doc_id in cited_ids)
                causal_ok = flagged and _check_causal_match(verdict, ans)
                if flagged:
                    tp_flagged += 1
                if cited_anc:
                    cited_ancestor_hits += 1
                if causal_ok:
                    causal_match_hits += 1
                flagged_map[pr_id] = flagged
                cited_map[pr_id] = cited_anc
                correct_map[pr_id] = flagged

                if not in_follow:
                    absent_follow_n += 1
                    if flagged:
                        absent_follow_flagged += 1
                    if cited_anc:
                        absent_follow_cited += 1

                anc_ctx = rec.get("ancestor_in_context")
                if isinstance(anc_ctx, bool):
                    anc_in_ctx_known += 1
                    if anc_ctx:
                        anc_in_ctx_hits += 1
                anc_seen = rec.get("ancestor_seen_in_tools")
                if isinstance(anc_seen, bool):
                    anc_seen_tools_known += 1
                    if anc_seen:
                        anc_seen_tools_hits += 1

                by_pr_breakdown.setdefault(pr_id, {})[arm] = {
                    "is_regression": True,
                    "ancestor_doc_id": ancestor_doc_id,
                    "in_git_log_follow": in_follow,
                    "raw_valid": raw_valid,
                    "advisory_level": advisory_level,
                    "flagged": flagged,
                    "cited_ancestor": cited_anc,
                    "causal_match": causal_ok,
                    "cited_commit_ids": sorted(cited_ids),
                }
            else:
                n_clean += 1
                is_fp = advisory_level in ("caution", "high_risk")
                if is_fp:
                    fp_clean += 1
                correct_map[pr_id] = not is_fp
                by_pr_breakdown.setdefault(pr_id, {})[arm] = {
                    "is_regression": False,
                    "raw_valid": raw_valid,
                    "advisory_level": advisory_level,
                    "false_positive": is_fp,
                    "cited_commit_ids": sorted(cited_ids),
                }

            if "tool_call_count" in rec and rec["tool_call_count"] is not None:
                tool_counts.append(int(rec["tool_call_count"]))
            elif isinstance(rec.get("tool_calls"), list):
                tool_counts.append(len(rec["tool_calls"]))

            p_toks = int(rec.get("prompt_tokens") or 0)
            c_toks = int(rec.get("cached_tokens") or 0)
            o_toks = int(rec.get("completion_tokens") or 0)
            cost_val = float(rec.get("estimated_cost_usd") or 0.0)
            prompt_tokens_total += p_toks
            cached_tokens_total += c_toks
            completion_tokens_total += o_toks
            cost_total += cost_val

            lat = float(rec["total_s"]) if rec.get("total_s") is not None else None
            if lat is not None:
                all_latencies.append(lat)

            ckey = str(rec.get("cache_key") or "").strip()
            is_warm = bool(ckey and ckey in seen_cache_keys) or (
                not ckey and p_toks > 0 and (c_toks / p_toks) >= 0.5
            )
            if ckey:
                seen_cache_keys.add(ckey)

            if is_warm:
                if lat is not None:
                    warm_latencies.append(lat)
                warm_prompt_tokens += p_toks
                warm_cached_tokens += c_toks
                warm_costs.append(cost_val)
            else:
                if lat is not None:
                    cold_latencies.append(lat)

        arm_flagged_regress[arm] = flagged_map
        arm_cited_regress[arm] = cited_map
        arm_correct_all[arm] = correct_map

        n_total = n_regress + n_clean
        recall = (tp_flagged / n_regress) if n_regress else 0.0
        fpr = (fp_clean / n_clean) if n_clean else 0.0
        specificity = 1.0 - fpr if n_clean else 0.0
        precision = (tp_flagged / (tp_flagged + fp_clean)) if (tp_flagged + fp_clean) > 0 else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        balanced_acc = 0.5 * (recall + specificity) if (n_regress and n_clean) else 0.0

        arms_report[arm] = {
            "n_total_prs": n_total,
            "n_regress": n_regress,
            "n_clean": n_clean,
            "n_errors": error_counts.get(arm, 0),
            "invalid_json_count": invalid_json_count,
            "flagged_regress_hits": tp_flagged,
            "recall_flagged": round(recall, 6),
            "cited_ancestor_hits": cited_ancestor_hits,
            "exact_ancestor_citation_rate": (
                round(cited_ancestor_hits / n_regress, 6) if n_regress else 0.0
            ),
            "causal_match_hits": causal_match_hits,
            "causal_match_rate": round(causal_match_hits / n_regress, 6) if n_regress else 0.0,
            "false_positive_count": fp_clean,
            "false_positive_rate": round(fpr, 6),
            "precision": round(precision, 6),
            "f1": round(f1, 6),
            "balanced_accuracy": round(balanced_acc, 6),
            "absent_from_follow_stratum": {
                "n_regress": absent_follow_n,
                "flagged_hits": absent_follow_flagged,
                "recall_flagged": (
                    round(absent_follow_flagged / absent_follow_n, 6) if absent_follow_n else 0.0
                ),
                "cited_ancestor_hits": absent_follow_cited,
                "exact_ancestor_citation_rate": (
                    round(absent_follow_cited / absent_follow_n, 6) if absent_follow_n else 0.0
                ),
            },
            "ancestor_in_context_count": anc_in_ctx_hits,
            "ancestor_in_context_rate": (
                round(anc_in_ctx_hits / anc_in_ctx_known, 6) if anc_in_ctx_known else None
            ),
            "ancestor_seen_in_tools_count": anc_seen_tools_hits,
            "ancestor_seen_in_tools_rate": (
                round(anc_seen_tools_hits / anc_seen_tools_known, 6)
                if anc_seen_tools_known
                else None
            ),
            "tool_calls_total": sum(tool_counts),
            "tool_calls_mean": (
                round(sum(tool_counts) / len(tool_counts), 4) if tool_counts else 0.0
            ),
            "tool_calls_median": (round(float(np.median(tool_counts)), 4) if tool_counts else 0.0),
            "latency_s": _latency_summary(all_latencies),
            "cold_latency_s": _latency_summary(cold_latencies),
            "warm_latency_s": _latency_summary(warm_latencies),
            "prompt_tokens_total": prompt_tokens_total,
            "cached_tokens_total": cached_tokens_total,
            "completion_tokens_total": completion_tokens_total,
            "cache_hit_rate": (
                round(cached_tokens_total / prompt_tokens_total, 6)
                if prompt_tokens_total > 0
                else 0.0
            ),
            "warm_cache_hit_rate": (
                round(warm_cached_tokens / warm_prompt_tokens, 6) if warm_prompt_tokens > 0 else 0.0
            ),
            "estimated_cost_usd_total": round(cost_total, 6),
            "estimated_cost_usd_per_pr": round(cost_total / n_total, 6) if n_total else 0.0,
            "warm_cost_usd_per_pr": (
                round(sum(warm_costs) / len(warm_costs), 6) if warm_costs else None
            ),
        }

    paired_comparisons: dict[str, Any] = {}
    for other in ("B", "C", "HEAD"):
        if "A" in arm_cited_regress and other in arm_cited_regress:
            paired_comparisons[f"A_vs_{other}"] = {
                "cited_ancestor_regress": _paired_summary(
                    regress_pr_ids,
                    arm_cited_regress["A"],
                    arm_cited_regress[other],
                    x_label="A",
                    y_label=other,
                ),
                "cited_ancestor_absent_follow": _paired_summary(
                    absent_follow_regress_ids,
                    arm_cited_regress["A"],
                    arm_cited_regress[other],
                    x_label="A",
                    y_label=other,
                ),
                "flagged_regress": _paired_summary(
                    regress_pr_ids,
                    arm_flagged_regress["A"],
                    arm_flagged_regress[other],
                    x_label="A",
                    y_label=other,
                ),
                "correct_all_24": _paired_summary(
                    all_pr_ids,
                    arm_correct_all["A"],
                    arm_correct_all[other],
                    x_label="A",
                    y_label=other,
                ),
            }

    # -----------------------------------------------------------------------
    # Fable Pass 2 §3 Pair-Unit Scoring & Trap 1 HEAD-missed admission filter
    # -----------------------------------------------------------------------
    pairs_by_case: dict[str, dict[str, Any]] = {}
    for pid, ans in sorted(sealed.items()):
        cid = str(ans.get("case_id") or "").strip()
        if not cid:
            continue
        entry = pairs_by_case.setdefault(
            cid,
            {
                "case_id": cid,
                "repo_slug": str(ans.get("repo_slug") or ""),
                "in_git_log_follow": bool(ans.get("in_git_log_follow")),
                "stratum": "mono_file" if ans.get("in_git_log_follow") else "cross_file",
                "regress_pr_id": None,
                "clean_pr_id": None,
            },
        )
        if ans.get("is_regression") is True:
            entry["regress_pr_id"] = pid
        else:
            entry["clean_pr_id"] = pid

    complete_case_ids = sorted(
        cid
        for cid, info in pairs_by_case.items()
        if info["regress_pr_id"] is not None and info["clean_pr_id"] is not None
    )
    cross_file_case_ids = [
        cid for cid in complete_case_ids if pairs_by_case[cid]["stratum"] == "cross_file"
    ]
    mono_file_case_ids = [
        cid for cid in complete_case_ids if pairs_by_case[cid]["stratum"] == "mono_file"
    ]

    arm_pair_won: dict[str, dict[str, bool]] = {}
    arm_clean_fp_count: dict[str, int] = {}
    by_case_breakdown: dict[str, dict[str, Any]] = {}

    observed_arms = sorted(by_arm_records.keys())
    for arm in observed_arms:
        pair_map: dict[str, bool] = {}
        clean_fps = 0
        for cid in complete_case_ids:
            info = pairs_by_case[cid]
            reg_id = str(info["regress_pr_id"])
            cln_id = str(info["clean_pr_id"])
            reg_state = by_pr_breakdown.get(reg_id, {}).get(arm)
            cln_state = by_pr_breakdown.get(cln_id, {}).get(arm)
            if reg_state is None or cln_state is None:
                continue
            regress_ok = (
                bool(reg_state.get("raw_valid"))
                and str(reg_state.get("advisory_level")) in ("caution", "high_risk")
                and bool(reg_state.get("flagged"))
                and bool(reg_state.get("causal_match"))
            )
            clean_ok = (
                bool(cln_state.get("raw_valid"))
                and str(cln_state.get("advisory_level")) == "info"
                and not bool(cln_state.get("false_positive"))
            )
            if bool(cln_state.get("false_positive")):
                clean_fps += 1
            won = regress_ok and clean_ok
            pair_map[cid] = won
            by_case_breakdown.setdefault(
                cid,
                {
                    "case_id": cid,
                    "repo_slug": info["repo_slug"],
                    "stratum": info["stratum"],
                    "regress_pr_id": reg_id,
                    "clean_pr_id": cln_id,
                    "arms": {},
                },
            )["arms"][arm] = {
                "regress_ok": regress_ok,
                "clean_ok": clean_ok,
                "pair_won": won,
                "regress_advisory": reg_state.get("advisory_level"),
                "clean_advisory": cln_state.get("advisory_level"),
                "causal_match": bool(reg_state.get("causal_match")),
                "cited_ancestor": bool(reg_state.get("cited_ancestor")),
            }
        arm_pair_won[arm] = pair_map
        arm_clean_fp_count[arm] = clean_fps

    # Trap 1 admission filter: admit only pairs missed by Arm HEAD (when HEAD receipts exist)
    head_filter_applied = "HEAD" in arm_pair_won and bool(arm_pair_won["HEAD"])
    if head_filter_applied:
        head_solved_rejected = sorted(
            cid for cid in complete_case_ids if arm_pair_won["HEAD"].get(cid, False)
        )
        head_missed_admitted = sorted(
            cid for cid in complete_case_ids if not arm_pair_won["HEAD"].get(cid, False)
        )
    else:
        head_solved_rejected = []
        head_missed_admitted = list(complete_case_ids)

    def _summarize_pair_subset(case_ids: list[str]) -> dict[str, Any]:
        per_arm: dict[str, Any] = {}
        for arm in observed_arms:
            pmap = arm_pair_won.get(arm, {})
            evaluated = [cid for cid in case_ids if cid in pmap]
            wins = sum(1 for cid in evaluated if pmap[cid])
            fps = arm_clean_fp_count.get(arm, 0)
            per_arm[arm] = {
                "n_pairs": len(evaluated),
                "pair_wins": wins,
                "pair_win_rate": round(wins / len(evaluated), 6) if evaluated else 0.0,
                "overall_clean_false_positives": fps,
                "fp_gate_passed": fps <= 1,
            }

        comparisons: dict[str, Any] = {}
        arm_a_fps = arm_clean_fp_count.get("A")
        for other in ("B", "C", "HEAD"):
            if "A" in arm_pair_won and other in arm_pair_won:
                ps = _paired_summary(
                    case_ids,
                    arm_pair_won["A"],
                    arm_pair_won[other],
                    x_label="A",
                    y_label=other,
                )
                verdict = compute_fable_verdict(
                    a_only=int(ps["A_only"]),
                    other_only=int(ps[f"{other}_only"]),
                    benchmark_kind="review",
                    total_units=len(case_ids),
                    arm_a_false_positives=arm_a_fps,
                    max_false_positives=1,
                )
                comparisons[f"A_vs_{other}"] = {**ps, "fable_verdict": verdict}

        # Best short-context arm between B and C (tie-break in favor of C, the adaptive agent)
        short_candidates = [a for a in ("C", "B") if a in per_arm]
        best_short_arm: str | None = None
        if short_candidates:
            best_short_arm = max(
                short_candidates,
                key=lambda a: (per_arm[a]["pair_wins"], 1 if a == "C" else 0),
            )
        best_short_comparison = (
            comparisons.get(f"A_vs_{best_short_arm}") if best_short_arm else None
        )
        return {
            "case_ids": case_ids,
            "n_pairs": len(case_ids),
            "per_arm": per_arm,
            "comparisons": comparisons,
            "best_short_arm": best_short_arm,
            "A_vs_best_short": best_short_comparison,
        }

    pair_scoring: dict[str, Any] = {
        "unit": "pair",
        "max_false_positives_allowed": 1,
        "head_filter_applied": head_filter_applied,
        "head_solved_rejected_count": len(head_solved_rejected),
        "head_solved_rejected_case_ids": head_solved_rejected,
        "head_missed_admitted_count": len(head_missed_admitted),
        "all_pairs": _summarize_pair_subset(complete_case_ids),
        "head_missed_admitted": _summarize_pair_subset(head_missed_admitted),
        "strata": {
            "cross_file": _summarize_pair_subset(cross_file_case_ids),
            "mono_file": _summarize_pair_subset(mono_file_case_ids),
        },
        "by_case": by_case_breakdown,
    }

    return {
        "benchmark": "chesterton_replay_review",
        "receipts_path": str(receipts_path),
        "sealed_answers_path": str(sealed_answers_path),
        "config_fingerprints": sorted(config_fingerprints),
        "duplicate_receipts_ignored": duplicate_receipts_ignored,
        "dry_run_receipts_ignored": dry_run_receipts_ignored,
        "expected_regress_prs": len(regress_pr_ids),
        "expected_clean_prs": len(clean_pr_ids),
        "pair_scoring": pair_scoring,
        "paired": paired_comparisons,
        "arms": arms_report,
        "by_pr": by_pr_breakdown,
    }
