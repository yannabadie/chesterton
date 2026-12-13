"""Multi-target commit lineage benchmark (`chesterton lineage`).

Evaluates 3 honest arms on the exact same `subq-savant-1.4` (`effort="high"`) and
the exact same two anonymized repository prefixes & `prompt_cache_key`s used by
`chesterton review-bench` (`review-httpx-e347fb5e` and `review-urllib3-90afd7d8`):
  - Arm A: 1 warm-cached full-history call reusing the exact `review` prefix & cache key.
  - Arm B: 128k short-context baseline (symbol-matched `git log --follow` + FastEmbed/BM25
    hybrid retrieval strictly within 128k token budget).
  - Arm C: 8-turn 128k iterative tool-calling agent (`search_commits`, `git_log_follow`,
    `get_commit_diff`, `read_snapshot_file`, forced `LINEAGE_SCHEMA` + `tool_choice="none"`
    on the final turn).

Provides 100% keyless exact-set deterministic scoring (`replay_lineage_scores`) with
Fable Pass 2 §3 3-tier verdicts (`NECESSITY` / `EXPLORATORY` / `PARITY`).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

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
    _rank_snapshot_files_by_symbols,
    _trim_messages_to_budget,
    extract_bug_report_hints,
    extract_json_object,
    run_git_log_follow,
)
from .corpus import CorpusDocument, estimate_tokens
from .retrieval import EmbeddingBackend, FastEmbedBackend, TfidfDenseBackend
from .review_bench import (
    DEFAULT_REVIEW_FULL_CONTEXT_MAX_TOKENS,
    RepoReviewCorpus,
    _resolve_repo_path,
    build_repo_review_corpus,
    compute_fable_verdict,
)
from .runner import _append_receipt, _latency_summary, _paired_summary, compute_config_fingerprint
from .savant_client import (
    FREE_PREVIEW_CUTOFF_UTC,
    IncompleteResponseError,
    PaidCallBlockedError,
    ReasoningEffort,
    SavantClient,
    _enforce_free_window_guard,
    _maybe_serialize,
)

VALID_LINEAGE_ARMS: tuple[str, ...] = ("A", "B", "C")

LINEAGE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["commit_ids", "summary"],
    "properties": {
        "commit_ids": {
            "type": "array",
            "items": {"type": "string"},
        },
        "summary": {"type": "string"},
    },
}

LINEAGE_SCHEMA: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "chesterton_lineage",
        "strict": True,
        "schema": LINEAGE_JSON_SCHEMA,
    },
}

LINEAGE_SYSTEM_PROMPT = (
    "You are Chesterton, a forensic software history analyst. "
    "Given a repository's anonymized commit history and a precise historical lineage question, "
    "return the COMPLETE and EXACT set of commit IDs satisfying the criterion.\n"
    "Rules:\n"
    "1. Check EVERY matching commit chronologically; do not omit earlier or renamed-file commits, "
    "and do not include commits that fail any part of the criterion.\n"
    "2. Only count `+` or `-` changed lines inside the specified production paths (ignore "
    "`+++`/`---` headers, unchanged context lines, and excluded test paths).\n"
    "3. Cite ONLY exact commit IDs present in the provided history. Never fabricate commit IDs.\n"
    "4. Return strictly valid JSON matching:\n"
    '{"commit_ids": ["<commit_id>", ...], "summary": "brief factual summary"}'
)

LINEAGE_ARM_C_SYSTEM_PROMPT = (
    "You are Chesterton, a forensic software history analyst operating with local Git and "
    "code search tools over an anonymized commit window and production codebase snapshot.\n"
    "Use the provided tools (`search_commits`, `git_log_follow`, `get_commit_diff`, "
    "`read_snapshot_file`) to find the COMPLETE and EXACT set of commit IDs satisfying the "
    "lineage question.\n"
    "Rules:\n"
    "1. Verify each candidate commit's actual diff with `get_commit_diff` before including it.\n"
    "2. Only count `+` or `-` changed lines inside the specified production paths (ignore "
    "`+++`/`---` headers, unchanged context lines, and excluded test paths).\n"
    "3. Cite ONLY exact commit IDs observed in tool outputs. Never fabricate commit IDs.\n"
    "4. When you have found the complete set, stop calling tools and return strictly valid JSON:\n"
    '{"commit_ids": ["<commit_id>", ...], "summary": "brief factual summary"}'
)


@dataclass(frozen=True)
class LineagePrediction:
    commit_ids: list[str]
    summary: str
    raw_valid: bool = True
    raw_text: str = ""
    parse_error: str | None = None
    dropped_commit_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "commit_ids": list(self.commit_ids),
            "summary": self.summary,
            "raw_valid": self.raw_valid,
            "parse_error": self.parse_error,
            "dropped_commit_ids": list(self.dropped_commit_ids),
        }


@dataclass(frozen=True)
class LineageArmResult:
    arm: str
    prediction: LineagePrediction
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
    gt_in_context_count: int | None = None
    gt_total_count: int | None = None
    gt_seen_in_tools_count: int | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    turns: int = 1
    retrieved_doc_ids: list[str] = field(default_factory=list)
    per_call_prompt_tokens: list[int] = field(default_factory=list)
    context_sha256: str = ""
    response_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "prediction": self.prediction.to_dict(),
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
            "gt_in_context_count": self.gt_in_context_count,
            "gt_total_count": self.gt_total_count,
            "gt_seen_in_tools_count": self.gt_seen_in_tools_count,
            "tool_calls": self.tool_calls,
            "tool_call_count": len(self.tool_calls),
            "turns": self.turns,
            "retrieved_doc_ids": self.retrieved_doc_ids,
            "context_sha256": self.context_sha256,
            "response_id": self.response_id,
        }


@dataclass(frozen=True)
class LineageBenchmarkRunSummary:
    run_id: str
    receipts_path: Path
    arms: list[str]
    total_questions: int
    executed_calls: int
    skipped_resumed: int
    errors: int
    stopped_by_cutoff: bool = False


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _invalid_lineage(
    raw_text: str,
    error: str,
    *,
    summary: str = "",
    commit_ids: list[str] | None = None,
    dropped: list[str] | None = None,
) -> LineagePrediction:
    return LineagePrediction(
        commit_ids=list(commit_ids or []),
        summary=summary,
        raw_valid=False,
        raw_text=raw_text,
        parse_error=error,
        dropped_commit_ids=list(dropped or []),
    )


def parse_lineage_response(
    raw_text: str,
    *,
    allowed_commit_ids: set[str] | None = None,
) -> LineagePrediction:
    """Strictly parse and validate a `LINEAGE_SCHEMA` JSON response before set scoring."""
    try:
        payload = extract_json_object(raw_text)
    except ValueError as exc:
        return _invalid_lineage(raw_text, str(exc))

    extra_keys = set(payload.keys()) - {"commit_ids", "summary"}
    if extra_keys:
        return _invalid_lineage(
            raw_text,
            f"Unexpected top-level keys in lineage JSON: {sorted(extra_keys)}",
        )

    raw_summary = payload.get("summary")
    if not isinstance(raw_summary, str):
        return _invalid_lineage(raw_text, "Field 'summary' must be a string.")
    summary = raw_summary.strip()

    raw_ids = payload.get("commit_ids")
    if not isinstance(raw_ids, list):
        return _invalid_lineage(
            raw_text, "Field 'commit_ids' must be a JSON array.", summary=summary
        )

    cleaned_ids: list[str] = []
    seen: set[str] = set()
    for idx, item in enumerate(raw_ids):
        if not isinstance(item, str) or not item.strip():
            return _invalid_lineage(
                raw_text,
                f"commit_ids[{idx}] must be a non-empty string.",
                summary=summary,
            )
        cid = item.strip()
        if cid not in seen:
            seen.add(cid)
            cleaned_ids.append(cid)

    dropped: list[str] = []
    if allowed_commit_ids is not None:
        dropped = [cid for cid in cleaned_ids if cid not in allowed_commit_ids]
        if dropped:
            return _invalid_lineage(
                raw_text,
                f"commit_ids cites ID(s) outside allowed context: {dropped}",
                summary=summary,
                commit_ids=cleaned_ids,
                dropped=dropped,
            )

    return LineagePrediction(
        commit_ids=cleaned_ids,
        summary=summary,
        raw_valid=True,
        raw_text=raw_text,
        parse_error=None,
        dropped_commit_ids=[],
    )


def format_lineage_question(question_text: str) -> str:
    return (
        f"{question_text.strip()}\n\n"
        'Return ONLY valid JSON matching `{"commit_ids": ["..."], "summary": "..."}`.'
    )


def load_lineage_manifest(manifest_path: str | Path) -> dict[str, Any]:
    raw = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("questions"), list):
        raise ValueError(f"Invalid lineage manifest structure in {manifest_path}")
    return raw


def load_lineage_sealed_answers(sealed_answers_path: str | Path) -> dict[str, dict[str, Any]]:
    raw = json.loads(Path(sealed_answers_path).read_text(encoding="utf-8"))
    if isinstance(raw, dict) and isinstance(raw.get("answers"), dict):
        return {str(k): dict(v) for k, v in raw["answers"].items() if isinstance(v, dict)}
    if isinstance(raw, dict):
        return {str(k): dict(v) for k, v in raw.items() if isinstance(v, dict)}
    raise ValueError(f"Invalid lineage sealed answers structure in {sealed_answers_path}")


def run_lineage_arm_a(
    client: SavantClient,
    *,
    corpus: RepoReviewCorpus,
    question_text: str,
    reasoning_effort: ReasoningEffort = "high",
    use_response_format: bool = True,
    gt_commit_ids: list[str] | None = None,
) -> LineageArmResult:
    """Arm A: 1 warm-cached full-history call reusing the exact `review` prefix & cache key."""
    allowed_ids = set(corpus.full_included_commit_ids)
    question = format_lineage_question(question_text)
    res = client.chat_stream(
        system_prompt=LINEAGE_SYSTEM_PROMPT,
        corpus_prefix=corpus.full_prefix,
        question=question,
        cache_key=corpus.prompt_cache_key,
        reasoning_effort=reasoning_effort,
        max_tokens=None,
        response_format=LINEAGE_SCHEMA if use_response_format else None,
    )
    pred = parse_lineage_response(res.content, allowed_commit_ids=allowed_ids)
    gt_in_ctx = sum(1 for cid in gt_commit_ids if cid in allowed_ids) if gt_commit_ids else None
    return LineageArmResult(
        arm="A",
        prediction=pred,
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
        gt_in_context_count=gt_in_ctx,
        gt_total_count=len(gt_commit_ids) if gt_commit_ids is not None else None,
        retrieved_doc_ids=corpus.full_included_commit_ids,
        per_call_prompt_tokens=[res.prompt_tokens],
        context_sha256=corpus.full_prefix_sha256,
        response_id=res.response_id,
    )


def build_lineage_arm_b_context(
    *,
    corpus: RepoReviewCorpus,
    question_text: str,
    symbol_hints: list[str] | None = None,
    token_budget: int = DEFAULT_SHORT_CONTEXT_BUDGET,
    follow_limit_per_file: int = 50,
    gt_commit_ids: list[str] | None = None,
) -> tuple[str, int, list[str], int | None]:
    """Build deterministic 128k short-context lineage package for Arm B.

    Combines:
      1. Symbol-matched production snapshot files (up to 15% of context budget).
      2. Real `git log --follow` commits on mentioned & symbol-matched files (up to 40%).
      3. FastEmbed + BM25 hybrid RRF top commits filling remaining budget within 128k.
    """
    formatted_q = format_lineage_question(question_text)
    overhead = (
        estimate_tokens(LINEAGE_SYSTEM_PROMPT)
        + estimate_tokens(formatted_q)
        + estimate_tokens("\n\n---\nQUESTION:\n")
        + estimate_tokens("=== RETRIEVED COMMITS (GIT LOG --FOLLOW + HYBRID BM25/DENSE) ===\n\n")
        + estimate_tokens("=== SYMBOL-MATCHED SNAPSHOT FILES AT BASE_REF ===\n\n")
        + 64
    )
    context_budget = max(0, token_budget - overhead)
    snap_budget = int(context_budget * 0.15)
    follow_budget = int(context_budget * 0.40)

    hint_text = question_text
    if symbol_hints:
        hint_text = f"{question_text}\n{' '.join(symbol_hints)}"
    hints = extract_bug_report_hints(hint_text)
    snap_by_path = {d.metadata.get("path", d.title): d for d in corpus.snapshot_docs}

    target_files: list[str] = []
    seen_files: set[str] = set()
    for candidate in list(hints.file_paths) + list(symbol_hints or []):
        norm = candidate.strip().lstrip("./")
        if norm in snap_by_path and norm not in seen_files:
            seen_files.add(norm)
            target_files.append(norm)
    for sym_file in _rank_snapshot_files_by_symbols(
        hint_text, hints, corpus.snapshot_docs, top_n=3
    ):
        if sym_file not in seen_files:
            seen_files.add(sym_file)
            target_files.append(sym_file)

    used_tokens = 0
    selected_snaps: list[CorpusDocument] = []
    snap_used = 0
    for path in target_files:
        sdoc = snap_by_path.get(path)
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
        res = corpus.retriever.search(hint_text, token_budget=max(context_budget * 2, 10**9))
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
            "=== SYMBOL-MATCHED SNAPSHOT FILES AT BASE_REF ===\n\n"
            + "\n\n".join(d.content for d in selected_snaps)
        )
    context_text = "\n\n".join(sections)
    total_prompt_est = estimate_tokens(context_text) + overhead
    selected_ids = [d.doc_id for d in all_commits]
    gt_in_ctx = (
        sum(1 for cid in gt_commit_ids if cid in selected_commit_set) if gt_commit_ids else None
    )
    return context_text, total_prompt_est, selected_ids, gt_in_ctx


def run_lineage_arm_b(
    client: SavantClient,
    *,
    corpus: RepoReviewCorpus,
    question_text: str,
    symbol_hints: list[str] | None = None,
    token_budget: int = DEFAULT_SHORT_CONTEXT_BUDGET,
    reasoning_effort: ReasoningEffort = "high",
    use_response_format: bool = True,
    gt_commit_ids: list[str] | None = None,
    cache_key: str | None = None,
) -> LineageArmResult:
    """Arm B: 128k FastEmbed + BM25 hybrid + symbol-matched `git log --follow`."""
    ctx_text, total_est, selected_ids, gt_in_ctx = build_lineage_arm_b_context(
        corpus=corpus,
        question_text=question_text,
        symbol_hints=symbol_hints,
        token_budget=token_budget,
        gt_commit_ids=gt_commit_ids,
    )
    allowed_ids = set(selected_ids)
    res = client.chat_stream(
        system_prompt=LINEAGE_SYSTEM_PROMPT,
        corpus_prefix=ctx_text,
        question=format_lineage_question(question_text),
        cache_key=cache_key,
        reasoning_effort=reasoning_effort,
        max_tokens=None,
        response_format=LINEAGE_SCHEMA if use_response_format else None,
    )
    pred = parse_lineage_response(res.content, allowed_commit_ids=allowed_ids)
    return LineageArmResult(
        arm="B",
        prediction=pred,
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
        gt_in_context_count=gt_in_ctx,
        gt_total_count=len(gt_commit_ids) if gt_commit_ids is not None else None,
        retrieved_doc_ids=selected_ids,
        per_call_prompt_tokens=[res.prompt_tokens],
        context_sha256=_sha256_text(ctx_text),
        response_id=res.response_id,
    )


def run_lineage_arm_c(
    client: SavantClient,
    *,
    corpus: RepoReviewCorpus,
    question_text: str,
    turn_token_budget: int = DEFAULT_SHORT_CONTEXT_BUDGET,
    max_turns: int = DEFAULT_ARM_C_MAX_TURNS,
    reasoning_effort: ReasoningEffort = "high",
    gt_commit_ids: list[str] | None = None,
    cache_key: str | None = None,
) -> LineageArmResult:
    """Arm C: 8-turn 128k iterative tool agent (7 tool turns + forced LINEAGE_SCHEMA final turn)."""
    commit_by_id = {d.doc_id: d for d in corpus.commit_docs}
    snap_by_path = {d.metadata.get("path", d.title): d for d in corpus.snapshot_docs}
    retriever = corpus.retriever
    tools_tokens = estimate_tokens(json.dumps(ARM_C_TOOLS))

    seen_commit_ids: set[str] = set()
    tool_call_log: list[dict[str, Any]] = []

    def _exec_tool(name: str, args: dict[str, Any], turn_idx: int) -> str:
        returned_ids: list[str] = []
        if name == "search_commits":
            query = str(args.get("query", "")).strip() or question_text[:500]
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
        f"Answer this multi-commit lineage question using your tools. You have up to {tool_turns} "
        f"tool-calling turns plus 1 final conclusion turn ({max_turns} turns total). "
        "When ready, reply with ONLY valid JSON matching the lineage schema.\n\n"
        + format_lineage_question(question_text)
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": LINEAGE_ARM_C_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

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
            kwargs["response_format"] = LINEAGE_SCHEMA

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
                f"Lineage Arm C turn {turn} truncated: finish_reason='length', "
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
                            'matching `{"commit_ids": ["..."], "summary": "..."}`.'
                        ),
                    }
                )
            continue

        final_content = content
        break

    total_s = time.perf_counter() - t_start
    retained_ids = _extract_retained_commit_ids(messages, seen_commit_ids)
    # Arm C may cite any commit ID it actually observed across its tool calls
    pred = parse_lineage_response(final_content, allowed_commit_ids=seen_commit_ids)
    gt_seen = sum(1 for cid in gt_commit_ids if cid in seen_commit_ids) if gt_commit_ids else None
    gt_ret = sum(1 for cid in gt_commit_ids if cid in retained_ids) if gt_commit_ids else None
    cache_rate = (total_cached / total_prompt) if total_prompt > 0 else 0.0
    cost_usd = _estimate_cost(total_prompt, total_cached, total_completion)
    actual_ctx_est = _estimate_messages_tokens(messages, tools_tokens=tools_tokens)

    return LineageArmResult(
        arm="C",
        prediction=pred,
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
        gt_in_context_count=gt_ret,
        gt_total_count=len(gt_commit_ids) if gt_commit_ids is not None else None,
        gt_seen_in_tools_count=gt_seen,
        tool_calls=tool_call_log,
        turns=turns_executed,
        retrieved_doc_ids=sorted(seen_commit_ids),
        per_call_prompt_tokens=per_call_prompt_tokens,
        context_sha256=_sha256_text(question_text),
        response_id=last_response_id,
    )


def _load_completed_lineage_keys(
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
                f"which conflicts with current config_fingerprint={expected_config_fingerprint!r}."
            )
        if rec.get("error") is None:
            qid = str(rec.get("question_id", "")).strip()
            arm = str(rec.get("arm", "")).strip()
            if qid and arm:
                completed.add((qid, arm))
    return completed


def run_lineage_benchmark(
    client: SavantClient,
    *,
    manifest_path: str | Path = Path("manifests/lineage_manifest.json"),
    run_id: str,
    receipts_dir: str | Path = Path("artifacts/receipts"),
    sealed_answers_path: str | Path | None = Path("artifacts/lineage_sealed_answers.json"),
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
) -> LineageBenchmarkRunSummary:
    """Run the 12 multi-target lineage questions with per-repo warm prefix caching."""
    selected_arms = arms or ["A", "B", "C"]
    for a in selected_arms:
        if a not in VALID_LINEAGE_ARMS:
            raise ValueError(f"Unknown lineage arm {a!r}; expected one of {VALID_LINEAGE_ARMS}")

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
        subset="lineage_12",
    )

    manifest = load_lineage_manifest(manifest_path)
    questions: list[dict[str, Any]] = [q for q in manifest["questions"] if isinstance(q, dict)]
    repos_meta: dict[str, Any] = manifest.get("repos") or {}

    sealed: dict[str, dict[str, Any]] = (
        load_lineage_sealed_answers(sealed_answers_path)
        if sealed_answers_path is not None and Path(sealed_answers_path).exists()
        else {}
    )

    receipts_path = Path(receipts_dir) / f"{run_id}.jsonl"
    completed = _load_completed_lineage_keys(receipts_path, expected_config_fingerprint=config_fp)

    repo_order: list[str] = []
    qs_by_repo: dict[str, list[dict[str, Any]]] = {}
    for q in questions:
        slug = str(q.get("repo_slug") or "").strip()
        if not slug:
            raise ValueError(f"Question missing repo_slug: {q.get('question_id')}")
        if slug not in qs_by_repo:
            repo_order.append(slug)
            qs_by_repo[slug] = []
        qs_by_repo[slug].append(q)

    need_retriever = any(a in ("B", "C") for a in selected_arms)
    corpora: dict[str, RepoReviewCorpus] = dict(preloaded_corpora or {})

    executed_calls = 0
    skipped_resumed = 0
    errors = 0
    stopped_by_cutoff = False

    for slug in repo_order:
        repo_qs = qs_by_repo[slug]
        if slug not in corpora:
            rmeta = repos_meta.get(slug) or {}
            base_ref = str(rmeta.get("base_ref") or repo_qs[0].get("base_ref") or "HEAD")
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

        for arm in selected_arms:
            if stopped_by_cutoff:
                break
            warm_call_idx = 0
            for q in repo_qs:
                qid = str(q["question_id"])
                if (qid, arm) in completed:
                    skipped_resumed += 1
                    continue

                if not client._is_mock_openai:
                    try:
                        _enforce_free_window_guard()
                    except PaidCallBlockedError:
                        stopped_by_cutoff = True
                        break

                ans = sealed.get(qid) or {}
                gt_ids = (
                    [str(x) for x in ans["commit_ids"]]
                    if isinstance(ans.get("commit_ids"), list)
                    else None
                )
                q_text = str(q["question"])
                sym_hints = (
                    [str(x) for x in q["symbol_hints"]]
                    if isinstance(q.get("symbol_hints"), list)
                    else None
                )
                ts = dt.datetime.now(dt.UTC).isoformat()

                try:
                    if arm == "A":
                        arm_res = run_lineage_arm_a(
                            client,
                            corpus=corpus,
                            question_text=q_text,
                            reasoning_effort=reasoning_effort,
                            use_response_format=use_response_format,
                            gt_commit_ids=gt_ids,
                        )
                    elif arm == "B":
                        arm_res = run_lineage_arm_b(
                            client,
                            corpus=corpus,
                            question_text=q_text,
                            symbol_hints=sym_hints,
                            token_budget=short_context_budget,
                            reasoning_effort=reasoning_effort,
                            use_response_format=use_response_format,
                            gt_commit_ids=gt_ids,
                        )
                    else:
                        arm_res = run_lineage_arm_c(
                            client,
                            corpus=corpus,
                            question_text=q_text,
                            turn_token_budget=short_context_budget,
                            max_turns=arm_c_max_turns,
                            reasoning_effort=reasoning_effort,
                            gt_commit_ids=gt_ids,
                        )

                    receipt = {
                        "run_id": run_id,
                        "timestamp_utc": ts,
                        "question_id": qid,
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
                    completed.add((qid, arm))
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
                            "question_id": qid,
                            "repo_slug": slug,
                            "base_ref": corpus.base_ref,
                            "arm": arm,
                            "config_fingerprint": config_fp,
                            "retriever_backend": dense_backend.name,
                            "reasoning_effort": reasoning_effort,
                            "error": f"{type(exc).__name__}: {exc}",
                        },
                    )

    return LineageBenchmarkRunSummary(
        run_id=run_id,
        receipts_path=receipts_path,
        arms=list(selected_arms),
        total_questions=len(questions),
        executed_calls=executed_calls,
        skipped_resumed=skipped_resumed,
        errors=errors,
        stopped_by_cutoff=stopped_by_cutoff,
    )


def _set_prf(predicted: set[str], ground_truth: set[str]) -> tuple[float, float, float]:
    """Compute descriptive set precision, recall, and F1."""
    if not ground_truth:
        return (1.0, 1.0, 1.0) if not predicted else (0.0, 0.0, 0.0)
    if not predicted:
        return (0.0, 0.0, 0.0)
    inter = len(predicted & ground_truth)
    prec = inter / len(predicted)
    rec = inter / len(ground_truth)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return (prec, rec, f1)


def replay_lineage_scores(
    receipts_path: str | Path,
    sealed_answers_path: str | Path = Path("artifacts/lineage_sealed_answers.json"),
    *,
    config_fingerprint: str | None = None,
) -> dict[str, Any]:
    """100% keyless exact-set scorer for the 12 Multi-Target Lineage Benchmark.

    Computes per-arm exact-set accuracy (`set(predicted) == set(gt)`), partial F1/recall
    (descriptive), paired `A vs B`, `A vs C`, and `A vs best_short` wins/losses + exact
    two-sided McNemar p-value, and Fable Pass 2 §3 3-tier verdict (`NECESSITY` /
    `EXPLORATORY` / `PARITY`).
    """
    sealed = load_lineage_sealed_answers(sealed_answers_path)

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
        qid = str(rec.get("question_id", "")).strip()
        arm = str(rec.get("arm", "")).strip()
        if not qid or not arm:
            continue
        if rec.get("error") is not None:
            error_counts[arm] = error_counts.get(arm, 0) + 1
            continue
        key = (qid, arm)
        if key in first_by_key:
            duplicate_receipts_ignored += 1
            continue
        first_by_key.setdefault(key, rec)
        fp = str(rec.get("config_fingerprint") or "").strip()
        if fp:
            config_fingerprints.add(fp)

    by_arm_records: dict[str, list[dict[str, Any]]] = {}
    for (_qid, arm), rec in sorted(first_by_key.items()):
        by_arm_records.setdefault(arm, []).append(rec)

    all_qids = sorted(sealed.keys())
    arms_report: dict[str, Any] = {}
    by_question_breakdown: dict[str, dict[str, Any]] = {}
    arm_exact_map: dict[str, dict[str, bool]] = {}

    for arm, records in sorted(by_arm_records.items()):
        n_scored = 0
        exact_hits = 0
        invalid_json_count = 0
        prec_list: list[float] = []
        rec_list: list[float] = []
        f1_list: list[float] = []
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

        exact_map: dict[str, bool] = {}

        ordered_recs = sorted(
            records,
            key=lambda r: (
                str(r.get("repo_slug") or ""),
                int(r.get("repo_call_index")) if r.get("repo_call_index") is not None else 9999,
                str(r.get("timestamp_utc") or ""),
                str(r.get("question_id") or ""),
            ),
        )
        seen_cache_keys: set[str] = set()

        for rec in ordered_recs:
            qid = str(rec["question_id"])
            ans = sealed.get(qid)
            if ans is None:
                continue
            gt_set = {str(x).strip() for x in (ans.get("commit_ids") or []) if str(x).strip()}

            pred = rec.get("prediction") if isinstance(rec.get("prediction"), dict) else {}
            raw_valid = bool(pred.get("raw_valid", False)) and pred.get("parse_error") is None
            if not raw_valid:
                invalid_json_count += 1
            pred_ids = (
                [str(x).strip() for x in pred.get("commit_ids") if isinstance(x, str) and x.strip()]
                if isinstance(pred.get("commit_ids"), list)
                else []
            )
            pred_set = set(pred_ids) if raw_valid else set()

            exact_match = raw_valid and (pred_set == gt_set)
            prec, recall, f1 = _set_prf(pred_set, gt_set)

            n_scored += 1
            if exact_match:
                exact_hits += 1
            exact_map[qid] = exact_match
            prec_list.append(prec)
            rec_list.append(recall)
            f1_list.append(f1)

            by_question_breakdown.setdefault(qid, {})[arm] = {
                "ground_truth_ids": sorted(gt_set),
                "predicted_ids": sorted(pred_set),
                "raw_valid": raw_valid,
                "exact_match": exact_match,
                "precision": round(prec, 6),
                "recall": round(recall, 6),
                "f1": round(f1, 6),
                "missing_ids": sorted(gt_set - pred_set),
                "extra_ids": sorted(pred_set - gt_set),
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

        arm_exact_map[arm] = exact_map
        arms_report[arm] = {
            "n_questions": n_scored,
            "n_errors": error_counts.get(arm, 0),
            "invalid_json_count": invalid_json_count,
            "exact_match_hits": exact_hits,
            "exact_match_rate": round(exact_hits / n_scored, 6) if n_scored else 0.0,
            "descriptive_macro_precision": (
                round(sum(prec_list) / len(prec_list), 6) if prec_list else 0.0
            ),
            "descriptive_macro_recall": (
                round(sum(rec_list) / len(rec_list), 6) if rec_list else 0.0
            ),
            "descriptive_macro_f1": round(sum(f1_list) / len(f1_list), 6) if f1_list else 0.0,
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
            "estimated_cost_usd_per_question": round(cost_total / n_scored, 6) if n_scored else 0.0,
            "warm_cost_usd_per_question": (
                round(sum(warm_costs) / len(warm_costs), 6) if warm_costs else None
            ),
        }

    paired_comparisons: dict[str, Any] = {}
    for other in ("B", "C"):
        if "A" in arm_exact_map and other in arm_exact_map:
            ps = _paired_summary(
                all_qids,
                arm_exact_map["A"],
                arm_exact_map[other],
                x_label="A",
                y_label=other,
            )
            verdict = compute_fable_verdict(
                a_only=int(ps["A_only"]),
                other_only=int(ps[f"{other}_only"]),
                benchmark_kind="lineage",
                total_units=len(all_qids),
                arm_a_false_positives=None,
            )
            paired_comparisons[f"A_vs_{other}"] = {**ps, "fable_verdict": verdict}

    short_candidates = [a for a in ("C", "B") if a in arms_report]
    best_short_arm: str | None = None
    if short_candidates:
        best_short_arm = max(
            short_candidates,
            key=lambda a: (arms_report[a]["exact_match_hits"], 1 if a == "C" else 0),
        )
    best_short_comparison = (
        paired_comparisons.get(f"A_vs_{best_short_arm}") if best_short_arm else None
    )

    return {
        "benchmark": "chesterton_lineage",
        "receipts_path": str(receipts_path),
        "sealed_answers_path": str(sealed_answers_path),
        "config_fingerprints": sorted(config_fingerprints),
        "duplicate_receipts_ignored": duplicate_receipts_ignored,
        "dry_run_receipts_ignored": dry_run_receipts_ignored,
        "expected_questions": len(all_qids),
        "best_short_arm": best_short_arm,
        "A_vs_best_short": best_short_comparison,
        "paired": paired_comparisons,
        "arms": arms_report,
        "by_question": by_question_breakdown,
    }
