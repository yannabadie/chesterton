"""Regression blame arms: Full-Context, Commits-Only, Git-Follow+Hybrid 128k, Iterative, HEAD."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from .corpus import CorpusDocument, estimate_tokens
from .retrieval import EmbeddingBackend, HybridRetriever, TfidfDenseBackend
from .savant_client import (
    PRICE_CACHED_PER_MTOK,
    PRICE_INPUT_PER_MTOK,
    PRICE_OUTPUT_PER_MTOK,
    ReasoningEffort,
    SavantClient,
    _enforce_free_window_guard,
    _maybe_serialize,
)

DEFAULT_FULL_CONTEXT_MAX_TOKENS = 3_850_000
DEFAULT_SHORT_CONTEXT_BUDGET = 128_000
DEFAULT_ARM_C_MAX_TURNS = 8

BLAME_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["status", "suspects"],
    "properties": {
        "status": {
            "type": "string",
            "enum": ["found", "out_of_window"],
        },
        "suspects": {
            "type": "array",
            "maxItems": 5,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "commit_id",
                    "confidence",
                    "cited_file",
                    "cited_excerpt",
                    "causal_chain",
                ],
                "properties": {
                    "commit_id": {"type": "string"},
                    "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "cited_file": {"type": "string"},
                    "cited_excerpt": {"type": "string"},
                    "causal_chain": {"type": "string"},
                },
            },
        },
    },
}

BLAME_SCHEMA: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "chesterton_blame",
        "strict": True,
        "schema": BLAME_JSON_SCHEMA,
    },
}

BLAME_SYSTEM_PROMPT = (
    "You are Chesterton, a forensic software regression analyst. "
    "Given a bug report and repository history, identify the single regression-introducing "
    "commit (and up to 5 ranked suspects total) that caused the reported failure.\n"
    "Rules:\n"
    "1. Cite ONLY exact commit IDs present in the provided commit history (e.g. c00042).\n"
    "2. If the root-cause commit is NOT present in the provided history window, you MUST "
    'return {"status": "out_of_window", "suspects": []}. Do NOT guess or fabricate a commit ID.\n'
    "3. For each suspect, quote the exact file path and minimal code excerpt from the diff "
    "and explain the concrete causal chain to the reported bug.\n"
    "4. Return strictly valid JSON matching this schema:\n"
    '{"status": "found" | "out_of_window", "suspects": ['
    '{"commit_id": "c00001", "confidence": 0.95, "cited_file": "path/to/file.py", '
    '"cited_excerpt": "exact diff line(s)", "causal_chain": "step-by-step causality"}'
    "]}"
)

HEAD_ONLY_SYSTEM_PROMPT = (
    "You are a software regression analyst participating in a memorization control test. "
    "No commit history is provided—only a bug report and current snapshot files. "
    "If you cannot verify a regression-introducing commit from the provided context alone, "
    'return {"status": "out_of_window", "suspects": []}. '
    "Return strictly valid JSON matching the schema:\n"
    '{"status": "found" | "out_of_window", "suspects": ['
    '{"commit_id": "...", "confidence": 0.0, "cited_file": "...", '
    '"cited_excerpt": "...", "causal_chain": "..."}'
    "]}"
)

ARM_C_SYSTEM_PROMPT = (
    "You are Chesterton, a forensic software regression analyst operating with local Git "
    "and code search tools over an anonymized commit window and codebase snapshot.\n"
    "Use the provided tools (search_commits, git_log_follow, get_commit_diff, read_snapshot_file) "
    "to investigate the bug report and find the regression-introducing commit.\n"
    "When you have enough evidence (or determine the culprit is not in the window), stop calling "
    "tools and return strictly valid JSON matching:\n"
    '{"status": "found" | "out_of_window", "suspects": ['
    '{"commit_id": "c00001", "confidence": 0.95, "cited_file": "path/to/file.py", '
    '"cited_excerpt": "exact diff line(s)", "causal_chain": "step-by-step causality"}'
    "]}\n"
    "Cite ONLY commit IDs observed in tool outputs. Never fabricate commit IDs."
)

ARM_C_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_commits",
            "description": (
                "Hybrid BM25 + semantic search over the anonymized commit window. "
                "Returns top matching commit IDs, dates, subjects, and short excerpts."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query (symbols, terms)."},
                    "top_k": {
                        "type": "integer",
                        "description": "Maximum number of commits to return (1-25).",
                        "default": 10,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git_log_follow",
            "description": (
                "List anonymized commits in the window that modified a file path "
                "(with rename tracking via git log --follow)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Repository-relative file path.",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum commits to return (default 25).",
                        "default": 25,
                    },
                },
                "required": ["file_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_commit_diff",
            "description": "Return the full anonymized commit message and diff for a commit_id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "commit_id": {
                        "type": "string",
                        "description": "Anonymized commit ID (e.g. c00042).",
                    },
                },
                "required": ["commit_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_snapshot_file",
            "description": (
                "Read lines from a source file in the exact pre-fix codebase snapshot (1-based)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Repository-relative file path.",
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "1-based start line (default 1).",
                        "default": 1,
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "1-based inclusive end line (default 200).",
                        "default": 200,
                    },
                },
                "required": ["file_path"],
            },
        },
    },
]


@dataclass(frozen=True)
class BlameSuspect:
    commit_id: str
    confidence: float
    cited_file: str
    cited_excerpt: str
    causal_chain: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "commit_id": self.commit_id,
            "confidence": self.confidence,
            "cited_file": self.cited_file,
            "cited_excerpt": self.cited_excerpt,
            "causal_chain": self.causal_chain,
        }


@dataclass(frozen=True)
class BlamePrediction:
    status: Literal["found", "out_of_window"]
    suspects: list[BlameSuspect]
    raw_text: str = ""
    parse_error: str | None = None
    dropped_commit_ids: list[str] = field(default_factory=list)

    @property
    def top_commit_id(self) -> str | None:
        if self.status != "found" or not self.suspects:
            return None
        return self.suspects[0].commit_id

    def rank_of(self, target_commit_id: str) -> int | None:
        """Return 1-based rank of `target_commit_id` in suspects, or None if absent."""
        if self.status != "found":
            return None
        for idx, suspect in enumerate(self.suspects, start=1):
            if suspect.commit_id == target_commit_id:
                return idx
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "suspects": [s.to_dict() for s in self.suspects],
            "parse_error": self.parse_error,
            "dropped_commit_ids": list(self.dropped_commit_ids),
        }


@dataclass(frozen=True)
class BugReportHints:
    file_paths: list[str]
    module_paths: list[str]
    identifiers: list[str]
    candidate_file_patterns: list[str]


@dataclass(frozen=True)
class ArmBContext:
    context_text: str
    context_sha256: str
    used_tokens: int
    selected_commit_ids: list[str]
    selected_snapshot_paths: list[str]
    git_follow_commit_ids: list[str]
    hybrid_commit_ids: list[str]
    mentioned_files: list[str]
    bad_in_retrieved_context: bool | None


@dataclass(frozen=True)
class ArmRunResult:
    arm: str
    prediction: BlamePrediction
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
    bad_in_retrieved_context: bool | None = None
    bad_seen_in_tools: bool | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    turns: int = 1
    retrieved_doc_ids: list[str] = field(default_factory=list)
    context_sha256: str = ""
    response_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "prediction": self.prediction.to_dict(),
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "total_s": round(self.total_s, 4),
            "ttft_s": round(self.ttft_s, 4) if self.ttft_s is not None else None,
            "estimated_cost_usd": round(self.estimated_cost_usd, 6),
            "cache_hit_rate": round(self.cache_hit_rate, 6),
            "model": self.model,
            "context_tokens_est": self.context_tokens_est,
            "bad_in_retrieved_context": self.bad_in_retrieved_context,
            "bad_seen_in_tools": self.bad_seen_in_tools,
            "tool_calls": self.tool_calls,
            "tool_call_count": len(self.tool_calls),
            "turns": self.turns,
            "retrieved_doc_ids": self.retrieved_doc_ids,
            "context_sha256": self.context_sha256,
            "response_id": self.response_id,
        }


_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)\n```", re.DOTALL | re.IGNORECASE)


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract a JSON object from text, tolerating markdown fences and surrounding prose."""
    stripped = raw_text.strip()
    if not stripped:
        raise ValueError("Empty model response.")

    # 1. Direct parse
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # 2. Markdown code fence(s)
    for match in _FENCE_RE.finditer(stripped):
        candidate = match.group(1).strip()
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

    # 3. Balanced top-level brace scan (string-aware)
    in_string = False
    escape = False
    depth = 0
    start_idx: int | None = None
    for idx, ch in enumerate(stripped):
        if escape:
            escape = False
            continue
        if ch == "\\" and in_string:
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            if depth == 0:
                start_idx = idx
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start_idx is not None:
                    snippet = stripped[start_idx : idx + 1]
                    try:
                        parsed = json.loads(snippet)
                        if isinstance(parsed, dict):
                            return parsed
                    except json.JSONDecodeError:
                        start_idx = None

    raise ValueError("No valid JSON object found in model output.")


def parse_blame_response(
    raw_text: str,
    *,
    allowed_commit_ids: set[str] | None = None,
) -> BlamePrediction:
    """Parse and validate a blame response against BLAME_SCHEMA and optional allowed commit IDs."""
    try:
        payload = extract_json_object(raw_text)
    except ValueError as exc:
        return BlamePrediction(
            status="out_of_window",
            suspects=[],
            raw_text=raw_text,
            parse_error=str(exc),
        )

    raw_status = str(payload.get("status", "")).strip().lower()
    raw_suspects = payload.get("suspects")
    if not isinstance(raw_suspects, list):
        raw_suspects = []

    suspects: list[BlameSuspect] = []
    seen_ids: set[str] = set()
    dropped_ids: list[str] = []

    for item in raw_suspects:
        if not isinstance(item, dict):
            continue
        commit_id = str(item.get("commit_id", "")).strip()
        if not commit_id or commit_id in seen_ids:
            continue
        if allowed_commit_ids is not None and commit_id not in allowed_commit_ids:
            dropped_ids.append(commit_id)
            continue
        seen_ids.add(commit_id)
        try:
            conf = float(item.get("confidence", 0.0))
        except (TypeError, ValueError):
            conf = 0.0
        conf = max(0.0, min(1.0, conf))
        suspects.append(
            BlameSuspect(
                commit_id=commit_id,
                confidence=conf,
                cited_file=str(item.get("cited_file", "")).strip(),
                cited_excerpt=str(item.get("cited_excerpt", "")).strip(),
                causal_chain=str(item.get("causal_chain", "")).strip(),
            )
        )
        if len(suspects) >= 5:
            break

    status: Literal["found", "out_of_window"]
    if raw_status == "out_of_window":
        status = "out_of_window"
        suspects = []
    elif raw_status == "found":
        status = "found" if suspects else "out_of_window"
    else:
        status = "found" if suspects else "out_of_window"

    return BlamePrediction(
        status=status,
        suspects=suspects,
        raw_text=raw_text,
        parse_error=None,
        dropped_commit_ids=dropped_ids,
    )


_FILE_EXTS = (
    "py|pyi|pyx|c|h|hpp|hh|cc|cpp|cxx|rs|go|js|jsx|ts|tsx|mjs|cjs|java|kt|rb|php|sh|bash|zsh|"
    "sql|yaml|yml|toml|json|ini|cfg|conf|xml|html|css|scss|md|rst|txt|cmake|mk"
)
_FILE_PATH_RE = re.compile(
    rf"(?<![A-Za-z0-9_.-])([A-Za-z0-9_./-]+\.(?:{_FILE_EXTS}))(?![A-Za-z0-9_])"
)
_DOTTED_MOD_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*){1,6})\b")
_BACKTICK_RE = re.compile(r"`([^`\n]{2,120})`")
_FILE_EXT_SET = set(_FILE_EXTS.split("|"))


def _dedup_preserve(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def extract_bug_report_hints(bug_report: str) -> BugReportHints:
    """Extract file paths, dotted module paths, and backticked code identifiers from a report."""
    raw_files = [m.group(1).lstrip("./") for m in _FILE_PATH_RE.finditer(bug_report)]
    file_paths = _dedup_preserve(raw_files)

    raw_mods: list[str] = []
    for m in _DOTTED_MOD_RE.finditer(bug_report):
        token = m.group(1)
        last_seg = token.rsplit(".", 1)[-1].lower()
        if last_seg in _FILE_EXT_SET:
            continue
        raw_mods.append(token)
    module_paths = _dedup_preserve(raw_mods)

    raw_idents: list[str] = []
    for m in _BACKTICK_RE.finditer(bug_report):
        val = m.group(1).strip()
        if val:
            raw_idents.append(val)
    identifiers = _dedup_preserve(raw_idents)

    candidate_patterns: list[str] = list(file_paths)
    for mod in module_paths:
        parts = mod.split(".")
        # Full module path as .py or package __init__.py, plus parent module (for pkg.mod.Class)
        rel = "/".join(parts)
        candidate_patterns.append(f"{rel}.py")
        candidate_patterns.append(f"{rel}/__init__.py")
        if len(parts) >= 2:
            parent_rel = "/".join(parts[:-1])
            candidate_patterns.append(f"{parent_rel}.py")
            candidate_patterns.append(f"{parent_rel}/__init__.py")
    for ident in identifiers:
        if "/" in ident and "." in ident:
            candidate_patterns.append(ident.lstrip("./"))

    return BugReportHints(
        file_paths=file_paths,
        module_paths=module_paths,
        identifiers=identifiers,
        candidate_file_patterns=_dedup_preserve(candidate_patterns),
    )


def resolve_mentioned_files(
    hints: BugReportHints,
    available_paths: list[str],
) -> list[str]:
    """Match extracted bug-report file/module hints against repository file paths."""
    if not available_paths or not hints.candidate_file_patterns:
        return []

    path_set = set(available_paths)
    matched: list[str] = []

    for pattern in hints.candidate_file_patterns:
        norm = pattern.lstrip("./")
        if norm in path_set:
            matched.append(norm)
            continue
        suffix = "/" + norm
        suffix_hits = [p for p in available_paths if p.endswith(suffix)]
        if suffix_hits:
            matched.extend(sorted(suffix_hits))

    return _dedup_preserve(matched)


def _list_repo_files_at_ref(repo_path: str | Path, ref: str) -> list[str]:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_path), "ls-tree", "-r", "--name-only", ref],
            text=True,
            errors="replace",
            stderr=subprocess.DEVNULL,
        )
        return [ln.strip() for ln in out.splitlines() if ln.strip()]
    except (subprocess.CalledProcessError, OSError):
        return []


def build_sha_to_doc_id(
    commit_docs: list[CorpusDocument],
    *,
    repo_path: str | Path | None = None,
    base_ref: str = "HEAD",
    pathspecs: list[str] | None = None,
    explicit_map: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build mapping from full/short git SHAs to anonymized commit doc_ids."""
    mapping: dict[str, str] = {}
    if explicit_map:
        for sha, doc_id in explicit_map.items():
            mapping[sha] = doc_id
            if len(sha) >= 12:
                mapping[sha[:12]] = doc_id
        return mapping

    for doc in commit_docs:
        orig_sha = doc.metadata.get("orig_sha", "").strip()
        if orig_sha:
            mapping[orig_sha] = doc.doc_id
            if len(orig_sha) >= 12:
                mapping[orig_sha[:12]] = doc.doc_id
    if mapping or repo_path is None or not commit_docs:
        return mapping

    cmd = [
        "git",
        "-C",
        str(repo_path),
        "rev-list",
        f"--max-count={len(commit_docs)}",
        base_ref,
    ]
    if pathspecs:
        cmd.append("--")
        cmd.extend(pathspecs)
    try:
        out = subprocess.check_output(cmd, text=True, errors="replace", stderr=subprocess.DEVNULL)
    except (subprocess.CalledProcessError, OSError):
        return mapping

    shas = [ln.strip() for ln in out.splitlines() if ln.strip()]
    shas.reverse()  # oldest-first, matching load_git_history
    for sha, doc in zip(shas, commit_docs, strict=False):
        mapping[sha] = doc.doc_id
        if len(sha) >= 12:
            mapping[sha[:12]] = doc.doc_id
    return mapping


def _fallback_commits_touching_file(
    file_path: str,
    commit_docs: list[CorpusDocument],
    limit: int = 25,
) -> list[CorpusDocument]:
    """Scan anonymized diffs newest-first for commits modifying `file_path`."""
    norm = file_path.lstrip("./")
    hits: list[CorpusDocument] = []
    for doc in reversed(commit_docs):
        for line in doc.content.splitlines():
            if line.startswith("diff --git "):
                if f"a/{norm} " in line or line.endswith(f"b/{norm}") or f"/{norm}" in line:
                    hits.append(doc)
                    break
        if len(hits) >= limit:
            break
    return hits


def run_git_log_follow(
    file_path: str,
    commit_docs: list[CorpusDocument],
    *,
    repo_path: str | Path | None = None,
    base_ref: str = "HEAD",
    sha_to_doc_id: dict[str, str] | None = None,
    limit: int = 25,
) -> list[CorpusDocument]:
    """Run real `git log --follow` up to `base_ref` and map hits to anonymized window docs."""
    commit_by_id = {d.doc_id: d for d in commit_docs}
    norm = file_path.lstrip("./")

    if repo_path is not None and sha_to_doc_id:
        cmd = [
            "git",
            "-C",
            str(repo_path),
            "log",
            "--follow",
            "--format=%H",
            f"-n{limit}",
            base_ref,
            "--",
            norm,
        ]
        try:
            out = subprocess.check_output(
                cmd, text=True, errors="replace", stderr=subprocess.DEVNULL
            )
            matched: list[CorpusDocument] = []
            seen: set[str] = set()
            for sha in (ln.strip() for ln in out.splitlines() if ln.strip()):
                doc_id = sha_to_doc_id.get(sha) or sha_to_doc_id.get(sha[:12])
                if doc_id and doc_id in commit_by_id and doc_id not in seen:
                    seen.add(doc_id)
                    matched.append(commit_by_id[doc_id])
            if matched:
                return matched
        except (subprocess.CalledProcessError, OSError):
            pass

    return _fallback_commits_touching_file(norm, commit_docs, limit=limit)


def build_full_context_prefix(
    commit_docs: list[CorpusDocument],
    snapshot_docs: list[CorpusDocument] | None = None,
    *,
    max_tokens: int = DEFAULT_FULL_CONTEXT_MAX_TOKENS,
) -> tuple[str, int, list[str]]:
    """Build deterministic full-context prefix (chronological commits + optional snapshot).

    Ordering commit history strictly first keeps the prefix stable for warm caching
    across blame queries and follow-up PR reviews over the same repository window.
    """
    sections: list[str] = []
    used_tokens = 0
    included_commit_ids: list[str] = []

    # Fit as many most-recent commits as possible within max_tokens, keeping chronological order
    selected_commits: list[CorpusDocument] = []
    commit_header = "=== REPOSITORY COMMIT HISTORY (OLDEST TO NEWEST) ==="
    used_tokens += estimate_tokens(commit_header)
    for doc in reversed(commit_docs):
        toks = estimate_tokens(doc.content)
        if used_tokens + toks > max_tokens:
            if selected_commits:
                break
            continue
        selected_commits.append(doc)
        used_tokens += toks
    selected_commits.reverse()

    if selected_commits:
        included_commit_ids = [d.doc_id for d in selected_commits]
        sections.append(commit_header + "\n\n" + "\n\n".join(d.content for d in selected_commits))

    if snapshot_docs:
        snap_header = "=== CODEBASE SNAPSHOT AT TARGET REF ==="
        header_toks = estimate_tokens(snap_header)
        selected_snaps: list[CorpusDocument] = []
        if used_tokens + header_toks < max_tokens:
            used_tokens += header_toks
            for sdoc in snapshot_docs:
                toks = estimate_tokens(sdoc.content)
                if used_tokens + toks > max_tokens:
                    continue
                selected_snaps.append(sdoc)
                used_tokens += toks
        if selected_snaps:
            sections.append(snap_header + "\n\n" + "\n\n".join(d.content for d in selected_snaps))

    prefix = "\n\n".join(sections)
    return prefix, estimate_tokens(prefix), included_commit_ids


def _format_blame_question(bug_report: str) -> str:
    return (
        "Identify the regression-introducing commit in the provided repository history "
        "for the following bug report. Return ONLY valid JSON matching the required schema.\n\n"
        f"BUG REPORT:\n{bug_report.strip()}"
    )


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def run_arm_full_context(
    client: SavantClient,
    *,
    bug_report: str,
    commit_docs: list[CorpusDocument],
    snapshot_docs: list[CorpusDocument],
    cache_key: str | None = None,
    max_context_tokens: int = DEFAULT_FULL_CONTEXT_MAX_TOKENS,
    reasoning_effort: ReasoningEffort = "high",
    use_response_format: bool = True,
    target_doc_id: str | None = None,
) -> ArmRunResult:
    """Arm A: exact snapshot at fix_sha~1 + full anonymized scrubbed commit window (<=3.85M)."""
    prefix, est_tokens, included_ids = build_full_context_prefix(
        commit_docs, snapshot_docs, max_tokens=max_context_tokens
    )
    allowed_ids = set(included_ids)
    res = client.chat_stream(
        system_prompt=BLAME_SYSTEM_PROMPT,
        corpus_prefix=prefix,
        question=_format_blame_question(bug_report),
        cache_key=cache_key,
        reasoning_effort=reasoning_effort,
        max_tokens=None,
        response_format=BLAME_SCHEMA if use_response_format else None,
    )
    pred = parse_blame_response(res.content, allowed_commit_ids=allowed_ids)
    bad_in_ctx = (target_doc_id in allowed_ids) if target_doc_id else None
    return ArmRunResult(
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
        context_tokens_est=est_tokens,
        bad_in_retrieved_context=bad_in_ctx,
        retrieved_doc_ids=included_ids,
        context_sha256=_sha256_text(prefix),
        response_id=res.response_id,
    )


def run_arm_commits_only(
    client: SavantClient,
    *,
    bug_report: str,
    commit_docs: list[CorpusDocument],
    cache_key: str | None = None,
    max_context_tokens: int = DEFAULT_FULL_CONTEXT_MAX_TOKENS,
    reasoning_effort: ReasoningEffort = "high",
    use_response_format: bool = True,
    target_doc_id: str | None = None,
) -> ArmRunResult:
    """Arm A': full anonymized commit window WITHOUT code snapshot."""
    prefix, est_tokens, included_ids = build_full_context_prefix(
        commit_docs, snapshot_docs=None, max_tokens=max_context_tokens
    )
    allowed_ids = set(included_ids)
    res = client.chat_stream(
        system_prompt=BLAME_SYSTEM_PROMPT,
        corpus_prefix=prefix,
        question=_format_blame_question(bug_report),
        cache_key=cache_key,
        reasoning_effort=reasoning_effort,
        max_tokens=None,
        response_format=BLAME_SCHEMA if use_response_format else None,
    )
    pred = parse_blame_response(res.content, allowed_commit_ids=allowed_ids)
    bad_in_ctx = (target_doc_id in allowed_ids) if target_doc_id else None
    return ArmRunResult(
        arm="A_prime",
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
        context_tokens_est=est_tokens,
        bad_in_retrieved_context=bad_in_ctx,
        retrieved_doc_ids=included_ids,
        context_sha256=_sha256_text(prefix),
        response_id=res.response_id,
    )


def build_arm_b_context(
    *,
    bug_report: str,
    commit_docs: list[CorpusDocument],
    snapshot_docs: list[CorpusDocument] | None = None,
    repo_path: str | Path | None = None,
    base_ref: str = "HEAD",
    sha_to_doc_id: dict[str, str] | None = None,
    token_budget: int = DEFAULT_SHORT_CONTEXT_BUDGET,
    embedder: EmbeddingBackend | None = None,
    follow_limit_per_file: int = 50,
    target_doc_id: str | None = None,
) -> ArmBContext:
    """Construct the deterministic 128k short-context package for Arm B.

    Combines:
    1. Mentioned snapshot files at `base_ref` (up to 25% of token budget).
    2. Real `git log --follow` commits for mentioned files, mapped to anonymized `cXXXXX` IDs
       (up to 40% of token budget).
    3. HybridRetriever (BM25 + dense semantic RRF) top commits filling the remaining budget.
    """
    snaps = snapshot_docs or []
    snap_by_path = {d.metadata.get("path", d.title): d for d in snaps}
    available_paths = sorted(snap_by_path.keys())
    if repo_path is not None and not available_paths:
        available_paths = _list_repo_files_at_ref(repo_path, base_ref)

    hints = extract_bug_report_hints(bug_report)
    mentioned_files = resolve_mentioned_files(hints, available_paths)

    resolved_sha_map = build_sha_to_doc_id(
        commit_docs,
        repo_path=repo_path,
        base_ref=base_ref,
        explicit_map=sha_to_doc_id,
    )

    used_tokens = 0
    snap_budget = int(token_budget * 0.25)
    follow_budget = int(token_budget * 0.40)

    # 1. Mentioned snapshot files
    selected_snaps: list[CorpusDocument] = []
    selected_snap_paths: list[str] = []
    snap_used = 0
    for path in mentioned_files:
        sdoc = snap_by_path.get(path)
        if sdoc is None:
            continue
        toks = estimate_tokens(sdoc.content)
        if snap_used + toks > snap_budget:
            continue
        selected_snaps.append(sdoc)
        selected_snap_paths.append(path)
        snap_used += toks
    used_tokens += snap_used

    # 2. git log --follow on matched files
    follow_docs: list[CorpusDocument] = []
    selected_commit_set: set[str] = set()
    follow_used = 0
    for path in mentioned_files:
        hits = run_git_log_follow(
            path,
            commit_docs,
            repo_path=repo_path,
            base_ref=base_ref,
            sha_to_doc_id=resolved_sha_map,
            limit=follow_limit_per_file,
        )
        for cdoc in hits:
            if cdoc.doc_id in selected_commit_set:
                continue
            toks = estimate_tokens(cdoc.content)
            if follow_used + toks > follow_budget or used_tokens + toks > token_budget:
                continue
            selected_commit_set.add(cdoc.doc_id)
            follow_docs.append(cdoc)
            follow_used += toks
            used_tokens += toks

    # 3. Fill remaining budget with HybridRetriever (BM25 + dense RRF)
    remaining_budget = max(0, token_budget - used_tokens)
    hybrid_docs: list[CorpusDocument] = []
    if commit_docs and remaining_budget > 0:
        # Exclude already-selected commits from remaining retrieval candidates? No: rank over full
        # commit_docs so IDF/RRF scores reflect the real corpus, then skip duplicates while packing.
        retriever = HybridRetriever(commit_docs, embedder=embedder or TfidfDenseBackend())
        # Ask retriever for full corpus ranking up to generous budget, then pack unused commits
        res = retriever.search(bug_report, token_budget=token_budget * 2)
        for hit in res.hits:
            if hit.doc.doc_id in selected_commit_set:
                continue
            toks = estimate_tokens(hit.doc.content)
            if used_tokens + toks > token_budget:
                if selected_commit_set:
                    break
                continue
            selected_commit_set.add(hit.doc.doc_id)
            hybrid_docs.append(hit.doc)
            used_tokens += toks

    all_selected_commits = follow_docs + hybrid_docs
    sections: list[str] = []
    if all_selected_commits:
        sections.append(
            "=== RETRIEVED COMMITS (GIT LOG --FOLLOW + HYBRID BM25/DENSE) ===\n\n"
            + "\n\n".join(d.content for d in all_selected_commits)
        )
    if selected_snaps:
        sections.append(
            "=== MENTIONED SNAPSHOT FILES ===\n\n" + "\n\n".join(d.content for d in selected_snaps)
        )

    context_text = "\n\n".join(sections)
    selected_commit_ids = [d.doc_id for d in all_selected_commits]
    bad_in_ctx = (target_doc_id in selected_commit_set) if target_doc_id else None

    return ArmBContext(
        context_text=context_text,
        context_sha256=_sha256_text(context_text),
        used_tokens=estimate_tokens(context_text),
        selected_commit_ids=selected_commit_ids,
        selected_snapshot_paths=selected_snap_paths,
        git_follow_commit_ids=[d.doc_id for d in follow_docs],
        hybrid_commit_ids=[d.doc_id for d in hybrid_docs],
        mentioned_files=mentioned_files,
        bad_in_retrieved_context=bad_in_ctx,
    )


def run_arm_git_follow_hybrid_128k(
    client: SavantClient,
    *,
    bug_report: str,
    commit_docs: list[CorpusDocument],
    snapshot_docs: list[CorpusDocument] | None = None,
    repo_path: str | Path | None = None,
    base_ref: str = "HEAD",
    sha_to_doc_id: dict[str, str] | None = None,
    token_budget: int = DEFAULT_SHORT_CONTEXT_BUDGET,
    embedder: EmbeddingBackend | None = None,
    cache_key: str | None = None,
    reasoning_effort: ReasoningEffort = "high",
    use_response_format: bool = True,
    target_doc_id: str | None = None,
) -> ArmRunResult:
    """Arm B: strong 128k short-context baseline (git log --follow + Hybrid BM25/dense + snapshot).

    Uses the exact same model (`subq-savant-1.4`, `effort="high"`), prompt, and schema as Arm A.
    """
    ctx = build_arm_b_context(
        bug_report=bug_report,
        commit_docs=commit_docs,
        snapshot_docs=snapshot_docs,
        repo_path=repo_path,
        base_ref=base_ref,
        sha_to_doc_id=sha_to_doc_id,
        token_budget=token_budget,
        embedder=embedder,
        target_doc_id=target_doc_id,
    )
    allowed_ids = {d.doc_id for d in commit_docs}
    res = client.chat_stream(
        system_prompt=BLAME_SYSTEM_PROMPT,
        corpus_prefix=ctx.context_text,
        question=_format_blame_question(bug_report),
        cache_key=cache_key,
        reasoning_effort=reasoning_effort,
        max_tokens=None,
        response_format=BLAME_SCHEMA if use_response_format else None,
    )
    pred = parse_blame_response(res.content, allowed_commit_ids=allowed_ids)
    return ArmRunResult(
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
        context_tokens_est=ctx.used_tokens,
        bad_in_retrieved_context=ctx.bad_in_retrieved_context,
        retrieved_doc_ids=ctx.selected_commit_ids,
        context_sha256=ctx.context_sha256,
        response_id=res.response_id,
    )


def _trim_messages_to_budget(messages: list[dict[str, Any]], token_budget: int) -> None:
    """In-place trim of older tool outputs if total message size approaches `token_budget`."""

    def _total_tokens() -> int:
        total = 0
        for m in messages:
            content = m.get("content")
            if isinstance(content, str):
                total += estimate_tokens(content)
            elif content is not None:
                total += estimate_tokens(json.dumps(content))
        return total

    if _total_tokens() <= token_budget:
        return

    for m in messages:
        if _total_tokens() <= token_budget:
            break
        if m.get("role") == "tool" and isinstance(m.get("content"), str):
            text = m["content"]
            if len(text) > 1200:
                m["content"] = text[:1000] + "\n... [truncated to stay within 128k turn budget]"


def _estimate_cost(prompt_tokens: int, cached_tokens: int, completion_tokens: int) -> float:
    uncached = max(0, prompt_tokens - cached_tokens)
    return (
        (uncached / 1_000_000) * PRICE_INPUT_PER_MTOK
        + (cached_tokens / 1_000_000) * PRICE_CACHED_PER_MTOK
        + (completion_tokens / 1_000_000) * PRICE_OUTPUT_PER_MTOK
    )


def _extract_attr_or_key(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def run_arm_iterative_128k(
    client: SavantClient,
    *,
    bug_report: str,
    commit_docs: list[CorpusDocument],
    snapshot_docs: list[CorpusDocument] | None = None,
    repo_path: str | Path | None = None,
    base_ref: str = "HEAD",
    sha_to_doc_id: dict[str, str] | None = None,
    turn_token_budget: int = DEFAULT_SHORT_CONTEXT_BUDGET,
    max_turns: int = DEFAULT_ARM_C_MAX_TURNS,
    embedder: EmbeddingBackend | None = None,
    cache_key: str | None = None,
    reasoning_effort: ReasoningEffort = "high",
    target_doc_id: str | None = None,
) -> ArmRunResult:
    """Arm C: strong iterative tool-calling agent baseline (<=128k/turn, up to 8 turns)."""
    snaps = snapshot_docs or []
    commit_by_id = {d.doc_id: d for d in commit_docs}
    snap_by_path = {d.metadata.get("path", d.title): d for d in snaps}
    allowed_ids = set(commit_by_id.keys())
    resolved_sha_map = build_sha_to_doc_id(
        commit_docs,
        repo_path=repo_path,
        base_ref=base_ref,
        explicit_map=sha_to_doc_id,
    )
    retriever = HybridRetriever(commit_docs, embedder=embedder or TfidfDenseBackend())

    seen_commit_ids: set[str] = set()
    tool_call_log: list[dict[str, Any]] = []

    def _exec_tool(name: str, args: dict[str, Any], turn_idx: int) -> str:
        returned_ids: list[str] = []
        if name == "search_commits":
            query = str(args.get("query", "")).strip()
            top_k = max(1, min(25, int(args.get("top_k", 10) or 10)))
            res = retriever.search(query or bug_report, token_budget=24_000, top_k=top_k)
            rows = []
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
                commit_docs,
                repo_path=repo_path,
                base_ref=base_ref,
                sha_to_doc_id=resolved_sha_map,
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
            doc = commit_by_id.get(cid)
            if doc is None:
                output = json.dumps({"error": f"Unknown commit_id: {cid}"})
            else:
                returned_ids.append(cid)
                diff_body = doc.content
                if len(diff_body) > 24_000:
                    diff_body = diff_body[:24_000] + "\n... [diff truncated]"
                output = diff_body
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
                numbered = "\n".join(
                    f"{idx}: {ln}" for idx, ln in enumerate(slice_lines, start=start_line)
                )
                output = numbered or "(empty slice)"
        else:
            output = json.dumps({"error": f"Unknown tool: {name}"})

        seen_commit_ids.update(returned_ids)
        tool_call_log.append(
            {
                "turn": turn_idx,
                "name": name,
                "args": args,
                "returned_commit_ids": returned_ids,
            }
        )
        return output

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": ARM_C_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Investigate this bug report using your tools. You have up to {max_turns} turns. "
                "When ready, reply with ONLY valid JSON matching the blame schema.\n\n"
                f"BUG REPORT:\n{bug_report.strip()}"
            ),
        },
    ]

    total_prompt = 0
    total_cached = 0
    total_completion = 0
    total_reasoning = 0
    t_start = time.perf_counter()
    final_content = ""
    last_response_id: str | None = None
    turns_executed = 0

    for turn in range(1, max_turns + 1):
        turns_executed = turn
        _trim_messages_to_budget(messages, turn_token_budget)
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
        }
        if extra_headers:
            kwargs["extra_headers"] = extra_headers
        if not is_final_turn:
            kwargs["tools"] = ARM_C_TOOLS
            kwargs["tool_choice"] = "auto"

        payload_chars = sum(len(str(m.get("content", ""))) for m in messages)
        with _maybe_serialize(client.config.big_call_lock, payload_chars):
            resp = client._openai.chat.completions.create(**kwargs)

        resp_id = _extract_attr_or_key(resp, "id")
        if resp_id:
            last_response_id = str(resp_id)
        usage = _extract_attr_or_key(resp, "usage")
        if usage is not None:
            total_prompt += int(_extract_attr_or_key(usage, "prompt_tokens", 0) or 0)
            total_completion += int(_extract_attr_or_key(usage, "completion_tokens", 0) or 0)
            p_det = _extract_attr_or_key(usage, "prompt_tokens_details")
            c_det = _extract_attr_or_key(usage, "completion_tokens_details")
            total_cached += int(_extract_attr_or_key(p_det, "cached_tokens", 0) or 0)
            total_reasoning += int(_extract_attr_or_key(c_det, "reasoning_tokens", 0) or 0)

        choices = _extract_attr_or_key(resp, "choices") or []
        if not choices:
            break
        msg = _extract_attr_or_key(choices[0], "message")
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
                            "verdict matching the blame schema."
                        ),
                    }
                )
            continue

        final_content = content
        break

    total_s = time.perf_counter() - t_start
    pred = parse_blame_response(final_content, allowed_commit_ids=allowed_ids)
    bad_seen = (target_doc_id in seen_commit_ids) if target_doc_id else None
    cache_rate = (total_cached / total_prompt) if total_prompt > 0 else 0.0
    cost_usd = _estimate_cost(total_prompt, total_cached, total_completion)

    return ArmRunResult(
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
        context_tokens_est=min(
            turn_token_budget,
            sum(estimate_tokens(str(m.get("content", ""))) for m in messages),
        ),
        bad_in_retrieved_context=bad_seen,
        bad_seen_in_tools=bad_seen,
        tool_calls=tool_call_log,
        turns=turns_executed,
        retrieved_doc_ids=sorted(seen_commit_ids),
        context_sha256=_sha256_text(bug_report),
        response_id=last_response_id,
    )


def run_arm_head_only(
    client: SavantClient,
    *,
    bug_report: str,
    snapshot_docs: list[CorpusDocument],
    token_budget: int = DEFAULT_SHORT_CONTEXT_BUDGET,
    cache_key: str | None = None,
    reasoning_effort: ReasoningEffort = "high",
    use_response_format: bool = True,
) -> ArmRunResult:
    """Arm HEAD_only: memory control (bug report + mentioned snapshot files only, NO history)."""
    snap_by_path = {d.metadata.get("path", d.title): d for d in snapshot_docs}
    hints = extract_bug_report_hints(bug_report)
    mentioned_files = resolve_mentioned_files(hints, sorted(snap_by_path.keys()))

    selected_snaps: list[CorpusDocument] = []
    used = 0
    for path in mentioned_files:
        sdoc = snap_by_path.get(path)
        if sdoc is None:
            continue
        toks = estimate_tokens(sdoc.content)
        if used + toks > token_budget:
            continue
        selected_snaps.append(sdoc)
        used += toks

    if selected_snaps:
        prefix = "=== MENTIONED SNAPSHOT FILES (NO COMMIT HISTORY PROVIDED) ===\n\n" + "\n\n".join(
            d.content for d in selected_snaps
        )
    else:
        prefix = "=== NO COMMIT HISTORY AND NO MATCHING SNAPSHOT FILES PROVIDED ==="

    res = client.chat_stream(
        system_prompt=HEAD_ONLY_SYSTEM_PROMPT,
        corpus_prefix=prefix,
        question=_format_blame_question(bug_report),
        cache_key=cache_key,
        reasoning_effort=reasoning_effort,
        max_tokens=None,
        response_format=BLAME_SCHEMA if use_response_format else None,
    )
    pred = parse_blame_response(res.content, allowed_commit_ids=None)
    return ArmRunResult(
        arm="HEAD",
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
        context_tokens_est=estimate_tokens(prefix),
        bad_in_retrieved_context=False,
        retrieved_doc_ids=[],
        context_sha256=_sha256_text(prefix),
        response_id=res.response_id,
    )
