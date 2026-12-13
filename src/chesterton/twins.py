"""Causal Twin-Archive builder and blind A-B-B-A verifier.

Proves that full-context regression localization relies causally on deep history
outside the 128k short-context retrieval window:
- Twin A contains the original anonymized history + pre-fix snapshot.
- Twin B neutralizes or removes `bad_doc_id` (and patches the snapshot if supplied).
- Arm B (128k git-follow + hybrid retrieval) receives byte-for-byte identical inputs
  for Twin A and Twin B (`sha256(arm_b_context_A) == sha256(arm_b_context_B)`).
- Independent blind `A-B-B-A` Savant sessions must name `bad_doc_id` on both A runs
  and abstain (`out_of_window`) on both B runs.
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from .baselines import (
    BLAME_SCHEMA,
    BLAME_SYSTEM_PROMPT,
    DEFAULT_FULL_CONTEXT_MAX_TOKENS,
    DEFAULT_SHORT_CONTEXT_BUDGET,
    ArmBContext,
    ArmRunResult,
    _format_blame_question,
    build_arm_b_context,
    run_arm_full_context,
)
from .corpus import CorpusDocument
from .retrieval import EmbeddingBackend, FastEmbedBackend
from .savant_client import DEFAULT_MODEL, ReasoningEffort, SavantClient

ABBA_SEQUENCE: tuple[Literal["A", "B"], ...] = ("A", "B", "B", "A")
_DIFF_GIT_PATH_RE = re.compile(r"^diff --git a/(\S+) b/(\S+)", re.MULTILINE)
_C_STYLE_EXTS = (".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".js", ".ts", ".go", ".rs", ".java")
SNAPSHOT_MODE_CONSTANT = "constant_snapshot_attribution_absent_from_log"
SNAPSHOT_MODE_PATCHED = "patched_snapshot_counterfactual"


class TwinPreconditionError(ValueError):
    """Raised when a pair fails eligibility for Twin-Archive causal testing."""


class TwinIdentityViolationError(AssertionError):
    """Raised when Arm B inputs for Twin A and Twin B are not byte-for-byte identical."""


@dataclass(frozen=True)
class TwinArchivePair:
    pair_id: str
    bad_doc_id: str
    bug_report: str
    twin_a_commits: list[CorpusDocument]
    twin_a_snapshot: list[CorpusDocument]
    twin_b_commits: list[CorpusDocument]
    twin_b_snapshot: list[CorpusDocument]
    arm_b_context_a: ArmBContext
    arm_b_context_b: ArmBContext
    arm_b_sha256_a: str
    arm_b_sha256_b: str
    arm_b_byte_identical: bool
    snapshot_mode: str = SNAPSHOT_MODE_CONSTANT
    retriever_backend: str = ""
    arm_b_request_payload_a: dict[str, Any] | None = None
    arm_b_request_payload_b: dict[str, Any] | None = None


@dataclass(frozen=True)
class TwinTrialResult:
    trial_index: int
    variant: Literal["A", "B"]
    cache_key: str
    arm_result: ArmRunResult
    matched_expectation: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "trial_index": self.trial_index,
            "variant": self.variant,
            "cache_key": self.cache_key,
            "matched_expectation": self.matched_expectation,
            "arm_result": self.arm_result.to_dict(),
        }


@dataclass(frozen=True)
class TwinArchiveReport:
    pair_id: str
    bad_doc_id: str
    arm_b_sha256_a: str
    arm_b_sha256_b: str
    arm_b_byte_identical: bool
    trials: list[TwinTrialResult]
    causal_proof_passed: bool
    snapshot_mode: str = SNAPSHOT_MODE_CONSTANT
    retriever_backend: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "pair_id": self.pair_id,
            "bad_doc_id": self.bad_doc_id,
            "snapshot_mode": self.snapshot_mode,
            "retriever_backend": self.retriever_backend,
            "scope_note": "Byte-identity proof covers Arm B (128k short-context), not Arm C.",
            "arm_b_sha256_a": self.arm_b_sha256_a,
            "arm_b_sha256_b": self.arm_b_sha256_b,
            "arm_b_byte_identical": self.arm_b_byte_identical,
            "causal_proof_passed": self.causal_proof_passed,
            "trials": [t.to_dict() for t in self.trials],
        }


def _extract_primary_commit_file(doc: CorpusDocument) -> str:
    for key in ("path", "file", "primary_file"):
        val = doc.metadata.get(key, "").strip()
        if val:
            return val.lstrip("./")
    m = _DIFF_GIT_PATH_RE.search(doc.content)
    if m:
        return m.group(2).lstrip("./")
    return "src/internal/helper.py"


def _neutralize_commit(doc: CorpusDocument, replacement_diff: str | None = None) -> CorpusDocument:
    """Replace a target commit with a plausible neutral edit touching the same production file.

    Preserves the exact commit doc_id and date (zero ID gaps) and avoids artificial
    out-of-scope marker files or 'maintenance note' subjects.
    """
    date = doc.metadata.get("date", "2000-01-01")
    target_path = _extract_primary_commit_file(doc)
    filename = Path(target_path).name or target_path
    subject = f"Clarify internal helper comment in {filename}"

    if replacement_diff is not None:
        body = replacement_diff.strip()
    else:
        if target_path.lower().endswith(_C_STYLE_EXTS):
            old_line = "/* Internal helper state description. */"
            new_line = "/* Internal helper state description (clarified). */"
        else:
            old_line = "# Internal helper behavior note."
            new_line = "# Internal helper behavior note (clarified)."
        body = (
            f"diff --git a/{target_path} b/{target_path}\n"
            "index [redacted]\n"
            f"--- a/{target_path}\n"
            f"+++ b/{target_path}\n"
            "@@ -1 +1 @@\n"
            f"-{old_line}\n"
            f"+{new_line}\n"
        )
    content = f"COMMIT {doc.doc_id} | {date} | {subject}\n{body}"
    return CorpusDocument(
        doc_id=doc.doc_id,
        kind=doc.kind,
        title=subject,
        content=content,
        metadata=dict(doc.metadata),
    )


def build_arm_b_request_payload(
    *,
    arm_b_context: ArmBContext,
    bug_report: str,
    retriever_backend: str,
    token_budget: int,
    model: str = DEFAULT_MODEL,
    reasoning_effort: ReasoningEffort = "high",
    use_response_format: bool = True,
) -> tuple[dict[str, Any], str]:
    """Render the exact canonical Arm B request payload and compute its byte-for-byte SHA-256."""
    question = _format_blame_question(bug_report)
    payload: dict[str, Any] = {
        "model": model,
        "reasoning_effort": reasoning_effort,
        "retriever_backend": retriever_backend,
        "token_budget": token_budget,
        "response_format": BLAME_SCHEMA if use_response_format else None,
        "messages": [
            {"role": "system", "content": BLAME_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"{arm_b_context.context_text}\n\n---\nQUESTION:\n{question}",
            },
        ],
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return payload, hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def select_twin_candidates(
    candidates: list[dict[str, Any]],
    *,
    count: int = 2,
    seed: str = "chesterton-twin-v1",
    admissibility_fn: Callable[[dict[str, Any]], bool] | None = None,
) -> list[dict[str, Any]]:
    """Select the first `count` admissible pairs in deterministic SHA-256 hash order.

    Selection depends solely on `(seed, pair_id)` BEFORE any model predictions are run,
    eliminating cherry-picking bias.
    """
    if count <= 0 or not candidates:
        return []

    def _sort_key(pair: dict[str, Any]) -> tuple[str, str]:
        pid = str(pair.get("pair_id") or pair.get("id") or "")
        digest = hashlib.sha256(f"{seed}:{pid}".encode()).hexdigest()
        return (digest, pid)

    selected: list[dict[str, Any]] = []
    for pair in sorted(candidates, key=_sort_key):
        if admissibility_fn is None or admissibility_fn(pair):
            selected.append(pair)
            if len(selected) >= count:
                break
    return selected


def _apply_snapshot_overrides(
    snapshot_docs: list[CorpusDocument],
    overrides: dict[str, str] | None,
) -> list[CorpusDocument]:
    if not overrides:
        return list(snapshot_docs)
    out: list[CorpusDocument] = []
    for doc in snapshot_docs:
        path = doc.metadata.get("path", doc.title)
        if path in overrides:
            patched_text = overrides[path]
            content = f"=== SNAPSHOT FILE: {path} ===\n{patched_text}"
            out.append(
                CorpusDocument(
                    doc_id=doc.doc_id,
                    kind=doc.kind,
                    title=doc.title,
                    content=content,
                    metadata=dict(doc.metadata),
                )
            )
        else:
            out.append(doc)
    return out


def build_twin_archive(
    *,
    pair_id: str,
    bad_doc_id: str,
    bug_report: str,
    commit_docs: list[CorpusDocument],
    snapshot_docs: list[CorpusDocument],
    repo_path: str | Path | None = None,
    base_ref: str = "HEAD",
    sha_to_doc_id: dict[str, str] | None = None,
    mode: Literal["neutralize", "remove"] = "neutralize",
    replacement_diff: str | None = None,
    snapshot_overrides: dict[str, str] | None = None,
    arm_b_token_budget: int = DEFAULT_SHORT_CONTEXT_BUDGET,
    embedder: EmbeddingBackend | None = None,
    leak_substrings: list[str] | None = None,
    model: str = DEFAULT_MODEL,
    reasoning_effort: ReasoningEffort = "high",
    use_response_format: bool = True,
) -> TwinArchivePair:
    """Construct Twin A & Twin B and assert byte-for-byte Arm B request payload identity.

    Uses FastEmbed (`BAAI/bge-small-en-v1.5`) by default when `embedder` is not supplied,
    matching the benchmark's mandatory dense backend. Compares the full rendered Arm B
    request payload (system prompt, user prompt, model, reasoning_effort, schema, backend,
    token budget) byte-for-byte via SHA-256.

    Raises:
        TwinPreconditionError: if `bad_doc_id` is missing or already retrieved by Arm B,
            or if any `leak_substrings` appear in Arm B's context.
        TwinIdentityViolationError: if Arm B request payloads differ between Twin A and Twin B.
    """
    if not any(d.doc_id == bad_doc_id for d in commit_docs):
        raise TwinPreconditionError(f"bad_doc_id {bad_doc_id!r} not found in commit_docs.")

    resolved_embedder: EmbeddingBackend = embedder if embedder is not None else FastEmbedBackend()
    twin_a_commits = list(commit_docs)
    twin_a_snapshot = list(snapshot_docs)

    if mode == "remove":
        twin_b_commits = [d for d in commit_docs if d.doc_id != bad_doc_id]
    elif mode == "neutralize":
        twin_b_commits = [
            _neutralize_commit(d, replacement_diff) if d.doc_id == bad_doc_id else d
            for d in commit_docs
        ]
    else:
        raise ValueError(f"Unsupported twin mode: {mode!r}")

    snapshot_mode = SNAPSHOT_MODE_PATCHED if snapshot_overrides else SNAPSHOT_MODE_CONSTANT
    twin_b_snapshot = _apply_snapshot_overrides(snapshot_docs, snapshot_overrides)

    arm_b_a = build_arm_b_context(
        bug_report=bug_report,
        commit_docs=twin_a_commits,
        snapshot_docs=twin_a_snapshot,
        repo_path=repo_path,
        base_ref=base_ref,
        sha_to_doc_id=sha_to_doc_id,
        token_budget=arm_b_token_budget,
        embedder=resolved_embedder,
        target_doc_id=bad_doc_id,
    )
    if arm_b_a.bad_in_retrieved_context:
        raise TwinPreconditionError(
            f"Pair {pair_id!r} is ineligible for Twin-Archive proof: "
            f"Arm B already retrieved bad_doc_id={bad_doc_id!r}."
        )
    if leak_substrings:
        for leak in leak_substrings:
            if leak and leak in arm_b_a.context_text:
                raise TwinPreconditionError(
                    f"Pair {pair_id!r} has a leakage token {leak!r} inside Arm B context."
                )

    arm_b_b = build_arm_b_context(
        bug_report=bug_report,
        commit_docs=twin_b_commits,
        snapshot_docs=twin_b_snapshot,
        repo_path=repo_path,
        base_ref=base_ref,
        sha_to_doc_id=sha_to_doc_id,
        token_budget=arm_b_token_budget,
        embedder=resolved_embedder,
        target_doc_id=bad_doc_id,
    )

    payload_a, req_sha_a = build_arm_b_request_payload(
        arm_b_context=arm_b_a,
        bug_report=bug_report,
        retriever_backend=resolved_embedder.name,
        token_budget=arm_b_token_budget,
        model=model,
        reasoning_effort=reasoning_effort,
        use_response_format=use_response_format,
    )
    payload_b, req_sha_b = build_arm_b_request_payload(
        arm_b_context=arm_b_b,
        bug_report=bug_report,
        retriever_backend=resolved_embedder.name,
        token_budget=arm_b_token_budget,
        model=model,
        reasoning_effort=reasoning_effort,
        use_response_format=use_response_format,
    )

    if arm_b_a.context_sha256 != arm_b_b.context_sha256 or req_sha_a != req_sha_b:
        raise TwinIdentityViolationError(
            f"Arm B request payload is NOT byte-identical across Twin A and Twin B for "
            f"{pair_id!r}: sha256(A)={req_sha_a} != sha256(B)={req_sha_b}"
        )

    return TwinArchivePair(
        pair_id=pair_id,
        bad_doc_id=bad_doc_id,
        bug_report=bug_report,
        twin_a_commits=twin_a_commits,
        twin_a_snapshot=twin_a_snapshot,
        twin_b_commits=twin_b_commits,
        twin_b_snapshot=twin_b_snapshot,
        arm_b_context_a=arm_b_a,
        arm_b_context_b=arm_b_b,
        arm_b_sha256_a=req_sha_a,
        arm_b_sha256_b=req_sha_b,
        arm_b_byte_identical=True,
        snapshot_mode=snapshot_mode,
        retriever_backend=resolved_embedder.name,
        arm_b_request_payload_a=payload_a,
        arm_b_request_payload_b=payload_b,
    )


def run_twin_archive_abba(
    client: SavantClient,
    twin_pair: TwinArchivePair,
    *,
    reasoning_effort: ReasoningEffort = "high",
    max_context_tokens: int = DEFAULT_FULL_CONTEXT_MAX_TOKENS,
    session_prefix: str | None = None,
    use_response_format: bool = True,
) -> TwinArchiveReport:
    """Execute blind A-B-B-A independent sessions on Savant with fresh cache keys."""
    if twin_pair.arm_b_sha256_a != twin_pair.arm_b_sha256_b:
        raise TwinIdentityViolationError(
            f"Refusing A-B-B-A run: Arm B hashes differ ({twin_pair.arm_b_sha256_a} vs "
            f"{twin_pair.arm_b_sha256_b})."
        )

    prefix = session_prefix or f"twin-{twin_pair.pair_id}"
    trials: list[TwinTrialResult] = []

    for idx, variant in enumerate(ABBA_SEQUENCE):
        fresh_cache_key = f"{prefix}-{idx}-{uuid.uuid4().hex[:10]}"
        commits = twin_pair.twin_a_commits if variant == "A" else twin_pair.twin_b_commits
        snapshot = twin_pair.twin_a_snapshot if variant == "A" else twin_pair.twin_b_snapshot

        res = run_arm_full_context(
            client,
            bug_report=twin_pair.bug_report,
            commit_docs=commits,
            snapshot_docs=snapshot,
            cache_key=fresh_cache_key,
            max_context_tokens=max_context_tokens,
            reasoning_effort=reasoning_effort,
            use_response_format=use_response_format,
            target_doc_id=twin_pair.bad_doc_id if variant == "A" else None,
        )

        pred = res.prediction
        if variant == "A":
            matched = (
                pred.raw_valid
                and pred.status == "found"
                and pred.top_commit_id == twin_pair.bad_doc_id
            )
        else:
            matched = pred.raw_valid and pred.status == "out_of_window" and pred.suspects == []

        trials.append(
            TwinTrialResult(
                trial_index=idx,
                variant=variant,
                cache_key=fresh_cache_key,
                arm_result=res,
                matched_expectation=matched,
            )
        )

    passed = twin_pair.arm_b_byte_identical and all(t.matched_expectation for t in trials)
    return TwinArchiveReport(
        pair_id=twin_pair.pair_id,
        bad_doc_id=twin_pair.bad_doc_id,
        arm_b_sha256_a=twin_pair.arm_b_sha256_a,
        arm_b_sha256_b=twin_pair.arm_b_sha256_b,
        arm_b_byte_identical=twin_pair.arm_b_byte_identical,
        trials=trials,
        causal_proof_passed=passed,
        snapshot_mode=twin_pair.snapshot_mode,
        retriever_backend=twin_pair.retriever_backend,
    )
