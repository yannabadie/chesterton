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
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from .baselines import (
    BLAME_SCHEMA,
    BLAME_SYSTEM_PROMPT,
    DEFAULT_ARM_C_MAX_TURNS,
    DEFAULT_FULL_CONTEXT_MAX_TOKENS,
    DEFAULT_SHORT_CONTEXT_BUDGET,
    ArmBContext,
    ArmRunResult,
    _format_blame_question,
    build_arm_b_context,
    run_arm_full_context,
    run_arm_iterative_128k,
)
from .corpus import CorpusDocument
from .retrieval import EmbeddingBackend, FastEmbedBackend, HybridRetriever, tokenize_code
from .review import REVIEW_SCHEMA, REVIEW_SYSTEM_PROMPT
from .review_bench import (
    DEFAULT_REVIEW_FULL_CONTEXT_MAX_TOKENS,
    RepoReviewCorpus,
    ReviewArmResult,
    build_review_arm_b_context,
    build_review_corpus_from_docs,
    format_review_question,
    run_review_arm_a,
    run_review_arm_c,
)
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


# ---------------------------------------------------------------------------
# Fable Pass 2 Trap 3: Token-Multiset-Constant Twins + Arm C Adversarial Check
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MultisetConstantTwinPair:
    """Twin pair created by swapping two tokens inside the EXACT same commit message.

    Guarantees identical BM25 token multiset and global document frequencies by construction,
    rebuilds both BM25 and dense indexes from scratch, and uses full Arm B request payload
    SHA-256 identity (`sha256(A) == sha256(B)`) as the strict admissibility gate.
    """

    pair_id: str
    target_doc_id: str
    swap_tokens: tuple[str, str]
    task_mode: Literal["review", "blame"]
    prompt_text: str
    pr_description: str
    twin_a_commits: list[CorpusDocument]
    twin_a_snapshot: list[CorpusDocument]
    twin_b_commits: list[CorpusDocument]
    twin_b_snapshot: list[CorpusDocument]
    arm_b_sha256_a: str
    arm_b_sha256_b: str
    arm_b_byte_identical: bool
    bm25_multiset_identical: bool
    admissible: bool
    admissibility_reason: str
    retriever_backend: str
    twins_tried: int = 1
    repo_slug: str = ""
    repo_path: Path | None = None
    base_ref: str = "HEAD"
    sha_to_doc_id: dict[str, str] | None = None
    touched_files: list[str] | None = None
    arm_b_selected_ids_a: list[str] = field(default_factory=list)
    arm_b_selected_ids_b: list[str] = field(default_factory=list)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "pair_id": self.pair_id,
            "target_doc_id": self.target_doc_id,
            "swap_tokens": list(self.swap_tokens),
            "task_mode": self.task_mode,
            "retriever_backend": self.retriever_backend,
            "bm25_multiset_identical": self.bm25_multiset_identical,
            "arm_b_sha256_a": self.arm_b_sha256_a,
            "arm_b_sha256_b": self.arm_b_sha256_b,
            "arm_b_byte_identical": self.arm_b_byte_identical,
            "admissible": self.admissible,
            "admissibility_reason": self.admissibility_reason,
            "twins_tried": self.twins_tried,
        }


@dataclass(frozen=True)
class TwinArmCReport:
    """Result of running Arm C (8-turn iterative agent) on Twin A vs Twin B (Fable Trap 3)."""

    pair_id: str
    target_doc_id: str
    task_mode: Literal["review", "blame"]
    arm_c_distinguished: bool
    withdraw_twin_scene: bool
    distinction_reason: str
    result_a: dict[str, Any]
    result_b: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "pair_id": self.pair_id,
            "target_doc_id": self.target_doc_id,
            "task_mode": self.task_mode,
            "arm_c_distinguished": self.arm_c_distinguished,
            "withdraw_twin_scene": self.withdraw_twin_scene,
            "distinction_reason": self.distinction_reason,
            "result_a": self.result_a,
            "result_b": self.result_b,
        }


def swap_two_tokens_in_commit_message(
    doc: CorpusDocument,
    token_a: str,
    token_b: str,
) -> tuple[CorpusDocument, bool]:
    """Swap two distinct whole-word tokens inside the exact same commit message header/body.

    Swapping one occurrence of `token_a` with one occurrence of `token_b` inside the same
    commit preserves the exact token multiset `Counter(tokenize_code(doc.content[:12000]))`
    and every global BM25 document frequency by construction.
    """
    if not token_a or not token_b or token_a == token_b:
        raise ValueError("token_a and token_b must be two distinct non-empty tokens.")

    # Split commit header line ("COMMIT cXXXXX | date | subject") + message/diff body
    lines = doc.content.splitlines(keepends=True)
    if not lines:
        raise TwinPreconditionError(f"Commit {doc.doc_id!r} has empty content.")

    header_line = lines[0]
    rest = "".join(lines[1:])

    # Locate the first diff marker so we only swap inside the commit message (header + body)
    diff_idx = rest.find("diff --git ")
    msg_body = rest if diff_idx == -1 else rest[:diff_idx]
    diff_body = "" if diff_idx == -1 else rest[diff_idx:]

    message_region = header_line + msg_body
    pat_a = re.compile(rf"\b{re.escape(token_a)}\b")
    pat_b = re.compile(rf"\b{re.escape(token_b)}\b")
    m_a = pat_a.search(message_region)
    m_b = pat_b.search(message_region)
    if m_a is None or m_b is None:
        raise TwinPreconditionError(
            f"Commit {doc.doc_id!r} message does not contain both tokens "
            f"{token_a!r} and {token_b!r}."
        )

    # Swap the exact matched spans cleanly without overlapping corruption
    span_a = m_a.span()
    span_b = m_b.span()
    if span_a[0] < span_b[0]:
        swapped_msg = (
            message_region[: span_a[0]]
            + token_b
            + message_region[span_a[1] : span_b[0]]
            + token_a
            + message_region[span_b[1] :]
        )
    else:
        swapped_msg = (
            message_region[: span_b[0]]
            + token_a
            + message_region[span_b[1] : span_a[0]]
            + token_b
            + message_region[span_a[1] :]
        )

    new_content = swapped_msg + diff_body
    # Update title if the swap occurred in the subject line
    new_first_line = swapped_msg.splitlines()[0] if swapped_msg.splitlines() else ""
    parts = new_first_line.split(" | ", 2)
    new_title = parts[2].strip() if len(parts) == 3 else doc.title

    swapped_doc = CorpusDocument(
        doc_id=doc.doc_id,
        kind=doc.kind,
        title=new_title,
        content=new_content,
        metadata=dict(doc.metadata),
    )

    multiset_equal = Counter(tokenize_code(doc.content[:12000])) == Counter(
        tokenize_code(swapped_doc.content[:12000])
    )
    return swapped_doc, multiset_equal


def _pick_swappable_message_tokens(doc: CorpusDocument) -> tuple[str, str] | None:
    """Deterministically pick two concrete swappable tokens from the commit message header."""
    first_line = doc.content.splitlines()[0] if doc.content.splitlines() else ""
    parts = first_line.split(" | ", 2)
    subject = parts[2] if len(parts) == 3 else doc.title
    # Prefer concrete alphanumeric tokens (len >= 3, not stopwords/redacted)
    stop = {
        "the",
        "and",
        "for",
        "with",
        "from",
        "into",
        "when",
        "that",
        "this",
        "fix",
        "add",
        "use",
        "redacted",
    }
    raw_tokens = re.findall(r"\b[A-Za-z][A-Za-z0-9_]{2,}\b|\b[0-9]{2,}\b", subject)
    distinct: list[str] = []
    seen_lower: set[str] = set()
    for tok in raw_tokens:
        low = tok.lower()
        if low in stop or low in seen_lower:
            continue
        seen_lower.add(low)
        distinct.append(tok)
        if len(distinct) == 2:
            return (distinct[0], distinct[1])
    return None


def _build_review_arm_b_request_payload(
    *,
    context_text: str,
    pr_diff: str,
    pr_description: str,
    retriever_backend: str,
    token_budget: int,
    model: str = DEFAULT_MODEL,
    reasoning_effort: ReasoningEffort = "high",
    use_response_format: bool = True,
) -> tuple[dict[str, Any], str]:
    question = format_review_question(pr_diff, pr_description)
    payload: dict[str, Any] = {
        "model": model,
        "reasoning_effort": reasoning_effort,
        "retriever_backend": retriever_backend,
        "token_budget": token_budget,
        "response_format": REVIEW_SCHEMA if use_response_format else None,
        "messages": [
            {"role": "system", "content": REVIEW_SYSTEM_PROMPT},
            {"role": "user", "content": f"{context_text}\n\n---\nQUESTION:\n{question}"},
        ],
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return payload, hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_multiset_constant_twin(
    *,
    pair_id: str,
    target_doc_id: str,
    commit_docs: list[CorpusDocument],
    snapshot_docs: list[CorpusDocument],
    token_a: str | None = None,
    token_b: str | None = None,
    task_mode: Literal["review", "blame"] = "review",
    pr_diff: str = "",
    pr_description: str = "",
    bug_report: str = "",
    touched_files: list[str] | None = None,
    repo_slug: str = "repo",
    repo_path: str | Path | None = None,
    base_ref: str = "HEAD",
    sha_to_doc_id: dict[str, str] | None = None,
    arm_b_token_budget: int = DEFAULT_SHORT_CONTEXT_BUDGET,
    embedder: EmbeddingBackend | None = None,
    model: str = DEFAULT_MODEL,
    reasoning_effort: ReasoningEffort = "high",
    use_response_format: bool = True,
    twins_tried: int = 1,
) -> MultisetConstantTwinPair:
    """Build a Fable Trap 3 token-multiset-constant twin and hash the full Arm B payload.

    1. Swaps `token_a` and `token_b` inside the exact same commit message of `target_doc_id`
       (auto-picks two concrete tokens from its subject if omitted).
    2. Verifies exact BM25 token multiset invariance (`Counter(tokenize_code(A)) == Counter(B)`).
    3. Rebuilds BOTH BM25 and dense (`embedder` / FastEmbed) indexes from scratch on Twin A
       and Twin B.
    4. Hashes the full rendered Arm B request payload; `sha256(A) == sha256(B)` AND
       `target_doc_id not in arm_b_selected_ids` strictly decide admissibility!
    """
    target_doc = next((d for d in commit_docs if d.doc_id == target_doc_id), None)
    if target_doc is None:
        raise TwinPreconditionError(f"target_doc_id {target_doc_id!r} not found in commit_docs.")

    if token_a is None or token_b is None:
        picked = _pick_swappable_message_tokens(target_doc)
        if picked is None:
            raise TwinPreconditionError(
                f"Could not find two swappable concrete tokens in commit {target_doc_id!r} message."
            )
        token_a, token_b = picked

    swapped_doc, multiset_ok = swap_two_tokens_in_commit_message(target_doc, token_a, token_b)
    if not multiset_ok:
        raise TwinPreconditionError(
            f"Swap ({token_a!r}, {token_b!r}) on {target_doc_id!r} failed BM25 multiset invariance."
        )

    twin_a_commits = list(commit_docs)
    twin_b_commits = [swapped_doc if d.doc_id == target_doc_id else d for d in commit_docs]
    twin_a_snapshot = list(snapshot_docs)
    twin_b_snapshot = list(snapshot_docs)

    resolved_embedder: EmbeddingBackend = embedder if embedder is not None else FastEmbedBackend()
    rpath = Path(repo_path) if repo_path is not None else None

    if task_mode == "review":
        corpus_a = build_review_corpus_from_docs(
            repo_slug=repo_slug,
            base_ref=base_ref,
            commit_docs=twin_a_commits,
            snapshot_docs=twin_a_snapshot,
            repo_path=rpath,
            sha_to_doc_id=sha_to_doc_id,
            embedder=resolved_embedder,
            build_retriever=True,
        )
        ctx_a, _est_a, sel_a, in_a = build_review_arm_b_context(
            corpus=corpus_a,
            pr_diff=pr_diff,
            pr_description=pr_description,
            touched_files=touched_files,
            token_budget=arm_b_token_budget,
            ancestor_doc_id=target_doc_id,
        )
        _pa, sha_a = _build_review_arm_b_request_payload(
            context_text=ctx_a,
            pr_diff=pr_diff,
            pr_description=pr_description,
            retriever_backend=resolved_embedder.name,
            token_budget=arm_b_token_budget,
            model=model,
            reasoning_effort=reasoning_effort,
            use_response_format=use_response_format,
        )
        if in_a:
            sel_b = []
            sha_b = ""
            target_in_arm_b = True
        else:
            corpus_b = build_review_corpus_from_docs(
                repo_slug=repo_slug,
                base_ref=base_ref,
                commit_docs=twin_b_commits,
                snapshot_docs=twin_b_snapshot,
                repo_path=rpath,
                sha_to_doc_id=sha_to_doc_id,
                embedder=resolved_embedder,
                build_retriever=True,
            )
            ctx_b, _est_b, sel_b, in_b = build_review_arm_b_context(
                corpus=corpus_b,
                pr_diff=pr_diff,
                pr_description=pr_description,
                touched_files=touched_files,
                token_budget=arm_b_token_budget,
                ancestor_doc_id=target_doc_id,
            )
            _pb, sha_b = _build_review_arm_b_request_payload(
                context_text=ctx_b,
                pr_diff=pr_diff,
                pr_description=pr_description,
                retriever_backend=resolved_embedder.name,
                token_budget=arm_b_token_budget,
                model=model,
                reasoning_effort=reasoning_effort,
                use_response_format=use_response_format,
            )
            target_in_arm_b = bool(in_b)
        prompt_text = pr_diff
    else:
        arm_b_a = build_arm_b_context(
            bug_report=bug_report,
            commit_docs=twin_a_commits,
            snapshot_docs=twin_a_snapshot,
            repo_path=rpath,
            base_ref=base_ref,
            sha_to_doc_id=sha_to_doc_id,
            token_budget=arm_b_token_budget,
            embedder=resolved_embedder,
            target_doc_id=target_doc_id,
        )
        arm_b_b = build_arm_b_context(
            bug_report=bug_report,
            commit_docs=twin_b_commits,
            snapshot_docs=twin_b_snapshot,
            repo_path=rpath,
            base_ref=base_ref,
            sha_to_doc_id=sha_to_doc_id,
            token_budget=arm_b_token_budget,
            embedder=resolved_embedder,
            target_doc_id=target_doc_id,
        )
        _pa, sha_a = build_arm_b_request_payload(
            arm_b_context=arm_b_a,
            bug_report=bug_report,
            retriever_backend=resolved_embedder.name,
            token_budget=arm_b_token_budget,
            model=model,
            reasoning_effort=reasoning_effort,
            use_response_format=use_response_format,
        )
        _pb, sha_b = build_arm_b_request_payload(
            arm_b_context=arm_b_b,
            bug_report=bug_report,
            retriever_backend=resolved_embedder.name,
            token_budget=arm_b_token_budget,
            model=model,
            reasoning_effort=reasoning_effort,
            use_response_format=use_response_format,
        )
        sel_a = arm_b_a.selected_commit_ids
        sel_b = arm_b_b.selected_commit_ids
        target_in_arm_b = bool(arm_b_a.bad_in_retrieved_context) or bool(
            arm_b_b.bad_in_retrieved_context
        )
        prompt_text = bug_report

    byte_identical = sha_a == sha_b
    if target_in_arm_b:
        admissible = False
        reason = f"Target commit {target_doc_id!r} already retrieved inside Arm B 128k window."
    elif not byte_identical:
        admissible = False
        reason = (
            f"Arm B request payload SHA-256 diverged after index rebuild "
            f"(dense half shifted ranking): {sha_a[:12]} != {sha_b[:12]}."
        )
    else:
        admissible = True
        reason = "Admissible: BM25 multiset invariant & full Arm B request SHA-256 byte-identical."

    return MultisetConstantTwinPair(
        pair_id=pair_id,
        target_doc_id=target_doc_id,
        swap_tokens=(token_a, token_b),
        task_mode=task_mode,
        prompt_text=prompt_text,
        pr_description=pr_description,
        twin_a_commits=twin_a_commits,
        twin_a_snapshot=twin_a_snapshot,
        twin_b_commits=twin_b_commits,
        twin_b_snapshot=twin_b_snapshot,
        arm_b_sha256_a=sha_a,
        arm_b_sha256_b=sha_b,
        arm_b_byte_identical=byte_identical,
        bm25_multiset_identical=multiset_ok,
        admissible=admissible,
        admissibility_reason=reason,
        retriever_backend=resolved_embedder.name,
        twins_tried=twins_tried,
        repo_slug=repo_slug,
        repo_path=rpath,
        base_ref=base_ref,
        sha_to_doc_id=sha_to_doc_id,
        touched_files=list(touched_files) if touched_files else None,
        arm_b_selected_ids_a=list(sel_a),
        arm_b_selected_ids_b=list(sel_b),
    )


def select_admissible_multiset_twins(
    candidates: list[dict[str, Any]],
    *,
    corpora_by_slug: dict[str, RepoReviewCorpus],
    count: int = 2,
    seed: str = "chesterton-review-twin-v2",
    arm_b_token_budget: int = DEFAULT_SHORT_CONTEXT_BUDGET,
    embedder: EmbeddingBackend | None = None,
) -> tuple[list[MultisetConstantTwinPair], int, list[dict[str, Any]]]:
    """Deterministically screen candidates and log exact `twins_tried` per Fable Trap 3."""

    def _sort_key(item: dict[str, Any]) -> tuple[str, str]:
        pid = str(item.get("case_id") or item.get("pair_id") or item.get("pr_id") or "")
        return (hashlib.sha256(f"{seed}:{pid}".encode()).hexdigest(), pid)

    admitted: list[MultisetConstantTwinPair] = []
    trial_log: list[dict[str, Any]] = []
    twins_tried = 0

    for cand in sorted(candidates, key=_sort_key):
        slug = str(cand["repo_slug"])
        corpus = corpora_by_slug[slug]
        twins_tried += 1
        pid = str(cand.get("case_id") or cand.get("pair_id") or cand.get("pr_id"))
        target_id = str(cand["ancestor_doc_id"])
        try:
            twin = build_multiset_constant_twin(
                pair_id=pid,
                target_doc_id=target_id,
                commit_docs=corpus.commit_docs,
                snapshot_docs=corpus.snapshot_docs,
                token_a=cand.get("token_a"),
                token_b=cand.get("token_b"),
                task_mode="review",
                pr_diff=str(cand["pr_diff"]),
                pr_description=str(cand.get("pr_description") or ""),
                touched_files=cand.get("touched_files"),
                repo_slug=slug,
                repo_path=corpus.repo_path,
                base_ref=corpus.base_ref,
                sha_to_doc_id=corpus.sha_to_doc_id,
                arm_b_token_budget=arm_b_token_budget,
                embedder=embedder or (corpus.retriever.embedder if corpus.retriever else None),
                twins_tried=twins_tried,
            )
            trial_log.append(twin.to_summary_dict())
            if twin.admissible:
                admitted.append(twin)
                if len(admitted) >= count:
                    break
        except TwinPreconditionError as exc:
            trial_log.append(
                {
                    "pair_id": pid,
                    "target_doc_id": target_id,
                    "admissible": False,
                    "admissibility_reason": str(exc),
                    "twins_tried": twins_tried,
                }
            )

    return admitted, twins_tried, trial_log


def run_review_twin_abba(
    client: SavantClient,
    twin_pair: MultisetConstantTwinPair,
    *,
    reasoning_effort: ReasoningEffort = "high",
    max_context_tokens: int = DEFAULT_REVIEW_FULL_CONTEXT_MAX_TOKENS,
    session_prefix: str | None = None,
    use_response_format: bool = True,
) -> dict[str, Any]:
    """Execute blind A-B-B-A independent Arm A sessions on a multiset-constant review twin."""
    if not twin_pair.admissible or twin_pair.arm_b_sha256_a != twin_pair.arm_b_sha256_b:
        raise TwinIdentityViolationError(
            f"Refusing review A-B-B-A run on inadmissible twin {twin_pair.pair_id!r}: "
            f"{twin_pair.admissibility_reason}"
        )

    prefix = session_prefix or f"revtwin-{twin_pair.pair_id}"
    corpus_a = build_review_corpus_from_docs(
        repo_slug=twin_pair.repo_slug or "repo",
        base_ref=twin_pair.base_ref,
        commit_docs=twin_pair.twin_a_commits,
        snapshot_docs=twin_pair.twin_a_snapshot,
        repo_path=twin_pair.repo_path,
        sha_to_doc_id=twin_pair.sha_to_doc_id,
        max_context_tokens=max_context_tokens,
        build_retriever=False,
    )
    corpus_b = build_review_corpus_from_docs(
        repo_slug=twin_pair.repo_slug or "repo",
        base_ref=twin_pair.base_ref,
        commit_docs=twin_pair.twin_b_commits,
        snapshot_docs=twin_pair.twin_b_snapshot,
        repo_path=twin_pair.repo_path,
        sha_to_doc_id=twin_pair.sha_to_doc_id,
        max_context_tokens=max_context_tokens,
        build_retriever=False,
    )

    trials: list[dict[str, Any]] = []
    for idx, variant in enumerate(ABBA_SEQUENCE):
        fresh_cache_key = f"{prefix}-{idx}-{uuid.uuid4().hex[:10]}"
        base_corpus = corpus_a if variant == "A" else corpus_b
        # Use fresh cache key per session so A and B never share server cache state
        trial_corpus = RepoReviewCorpus(
            repo_slug=base_corpus.repo_slug,
            repo_path=base_corpus.repo_path,
            base_ref=base_corpus.base_ref,
            prompt_cache_key=fresh_cache_key,
            commit_docs=base_corpus.commit_docs,
            snapshot_docs=base_corpus.snapshot_docs,
            full_prefix=base_corpus.full_prefix,
            full_prefix_tokens_est=base_corpus.full_prefix_tokens_est,
            full_included_commit_ids=base_corpus.full_included_commit_ids,
            full_omitted_snapshot_files=base_corpus.full_omitted_snapshot_files,
            full_prefix_sha256=base_corpus.full_prefix_sha256,
            sha_to_doc_id=base_corpus.sha_to_doc_id,
            retriever=None,
        )
        res = run_review_arm_a(
            client,
            corpus=trial_corpus,
            pr_diff=twin_pair.prompt_text,
            pr_description=twin_pair.pr_description,
            reasoning_effort=reasoning_effort,
            use_response_format=use_response_format,
            ancestor_doc_id=twin_pair.target_doc_id,
        )
        trials.append(
            {
                "trial_index": idx,
                "variant": variant,
                "cache_key": fresh_cache_key,
                "arm_result": res.to_dict(),
            }
        )

    return {
        "pair_id": twin_pair.pair_id,
        "target_doc_id": twin_pair.target_doc_id,
        "swap_tokens": list(twin_pair.swap_tokens),
        "twins_tried": twin_pair.twins_tried,
        "arm_b_sha256_a": twin_pair.arm_b_sha256_a,
        "arm_b_sha256_b": twin_pair.arm_b_sha256_b,
        "arm_b_byte_identical": twin_pair.arm_b_byte_identical,
        "bm25_multiset_identical": twin_pair.bm25_multiset_identical,
        "trials": trials,
    }


def _review_arm_c_signature(res: ReviewArmResult) -> tuple[bool, str, tuple[str, ...]]:
    v = res.verdict
    flagged = v.raw_valid and v.advisory_level in ("caution", "high_risk") and bool(v.findings)
    cited = tuple(sorted({f.threatened_commit_id for f in v.findings}))
    return (flagged, v.advisory_level, cited)


def run_twin_with_arm_c(
    client: SavantClient,
    twin_pair: MultisetConstantTwinPair | TwinArchivePair,
    *,
    embedder: EmbeddingBackend | None = None,
    turn_token_budget: int = DEFAULT_SHORT_CONTEXT_BUDGET,
    max_turns: int = DEFAULT_ARM_C_MAX_TURNS,
    reasoning_effort: ReasoningEffort = "high",
) -> TwinArmCReport:
    """Fable Trap 3 check: run Arm C (8-turn iterative agent) on both Twin A and Twin B.

    If Arm C distinguishes Twin A from Twin B, sets `arm_c_distinguished = True` and
    `withdraw_twin_scene = True` (mandatory withdrawal per Fable Pass 2 Trap 3).
    """
    resolved_embedder: EmbeddingBackend = embedder if embedder is not None else FastEmbedBackend()

    if isinstance(twin_pair, MultisetConstantTwinPair) and twin_pair.task_mode == "review":
        corpus_a = build_review_corpus_from_docs(
            repo_slug=twin_pair.repo_slug or "repo",
            base_ref=twin_pair.base_ref,
            commit_docs=twin_pair.twin_a_commits,
            snapshot_docs=twin_pair.twin_a_snapshot,
            repo_path=twin_pair.repo_path,
            sha_to_doc_id=twin_pair.sha_to_doc_id,
            embedder=resolved_embedder,
            build_retriever=True,
        )
        corpus_b = build_review_corpus_from_docs(
            repo_slug=twin_pair.repo_slug or "repo",
            base_ref=twin_pair.base_ref,
            commit_docs=twin_pair.twin_b_commits,
            snapshot_docs=twin_pair.twin_b_snapshot,
            repo_path=twin_pair.repo_path,
            sha_to_doc_id=twin_pair.sha_to_doc_id,
            embedder=resolved_embedder,
            build_retriever=True,
        )
        res_a = run_review_arm_c(
            client,
            corpus=corpus_a,
            pr_diff=twin_pair.prompt_text,
            pr_description=twin_pair.pr_description,
            turn_token_budget=turn_token_budget,
            max_turns=max_turns,
            reasoning_effort=reasoning_effort,
            ancestor_doc_id=twin_pair.target_doc_id,
        )
        res_b = run_review_arm_c(
            client,
            corpus=corpus_b,
            pr_diff=twin_pair.prompt_text,
            pr_description=twin_pair.pr_description,
            turn_token_budget=turn_token_budget,
            max_turns=max_turns,
            reasoning_effort=reasoning_effort,
            ancestor_doc_id=twin_pair.target_doc_id,
        )
        sig_a = _review_arm_c_signature(res_a)
        sig_b = _review_arm_c_signature(res_b)
        # Also check if Arm C actually read the target commit in tools AND changed verdict/quote
        quote_a = (res_a.verdict.causal_quote or "").strip()
        quote_b = (res_b.verdict.causal_quote or "").strip()
        swap_a, swap_b = twin_pair.swap_tokens
        quote_tracks_swap = (
            bool(res_a.ancestor_seen_in_tools)
            and bool(res_b.ancestor_seen_in_tools)
            and quote_a != quote_b
            and (swap_a in quote_a or swap_b in quote_a)
            and (swap_a in quote_b or swap_b in quote_b)
        )
        distinguished = (sig_a != sig_b) or quote_tracks_swap
        reason = (
            f"Arm C distinguished Twin A {sig_a} from Twin B {sig_b} (withdraw twin scene)."
            if distinguished
            else f"Arm C produced identical verdict signature {sig_a} on Twin A and Twin B."
        )
        return TwinArmCReport(
            pair_id=twin_pair.pair_id,
            target_doc_id=twin_pair.target_doc_id,
            task_mode="review",
            arm_c_distinguished=distinguished,
            withdraw_twin_scene=distinguished,
            distinction_reason=reason,
            result_a=res_a.to_dict(),
            result_b=res_b.to_dict(),
        )

    # Blame mode (works for both MultisetConstantTwinPair(task_mode="blame") and TwinArchivePair)
    if isinstance(twin_pair, MultisetConstantTwinPair):
        target_id = twin_pair.target_doc_id
        bug_report = twin_pair.prompt_text
        rpath = twin_pair.repo_path
        bref = twin_pair.base_ref
        sha_map = twin_pair.sha_to_doc_id
    else:
        target_id = twin_pair.bad_doc_id
        bug_report = twin_pair.bug_report
        rpath = None
        bref = "HEAD"
        sha_map = None

    ret_a = HybridRetriever(twin_pair.twin_a_commits, embedder=resolved_embedder)
    ret_b = HybridRetriever(twin_pair.twin_b_commits, embedder=resolved_embedder)
    blame_a = run_arm_iterative_128k(
        client,
        bug_report=bug_report,
        commit_docs=twin_pair.twin_a_commits,
        snapshot_docs=twin_pair.twin_a_snapshot,
        repo_path=rpath,
        base_ref=bref,
        sha_to_doc_id=sha_map,
        turn_token_budget=turn_token_budget,
        max_turns=max_turns,
        embedder=resolved_embedder,
        retriever=ret_a,
        reasoning_effort=reasoning_effort,
        target_doc_id=target_id,
    )
    blame_b = run_arm_iterative_128k(
        client,
        bug_report=bug_report,
        commit_docs=twin_pair.twin_b_commits,
        snapshot_docs=twin_pair.twin_b_snapshot,
        repo_path=rpath,
        base_ref=bref,
        sha_to_doc_id=sha_map,
        turn_token_budget=turn_token_budget,
        max_turns=max_turns,
        embedder=resolved_embedder,
        retriever=ret_b,
        reasoning_effort=reasoning_effort,
        target_doc_id=target_id,
    )
    sig_ba = (blame_a.prediction.status, blame_a.prediction.top_commit_id)
    sig_bb = (blame_b.prediction.status, blame_b.prediction.top_commit_id)
    distinguished = sig_ba != sig_bb
    reason = (
        f"Arm C distinguished Twin A {sig_ba} from Twin B {sig_bb} (withdraw twin scene)."
        if distinguished
        else f"Arm C produced identical blame outcome {sig_ba} on Twin A and Twin B."
    )
    return TwinArmCReport(
        pair_id=twin_pair.pair_id,
        target_doc_id=target_id,
        task_mode="blame",
        arm_c_distinguished=distinguished,
        withdraw_twin_scene=distinguished,
        distinction_reason=reason,
        result_a=blame_a.to_dict(),
        result_b=blame_b.to_dict(),
    )
