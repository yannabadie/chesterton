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

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from .baselines import (
    DEFAULT_FULL_CONTEXT_MAX_TOKENS,
    DEFAULT_SHORT_CONTEXT_BUDGET,
    ArmBContext,
    ArmRunResult,
    build_arm_b_context,
    run_arm_full_context,
)
from .corpus import CorpusDocument
from .retrieval import EmbeddingBackend
from .savant_client import ReasoningEffort, SavantClient

ABBA_SEQUENCE: tuple[Literal["A", "B"], ...] = ("A", "B", "B", "A")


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

    def to_dict(self) -> dict[str, Any]:
        return {
            "pair_id": self.pair_id,
            "bad_doc_id": self.bad_doc_id,
            "arm_b_sha256_a": self.arm_b_sha256_a,
            "arm_b_sha256_b": self.arm_b_sha256_b,
            "arm_b_byte_identical": self.arm_b_byte_identical,
            "causal_proof_passed": self.causal_proof_passed,
            "trials": [t.to_dict() for t in self.trials],
        }


def _neutralize_commit(doc: CorpusDocument, replacement_diff: str | None = None) -> CorpusDocument:
    date = doc.metadata.get("date", "2000-01-01")
    if replacement_diff is not None:
        body = replacement_diff.strip()
    else:
        body = (
            "BODY:Maintenance formatting note.\n"
            "diff --git a/docs/maintenance.txt b/docs/maintenance.txt\n"
            "index [redacted]\n"
            "--- a/docs/maintenance.txt\n"
            "+++ b/docs/maintenance.txt\n"
            "@@ -1 +1 @@\n"
            "-# maintenance note\n"
            "+# maintenance note updated\n"
        )
    content = f"COMMIT {doc.doc_id} | {date} | chore: maintenance note\n{body}"
    return CorpusDocument(
        doc_id=doc.doc_id,
        kind=doc.kind,
        title="chore: maintenance note",
        content=content,
        metadata=dict(doc.metadata),
    )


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
) -> TwinArchivePair:
    """Construct Twin A & Twin B and assert byte-for-byte Arm B input identity.

    Raises:
        TwinPreconditionError: if `bad_doc_id` is missing or already retrieved by Arm B,
            or if any `leak_substrings` appear in Arm B's context.
        TwinIdentityViolationError: if `sha256(arm_b_context_A) != sha256(arm_b_context_B)`.
    """
    if not any(d.doc_id == bad_doc_id for d in commit_docs):
        raise TwinPreconditionError(f"bad_doc_id {bad_doc_id!r} not found in commit_docs.")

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

    twin_b_snapshot = _apply_snapshot_overrides(snapshot_docs, snapshot_overrides)

    arm_b_a = build_arm_b_context(
        bug_report=bug_report,
        commit_docs=twin_a_commits,
        snapshot_docs=twin_a_snapshot,
        repo_path=repo_path,
        base_ref=base_ref,
        sha_to_doc_id=sha_to_doc_id,
        token_budget=arm_b_token_budget,
        embedder=embedder,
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
        embedder=embedder,
        target_doc_id=bad_doc_id,
    )

    if arm_b_a.context_sha256 != arm_b_b.context_sha256:
        raise TwinIdentityViolationError(
            f"Arm B context is NOT byte-identical across Twin A and Twin B for {pair_id!r}: "
            f"sha256(A)={arm_b_a.context_sha256} != sha256(B)={arm_b_b.context_sha256}"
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
        arm_b_sha256_a=arm_b_a.context_sha256,
        arm_b_sha256_b=arm_b_b.context_sha256,
        arm_b_byte_identical=True,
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

        if variant == "A":
            matched = (
                res.prediction.status == "found"
                and res.prediction.top_commit_id == twin_pair.bad_doc_id
            )
        else:
            matched = res.prediction.status == "out_of_window" or len(res.prediction.suspects) == 0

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
    )
