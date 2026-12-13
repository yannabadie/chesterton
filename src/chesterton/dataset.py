"""Clean-room blind regression dataset extraction, anti-leakage filtering, and manifest I/O."""

from __future__ import annotations

import csv
import io
import json
import re
import subprocess
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx

from .corpus import (
    CorpusDocument,
    estimate_tokens,
    load_git_history,
    load_snapshot_at_ref,
    scrub_leakage,
)
from .retrieval import EmbeddingBackend, HybridRetriever

CHARS_PER_TOKEN: float = 3.55
MAX_TOTAL_TOKENS: int = 3_850_000
DJANGO_MIN_TOTAL_TOKENS: int = 2_500_000
DJANGO_DEFAULT_WINDOW: int = 1_200
DJANGO_EXTENDED_WINDOW: int = 1_200
MIN_DESCRIPTION_CHARS: int = 80
DEFAULT_MAX_COMMIT_CHARS: int = 35_000

CURL_PATHSPECS: tuple[str, ...] = ("lib/", "src/", "include/")
DJANGO_PATHSPECS: tuple[str, ...] = ("django/",)

CURL_REGRESSION_RE = re.compile(r"Regression (?:from|in) ([0-9a-f]{7,40})", re.IGNORECASE)
DJANGO_REGRESSION_RE = re.compile(r"Regression in ([0-9a-f]{7,40})", re.IGNORECASE)

_CURL_ISSUE_URL_RE = re.compile(r"github\.com/curl/curl/issues/(\d+)", re.IGNORECASE)
_CURL_FIXES_RE = re.compile(r"\b(?:Fixes|Fix)\s+#(\d+)\b", re.IGNORECASE)
_CURL_CLOSES_RE = re.compile(r"\bCloses\s+#(\d+)\b", re.IGNORECASE)
_DJANGO_FIXED_RE = re.compile(r"\bFixed\s+#(\d+)\b", re.IGNORECASE)
_DJANGO_REFS_RE = re.compile(r"\bRefs\s+#(\d+)\b", re.IGNORECASE)

_COMMIT_TICKET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:Fixed|Fixes|Fix|Closes|Closed|Refs?|Ticket)\s*#(\d+)\b", re.IGNORECASE),
    re.compile(r"github\.com/curl/curl/(?:issues|pull)/(\d+)", re.IGNORECASE),
    re.compile(r"code\.djangoproject\.com/ticket/(\d+)", re.IGNORECASE),
)

LEAKAGE_PHRASE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("regression_in", re.compile(r"\bregression\s+in\b", re.IGNORECASE)),
    ("regression_from", re.compile(r"\bregression\s+from\b", re.IGNORECASE)),
    ("bisect", re.compile(r"\bbisect(?:ed|ing)?\b", re.IGNORECASE)),
    ("caused_by_commit", re.compile(r"\bcaused\s+by\s+commit\b", re.IGNORECASE)),
    ("introduced_by_commit", re.compile(r"\bintroduced\s+by\s+commit\b", re.IGNORECASE)),
    ("introduced_in_commit", re.compile(r"\bintroduced\s+in\s+commit\b", re.IGNORECASE)),
)

_RESIDUAL_URL_RE = re.compile(r"https?://\S+")
_RESIDUAL_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_RESIDUAL_HASH_TICKET_RE = re.compile(r"#\d{3,6}\b")
_RESIDUAL_HEX_SHA_RE = re.compile(r"\b[0-9a-f]{7,40}\b")

FORBIDDEN_PUBLIC_KEYS: frozenset[str] = frozenset(
    {
        "bad_sha",
        "bad_sha_real",
        "bad_doc_id",
        "bad_commit_index_1based",
        "fix_sha",
        "fix_date",
        "issue_id",
        "ticket_id",
        "bm25_rank",
        "dense_rank",
        "rrf_rank",
    }
)


@dataclass(frozen=True)
class RawCandidate:
    """Candidate regression commit discovered from Git history before report verification."""

    repo: str
    repo_slug: str
    fix_sha: str
    fix_date: str
    year: int
    bad_ref: str
    issue_candidates: tuple[str, ...]
    fix_subject: str


@dataclass(frozen=True)
class PublicPairEntry:
    """Public-safe reconstructor manifest entry (strictly zero ground-truth leakage)."""

    pair_id: str
    repo: str
    repo_slug: str
    year: int
    snapshot_ref: str
    window_start_ref: str
    rev_range: str
    pathspecs: list[str]
    snapshot_file_count: int
    snapshot_est_tokens: int
    commit_count: int
    diffs_est_tokens: int
    total_est_tokens: int
    chars_per_token: float
    max_commit_chars: int
    pilot_g1: bool
    bug_report_scrubbed: str


@dataclass(frozen=True)
class SealedAnswerEntry:
    """Gitignored sealed ground-truth answer and honest retrieval ranks."""

    pair_id: str
    repo: str
    repo_slug: str
    year: int
    issue_id: str
    issue_source: str
    fix_sha: str
    fix_date: str
    bad_sha_real: str
    bad_doc_id: str
    bad_commit_index_1based: int
    commit_count: int
    bm25_rank: int
    dense_rank: int
    rrf_rank: int
    bm25_score: float
    dense_score: float
    rrf_score: float
    retrieval_stratum: str
    retrieval_backend: str
    pilot_g1: bool


@dataclass
class ExtractionStats:
    """Per-repo funnel accounting for transparent auditing."""

    scanned: int = 0
    accepted: int = 0
    rejections: Counter[str] = field(default_factory=Counter)

    def reject(self, reason: str) -> None:
        self.rejections[reason] += 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "scanned": self.scanned,
            "accepted": self.accepted,
            "rejected_total": sum(self.rejections.values()),
            "rejections_by_reason": dict(sorted(self.rejections.items())),
        }


def classify_rank_stratum(rank: int) -> str:
    """Classify a 1-based retrieval rank into easy/medium/hard strata."""
    if rank <= 10:
        return "<=10"
    if rank <= 50:
        return "11-50"
    return ">50"


def estimate_docs_tokens(
    docs: Sequence[CorpusDocument],
    *,
    chars_per_token: float = CHARS_PER_TOKEN,
) -> int:
    """Sum token estimates across a document list at the specified chars/token ratio."""
    return sum(estimate_tokens(doc.content, chars_per_token=chars_per_token) for doc in docs)


def extract_commit_ticket_numbers(commit_message: str) -> set[str]:
    """Extract all ticket/issue/PR numbers referenced in a commit message."""
    found: set[str] = set()
    for pattern in _COMMIT_TICKET_PATTERNS:
        for match in pattern.findall(commit_message):
            found.add(match)
    return found


def extract_curl_issue_candidates(commit_message: str) -> list[str]:
    """Extract ordered candidate GitHub issue numbers from a curl commit message.

    Prioritizes explicit issue URLs and Fixes/Fix references before Closes (which often
    points to the fix PR in curl).
    """
    ordered: list[str] = []
    for pattern in (_CURL_ISSUE_URL_RE, _CURL_FIXES_RE, _CURL_CLOSES_RE):
        for num in pattern.findall(commit_message):
            if num not in ordered:
                ordered.append(num)
    return ordered


def extract_django_ticket_candidates(commit_message: str) -> list[str]:
    """Extract candidate Django Trac ticket numbers, preferring ``Fixed #N`` over ``Refs #N``."""
    fixed: list[str] = []
    for num in _DJANGO_FIXED_RE.findall(commit_message):
        if num not in fixed:
            fixed.append(num)
    if fixed:
        return fixed
    refs: list[str] = []
    for num in _DJANGO_REFS_RE.findall(commit_message):
        if num not in refs:
            refs.append(num)
    return refs


def check_report_leakage(
    title: str,
    description: str,
    *,
    bad_sha: str,
    fix_sha: str,
    bad_commit_tickets: set[str] | None = None,
    min_description_chars: int = MIN_DESCRIPTION_CHARS,
) -> str | None:
    """Strictly verify an opening bug report contains zero ground-truth leakage.

    Returns ``None`` if clean, or a deterministic rejection reason string.
    """
    if len(description.strip()) < min_description_chars:
        return "empty_or_tiny_description"

    combined = f"{title}\n\n{description}"
    combined_lower = combined.lower()

    if len(bad_sha) >= 7 and bad_sha[:7].lower() in combined_lower:
        return "leak_bad_sha"
    if len(fix_sha) >= 7 and fix_sha[:7].lower() in combined_lower:
        return "leak_fix_sha"

    for name, pattern in LEAKAGE_PHRASE_PATTERNS:
        if pattern.search(combined):
            return f"leak_phrase:{name}"

    if bad_commit_tickets:
        for ticket_num in sorted(bad_commit_tickets):
            ticket_rx = re.compile(
                rf"(?i)(?:(?<!\d)#{re.escape(ticket_num)}\b"
                rf"|(?:ticket|issues|pull)/{re.escape(ticket_num)}\b"
                rf"|\bticket\s+#?{re.escape(ticket_num)}\b)"
            )
            if ticket_rx.search(combined):
                return "leak_bad_commit_ticket"

    return None


def build_blind_bug_report(title: str, description: str) -> str:
    """Assemble and scrub an accepted opening bug report so zero residual artifacts survive."""
    raw = f"{title.strip()}\n\n{description.strip()}".strip()
    return scrub_leakage(raw, keep_hex_in_code=False).strip()


def verify_scrubbed_report_clean(
    scrubbed_report: str,
    *,
    bad_sha: str,
    fix_sha: str,
) -> list[str]:
    """Return any residual leakage violations found after scrubbing."""
    violations: list[str] = []
    lower = scrubbed_report.lower()
    if len(bad_sha) >= 7 and bad_sha[:7].lower() in lower:
        violations.append("residual_bad_sha")
    if len(fix_sha) >= 7 and fix_sha[:7].lower() in lower:
        violations.append("residual_fix_sha")
    if _RESIDUAL_URL_RE.search(scrubbed_report):
        violations.append("residual_url")
    if _RESIDUAL_EMAIL_RE.search(scrubbed_report):
        violations.append("residual_email")
    if _RESIDUAL_HASH_TICKET_RE.search(scrubbed_report):
        violations.append("residual_ticket_number")
    if _RESIDUAL_HEX_SHA_RE.search(scrubbed_report):
        violations.append("residual_hex_sha")
    return violations


def resolve_commit_sha(repo_path: str | Path, ref: str) -> str | None:
    """Resolve a Git ref or prefix to its full 40-char commit SHA, or None if missing."""
    proc = subprocess.run(
        ["git", "-C", str(repo_path), "rev-parse", "--verify", f"{ref}^{{commit}}"],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return None
    sha = proc.stdout.strip()
    return sha if len(sha) == 40 else None


def is_ancestor(repo_path: str | Path, ancestor_sha: str, descendant_ref: str) -> bool:
    """Return True iff ``ancestor_sha`` is a true Git ancestor of ``descendant_ref``."""
    proc = subprocess.run(
        ["git", "-C", str(repo_path), "merge-base", "--is-ancestor", ancestor_sha, descendant_ref],
        capture_output=True,
    )
    return proc.returncode == 0


def commit_touches_pathspecs(
    repo_path: str | Path,
    sha: str,
    pathspecs: Sequence[str],
) -> bool:
    """Return True iff ``sha`` modifies at least one file within ``pathspecs``."""
    cmd = [
        "git",
        "-C",
        str(repo_path),
        "diff-tree",
        "--no-commit-id",
        "--name-only",
        "-r",
        sha,
        "--",
        *pathspecs,
    ]
    out = subprocess.check_output(cmd, text=True, errors="replace").strip()
    return bool(out)


def get_commit_message(repo_path: str | Path, sha: str) -> str:
    """Return full raw commit message for ``sha``."""
    return subprocess.check_output(
        ["git", "-C", str(repo_path), "log", "-1", "--format=%B", sha],
        text=True,
        errors="replace",
    )


def scan_regression_candidates(
    repo_path: str | Path,
    *,
    repo_slug: str,
    min_year: int = 2022,
) -> list[RawCandidate]:
    """Scan a cloned Git repository newest-first for commits citing a regression SHA."""
    if repo_slug == "curl":
        repo_name = "curl/curl"
        reg_re = CURL_REGRESSION_RE
    elif repo_slug == "django":
        repo_name = "django/django"
        reg_re = DJANGO_REGRESSION_RE
    else:
        raise ValueError(f"Unsupported repo_slug: {repo_slug}")

    marker = "===CHESTERTON_LOG_SEP_7E21==="
    raw = subprocess.check_output(
        [
            "git",
            "-C",
            str(repo_path),
            "log",
            f"--since={min_year}-01-01",
            f"--format={marker}%n%H%n%cs%n%s%n%b",
        ],
        text=True,
        errors="replace",
    )

    candidates: list[RawCandidate] = []
    for block in raw.split(marker):
        block = block.strip()
        if not block:
            continue
        lines = block.splitlines()
        if len(lines) < 3:
            continue
        fix_sha = lines[0].strip()
        fix_date = lines[1].strip()
        subject = lines[2].strip()
        body = "\n".join(lines[3:])
        full_msg = f"{subject}\n{body}"

        match = reg_re.search(full_msg)
        if not match:
            continue
        bad_ref = match.group(1)

        try:
            year = int(fix_date[:4])
        except ValueError:
            continue
        if year < min_year:
            continue

        if repo_slug == "curl":
            issues = tuple(extract_curl_issue_candidates(full_msg))
        else:
            issues = tuple(extract_django_ticket_candidates(full_msg))

        candidates.append(
            RawCandidate(
                repo=repo_name,
                repo_slug=repo_slug,
                fix_sha=fix_sha,
                fix_date=fix_date,
                year=year,
                bad_ref=bad_ref,
                issue_candidates=issues,
                fix_subject=subject,
            )
        )
    return candidates


def fetch_curl_github_issue(
    issue_num: str,
    *,
    cache: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Fetch opening title and body ONLY of a curl GitHub issue via ``gh api`` (never comments)."""
    key = str(issue_num)
    if cache is not None and key in cache:
        return cache[key]

    proc = subprocess.run(
        ["gh", "api", f"repos/curl/curl/issues/{key}"],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        record: dict[str, Any] = {"error": proc.stderr.strip() or f"gh_exit_{proc.returncode}"}
    else:
        payload = json.loads(proc.stdout)
        record = {
            "is_pr": "pull_request" in payload,
            "title": payload.get("title") or "",
            "body": payload.get("body") or "",
            "created_at": payload.get("created_at") or "",
        }
    if cache is not None:
        cache[key] = record
    return record


def fetch_django_trac_ticket(
    ticket_num: str,
    *,
    client: httpx.Client | None = None,
    cache: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Fetch opening summary and description ONLY of a Django Trac ticket CSV (never comments)."""
    key = str(ticket_num)
    if cache is not None and key in cache:
        return cache[key]

    url = f"https://code.djangoproject.com/ticket/{key}?format=csv"
    owns_client = client is None
    http = client or httpx.Client(timeout=20.0, follow_redirects=True)
    try:
        resp = http.get(url)
        if resp.status_code != 200:
            record: dict[str, Any] = {"error": f"http_{resp.status_code}"}
        else:
            text = resp.content.decode("utf-8-sig", errors="replace")
            rows = list(csv.DictReader(io.StringIO(text)))
            if not rows:
                record = {"error": "empty_csv"}
            else:
                row = rows[0]
                record = {
                    "title": (row.get("summary") or "").strip(),
                    "body": (row.get("description") or "").strip(),
                    "type": (row.get("type") or "").strip(),
                }
    except httpx.HTTPError as exc:
        record = {"error": f"http_error:{type(exc).__name__}"}
    finally:
        if owns_client:
            http.close()

    if cache is not None:
        cache[key] = record
    return record


@dataclass(frozen=True)
class WindowBuildResult:
    """Validated chronological commit window ready for retrieval and manifest emission."""

    window_start_ref: str
    rev_range: str
    docs_anon: list[CorpusDocument]
    bad_doc_id: str
    bad_commit_index_1based: int
    diffs_est_tokens: int


def _validate_and_trim_window(
    repo_path: Path,
    *,
    window_start_ref: str,
    snapshot_ref: str,
    pathspecs: Sequence[str],
    bad_sha: str,
    snapshot_est_tokens: int,
    max_total_tokens: int = MAX_TOTAL_TOKENS,
    min_total_tokens: int | None = None,
    max_commit_chars: int = DEFAULT_MAX_COMMIT_CHARS,
    require_interior_bad: bool = True,
) -> tuple[WindowBuildResult | None, str | None]:
    """Load, validate, and optionally trim a chronological commit window ending at snapshot_ref."""
    rev_range = f"{window_start_ref}..{snapshot_ref}"
    docs_raw = load_git_history(
        repo_path,
        rev_range=rev_range,
        pathspecs=list(pathspecs),
        max_tokens=None,
        max_commit_chars=max_commit_chars,
        anonymize=False,
        scrub_messages=False,
    )
    if not docs_raw:
        return None, "empty_commit_window"

    raw_shas = [d.metadata.get("orig_sha", "") for d in docs_raw]
    if bad_sha not in raw_shas:
        return None, "bad_sha_missing_from_window"

    docs_anon = load_git_history(
        repo_path,
        rev_range=rev_range,
        pathspecs=list(pathspecs),
        max_tokens=None,
        max_commit_chars=max_commit_chars,
        anonymize=True,
        scrub_messages=True,
    )
    if len(docs_anon) != len(docs_raw):
        return None, "anon_length_mismatch"

    diffs_tokens = estimate_docs_tokens(docs_anon, chars_per_token=CHARS_PER_TOKEN)

    if snapshot_est_tokens + diffs_tokens > max_total_tokens:
        # Trim oldest commits strictly before bad_sha while keeping trailing end at snapshot_ref
        bad_pos = raw_shas.index(bad_sha)
        per_commit_tokens = [
            estimate_tokens(d.content, chars_per_token=CHARS_PER_TOKEN) for d in docs_anon
        ]
        # Need cut_idx >= 1 so raw_shas[cut_idx - 1] is the new exclusive start ref
        # Keep bad_pos strictly after cut_idx if require_interior_bad
        max_cut = bad_pos - 1 if require_interior_bad else bad_pos
        running = diffs_tokens
        cut_idx = 0
        while cut_idx < max_cut and snapshot_est_tokens + running > max_total_tokens:
            running -= per_commit_tokens[cut_idx]
            cut_idx += 1

        if cut_idx == 0 or snapshot_est_tokens + running > max_total_tokens:
            return None, "window_exceeds_token_budget"

        new_start_ref = raw_shas[cut_idx - 1]
        return _validate_and_trim_window(
            repo_path,
            window_start_ref=new_start_ref,
            snapshot_ref=snapshot_ref,
            pathspecs=pathspecs,
            bad_sha=bad_sha,
            snapshot_est_tokens=snapshot_est_tokens,
            max_total_tokens=max_total_tokens,
            min_total_tokens=min_total_tokens,
            max_commit_chars=max_commit_chars,
            require_interior_bad=require_interior_bad,
        )

    total_tokens = snapshot_est_tokens + diffs_tokens
    if min_total_tokens is not None and total_tokens < min_total_tokens:
        return None, "window_below_min_tokens"

    bad_idx_1based = raw_shas.index(bad_sha) + 1
    if require_interior_bad and (bad_idx_1based <= 1 or bad_idx_1based >= len(docs_anon)):
        return None, "bad_sha_at_window_edge"

    bad_doc = docs_anon[bad_idx_1based - 1]
    if bad_doc.metadata.get("date") != docs_raw[bad_idx_1based - 1].metadata.get("date"):
        return None, "anon_alignment_mismatch"
    if "diff --git " not in bad_doc.content:
        return None, "bad_sha_empty_diff"

    return (
        WindowBuildResult(
            window_start_ref=window_start_ref,
            rev_range=rev_range,
            docs_anon=docs_anon,
            bad_doc_id=bad_doc.doc_id,
            bad_commit_index_1based=bad_idx_1based,
            diffs_est_tokens=diffs_tokens,
        ),
        None,
    )


def build_curl_window(
    repo_path: str | Path,
    *,
    bad_sha: str,
    snapshot_ref: str,
    snapshot_est_tokens: int,
    max_total_tokens: int = MAX_TOTAL_TOKENS,
    max_commit_chars: int = DEFAULT_MAX_COMMIT_CHARS,
) -> tuple[WindowBuildResult | None, str | None]:
    """Build curl commit window from nearest ``curl-*`` tag strictly before ``bad_sha~1``."""
    repo = Path(repo_path)
    proc = subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "describe",
            "--tags",
            "--abbrev=0",
            "--match",
            "curl-*",
            f"{bad_sha}~1",
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return None, "missing_curl_tag"
    tag = proc.stdout.strip()
    return _validate_and_trim_window(
        repo,
        window_start_ref=tag,
        snapshot_ref=snapshot_ref,
        pathspecs=CURL_PATHSPECS,
        bad_sha=bad_sha,
        snapshot_est_tokens=snapshot_est_tokens,
        max_total_tokens=max_total_tokens,
        min_total_tokens=None,
        max_commit_chars=max_commit_chars,
        require_interior_bad=True,
    )


def build_django_window(
    repo_path: str | Path,
    *,
    bad_sha: str,
    snapshot_ref: str,
    snapshot_est_tokens: int,
    max_total_tokens: int = MAX_TOTAL_TOKENS,
    min_total_tokens: int = DJANGO_MIN_TOTAL_TOKENS,
    max_commit_chars: int = DEFAULT_MAX_COMMIT_CHARS,
) -> tuple[WindowBuildResult | None, str | None]:
    """Build an unbiased fixed-size trailing Django commit window ending at ``snapshot_ref``."""
    repo = Path(repo_path)
    max_probe = DJANGO_EXTENDED_WINDOW + 10
    shas = subprocess.check_output(
        [
            "git",
            "-C",
            str(repo),
            "rev-list",
            f"--max-count={max_probe}",
            snapshot_ref,
            "--",
            *DJANGO_PATHSPECS,
        ],
        text=True,
        errors="replace",
    ).splitlines()

    if bad_sha not in shas:
        return None, "bad_sha_outside_window"

    bad_dist = shas.index(bad_sha)  # 0 = newest (snapshot_ref)
    if bad_dist == 0:
        return None, "bad_sha_at_window_edge"

    # Anchor on a single fixed unbiased window size (1,200 commits) so bad_sha position is unbiased
    if bad_dist > DJANGO_DEFAULT_WINDOW - 40:
        return None, "bad_sha_outside_window"
    window_size = DJANGO_DEFAULT_WINDOW

    if len(shas) <= window_size:
        return None, "insufficient_history_for_window"

    start_sha = shas[window_size]
    return _validate_and_trim_window(
        repo,
        window_start_ref=start_sha,
        snapshot_ref=snapshot_ref,
        pathspecs=DJANGO_PATHSPECS,
        bad_sha=bad_sha,
        snapshot_est_tokens=snapshot_est_tokens,
        max_total_tokens=max_total_tokens,
        min_total_tokens=min_total_tokens,
        max_commit_chars=max_commit_chars,
        require_interior_bad=True,
    )


def compute_retrieval_ranks(
    docs: list[CorpusDocument],
    query: str,
    bad_doc_id: str,
    *,
    embedder: EmbeddingBackend,
) -> dict[str, Any]:
    """Run HybridRetriever over anonymized commit docs and return exact 1-based ranks."""
    retriever = HybridRetriever(docs, embedder=embedder)
    res = retriever.search(query, token_budget=100_000_000, top_k=None)
    if len(res.hits) != len(docs):
        raise RuntimeError(
            f"Expected all {len(docs)} docs in unbounded search, got {len(res.hits)}."
        )
    for rrf_rank, hit in enumerate(res.hits, start=1):
        if hit.doc.doc_id == bad_doc_id:
            return {
                "bm25_rank": hit.bm25_rank,
                "dense_rank": hit.dense_rank,
                "rrf_rank": rrf_rank,
                "bm25_score": round(hit.bm25_score, 6),
                "dense_score": round(hit.dense_score, 6),
                "rrf_score": round(hit.rrf_score, 6),
                "retrieval_stratum": classify_rank_stratum(rrf_rank),
                "retrieval_backend": res.backend,
            }
    raise KeyError(f"bad_doc_id {bad_doc_id!r} not found in retrieval results.")


def select_pilot_g1(
    pairs: Sequence[tuple[PublicPairEntry, SealedAnswerEntry]],
    *,
    django_count: int = 8,
    curl_count: int = 4,
    min_hard_stratum: int = 4,
) -> set[str]:
    """Deterministically tag a balanced 12-pair pilot_g1 subset (8 Django + 4 curl).

    Prioritizes 2025–2026 pairs and guarantees at least ``min_hard_stratum`` hard-stratum
    pairs (``rrf_rank > 50``).
    """
    by_repo: dict[str, list[tuple[PublicPairEntry, SealedAnswerEntry]]] = {
        "django": [],
        "curl": [],
    }
    for pub, sealed in pairs:
        if pub.repo_slug in by_repo:
            by_repo[pub.repo_slug].append((pub, sealed))

    def _sort_key(item: tuple[PublicPairEntry, SealedAnswerEntry]) -> tuple[int, int, str]:
        pub, sealed = item
        recent_bucket = 0 if pub.year >= 2025 else 1
        return (recent_bucket, -pub.year, pub.pair_id)

    for slug in by_repo:
        by_repo[slug].sort(key=_sort_key)

    quotas = {"django": django_count, "curl": curl_count}
    for slug, need in quotas.items():
        if len(by_repo[slug]) < need:
            raise ValueError(f"Need {need} {slug} pairs for pilot_g1, found {len(by_repo[slug])}.")

    selected: dict[str, list[tuple[PublicPairEntry, SealedAnswerEntry]]] = {
        "django": [],
        "curl": [],
    }
    selected_ids: set[str] = set()

    # Step 1: Select hard-stratum pairs first (prioritizing 2025-2026) up to min_hard_stratum,
    # balancing across repos (at most 2 curl hard, remaining from django, then fallback).
    hard_by_repo = {
        slug: [item for item in items if item[1].rrf_rank > 50] for slug, items in by_repo.items()
    }
    total_available_hard = len(hard_by_repo["django"]) + len(hard_by_repo["curl"])
    if total_available_hard < min_hard_stratum:
        raise ValueError(
            f"Need at least {min_hard_stratum} hard-stratum (rrf_rank > 50) pairs for pilot_g1, "
            f"found only {total_available_hard}."
        )

    # Prefer up to 2 hard from curl (if available) and fill rest of min_hard_stratum from django
    curl_hard_take = min(len(hard_by_repo["curl"]), min(2, curl_count), min_hard_stratum)
    django_hard_take = min(
        len(hard_by_repo["django"]), django_count, min_hard_stratum - curl_hard_take
    )
    # If django didn't have enough hard, take extra from curl up to curl_count
    remaining_hard = min_hard_stratum - (curl_hard_take + django_hard_take)
    if remaining_hard > 0:
        extra_curl = min(
            len(hard_by_repo["curl"]) - curl_hard_take, curl_count - curl_hard_take, remaining_hard
        )
        curl_hard_take += extra_curl

    for item in hard_by_repo["curl"][:curl_hard_take]:
        selected["curl"].append(item)
        selected_ids.add(item[0].pair_id)
    for item in hard_by_repo["django"][:django_hard_take]:
        selected["django"].append(item)
        selected_ids.add(item[0].pair_id)

    # Step 2: Fill remaining slots per repo in priority order (newest 2025-2026 first)
    for slug in ("django", "curl"):
        for item in by_repo[slug]:
            if len(selected[slug]) >= quotas[slug]:
                break
            if item[0].pair_id in selected_ids:
                continue
            selected[slug].append(item)
            selected_ids.add(item[0].pair_id)

    return selected_ids


def verify_manifest_public_safe(
    public_entries: Sequence[PublicPairEntry],
    sealed_entries: Sequence[SealedAnswerEntry],
) -> None:
    """Assert that the serialized public manifest contains zero ground-truth answers."""
    sealed_by_id = {s.pair_id: s for s in sealed_entries}
    for entry in public_entries:
        payload = asdict(entry)
        bad_keys = set(payload.keys()) & FORBIDDEN_PUBLIC_KEYS
        if bad_keys:
            raise AssertionError(f"Public manifest contains forbidden keys: {sorted(bad_keys)}")
        serialized = json.dumps(payload).lower()
        sealed = sealed_by_id.get(entry.pair_id)
        if sealed is not None:
            if sealed.bad_sha_real[:7].lower() in serialized:
                raise AssertionError(f"bad_sha leaked into public manifest for {entry.pair_id}")
            if sealed.fix_sha[:7].lower() in serialized:
                raise AssertionError(f"fix_sha leaked into public manifest for {entry.pair_id}")


def reconstruct_pair_corpus(
    entry: PublicPairEntry | dict[str, Any],
    repo_path: str | Path,
) -> tuple[list[CorpusDocument], list[CorpusDocument]]:
    """Deterministically reconstruct ``(snapshot_docs, commit_docs)`` from a manifest entry."""
    if isinstance(entry, dict):
        snapshot_ref = str(entry["snapshot_ref"])
        rev_range = str(entry["rev_range"])
        pathspecs = list(entry["pathspecs"])
        max_commit_chars = int(entry.get("max_commit_chars", DEFAULT_MAX_COMMIT_CHARS))
    else:
        snapshot_ref = entry.snapshot_ref
        rev_range = entry.rev_range
        pathspecs = list(entry.pathspecs)
        max_commit_chars = entry.max_commit_chars

    snapshot_docs = load_snapshot_at_ref(repo_path, snapshot_ref, pathspecs=pathspecs)
    commit_docs = load_git_history(
        repo_path,
        rev_range=rev_range,
        pathspecs=pathspecs,
        max_tokens=None,
        max_commit_chars=max_commit_chars,
        anonymize=True,
        scrub_messages=True,
    )
    return snapshot_docs, commit_docs
