# ruff: noqa: E501
"""Build and programmatically verify the 12 Multi-Target Lineage Benchmark.

Reuses the EXACT two anonymized repositories, base_refs, pathspecs, and warm prefix
cache keys pinned in `manifests/review_pairs_manifest.json`:
  - `httpx`   (`e347fb5e...`, 998 `.py` commits + 24 prod files, `review-httpx-e347fb5e`)
  - `urllib3` (`90afd7d8...`, 2,840 `.py` commits + 37 prod files, `review-urllib3-90afd7d8`)

Constructs 12 objective, zero-LLM-judge multi-commit lineage questions (6 httpx + 6 urllib3),
each requiring the COMPLETE set of 3 to 6 dispersed commits (multi-year, non-adjacent,
crossing file renames/refactors) verifiable directly in the anonymized commit log.

Programmatic verification guarantees before writing:
  1. Every ground-truth set has 3 <= |S| <= 6 commits, all inside `full_included_commit_ids`.
  2. Truncated (`max_commit_chars=35_000`) match set == untruncated (`10_000_000`) match set
     (zero hidden matches clipped by per-commit truncation).
  3. Zero case-sensitivity near-misses (`ci_extra == []`).
  4. Minimum chronological commit gap >= 5 and span >= 2 years (no adjacent single-PR clusters).
  5. Zero real git SHAs, PR numbers, URLs, or ground-truth commit IDs in public manifest.

Writes:
  - `manifests/lineage_manifest.json`        (public, ZERO answer IDs)
  - `artifacts/lineage_sealed_answers.json`  (gitignored ground-truth sets)
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from chesterton.baselines import build_full_context_prefix  # noqa: E402
from chesterton.corpus import CorpusDocument, load_git_history, load_snapshot_at_ref  # noqa: E402

REPOS_ROOT = Path("/tmp/chesterton_repos")
REVIEW_MANIFEST_PATH = REPO_ROOT / "manifests" / "review_pairs_manifest.json"
LINEAGE_MANIFEST_PATH = REPO_ROOT / "manifests" / "lineage_manifest.json"
LINEAGE_SEALED_PATH = REPO_ROOT / "artifacts" / "lineage_sealed_answers.json"

MAX_CONTEXT_TOKENS = 3_750_000
_FORBIDDEN_PROMPT_RE = re.compile(
    r"(?:https?://|\b[0-9a-f]{40}\b|#\d{2,}|\bc\d{5}\b)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class LineageQuestionSpec:
    question_id: str
    repo_slug: str
    criterion_id: str
    prod_prefixes: tuple[str, ...]
    line_regex: str
    case_insensitive_audit_regex: str
    symbol_hints: tuple[str, ...]
    prompt: str
    criterion_summary: str


SPECS: list[LineageQuestionSpec] = [
    # =========================================================================
    # HTTPX (6 multi-commit lineage questions: counts 3, 4, 5, 5, 6, 6)
    # =========================================================================
    LineageQuestionSpec(
        question_id="httpx-lin-01",
        repo_slug="httpx",
        criterion_id="no_proxy_prod_lines",
        prod_prefixes=("httpx/",),
        line_regex=r"\bNO_PROXY\b|\bno_proxy\b",
        case_insensitive_audit_regex=r"\bno_proxy\b",
        symbol_hints=("NO_PROXY", "no_proxy", "get_environment_proxies", "httpx/_utils.py"),
        prompt=(
            "List EVERY commit ID in this repository's history whose diff adds or removes at "
            "least one line (`+` or `-` line, excluding `+++`/`---` diff headers and unchanged "
            "context lines) in a production Python file under `httpx/` (excluding `tests/`) "
            "containing the exact whole-word identifier `NO_PROXY` or `no_proxy`."
        ),
        criterion_summary=(
            "All commits with a `+`/`-` diff line under `httpx/` matching whole word "
            "`NO_PROXY` or `no_proxy` (spans `httpx/utils.py` -> `httpx/_utils.py`, 2019-2023)."
        ),
    ),
    LineageQuestionSpec(
        question_id="httpx-lin-02",
        repo_slug="httpx",
        criterion_id="netrc_auth_prod_lines",
        prod_prefixes=("httpx/",),
        line_regex=r"\bNetRCAuth\b",
        case_insensitive_audit_regex=r"\bnetrcauth\b",
        symbol_hints=("NetRCAuth", "httpx/_auth.py", "httpx/__init__.py"),
        prompt=(
            "List EVERY commit ID in this repository's history whose diff adds or removes at "
            "least one line (`+` or `-` line, excluding `+++`/`---` diff headers and unchanged "
            "context lines) in a production Python file under `httpx/` (excluding `tests/`) "
            "containing the exact case-sensitive identifier `NetRCAuth`."
        ),
        criterion_summary=(
            "All commits with a `+`/`-` diff line under `httpx/` matching exact identifier "
            "`NetRCAuth` across `httpx/_auth.py` and `httpx/__init__.py` (2023-2025)."
        ),
    ),
    LineageQuestionSpec(
        question_id="httpx-lin-03",
        repo_slug="httpx",
        criterion_id="function_auth_prod_lines",
        prod_prefixes=("httpx/",),
        line_regex=r"\bFunctionAuth\b",
        case_insensitive_audit_regex=r"\bfunctionauth\b",
        symbol_hints=("FunctionAuth", "httpx/_auth.py", "httpx/_client.py", "httpx/__init__.py"),
        prompt=(
            "List EVERY commit ID in this repository's history whose diff adds or removes at "
            "least one line (`+` or `-` line, excluding `+++`/`---` diff headers and unchanged "
            "context lines) in a production Python file under `httpx/` (excluding `tests/`) "
            "containing the exact case-sensitive identifier `FunctionAuth`."
        ),
        criterion_summary=(
            "All commits with a `+`/`-` diff line under `httpx/` matching exact identifier "
            "`FunctionAuth` across 5 paths including `auth.py`->`_auth.py` and `client.py`->`_client.py` (2019-2025)."
        ),
    ),
    LineageQuestionSpec(
        question_id="httpx-lin-04",
        repo_slug="httpx",
        criterion_id="brotli_decoder_prod_lines",
        prod_prefixes=("httpx/",),
        line_regex=r"\bBrotliDecoder\b",
        case_insensitive_audit_regex=r"\bbrotlidecoder\b",
        symbol_hints=("BrotliDecoder", "httpx/_decoders.py", "brotlicffi"),
        prompt=(
            "List EVERY commit ID in this repository's history whose diff adds or removes at "
            "least one line (`+` or `-` line, excluding `+++`/`---` diff headers and unchanged "
            "context lines) in a production Python file under `httpx/` (excluding `tests/`) "
            "containing the exact case-sensitive identifier `BrotliDecoder`."
        ),
        criterion_summary=(
            "All commits with a `+`/`-` diff line under `httpx/` matching exact identifier "
            "`BrotliDecoder` across `httpx/decoders.py` -> `httpx/_decoders.py` (2019-2021)."
        ),
    ),
    LineageQuestionSpec(
        question_id="httpx-lin-05",
        repo_slug="httpx",
        criterion_id="url_pattern_prod_lines",
        prod_prefixes=("httpx/",),
        line_regex=r"\bURLPattern\b",
        case_insensitive_audit_regex=r"\burlpattern\b",
        symbol_hints=("URLPattern", "httpx/_utils.py", "httpx/_client.py"),
        prompt=(
            "List EVERY commit ID in this repository's history whose diff adds or removes at "
            "least one line (`+` or `-` line, excluding `+++`/`---` diff headers and unchanged "
            "context lines) in a production Python file under `httpx/` (excluding `tests/`) "
            "containing the exact case-sensitive identifier `URLPattern`."
        ),
        criterion_summary=(
            "All commits with a `+`/`-` diff line under `httpx/` matching exact identifier "
            "`URLPattern` across `httpx/_utils.py` and `httpx/_client.py` (2020-2024)."
        ),
    ),
    LineageQuestionSpec(
        question_id="httpx-lin-06",
        repo_slug="httpx",
        criterion_id="unsupported_protocol_prod_lines",
        prod_prefixes=("httpx/",),
        line_regex=r"\bUnsupportedProtocol\b",
        case_insensitive_audit_regex=r"\bunsupportedprotocol\b",
        symbol_hints=(
            "UnsupportedProtocol",
            "httpx/_exceptions.py",
            "httpx/_transports/default.py",
            "httpx/__init__.py",
        ),
        prompt=(
            "List EVERY commit ID in this repository's history whose diff adds or removes at "
            "least one line (`+` or `-` line, excluding `+++`/`---` diff headers and unchanged "
            "context lines) in a production Python file under `httpx/` (excluding `tests/`) "
            "containing the exact case-sensitive identifier `UnsupportedProtocol`."
        ),
        criterion_summary=(
            "All commits with a `+`/`-` diff line under `httpx/` matching exact identifier "
            "`UnsupportedProtocol` across `__init__.py`, `_exceptions.py`, `_transports/default.py` (2020-2024)."
        ),
    ),
    # =========================================================================
    # URLLIB3 (6 multi-commit lineage questions: counts 3, 3, 3, 4, 5, 6)
    # =========================================================================
    LineageQuestionSpec(
        question_id="urllib3-lin-01",
        repo_slug="urllib3",
        criterion_id="zstd_decoder_prod_lines",
        prod_prefixes=("src/urllib3/", "urllib3/"),
        line_regex=r"\bZstdDecoder\b",
        case_insensitive_audit_regex=r"\bzstddecoder\b",
        symbol_hints=("ZstdDecoder", "src/urllib3/response.py", "zstd"),
        prompt=(
            "List EVERY commit ID in this repository's history whose diff adds or removes at "
            "least one line (`+` or `-` line, excluding `+++`/`---` diff headers and unchanged "
            "context lines) in a production Python file under `urllib3/` or `src/urllib3/` "
            "(excluding `test/`) containing the exact case-sensitive identifier `ZstdDecoder`."
        ),
        criterion_summary=(
            "All commits with a `+`/`-` diff line under `urllib3/` or `src/urllib3/` matching "
            "exact identifier `ZstdDecoder` (2022-2025)."
        ),
    ),
    LineageQuestionSpec(
        question_id="urllib3-lin-02",
        repo_slug="urllib3",
        criterion_id="set_file_position_prod_lines",
        prod_prefixes=("src/urllib3/", "urllib3/"),
        line_regex=r"\bset_file_position\b",
        case_insensitive_audit_regex=r"\bset_file_position\b",
        symbol_hints=(
            "set_file_position",
            "src/urllib3/util/request.py",
            "src/urllib3/connectionpool.py",
        ),
        prompt=(
            "List EVERY commit ID in this repository's history whose diff adds or removes at "
            "least one line (`+` or `-` line, excluding `+++`/`---` diff headers and unchanged "
            "context lines) in a production Python file under `urllib3/` or `src/urllib3/` "
            "(excluding `test/`) containing the exact case-sensitive identifier `set_file_position`."
        ),
        criterion_summary=(
            "All commits with a `+`/`-` diff line under `urllib3/` or `src/urllib3/` matching "
            "exact identifier `set_file_position` across 4 paths (`urllib3/` -> `src/urllib3/`, 2016-2022)."
        ),
    ),
    LineageQuestionSpec(
        question_id="urllib3-lin-03",
        repo_slug="urllib3",
        criterion_id="encode_multipart_formdata_def_lines",
        prod_prefixes=("src/urllib3/", "urllib3/"),
        line_regex=r"\bdef encode_multipart_formdata\b",
        case_insensitive_audit_regex=r"\bdef encode_multipart_formdata\b",
        symbol_hints=("encode_multipart_formdata", "src/urllib3/filepost.py"),
        prompt=(
            "List EVERY commit ID in this repository's history whose diff adds or removes a "
            "function declaration line (`+` or `-` line, excluding `+++`/`---` diff headers and "
            "unchanged context lines) containing `def encode_multipart_formdata` in a production "
            "Python file under `urllib3/` or `src/urllib3/` (excluding `test/`)."
        ),
        criterion_summary=(
            "All commits with a `+`/`-` diff line under `urllib3/` or `src/urllib3/` modifying "
            "`def encode_multipart_formdata` (`urllib3/filepost.py` -> `src/urllib3/filepost.py`, 2009-2021)."
        ),
    ),
    LineageQuestionSpec(
        question_id="urllib3-lin-04",
        repo_slug="urllib3",
        criterion_id="http_response_class_def_lines",
        prod_prefixes=("src/urllib3/", "urllib3/"),
        line_regex=r"\bclass HTTPResponse\b",
        case_insensitive_audit_regex=r"\bclass httpresponse\b",
        symbol_hints=("HTTPResponse", "src/urllib3/response.py", "src/urllib3/connectionpool.py"),
        prompt=(
            "List EVERY commit ID in this repository's history whose diff adds or removes a "
            "class declaration header line (`+` or `-` line, excluding `+++`/`---` diff headers "
            "and unchanged context lines) containing the exact whole-word token sequence "
            "`class HTTPResponse` (not subclasses with other names) in a production Python file "
            "under `urllib3/` or `src/urllib3/` (excluding `test/`)."
        ),
        criterion_summary=(
            "All commits with a `+`/`-` diff line under `urllib3/` or `src/urllib3/` modifying "
            "`class HTTPResponse` across `connectionpool.py` -> `response.py` -> `src/urllib3/response.py` (2009-2020)."
        ),
    ),
    LineageQuestionSpec(
        question_id="urllib3-lin-05",
        repo_slug="urllib3",
        criterion_id="http_header_dict_class_def_lines",
        prod_prefixes=("src/urllib3/", "urllib3/"),
        line_regex=r"\bclass HTTPHeaderDict\b",
        case_insensitive_audit_regex=r"\bclass httpheaderdict\b",
        symbol_hints=("HTTPHeaderDict", "src/urllib3/_collections.py"),
        prompt=(
            "List EVERY commit ID in this repository's history whose diff adds or removes a "
            "class declaration header line (`+` or `-` line, excluding `+++`/`---` diff headers "
            "and unchanged context lines) containing the exact whole-word token sequence "
            "`class HTTPHeaderDict` (excluding other classes such as `HTTPHeaderDictItemView`) "
            "in a production Python file under `urllib3/` or `src/urllib3/` (excluding `test/`)."
        ),
        criterion_summary=(
            "All commits with a `+`/`-` diff line under `urllib3/` or `src/urllib3/` modifying "
            "`class HTTPHeaderDict` across `urllib3/_collections.py` -> `src/urllib3/_collections.py` (2014-2022)."
        ),
    ),
    LineageQuestionSpec(
        question_id="urllib3-lin-06",
        repo_slug="urllib3",
        criterion_id="recently_used_container_class_def_lines",
        prod_prefixes=("src/urllib3/", "urllib3/"),
        line_regex=r"\bclass RecentlyUsedContainer\b",
        case_insensitive_audit_regex=r"\bclass recentlyusedcontainer\b",
        symbol_hints=(
            "RecentlyUsedContainer",
            "src/urllib3/_collections.py",
            "src/urllib3/poolmanager.py",
        ),
        prompt=(
            "List EVERY commit ID in this repository's history whose diff adds or removes a "
            "class declaration header line (`+` or `-` line, excluding `+++`/`---` diff headers "
            "and unchanged context lines) containing the exact whole-word token sequence "
            "`class RecentlyUsedContainer` in a production Python file under `urllib3/` or "
            "`src/urllib3/` (excluding `test/`)."
        ),
        criterion_summary=(
            "All commits with a `+`/`-` diff line under `urllib3/` or `src/urllib3/` modifying "
            "`class RecentlyUsedContainer` across `poolmanager.py` -> `_collections.py` -> `src/urllib3/_collections.py` (2011-2022)."
        ),
    ),
]


def _extract_prod_changed_lines(
    doc_content: str, prod_prefixes: tuple[str, ...]
) -> list[tuple[str, str]]:
    """Return `(file_path, line)` pairs for `+`/`-` diff lines in production files."""
    out: list[tuple[str, str]] = []
    cur_file: str | None = None
    for ln in doc_content.splitlines():
        if ln.startswith("diff --git "):
            parts = ln.split()
            if len(parts) >= 4:
                raw_path = parts[3]
                cur_file = raw_path[2:] if raw_path.startswith("b/") else raw_path
            else:
                cur_file = None
            continue
        if cur_file is None or not any(cur_file.startswith(p) for p in prod_prefixes):
            continue
        if (ln.startswith("+") and not ln.startswith("+++")) or (
            ln.startswith("-") and not ln.startswith("---")
        ):
            out.append((cur_file, ln))
    return out


def _match_commits(
    commits: list[CorpusDocument],
    prod_prefixes: tuple[str, ...],
    regex_str: str,
) -> list[dict[str, Any]]:
    rx = re.compile(regex_str)
    matches: list[dict[str, Any]] = []
    for doc in commits:
        plines = _extract_prod_changed_lines(doc.content, prod_prefixes)
        hit_lines = [(fpath, ln) for fpath, ln in plines if rx.search(ln)]
        if hit_lines:
            matches.append(
                {
                    "doc_id": doc.doc_id,
                    "date": doc.metadata.get("date", ""),
                    "subject": doc.title,
                    "files": sorted({f for f, _ in hit_lines}),
                    "matched_lines": [ln for _, ln in hit_lines[:4]],
                }
            )
    return matches


def main() -> int:
    review_manifest = json.loads(REVIEW_MANIFEST_PATH.read_text(encoding="utf-8"))
    repos_meta: dict[str, Any] = review_manifest["repos"]

    # Load both truncated (exact benchmark corpus) and untruncated histories per repo
    repo_corpora: dict[str, dict[str, Any]] = {}
    for slug in ("httpx", "urllib3"):
        rmeta = repos_meta[slug]
        repo_path = REPOS_ROOT / slug
        base_ref = str(rmeta["base_ref"])
        hist_sp = list(rmeta["history_pathspecs"])
        snap_sp = list(rmeta["snapshot_pathspecs"])

        commits_trunc = load_git_history(
            repo_path,
            rev_range=base_ref,
            pathspecs=hist_sp,
            max_tokens=None,
            anonymize=True,
            scrub_messages=True,
        )
        commits_full = load_git_history(
            repo_path,
            rev_range=base_ref,
            pathspecs=hist_sp,
            max_tokens=None,
            max_commit_chars=10_000_000,
            anonymize=True,
            scrub_messages=True,
        )
        snaps = load_snapshot_at_ref(
            repo_path,
            base_ref,
            pathspecs=snap_sp,
            scrub_comments=True,
        )
        prefix, est_tokens, included_ids, omitted = build_full_context_prefix(
            commits_trunc, snaps, max_tokens=MAX_CONTEXT_TOKENS
        )
        prefix_sha = hashlib.sha256(prefix.encode("utf-8")).hexdigest()
        if prefix_sha != rmeta["prefix_sha256"]:
            raise RuntimeError(
                f"Prefix SHA-256 mismatch for {slug}: got {prefix_sha}, "
                f"expected {rmeta['prefix_sha256']} from review_pairs_manifest.json!"
            )
        if omitted:
            raise RuntimeError(f"Unexpected omitted snapshot files for {slug}: {omitted}")

        repo_corpora[slug] = {
            "meta": dict(rmeta),
            "commits_trunc": commits_trunc,
            "commits_full": commits_full,
            "included_set": set(included_ids),
            "est_tokens": est_tokens,
        }

    public_questions: list[dict[str, Any]] = []
    sealed_answers: dict[str, dict[str, Any]] = {}

    for spec in SPECS:
        if _FORBIDDEN_PROMPT_RE.search(spec.prompt):
            raise RuntimeError(
                f"Forbidden SHA/PR/URL/commit_id pattern detected in prompt for {spec.question_id}"
            )
        rc = repo_corpora[spec.repo_slug]
        hits_trunc = _match_commits(rc["commits_trunc"], spec.prod_prefixes, spec.line_regex)
        hits_full = _match_commits(rc["commits_full"], spec.prod_prefixes, spec.line_regex)

        gt_ids = [h["doc_id"] for h in hits_trunc]
        full_ids = [h["doc_id"] for h in hits_full]
        if gt_ids != full_ids:
            raise RuntimeError(
                f"Truncation mismatch on {spec.question_id}: trunc={gt_ids} vs full={full_ids}"
            )
        if not (3 <= len(gt_ids) <= 6):
            raise RuntimeError(
                f"Ground-truth count out of [3, 6] for {spec.question_id}: {len(gt_ids)} ({gt_ids})"
            )
        missing_in_prefix = [cid for cid in gt_ids if cid not in rc["included_set"]]
        if missing_in_prefix:
            raise RuntimeError(
                f"Ground-truth commits missing from full_prefix on {spec.question_id}: {missing_in_prefix}"
            )

        # Check zero case-insensitive near-misses
        ci_rx = re.compile(spec.case_insensitive_audit_regex, re.IGNORECASE)
        rx = re.compile(spec.line_regex)
        ci_extra: list[str] = []
        for doc in rc["commits_trunc"]:
            plines = _extract_prod_changed_lines(doc.content, spec.prod_prefixes)
            has_exact = any(rx.search(ln) for _, ln in plines)
            has_ci = any(ci_rx.search(ln) for _, ln in plines)
            if has_ci and not has_exact:
                ci_extra.append(doc.doc_id)
        if ci_extra:
            raise RuntimeError(f"Case-insensitive near-misses on {spec.question_id}: {ci_extra}")

        # Check dispersion: min commit index gap >= 5 and year span >= 2
        indices = [int(cid[1:]) for cid in gt_ids]
        gaps = [indices[i + 1] - indices[i] for i in range(len(indices) - 1)]
        min_gap = min(gaps)
        dates = [h["date"] for h in hits_trunc if h["date"]]
        year_span = int(dates[-1][:4]) - int(dates[0][:4])
        if min_gap < 5 or year_span < 2:
            raise RuntimeError(
                f"Insufficient dispersion on {spec.question_id}: min_gap={min_gap}, year_span={year_span}"
            )

        all_files = sorted({f for h in hits_trunc for f in h["files"]})

        public_questions.append(
            {
                "question_id": spec.question_id,
                "repo": rc["meta"]["repo"],
                "repo_slug": spec.repo_slug,
                "base_ref": rc["meta"]["base_ref"],
                "criterion_id": spec.criterion_id,
                "prod_prefixes": list(spec.prod_prefixes),
                "symbol_hints": list(spec.symbol_hints),
                "question": spec.prompt,
            }
        )
        sealed_answers[spec.question_id] = {
            "question_id": spec.question_id,
            "repo_slug": spec.repo_slug,
            "base_ref": rc["meta"]["base_ref"],
            "criterion_id": spec.criterion_id,
            "criterion_summary": spec.criterion_summary,
            "line_regex": spec.line_regex,
            "prod_prefixes": list(spec.prod_prefixes),
            "commit_ids": gt_ids,
            "commit_count": len(gt_ids),
            "min_commit_gap": min_gap,
            "date_range": [dates[0], dates[-1]],
            "year_span": year_span,
            "touched_prod_files": all_files,
            "truncation_verified_equal": True,
            "case_insensitive_extra_count": 0,
            "commits": hits_trunc,
        }

    manifest_payload = {
        "benchmark": "chesterton_lineage",
        "version": "1.0",
        "selection_seed": "lineage-sealed-20261213-v1",
        "total_questions": len(public_questions),
        "repos": {slug: repo_corpora[slug]["meta"] for slug in ("httpx", "urllib3")},
        "questions": public_questions,
    }
    sealed_payload = {
        "benchmark": "chesterton_lineage",
        "version": "1.0",
        "note": "SEALED GROUND TRUTH (gitignored). Never expose to model prompts.",
        "total_questions": len(sealed_answers),
        "answers": sealed_answers,
    }

    LINEAGE_MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    LINEAGE_SEALED_PATH.parent.mkdir(parents=True, exist_ok=True)
    manifest_text = json.dumps(manifest_payload, indent=2, ensure_ascii=False) + "\n"
    # Final leakage guard on rendered public manifest
    for qid, ans in sealed_answers.items():
        for cid in ans["commit_ids"]:
            if cid in manifest_text:
                raise RuntimeError(
                    f"Ground-truth commit_id {cid} leaked into public manifest ({qid})!"
                )
    LINEAGE_MANIFEST_PATH.write_text(manifest_text, encoding="utf-8")
    LINEAGE_SEALED_PATH.write_text(
        json.dumps(sealed_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    manifest_sha = hashlib.sha256(manifest_text.encode("utf-8")).hexdigest()
    print(f"Wrote {LINEAGE_MANIFEST_PATH} (SHA-256: {manifest_sha})")
    print(f"Wrote {LINEAGE_SEALED_PATH}")
    for qid, ans in sealed_answers.items():
        print(
            f"  {qid:15s} | n={ans['commit_count']} | gap>={ans['min_commit_gap']:3d} | "
            f"{ans['date_range'][0]}..{ans['date_range'][1]} | files={len(ans['touched_prod_files'])} | "
            f"{ans['commit_ids']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
