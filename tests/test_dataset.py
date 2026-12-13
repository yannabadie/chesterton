"""Unit tests for blind regression dataset extraction, anti-leakage filter, and scrubbing."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from chesterton.corpus import CorpusDocument
from chesterton.dataset import (
    MAX_TOTAL_TOKENS,
    PublicPairEntry,
    SealedAnswerEntry,
    build_blind_bug_report,
    check_report_leakage,
    classify_rank_stratum,
    compute_retrieval_ranks,
    extract_commit_ticket_numbers,
    extract_curl_issue_candidates,
    extract_django_ticket_candidates,
    reconstruct_pair_corpus,
    select_pilot_g1,
    verify_manifest_public_safe,
    verify_scrubbed_report_clean,
)
from chesterton.retrieval import TfidfDenseBackend

CLEAN_DESC = (
    "When passing an IPv6 literal with a zone identifier starting with the digits 25 "
    "to the URL parser, the parser strips the leading two characters and silently "
    "produces a corrupted zone identifier when formatting the URL back to a string."
)
BAD_SHA = "04afd160767d220123456789abcdef0123456789"
FIX_SHA = "a7023cafb891176706f98481e3bab6283ff11fd0"


def test_check_report_leakage_accepts_clean_blind_report() -> None:
    reason = check_report_leakage(
        "IPv6 zone id starting with 25 loses characters",
        CLEAN_DESC,
        bad_sha=BAD_SHA,
        fix_sha=FIX_SHA,
        bad_commit_tickets={"19001", "19002"},
    )
    assert reason is None


def test_check_report_leakage_rejects_empty_or_tiny_description() -> None:
    assert (
        check_report_leakage("Bug", "", bad_sha=BAD_SHA, fix_sha=FIX_SHA)
        == "empty_or_tiny_description"
    )
    assert (
        check_report_leakage("Bug", "Too short description.", bad_sha=BAD_SHA, fix_sha=FIX_SHA)
        == "empty_or_tiny_description"
    )


def test_check_report_leakage_rejects_bad_and_fix_sha_prefixes() -> None:
    desc_with_bad = f"{CLEAN_DESC}\nLooks related to {BAD_SHA[:7].upper()}."
    assert (
        check_report_leakage("Title", desc_with_bad, bad_sha=BAD_SHA, fix_sha=FIX_SHA)
        == "leak_bad_sha"
    )

    desc_with_long_bad = f"{CLEAN_DESC}\nSuspected commit {BAD_SHA[:14]}."
    assert (
        check_report_leakage("Title", desc_with_long_bad, bad_sha=BAD_SHA, fix_sha=FIX_SHA)
        == "leak_bad_sha"
    )

    desc_with_fix = f"{CLEAN_DESC}\nFixed in {FIX_SHA[:8]}."
    assert (
        check_report_leakage("Title", desc_with_fix, bad_sha=BAD_SHA, fix_sha=FIX_SHA)
        == "leak_fix_sha"
    )


@pytest.mark.parametrize(
    ("phrase", "expected"),
    [
        ("This is a regression in 5.2 query compiler.", "leak_phrase:regression_in"),
        ("Looks like a Regression From the previous release.", "leak_phrase:regression_from"),
        ("I ran git bisect and found the culprit.", "leak_phrase:bisect"),
        ("Bisected this failure to last month.", "leak_phrase:bisect"),
        ("This failure was caused by commit foo.", "leak_phrase:caused_by_commit"),
        ("Bug introduced by commit xyz.", "leak_phrase:introduced_by_commit"),
        ("Issue introduced in commit xyz.", "leak_phrase:introduced_in_commit"),
    ],
)
def test_check_report_leakage_rejects_forbidden_phrases(phrase: str, expected: str) -> None:
    reason = check_report_leakage(
        "Parser failure",
        f"{CLEAN_DESC}\n{phrase}",
        bad_sha=BAD_SHA,
        fix_sha=FIX_SHA,
    )
    assert reason == expected


def test_check_report_leakage_rejects_bad_commit_ticket_citation() -> None:
    bad_msg = "Fixed #35412, Refs #31000 -- Refactored index deferred SQL handling."
    tickets = extract_commit_ticket_numbers(bad_msg)
    assert {"35412", "31000"} <= tickets

    desc_citing_ticket = f"{CLEAN_DESC}\nThis breaks after the changes from #35412."
    assert (
        check_report_leakage(
            "Migration crash",
            desc_citing_ticket,
            bad_sha=BAD_SHA,
            fix_sha=FIX_SHA,
            bad_commit_tickets=tickets,
        )
        == "leak_bad_commit_ticket"
    )

    desc_citing_url = f"{CLEAN_DESC}\nSee https://code.djangoproject.com/ticket/31000 for details."
    assert (
        check_report_leakage(
            "Migration crash",
            desc_citing_url,
            bad_sha=BAD_SHA,
            fix_sha=FIX_SHA,
            bad_commit_tickets=tickets,
        )
        == "leak_bad_commit_ticket"
    )


def test_build_blind_bug_report_scrubs_residual_artifacts() -> None:
    title = "Crash on ticket #44123 when contacting dev@example.com"
    body = (
        f"{CLEAN_DESC}\n"
        "Reproducer at https://example.org/repro/case1 and unrelated hash deadbeef1234.\n"
        "Also see #98765 and Fixes #12345."
    )
    scrubbed = build_blind_bug_report(title, body)
    assert "https://example.org" not in scrubbed
    assert "dev@example.com" not in scrubbed
    assert "#44123" not in scrubbed
    assert "#98765" not in scrubbed
    assert "deadbeef1234" not in scrubbed
    assert verify_scrubbed_report_clean(scrubbed, bad_sha=BAD_SHA, fix_sha=FIX_SHA) == []


def test_extract_issue_and_ticket_candidates_priority() -> None:
    curl_msg = (
        "urlapi: make zoneids work\n\nRegression from 04afd16076\nFixes #23658\nCloses #23664\n"
    )
    assert extract_curl_issue_candidates(curl_msg) == ["23658", "23664"]

    django_msg = "Refs #31317, Fixed #37519 -- Preserved deferred SQL.\nRegression in cd385e6b8c."
    assert extract_django_ticket_candidates(django_msg) == ["37519"]

    django_refs_only = "Refs #37500 -- Adjusted cache key.\nRegression in cd385e6b8c."
    assert extract_django_ticket_candidates(django_refs_only) == ["37500"]


def test_select_pilot_g1_balanced_and_hard_stratum_guarantee() -> None:
    pairs: list[tuple[PublicPairEntry, SealedAnswerEntry]] = []
    # 12 django pairs (2026 & 2025, 3 hard) and 6 curl pairs (2026-2023, 2 hard)
    django_specs = [
        (2026, 3),
        (2026, 20),
        (2026, 90),
        (2026, 120),
        (2025, 5),
        (2025, 18),
        (2025, 75),
        (2025, 9),
        (2025, 12),
        (2024, 4),
        (2024, 200),
        (2024, 15),
    ]
    for i, (yr, rank) in enumerate(django_specs, start=1):
        pid = f"django-{i:03d}"
        pub = PublicPairEntry(
            pair_id=pid,
            repo="django/django",
            repo_slug="django",
            year=yr,
            snapshot_ref="a" * 40,
            window_start_ref="b" * 40,
            rev_range=f"{'b' * 40}..{'a' * 40}",
            pathspecs=["django/"],
            snapshot_file_count=100,
            snapshot_est_tokens=2_000_000,
            commit_count=800,
            diffs_est_tokens=800_000,
            total_est_tokens=2_800_000,
            chars_per_token=3.55,
            max_commit_chars=35_000,
            pilot_g1=False,
            bug_report_scrubbed=CLEAN_DESC,
        )
        sealed = SealedAnswerEntry(
            pair_id=pid,
            repo="django/django",
            repo_slug="django",
            year=yr,
            issue_id=str(37000 + i),
            issue_source="django_trac",
            fix_sha=f"{i:040x}",
            fix_date=f"{yr}-05-01",
            bad_sha_real=f"{1000 + i:040x}",
            bad_doc_id="c00100",
            bad_commit_index_1based=100,
            commit_count=800,
            bm25_rank=rank,
            dense_rank=rank,
            rrf_rank=rank,
            bm25_score=1.0,
            dense_score=0.5,
            rrf_score=0.02,
            retrieval_stratum=classify_rank_stratum(rank),
            retrieval_backend="fastembed:BAAI/bge-small-en-v1.5",
            pilot_g1=False,
        )
        pairs.append((pub, sealed))

    curl_specs = [(2026, 80), (2025, 4), (2025, 25), (2024, 150), (2024, 12), (2023, 60)]
    for i, (yr, rank) in enumerate(curl_specs, start=1):
        pid = f"curl-{i:03d}"
        pub = PublicPairEntry(
            pair_id=pid,
            repo="curl/curl",
            repo_slug="curl",
            year=yr,
            snapshot_ref="c" * 40,
            window_start_ref="curl-8_15_0",
            rev_range=f"curl-8_15_0..{'c' * 40}",
            pathspecs=["lib/", "src/", "include/"],
            snapshot_file_count=50,
            snapshot_est_tokens=1_800_000,
            commit_count=200,
            diffs_est_tokens=300_000,
            total_est_tokens=2_100_000,
            chars_per_token=3.55,
            max_commit_chars=35_000,
            pilot_g1=False,
            bug_report_scrubbed=CLEAN_DESC,
        )
        sealed = SealedAnswerEntry(
            pair_id=pid,
            repo="curl/curl",
            repo_slug="curl",
            year=yr,
            issue_id=str(18000 + i),
            issue_source="github_issue",
            fix_sha=f"{2000 + i:040x}",
            fix_date=f"{yr}-06-01",
            bad_sha_real=f"{3000 + i:040x}",
            bad_doc_id="c00050",
            bad_commit_index_1based=50,
            commit_count=200,
            bm25_rank=rank,
            dense_rank=rank,
            rrf_rank=rank,
            bm25_score=1.0,
            dense_score=0.5,
            rrf_score=0.02,
            retrieval_stratum=classify_rank_stratum(rank),
            retrieval_backend="fastembed:BAAI/bge-small-en-v1.5",
            pilot_g1=False,
        )
        pairs.append((pub, sealed))

    pilot_ids = select_pilot_g1(pairs, django_count=8, curl_count=4, min_hard_stratum=4)
    assert len(pilot_ids) == 12
    chosen_sealed = [s for _, s in pairs if s.pair_id in pilot_ids]
    assert sum(1 for s in chosen_sealed if s.repo_slug == "django") == 8
    assert sum(1 for s in chosen_sealed if s.repo_slug == "curl") == 4
    assert sum(1 for s in chosen_sealed if s.rrf_rank > 50) >= 4
    # Deterministic on repeated calls
    assert select_pilot_g1(pairs) == pilot_ids


def test_verify_manifest_public_safe_catches_leaked_sha() -> None:
    pub = PublicPairEntry(
        pair_id="curl-001",
        repo="curl/curl",
        repo_slug="curl",
        year=2026,
        snapshot_ref="c" * 40,
        window_start_ref="curl-8_20_0",
        rev_range=f"curl-8_20_0..{'c' * 40}",
        pathspecs=["lib/"],
        snapshot_file_count=10,
        snapshot_est_tokens=1000,
        commit_count=10,
        diffs_est_tokens=500,
        total_est_tokens=1500,
        chars_per_token=3.55,
        max_commit_chars=35_000,
        pilot_g1=True,
        bug_report_scrubbed=f"Clean report mentioning {BAD_SHA[:7]} accidentally.",
    )
    sealed = SealedAnswerEntry(
        pair_id="curl-001",
        repo="curl/curl",
        repo_slug="curl",
        year=2026,
        issue_id="23658",
        issue_source="github_issue",
        fix_sha=FIX_SHA,
        fix_date="2026-10-29",
        bad_sha_real=BAD_SHA,
        bad_doc_id="c00005",
        bad_commit_index_1based=5,
        commit_count=10,
        bm25_rank=2,
        dense_rank=3,
        rrf_rank=2,
        bm25_score=1.0,
        dense_score=0.5,
        rrf_score=0.03,
        retrieval_stratum="<=10",
        retrieval_backend="fastembed:BAAI/bge-small-en-v1.5",
        pilot_g1=True,
    )
    with pytest.raises(AssertionError, match="bad_sha leaked"):
        verify_manifest_public_safe([pub], [sealed])


def test_reconstruct_pair_corpus_and_compute_retrieval_ranks(tmp_path: Path) -> None:
    repo = tmp_path / "mini_repo"
    repo.mkdir()
    subprocess.run(["git", "-C", str(repo), "init", "-b", "main"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "dev@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Dev"], check=True)

    (repo / "lib").mkdir()
    (repo / "lib" / "url.c").write_text("int parse_zone(void) { return 0; }\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "init"], check=True)
    base_sha = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()

    (repo / "lib" / "url.c").write_text(
        "int parse_zone(const char *z) { return z[0] == '2' ? 1 : 0; }\n", encoding="utf-8"
    )
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "urlapi: tweak zoneid"], check=True)

    (repo / "lib" / "misc.c").write_text("int helper(void) { return 42; }\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "misc helper"], check=True)
    snap_sha = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()

    entry = {
        "snapshot_ref": snap_sha,
        "rev_range": f"{base_sha}..{snap_sha}",
        "pathspecs": ["lib/"],
        "max_commit_chars": 35_000,
    }
    snap_docs, commit_docs = reconstruct_pair_corpus(entry, repo)
    assert len(snap_docs) == 2
    assert [d.doc_id for d in commit_docs] == ["c00001", "c00002"]

    ranks = compute_retrieval_ranks(
        commit_docs,
        "parse_zone urlapi zoneid fails on 25",
        "c00001",
        embedder=TfidfDenseBackend(dims=256),
    )
    assert ranks["rrf_rank"] == 1
    assert ranks["retrieval_stratum"] == "<=10"


def test_build_blind_bug_report_strips_cve_attribution_solution_and_metadata() -> None:
    assert MAX_TOTAL_TOKENS == 3_750_000

    title = (
        "Malformed Accept header crashes HttpRequest.accepts() (HTTP 500) since CVE-2026-84429 fix"
    )
    body = (
        "Since the CVE-2026-84429 fix (5.2.18 / 6.0.9), which made `parse_header_parameters()` "
        "use `email.message.Message`, short Accept headers raise `ValueError`.\n\n"
        " * 6.1.3: 500\n"
        " * 6.1.1: 204\n\n"
        "The CVE fix widened what triggers it.\n\n"
        "A possible fix is to skip invalid media ranges. I have a patch and can open a PR.\n\n"
        "Related but distinct: #37445.\n\n"
        "Reported by Alice Example\n"
        "AI disclosure: Tool X was used.\n\n"
        "== Proposed solution\n\n"
        "Change foo() to return [] instead.\n"
    )
    cleaned = build_blind_bug_report(title, body)
    assert "CVE-2026-84429" not in cleaned
    assert "parse_header_parameters" not in cleaned
    assert "possible fix" not in cleaned.lower()
    assert "open a pr" not in cleaned.lower()
    assert "Proposed solution" not in cleaned
    assert "Alice Example" not in cleaned
    assert "AI disclosure" not in cleaned
    assert "6.1.3: 500" in cleaned
    assert "6.1.1: 204" in cleaned
    assert (
        "short Accept headers raise `ValueError`." in cleaned
        or "Short Accept headers raise `ValueError`." in cleaned
    )
    assert verify_scrubbed_report_clean(cleaned, bad_sha=BAD_SHA, fix_sha=FIX_SHA) == []


def test_build_blind_bug_report_strips_diff_headers_and_conjecture_and_keeps_assertions() -> None:
    title = "bulk_update() mishandles JSONField None"
    body = (
        "Failing test:\n"
        "{{{#!diff\n"
        "diff --git a/tests/queries/test_bulk_update.py b/tests/queries/test_bulk_update.py\n"
        "index 765fa934ca..2d24a74a60 100644\n"
        "--- a/tests/queries/test_bulk_update.py\n"
        "+++ b/tests/queries/test_bulk_update.py\n"
        "@@ -300,6 +300,10 @@ class BulkUpdateTests(TestCase):\n"
        "     def surrounding_context(self):\n"
        "         pass\n"
        "+    def test_json_field_none(self):\n"
        "+        self.assertSequenceEqual(qs, [obj])\n"
        "}}}\n\n"
        "The same query worked in Django 6.0. The problem might be related to #37466.\n"
        "Maybe broken by "
        "https://github.com/curl/curl/commit/4d025fd9120603dfbb3a9bd40747d954de9e9147 ?\n\n"
        "### curl/libcurl version\n\n"
        "curl 8.16.0 (aarch64)\n"
        "Release-Date: 2025-09-10\n\n"
        "### operating system\n\n"
        "Linux 0219521c82a8 6.10.14-linuxkit\n"
    )
    cleaned = build_blind_bug_report(title, body)
    assert "diff --git" not in cleaned
    assert "test_bulk_update.py" not in cleaned
    assert "@@ -300" not in cleaned
    assert "surrounding_context" not in cleaned
    assert "def test_json_field_none(self):" in cleaned
    assert "self.assertSequenceEqual(qs, [obj])" in cleaned
    assert "worked in Django 6.0" in cleaned
    assert "might be related" not in cleaned
    assert "Maybe broken by" not in cleaned
    assert "Release-Date" not in cleaned
    assert "2025-09-10" not in cleaned
    assert "linuxkit" not in cleaned
    assert "curl 8.16.0" in cleaned


def test_verify_scrubbed_report_clean_catches_cve_and_unique_target_refs() -> None:
    # Residual CVE and GHSA are rejected
    viols = verify_scrubbed_report_clean(
        "Crash after CVE-2025-26699 and GHSA-abcd-1234-ef56",
        bad_sha=BAD_SHA,
        fix_sha=FIX_SHA,
    )
    assert "residual_cve" in viols
    assert "residual_ghsa" in viols

    # python@3.11 is NOT rejected as an email
    assert (
        verify_scrubbed_report_clean(
            'File "/opt/homebrew/Cellar/python@3.11/3.11.6_1/lib/app.py", line 10',
            bad_sha=BAD_SHA,
            fix_sha=FIX_SHA,
        )
        == []
    )

    # Unique non-code reference token matching ONLY bad_doc_id in window is rejected
    docs = [
        CorpusDocument(
            doc_id="c00001",
            kind="commit",
            title="unrelated commit",
            content="COMMIT c00001 | 2025-01-01 | unrelated\nSee RFC 9110.",
        ),
        CorpusDocument(
            doc_id="c00002",
            kind="commit",
            title="fix CWE-999 handling",
            content="COMMIT c00002 | 2025-02-01 | fix CWE-999 handling\nSee RFC 9110.",
        ),
    ]
    unique_viols = verify_scrubbed_report_clean(
        "Parser fails on CWE-999 input under RFC 9110.",
        bad_sha=BAD_SHA,
        fix_sha=FIX_SHA,
        window_commit_docs=docs,
        bad_doc_id="c00002",
    )
    assert unique_viols == ["unique_target_ref:CWE-999"]

    # Non-unique token (RFC 9110 matches both c00001 and c00002) is allowed
    shared_viols = verify_scrubbed_report_clean(
        "Parser fails on input under RFC 9110.",
        bad_sha=BAD_SHA,
        fix_sha=FIX_SHA,
        window_commit_docs=docs,
        bad_doc_id="c00002",
    )
    assert shared_viols == []
