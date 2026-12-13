"""Unit tests for Git history loader, code archive loader, and clean-room hygiene."""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

import pytest

from chesterton.corpus import (
    CHARS_PER_TOKEN,
    estimate_tokens,
    load_code_archive,
    load_git_history,
    load_snapshot_at_ref,
    render_corpus_text,
    scrub_code_comments,
    scrub_leakage,
)


def _init_repo(repo: Path) -> None:
    repo.mkdir()
    subprocess.run(["git", "-C", str(repo), "init", "-b", "main"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "dev@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Dev"], check=True)


def test_estimate_tokens_uses_unified_chars_per_token() -> None:
    assert CHARS_PER_TOKEN == pytest.approx(3.55)
    sample = "x" * 3550
    assert estimate_tokens(sample) == 1000
    assert estimate_tokens(sample, chars_per_token=CHARS_PER_TOKEN) == 1000


def test_scrub_leakage_redacts_cve_ghsa_and_preserves_python_at_version() -> None:
    text = (
        "Fixed CVE-2026-84429 and GHSA-abcd-1234-ef56 reported by dev@example.com.\n"
        "Traceback path: /opt/homebrew/Cellar/python@3.11/3.11.6_1/lib/python3.11/app.py\n"
        "Also see a.b+c@sub.domain.co.uk and commit deadbeef1234."
    )
    cleaned = scrub_leakage(text)
    assert "CVE-2026-84429" not in cleaned
    assert "GHSA-abcd-1234-ef56" not in cleaned
    assert "[ref]" in cleaned
    assert "dev@example.com" not in cleaned
    assert "a.b+c@sub.domain.co.uk" not in cleaned
    assert "deadbeef1234" not in cleaned
    assert "python@3.11" in cleaned


def test_scrub_code_comments_only_mutates_comments() -> None:
    code = (
        'const char *msg = "keep CVE-2026-11111 in string";\n'
        "#include <stdio.h>\n"
        "/* multi-line note:\n"
        "   Due to CVE-2010-4180 and GHSA-1234-abcd-5678\n"
        "   we keep this check. */\n"
        "int x = 1; // Regression in deadbeef1234\n"
        'y = "# CVE-2025-99999 not a comment"  # actual CVE-2025-26699 note\n'
        "+ * continuation CVE-2024-24680 inside diff hunk\n"
    )
    scrubbed = scrub_code_comments(code)
    assert "keep CVE-2026-11111 in string" in scrubbed
    assert "#include <stdio.h>" in scrubbed
    assert "CVE-2010-4180" not in scrubbed
    assert "GHSA-1234-abcd-5678" not in scrubbed
    assert "deadbeef1234" not in scrubbed
    assert "[redacted-backref]" in scrubbed
    assert '"# CVE-2025-99999 not a comment"' in scrubbed
    assert "CVE-2025-26699" not in scrubbed
    assert "CVE-2024-24680" not in scrubbed


def test_load_git_history_chronological_anonymize_and_scrubbed_title(tmp_path: Path) -> None:
    repo = tmp_path / "demo_repo"
    _init_repo(repo)

    (repo / "app.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "app.py"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "init"], check=True)

    (repo / "app.py").write_text(
        "def f():\n    # Mitigate CVE-2026-84429\n    return 2\n", encoding="utf-8"
    )
    subprocess.run(["git", "-C", str(repo), "add", "app.py"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "commit",
            "-m",
            "Fixed #37538 -- Mitigate CVE-2026-84429 from deadbeef12",
        ],
        check=True,
    )

    docs = load_git_history(repo, anonymize=True, scrub_messages=True)
    assert [d.doc_id for d in docs] == ["c00001", "c00002"]
    assert docs[0].title == "init"
    # Line 251 fix: doc.title must be scrubbed, never raw subject
    assert "CVE-2026-84429" not in docs[1].title
    assert "#37538" not in docs[1].title
    assert "deadbeef12" not in docs[1].title
    assert "[ref]" in docs[1].title
    # Diff comment must also be scrubbed
    assert "CVE-2026-84429" not in docs[1].content
    assert "return 2" in render_corpus_text(docs)


def test_load_snapshot_at_ref_scrubs_comments_and_logs_skipped(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    repo = tmp_path / "snap_repo"
    _init_repo(repo)

    (repo / "a.py").write_text("# Fix CVE-2025-26699\nx = 1\n", encoding="utf-8")
    (repo / "b.py").write_text("y = '" + ("z" * 4000) + "'\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "add files"], check=True)

    skipped: list[str] = []
    with caplog.at_level(logging.WARNING):
        docs = load_snapshot_at_ref(
            repo,
            "HEAD",
            max_tokens=200,
            scrub_comments=True,
            skipped_paths=skipped,
        )

    assert [d.doc_id for d in docs] == ["snap:a.py"]
    assert "CVE-2025-26699" not in docs[0].content
    assert "[ref]" in docs[0].content
    assert skipped == ["b.py"]
    assert "b.py" in caplog.text


def test_load_code_archive_skips_binaries_and_respects_budget(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("y = 2\n", encoding="utf-8")
    (tmp_path / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00")

    docs = load_code_archive(tmp_path, extensions={".py"})
    assert [d.doc_id for d in docs] == ["a.py", "b.py"]
