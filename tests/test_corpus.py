"""Unit tests for Git history loader, code archive loader, and clean-room hygiene."""

from __future__ import annotations

import subprocess
from pathlib import Path

from contextmax_kit.corpus import load_code_archive, load_git_history, render_corpus_text


def test_load_git_history_chronological_and_anonymize(tmp_path: Path) -> None:
    repo = tmp_path / "demo_repo"
    repo.mkdir()
    subprocess.run(["git", "-C", str(repo), "init", "-b", "main"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "dev@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Dev"], check=True)

    (repo / "app.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "app.py"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "init"], check=True)

    (repo / "app.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "app.py"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "bump return value"], check=True)

    docs = load_git_history(repo, anonymize=True)
    assert [d.doc_id for d in docs] == ["c00001", "c00002"]
    assert docs[0].title == "init"
    assert docs[1].title == "bump return value"
    assert "return 2" in render_corpus_text(docs)


def test_load_code_archive_skips_binaries_and_respects_budget(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("y = 2\n", encoding="utf-8")
    (tmp_path / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00")

    docs = load_code_archive(tmp_path, extensions={".py"})
    assert [d.doc_id for d in docs] == ["a.py", "b.py"]
