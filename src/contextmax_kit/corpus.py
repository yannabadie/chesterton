"""Uniform corpus loaders for Git commit histories and file-based code archives."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "dist",
    "build",
}

DEFAULT_SKIP_SUFFIXES = {
    ".lock",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".ico",
    ".pdf",
    ".zip",
    ".tar",
    ".gz",
    ".whl",
    ".so",
    ".dylib",
    ".pyc",
    ".min.js",
    ".map",
}


def estimate_tokens(text: str, chars_per_token: float = 3.5) -> int:
    """Fast conservative token estimate for code and diffs."""
    if not text:
        return 0
    return max(1, int(len(text) / chars_per_token))


@dataclass(frozen=True)
class CorpusDocument:
    """Single unit of a code archive or Git history."""

    doc_id: str
    kind: str  # "commit" | "file"
    title: str
    content: str
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def estimated_tokens(self) -> int:
        return estimate_tokens(self.content)


def load_git_history(
    repo_path: str | Path,
    *,
    rev_range: str = "HEAD",
    pathspecs: list[str] | None = None,
    max_tokens: int | None = None,
    max_commit_chars: int = 40_000,
    anonymize: bool = False,
) -> list[CorpusDocument]:
    """Extract chronological Git commits with patches up to an optional token budget.

    Commits are returned oldest-first (chronological order) so prefix caching stays
    stable as newer commits or PR diffs are appended at the end.
    """
    repo = Path(repo_path)
    marker = "===COMMIT_BOUNDARY_9F3A==="
    cmd = [
        "git",
        "-C",
        str(repo),
        "log",
        "--no-color",
        "--stat",
        "-p",
        f"--format={marker}%nSHA:%H%nDATE:%cs%nSUBJECT:%s%nBODY:%b",
        rev_range,
    ]
    if pathspecs:
        cmd.append("--")
        cmd.extend(pathspecs)

    raw = subprocess.check_output(cmd, text=True, errors="replace")
    raw_entries = [part.strip() for part in raw.split(marker) if part.strip()]

    # git log returns newest-first; take most recent commits fitting budget, then reverse
    selected_raw: list[tuple[str, str, str, str]] = []
    used_tokens = 0
    for entry in raw_entries:
        lines = entry.splitlines()
        sha = ""
        date = ""
        subject = ""
        body_start = 0
        for idx, line in enumerate(lines):
            if line.startswith("SHA:"):
                sha = line[4:].strip()
            elif line.startswith("DATE:"):
                date = line[5:].strip()
            elif line.startswith("SUBJECT:"):
                subject = line[8:].strip()
            elif line.startswith("BODY:"):
                body_start = idx
                break
        body = "\n".join(lines[body_start:])
        if len(body) > max_commit_chars:
            body = body[:max_commit_chars] + "\n... [commit diff truncated for budget]"

        text = f"COMMIT {sha[:12]} | {date} | {subject}\n{body}"
        toks = estimate_tokens(text)
        if max_tokens is not None and used_tokens + toks > max_tokens:
            if selected_raw:
                break
            # Single commit exceeds budget: clip it to fit
            allowed_chars = max(500, int(max_tokens * 3.5))
            text = text[:allowed_chars]
            toks = estimate_tokens(text)
        selected_raw.append((sha, date, subject, text))
        used_tokens += toks

    # Chronological order (oldest -> newest) for stable prefix caching
    selected_raw.reverse()
    docs: list[CorpusDocument] = []
    for idx, (sha, date, subject, text) in enumerate(selected_raw, start=1):
        doc_id = f"c{idx:05d}" if anonymize else sha[:12]
        content = text.replace(sha, doc_id).replace(sha[:12], doc_id) if anonymize and sha else text
        docs.append(
            CorpusDocument(
                doc_id=doc_id,
                kind="commit",
                title=subject,
                content=content,
                metadata={"date": date, "orig_sha": "" if anonymize else sha},
            )
        )
    return docs


def load_code_archive(
    root_path: str | Path,
    *,
    extensions: set[str] | None = None,
    max_tokens: int | None = None,
    max_file_bytes: int = 250_000,
) -> list[CorpusDocument]:
    """Load source files from a directory deterministically up to a token budget."""
    root = Path(root_path)
    docs: list[CorpusDocument] = []
    used_tokens = 0

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if any(part in DEFAULT_SKIP_DIRS for part in rel.parts):
            continue
        if any(str(rel).endswith(suf) for suf in DEFAULT_SKIP_SUFFIXES):
            continue
        if extensions is not None and path.suffix not in extensions:
            continue
        try:
            if path.stat().st_size > max_file_bytes:
                continue
            raw_text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if "\x00" in raw_text:
            continue

        content = f"=== FILE: {rel.as_posix()} ===\n{raw_text}"
        toks = estimate_tokens(content)
        if max_tokens is not None and used_tokens + toks > max_tokens:
            break
        docs.append(
            CorpusDocument(
                doc_id=rel.as_posix(),
                kind="file",
                title=rel.as_posix(),
                content=content,
                metadata={"path": rel.as_posix()},
            )
        )
        used_tokens += toks

    return docs


def render_corpus_text(docs: list[CorpusDocument]) -> str:
    """Render a list of documents into a single deterministic prompt block."""
    return "\n\n".join(doc.content for doc in docs)
