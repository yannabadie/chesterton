"""Mechanical 2-build Git regression verifier using isolated temporary worktrees."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_VERIFY_TIMEOUT_S = 120.0
MAX_LOG_CHARS = 20_000


@dataclass(frozen=True)
class VerificationVerdict:
    suspect_sha: str
    parent_sha: str
    sha_exists: bool
    parent_passed: bool
    suspect_failed: bool
    proven_regression: bool
    builds_run: int
    parent_exit_code: int | None = None
    suspect_exit_code: int | None = None
    parent_log: str = ""
    suspect_log: str = ""
    duration_s: float = 0.0
    test_patch_applied: bool = False
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "suspect_sha": self.suspect_sha,
            "parent_sha": self.parent_sha,
            "sha_exists": self.sha_exists,
            "parent_passed": self.parent_passed,
            "suspect_failed": self.suspect_failed,
            "proven_regression": self.proven_regression,
            "builds_run": self.builds_run,
            "parent_exit_code": self.parent_exit_code,
            "suspect_exit_code": self.suspect_exit_code,
            "parent_log": self.parent_log,
            "suspect_log": self.suspect_log,
            "duration_s": round(self.duration_s, 4),
            "test_patch_applied": self.test_patch_applied,
            "error": self.error,
        }


def _git_rev_parse(repo_path: Path, ref: str) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_path), "rev-parse", "--verify", f"{ref}^{{commit}}"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return out.strip() or None
    except (subprocess.CalledProcessError, OSError):
        return None


def _is_test_path(rel_path: str) -> bool:
    parts = [p.lower() for p in Path(rel_path).parts]
    name = parts[-1] if parts else ""
    if any(p in {"test", "tests", "testing", "__tests__"} for p in parts[:-1]):
        return True
    return (
        name.startswith("test_")
        or name.endswith("_test.py")
        or name.endswith("_test.go")
        or name.endswith("_test.rs")
        or name.endswith(".spec.ts")
        or name.endswith(".test.ts")
        or name.endswith(".spec.js")
        or name.endswith(".test.js")
        or name == "tests.py"
    )


def extract_test_patch_from_fix(
    repo_path: str | Path,
    fix_sha: str,
    *,
    test_paths: list[str] | None = None,
) -> str:
    """Extract only the test-file diff introduced by `fix_sha`."""
    repo = Path(repo_path)
    if test_paths is None:
        changed = subprocess.check_output(
            [
                "git",
                "-C",
                str(repo),
                "diff",
                "--name-only",
                f"{fix_sha}~1",
                fix_sha,
            ],
            text=True,
            errors="replace",
        ).splitlines()
        test_paths = [p.strip() for p in changed if p.strip() and _is_test_path(p.strip())]

    if not test_paths:
        return ""

    cmd = ["git", "-C", str(repo), "diff", f"{fix_sha}~1", fix_sha, "--", *test_paths]
    return subprocess.check_output(cmd, text=True, errors="replace")


def _offline_env(extra_env: dict[str, str] | None = None) -> dict[str, str]:
    """Return a clean environment with outbound network proxies blocked."""
    env = dict(os.environ)
    env.update(
        {
            "HTTP_PROXY": "http://127.0.0.1:1",
            "HTTPS_PROXY": "http://127.0.0.1:1",
            "ALL_PROXY": "http://127.0.0.1:1",
            "http_proxy": "http://127.0.0.1:1",
            "https_proxy": "http://127.0.0.1:1",
            "all_proxy": "http://127.0.0.1:1",
            "NO_PROXY": "",
            "no_proxy": "",
            "PIP_NO_INDEX": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "CHESTERTON_NO_NETWORK": "1",
        }
    )
    if extra_env:
        env.update(extra_env)
    return env


def _truncate_log(text: str, limit: int = MAX_LOG_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "\n... [log truncated]"


def _run_test_in_worktree(
    worktree_dir: Path,
    test_cmd: str,
    *,
    timeout_s: float,
    env: dict[str, str],
) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            test_cmd,
            shell=True,
            cwd=str(worktree_dir),
            env=env,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout_s,
        )
        combined = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
        return proc.returncode, _truncate_log(combined.strip())
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else ""
        err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else ""
        return 124, _truncate_log(f"[TIMEOUT after {timeout_s}s]\n{out}\n{err}".strip())


def _apply_patch(worktree_dir: Path, patch_text: str) -> tuple[bool, str]:
    proc = subprocess.run(
        ["git", "-C", str(worktree_dir), "apply", "--whitespace=nowarn", "-"],
        input=patch_text,
        capture_output=True,
        text=True,
        errors="replace",
    )
    if proc.returncode == 0:
        return True, ""
    return False, (proc.stderr or proc.stdout or "git apply failed").strip()


def verify_regression_commit(
    repo_path: str | Path,
    suspect_sha: str,
    test_cmd: str,
    *,
    fix_sha: str | None = None,
    test_patch: str | None = None,
    test_paths: list[str] | None = None,
    timeout_s: float = DEFAULT_VERIFY_TIMEOUT_S,
    extra_env: dict[str, str] | None = None,
) -> VerificationVerdict:
    """Mechanically verify whether `suspect_sha` introduces a regression in 2 isolated builds.

    Checks out `suspect_sha~1` and `suspect_sha` into temporary `/tmp` worktrees,
    optionally applies a test patch extracted from `fix_sha`, runs `test_cmd` with
    outbound network blocked and a hard timeout, and always cleans up both worktrees.
    """
    t0 = time.perf_counter()
    repo = Path(repo_path).resolve()

    resolved_suspect = _git_rev_parse(repo, suspect_sha)
    resolved_parent = _git_rev_parse(repo, f"{suspect_sha}~1") if resolved_suspect else None
    if not resolved_suspect or not resolved_parent:
        return VerificationVerdict(
            suspect_sha=suspect_sha,
            parent_sha=resolved_parent or "",
            sha_exists=False,
            parent_passed=False,
            suspect_failed=False,
            proven_regression=False,
            builds_run=0,
            duration_s=time.perf_counter() - t0,
            error=f"Commit or parent not found in repo: {suspect_sha}",
        )

    patch_to_apply = test_patch
    if patch_to_apply is None and fix_sha:
        try:
            patch_to_apply = extract_test_patch_from_fix(repo, fix_sha, test_paths=test_paths)
        except (subprocess.CalledProcessError, OSError) as exc:
            return VerificationVerdict(
                suspect_sha=resolved_suspect,
                parent_sha=resolved_parent,
                sha_exists=True,
                parent_passed=False,
                suspect_failed=False,
                proven_regression=False,
                builds_run=0,
                duration_s=time.perf_counter() - t0,
                error=f"Failed to extract test patch from {fix_sha}: {exc}",
            )

    tmp_root = Path(tempfile.mkdtemp(prefix="chesterton-verify-", dir="/tmp"))
    wt_parent = tmp_root / "parent"
    wt_suspect = tmp_root / "suspect"
    created_worktrees: list[Path] = []
    env = _offline_env(extra_env)

    try:
        for wt_dir, ref in ((wt_parent, resolved_parent), (wt_suspect, resolved_suspect)):
            subprocess.run(
                ["git", "-C", str(repo), "worktree", "add", "--detach", str(wt_dir), ref],
                check=True,
                capture_output=True,
                text=True,
            )
            created_worktrees.append(wt_dir)

        patch_applied = False
        if patch_to_apply and patch_to_apply.strip():
            for label, wt_dir in (("parent", wt_parent), ("suspect", wt_suspect)):
                ok, err = _apply_patch(wt_dir, patch_to_apply)
                if not ok:
                    return VerificationVerdict(
                        suspect_sha=resolved_suspect,
                        parent_sha=resolved_parent,
                        sha_exists=True,
                        parent_passed=False,
                        suspect_failed=False,
                        proven_regression=False,
                        builds_run=0,
                        duration_s=time.perf_counter() - t0,
                        test_patch_applied=False,
                        error=f"Failed to apply test patch on {label} worktree: {err}",
                    )
            patch_applied = True

        parent_code, parent_log = _run_test_in_worktree(
            wt_parent, test_cmd, timeout_s=timeout_s, env=env
        )
        suspect_code, suspect_log = _run_test_in_worktree(
            wt_suspect, test_cmd, timeout_s=timeout_s, env=env
        )

        parent_passed = parent_code == 0
        suspect_failed = suspect_code != 0
        return VerificationVerdict(
            suspect_sha=resolved_suspect,
            parent_sha=resolved_parent,
            sha_exists=True,
            parent_passed=parent_passed,
            suspect_failed=suspect_failed,
            proven_regression=parent_passed and suspect_failed,
            builds_run=2,
            parent_exit_code=parent_code,
            suspect_exit_code=suspect_code,
            parent_log=parent_log,
            suspect_log=suspect_log,
            duration_s=time.perf_counter() - t0,
            test_patch_applied=patch_applied,
            error=None,
        )
    except (subprocess.CalledProcessError, OSError) as exc:
        return VerificationVerdict(
            suspect_sha=resolved_suspect,
            parent_sha=resolved_parent,
            sha_exists=True,
            parent_passed=False,
            suspect_failed=False,
            proven_regression=False,
            builds_run=0,
            duration_s=time.perf_counter() - t0,
            error=str(exc),
        )
    finally:
        for wt_dir in created_worktrees:
            subprocess.run(
                ["git", "-C", str(repo), "worktree", "remove", "--force", str(wt_dir)],
                capture_output=True,
                text=True,
            )
        shutil.rmtree(tmp_root, ignore_errors=True)
        subprocess.run(
            ["git", "-C", str(repo), "worktree", "prune"],
            capture_output=True,
            text=True,
        )
