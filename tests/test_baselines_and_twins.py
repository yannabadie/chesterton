"""Thorough mocked unit tests for baselines, verifier, twin-archive, review, runner, and CLI."""

from __future__ import annotations

import datetime as dt
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from chesterton import savant_client
from chesterton.baselines import (
    BLAME_SCHEMA,
    build_arm_b_context,
    extract_bug_report_hints,
    parse_blame_response,
    run_arm_commits_only,
    run_arm_full_context,
    run_arm_git_follow_hybrid_128k,
    run_arm_head_only,
    run_arm_iterative_128k,
)
from chesterton.cli import main as cli_main
from chesterton.corpus import CorpusDocument, load_git_history, load_snapshot_at_ref
from chesterton.retrieval import TfidfDenseBackend
from chesterton.review import parse_review_response, run_consultative_review
from chesterton.runner import replay_scores, run_benchmark
from chesterton.savant_client import (
    FREE_PREVIEW_CUTOFF_UTC,
    PaidCallBlockedError,
    SavantClient,
    SavantConfig,
    _enforce_free_window_guard,
)
from chesterton.twins import (
    TwinIdentityViolationError,
    TwinPreconditionError,
    build_twin_archive,
    run_twin_archive_abba,
)
from chesterton.verifier import verify_regression_commit


def _make_stream_events(
    content: str,
    *,
    prompt_tokens: int = 100_000,
    cached_tokens: int = 80_000,
    completion_tokens: int = 120,
    reasoning_tokens: int = 60,
    resp_id: str = "chatcmpl-test",
) -> list[Any]:
    return [
        SimpleNamespace(
            id=resp_id,
            usage=None,
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    delta=SimpleNamespace(reasoning="step", content=content),
                )
            ],
        ),
        SimpleNamespace(
            id=resp_id,
            usage=SimpleNamespace(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                prompt_tokens_details=SimpleNamespace(cached_tokens=cached_tokens),
                completion_tokens_details=SimpleNamespace(reasoning_tokens=reasoning_tokens),
            ),
            choices=[],
        ),
    ]


class _ScriptedCompletions:
    """Mock OpenAI chat.completions supporting both streaming and non-streaming tool loops."""

    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if not self._responses:
            raise AssertionError("Unexpected extra OpenAI call in mock.")
        item = self._responses.pop(0)
        if callable(item):
            item = item(kwargs)
        if kwargs.get("stream"):
            return iter(item)
        return item


class _ScriptedOpenAI:
    def __init__(self, responses: list[Any]) -> None:
        self.completions = _ScriptedCompletions(responses)
        self.chat = SimpleNamespace(completions=self.completions)

    @property
    def calls(self) -> list[dict[str, Any]]:
        return self.completions.calls


def _mock_client(responses: list[Any]) -> tuple[SavantClient, _ScriptedOpenAI]:
    fake = _ScriptedOpenAI(responses)
    client = SavantClient(
        SavantConfig(api_key="test-key", big_call_lock=None),
        openai_client=fake,  # type: ignore[arg-type]
    )
    return client, fake


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def _init_git_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "dev@example.com")
    _git(repo, "config", "user.name", "Dev")


# ---------------------------------------------------------------------------
# 1. JSON parser & schema validation
# ---------------------------------------------------------------------------


def test_parse_blame_response_handles_fences_prose_and_validation() -> None:
    raw = (
        "Here is my analysis after inspecting the commit log:\n"
        "```json\n"
        "{\n"
        '  "status": "found",\n'
        '  "suspects": [\n'
        '    {"commit_id": "c00999", "confidence": 0.99, "cited_file": "x.py", '
        '"cited_excerpt": "bad", "causal_chain": "hallucinated"},\n'
        '    {"commit_id": "c00002", "confidence": 1.4, "cited_file": "pkg/core.py", '
        '"cited_excerpt": "- return x + 1\\n+ return x - 1", "causal_chain": "sign flip"},\n'
        '    {"commit_id": "c00002", "confidence": 0.5, "cited_file": "dup.py", '
        '"cited_excerpt": "dup", "causal_chain": "duplicate"},\n'
        '    {"commit_id": "c00001", "confidence": -0.2, "cited_file": "pkg/core.py", '
        '"cited_excerpt": "init", "causal_chain": "baseline"}\n'
        "  ]\n"
        "}\n"
        "```\n"
        "End of report."
    )
    pred = parse_blame_response(raw, allowed_commit_ids={"c00001", "c00002", "c00003"})
    assert pred.status == "found"
    assert pred.parse_error is None
    assert pred.dropped_commit_ids == ["c00999"]
    assert [s.commit_id for s in pred.suspects] == ["c00002", "c00001"]
    assert pred.suspects[0].confidence == 1.0
    assert pred.suspects[1].confidence == 0.0
    assert pred.top_commit_id == "c00002"
    assert pred.rank_of("c00002") == 1
    assert pred.rank_of("c00001") == 2
    assert pred.rank_of("c00003") is None


def test_parse_blame_response_out_of_window_and_invalid_json() -> None:
    ow = parse_blame_response('{"status": "out_of_window", "suspects": []}')
    assert ow.status == "out_of_window"
    assert ow.suspects == []
    assert ow.top_commit_id is None

    bad = parse_blame_response("not json at all")
    assert bad.status == "out_of_window"
    assert bad.parse_error is not None


# ---------------------------------------------------------------------------
# 2. Arm A, Arm A', Arm HEAD
# ---------------------------------------------------------------------------


def test_arms_a_aprime_and_head_prompt_construction() -> None:
    commits = [
        CorpusDocument("c00001", "commit", "init", "COMMIT c00001 | 2025-01-01 | init\n+x=1"),
        CorpusDocument(
            "c00002", "commit", "break", "COMMIT c00002 | 2025-01-02 | break\n-x=1\n+x=0"
        ),
    ]
    snaps = [
        CorpusDocument(
            "snap:pkg/calc.py",
            "file",
            "pkg/calc.py",
            "=== SNAPSHOT FILE: pkg/calc.py ===\nx = 0\n",
            metadata={"path": "pkg/calc.py"},
        )
    ]
    found_json = json.dumps(
        {
            "status": "found",
            "suspects": [
                {
                    "commit_id": "c00002",
                    "confidence": 0.92,
                    "cited_file": "pkg/calc.py",
                    "cited_excerpt": "+x=0",
                    "causal_chain": "Zeroes x",
                }
            ],
        }
    )
    ow_json = json.dumps({"status": "out_of_window", "suspects": []})
    client, fake = _mock_client(
        [
            _make_stream_events(found_json),
            _make_stream_events(found_json),
            _make_stream_events(ow_json),
        ]
    )

    res_a = run_arm_full_context(
        client,
        bug_report="pkg/calc.py returns 0",
        commit_docs=commits,
        snapshot_docs=snaps,
        cache_key="k-a",
        target_doc_id="c00002",
    )
    res_ap = run_arm_commits_only(
        client,
        bug_report="pkg/calc.py returns 0",
        commit_docs=commits,
        cache_key="k-ap",
        target_doc_id="c00002",
    )
    res_head = run_arm_head_only(
        client,
        bug_report="pkg/calc.py returns 0",
        snapshot_docs=snaps,
        cache_key="k-h",
    )

    assert res_a.arm == "A"
    assert res_a.prediction.top_commit_id == "c00002"
    assert res_a.bad_in_retrieved_context is True
    assert "CODEBASE SNAPSHOT" in fake.calls[0]["messages"][1]["content"]
    assert fake.calls[0]["response_format"] == BLAME_SCHEMA
    assert "max_tokens" not in fake.calls[0]

    assert res_ap.arm == "A_prime"
    assert "CODEBASE SNAPSHOT" not in fake.calls[1]["messages"][1]["content"]

    assert res_head.arm == "HEAD"
    assert "COMMIT c00002" not in fake.calls[2]["messages"][1]["content"]
    assert "pkg/calc.py" in fake.calls[2]["messages"][1]["content"]


# ---------------------------------------------------------------------------
# 3. Arm B: real git log --follow across rename + hybrid retrieval
# ---------------------------------------------------------------------------


def test_arm_b_git_log_follow_tracks_rename_and_hybrid_fills_budget(tmp_path: Path) -> None:
    repo = tmp_path / "follow_repo"
    _init_git_repo(repo)
    (repo / "pkg").mkdir()
    (repo / "pkg" / "legacy_auth.py").write_text("def check_token(t):\n    return bool(t)\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial legacy auth")

    # Regression introduced BEFORE rename
    (repo / "pkg" / "legacy_auth.py").write_text("def check_token(t):\n    return len(t) > 999\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "tighten length threshold")

    # Rename file
    _git(repo, "mv", "pkg/legacy_auth.py", "pkg/session_guard.py")
    _git(repo, "commit", "-m", "rename auth module to session_guard")

    # Unrelated noise commits
    for idx in range(5):
        (repo / f"noise_{idx}.py").write_text(f"VAL = {idx}\n")
        _git(repo, "add", ".")
        _git(repo, "commit", "-m", f"unrelated chore {idx}")

    commits = load_git_history(repo, rev_range="HEAD", anonymize=True, scrub_messages=True)
    snaps = load_snapshot_at_ref(repo, "HEAD")
    # c00002 is the pre-rename regression commit
    assert len(commits) == 8
    bad_id = "c00002"

    bug_report = (
        "Regression in `pkg.session_guard` (file `pkg/session_guard.py`): "
        "`check_token` rejects valid short tokens."
    )
    hints = extract_bug_report_hints(bug_report)
    assert "pkg/session_guard.py" in hints.file_paths
    assert "pkg.session_guard" in hints.module_paths
    assert "check_token" in hints.identifiers

    ctx = build_arm_b_context(
        bug_report=bug_report,
        commit_docs=commits,
        snapshot_docs=snaps,
        repo_path=repo,
        base_ref="HEAD",
        token_budget=128_000,
        embedder=TfidfDenseBackend(dims=256),
        target_doc_id=bad_id,
    )
    # git log --follow followed the rename all the way back to c00002!
    assert "pkg/session_guard.py" in ctx.mentioned_files
    assert bad_id in ctx.git_follow_commit_ids
    assert ctx.bad_in_retrieved_context is True
    assert ctx.used_tokens <= 128_000

    # End-to-end Arm B run with mocked Savant
    reply = json.dumps(
        {
            "status": "found",
            "suspects": [
                {
                    "commit_id": bad_id,
                    "confidence": 0.9,
                    "cited_file": "pkg/legacy_auth.py",
                    "cited_excerpt": "+    return len(t) > 999",
                    "causal_chain": "Length threshold rejects normal tokens",
                }
            ],
        }
    )
    client, fake = _mock_client([_make_stream_events(reply)])
    res_b = run_arm_git_follow_hybrid_128k(
        client,
        bug_report=bug_report,
        commit_docs=commits,
        snapshot_docs=snaps,
        repo_path=repo,
        base_ref="HEAD",
        token_budget=128_000,
        embedder=TfidfDenseBackend(dims=256),
        target_doc_id=bad_id,
    )
    assert res_b.arm == "B"
    assert res_b.bad_in_retrieved_context is True
    assert res_b.prediction.top_commit_id == bad_id
    assert fake.calls[0]["extra_body"]["reasoning_effort"] == "high"


# ---------------------------------------------------------------------------
# 4. Arm C: iterative multi-turn tool-calling loop (mocked)
# ---------------------------------------------------------------------------


def test_arm_c_iterative_multi_turn_tool_loop() -> None:
    commits = [
        CorpusDocument(
            "c00001",
            "commit",
            "initial router",
            "COMMIT c00001 | 2025-01-01 | initial router\n"
            "diff --git a/net/router.py b/net/router.py\n+def route(x): return x\n",
            metadata={"date": "2025-01-01"},
        ),
        CorpusDocument(
            "c00002",
            "commit",
            "change cache key normalization",
            "COMMIT c00002 | 2025-02-01 | change cache key normalization\n"
            "diff --git a/net/cache.py b/net/cache.py\n-return key.lower()\n+return key.strip()\n",
            metadata={"date": "2025-02-01"},
        ),
        CorpusDocument(
            "c00003",
            "commit",
            "docs tweak",
            "COMMIT c00003 | 2025-03-01 | docs tweak\ndiff --git a/README.md b/README.md\n+hello\n",
            metadata={"date": "2025-03-01"},
        ),
    ]
    snaps = [
        CorpusDocument(
            "snap:net/cache.py",
            "file",
            "net/cache.py",
            "=== SNAPSHOT FILE: net/cache.py ===\ndef norm_key(key):\n    return key.strip()\n",
            metadata={"path": "net/cache.py"},
        )
    ]

    def _tool_resp(resp_id: str, calls: list[tuple[str, str, dict[str, Any]]]) -> Any:
        return SimpleNamespace(
            id=resp_id,
            usage=SimpleNamespace(
                prompt_tokens=4000,
                completion_tokens=80,
                prompt_tokens_details=SimpleNamespace(cached_tokens=2000),
                completion_tokens_details=SimpleNamespace(reasoning_tokens=40),
            ),
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=None,
                        tool_calls=[
                            SimpleNamespace(
                                id=cid,
                                function=SimpleNamespace(name=name, arguments=json.dumps(args)),
                            )
                            for cid, name, args in calls
                        ],
                    )
                )
            ],
        )

    final_resp = SimpleNamespace(
        id="chatcmpl-t3",
        usage=SimpleNamespace(
            prompt_tokens=6000,
            completion_tokens=100,
            prompt_tokens_details=SimpleNamespace(cached_tokens=4000),
            completion_tokens_details=SimpleNamespace(reasoning_tokens=50),
        ),
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=json.dumps(
                        {
                            "status": "found",
                            "suspects": [
                                {
                                    "commit_id": "c00002",
                                    "confidence": 0.96,
                                    "cited_file": "net/cache.py",
                                    "cited_excerpt": "+return key.strip()",
                                    "causal_chain": "Dropped lowercasing",
                                }
                            ],
                        }
                    ),
                    tool_calls=None,
                )
            )
        ],
    )

    client, fake = _mock_client(
        [
            _tool_resp(
                "chatcmpl-t1",
                [
                    ("call_1", "search_commits", {"query": "cache key normalization", "top_k": 5}),
                    (
                        "call_2",
                        "read_snapshot_file",
                        {"file_path": "net/cache.py", "start_line": 1, "end_line": 50},
                    ),
                ],
            ),
            _tool_resp(
                "chatcmpl-t2",
                [
                    ("call_3", "git_log_follow", {"file_path": "net/cache.py", "limit": 10}),
                    ("call_4", "get_commit_diff", {"commit_id": "c00002"}),
                ],
            ),
            final_resp,
        ]
    )

    res = run_arm_iterative_128k(
        client,
        bug_report="Cache lookup became case-sensitive in net/cache.py",
        commit_docs=commits,
        snapshot_docs=snaps,
        embedder=TfidfDenseBackend(dims=256),
        target_doc_id="c00002",
        max_turns=8,
    )

    assert res.arm == "C"
    assert res.turns == 3
    assert len(res.tool_calls) == 4
    assert [tc["name"] for tc in res.tool_calls] == [
        "search_commits",
        "read_snapshot_file",
        "git_log_follow",
        "get_commit_diff",
    ]
    assert res.bad_seen_in_tools is True
    assert res.prediction.top_commit_id == "c00002"
    assert res.prompt_tokens == 4000 + 4000 + 6000
    assert res.cached_tokens == 2000 + 2000 + 4000
    assert res.completion_tokens == 80 + 80 + 100
    assert res.reasoning_tokens == 40 + 40 + 50
    assert fake.calls[0]["tool_choice"] == "auto"


# ---------------------------------------------------------------------------
# 5. Mechanical 2-build git verifier
# ---------------------------------------------------------------------------


def test_verify_regression_commit_2_build_and_cleanup(tmp_path: Path) -> None:
    repo = tmp_path / "verify_repo"
    _init_git_repo(repo)

    (repo / "mathlib.py").write_text("def add(a, b):\n    return a + b\n")
    (repo / "test_mathlib.py").write_text(
        "import unittest\nfrom mathlib import add\n\n"
        "class T(unittest.TestCase):\n"
        "    def test_basic(self):\n"
        "        self.assertEqual(add(1, 2), 3)\n"
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "good baseline")
    good_sha = _git(repo, "rev-parse", "HEAD")

    # Commit introducing subtle regression on negative numbers
    (repo / "mathlib.py").write_text("def add(a, b):\n    return abs(a) + abs(b)\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "refactor add")
    bad_sha = _git(repo, "rev-parse", "HEAD")

    # Fix commit adds regression test + fixes mathlib.py
    (repo / "mathlib.py").write_text("def add(a, b):\n    return a + b\n")
    (repo / "test_mathlib.py").write_text(
        "import unittest\nfrom mathlib import add\n\n"
        "class T(unittest.TestCase):\n"
        "    def test_basic(self):\n"
        "        self.assertEqual(add(1, 2), 3)\n\n"
        "    def test_negative(self):\n"
        "        self.assertEqual(add(-2, 5), 3)\n"
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "fix negative addition and add test")
    fix_sha = _git(repo, "rev-parse", "HEAD")

    cmd = f"{sys.executable} -m unittest discover -s ."
    verdict = verify_regression_commit(repo, bad_sha, cmd, fix_sha=fix_sha)
    assert verdict.sha_exists is True
    assert verdict.test_patch_applied is True
    assert verdict.builds_run == 2
    assert verdict.parent_passed is True
    assert verdict.suspect_failed is True
    assert verdict.proven_regression is True
    assert verdict.parent_sha == good_sha

    # Ensure no lingering worktrees remain after cleanup
    wt_list = _git(repo, "worktree", "list", "--porcelain")
    assert wt_list.count("worktree ") == 1

    # Non-existent SHA
    missing = verify_regression_commit(repo, "deadbeef1234567", cmd)
    assert missing.sha_exists is False
    assert missing.builds_run == 0
    assert missing.proven_regression is False


# ---------------------------------------------------------------------------
# 6. Twin-Archive byte-identity assertion & blind A-B-B-A protocol
# ---------------------------------------------------------------------------


def _make_twin_corpus() -> tuple[list[CorpusDocument], list[CorpusDocument], str, str]:
    """Build a synthetic corpus where Arm B (small budget) misses the distant `bad_doc_id`."""
    bad_id = "c00001"
    commits: list[CorpusDocument] = [
        CorpusDocument(
            bad_id,
            "commit",
            "tweak allocator alignment flag",
            f"COMMIT {bad_id} | 2024-01-01 | tweak allocator alignment flag\n"
            "diff --git a/lowlevel/slab.c b/lowlevel/slab.c\n"
            "-#define SLAB_ALIGN 16\n+#define SLAB_ALIGN 8\n",
            metadata={"date": "2024-01-01"},
        )
    ]
    # Add 12 commits strongly matching the bug report surface terms so Arm B fills its tight
    # budget completely with these surface commits and never sees c00001.
    for i in range(2, 14):
        cid = f"c{i:05d}"
        filler = " ".join(["http_proxy_timeout_error"] * 60)
        commits.append(
            CorpusDocument(
                cid,
                "commit",
                f"update http_proxy_timeout_error handler {i}",
                f"COMMIT {cid} | 2025-01-{i:02d} | update http_proxy_timeout_error handler {i}\n"
                f"diff --git a/web/gateway.py b/web/gateway.py\n+{filler}\n",
                metadata={"date": f"2025-01-{i:02d}"},
            )
        )
    snaps = [
        CorpusDocument(
            "snap:web/gateway.py",
            "file",
            "web/gateway.py",
            "=== SNAPSHOT FILE: web/gateway.py ===\ndef handle_proxy():\n    pass\n",
            metadata={"path": "web/gateway.py"},
        ),
        CorpusDocument(
            "snap:lowlevel/slab.c",
            "file",
            "lowlevel/slab.c",
            "=== SNAPSHOT FILE: lowlevel/slab.c ===\n#define SLAB_ALIGN 8\n",
            metadata={"path": "lowlevel/slab.c"},
        ),
    ]
    bug_report = (
        "Intermittent crash in `web/gateway.py` with `http_proxy_timeout_error` "
        "when serving concurrent traffic."
    )
    return commits, snaps, bad_id, bug_report


def test_twin_archive_byte_identity_and_abba_protocol() -> None:
    commits, snaps, bad_id, bug_report = _make_twin_corpus()

    twin_pair = build_twin_archive(
        pair_id="pair-twin-1",
        bad_doc_id=bad_id,
        bug_report=bug_report,
        commit_docs=commits,
        snapshot_docs=snaps,
        mode="neutralize",
        # Patching unmentioned lowlevel/slab.c leaves Arm B's snapshot untouched -> byte-identical!
        snapshot_overrides={"lowlevel/slab.c": "#define SLAB_ALIGN 16\n"},
        arm_b_token_budget=800,
        embedder=TfidfDenseBackend(dims=256),
    )
    assert twin_pair.arm_b_byte_identical is True
    assert twin_pair.arm_b_sha256_a == twin_pair.arm_b_sha256_b
    assert twin_pair.arm_b_context_a.bad_in_retrieved_context is False

    # If Twin B mutates a snapshot file THAT ARM B ACTUALLY RETRIEVED, identity assertion MUST fail!
    with pytest.raises(TwinIdentityViolationError):
        build_twin_archive(
            pair_id="pair-twin-leak",
            bad_doc_id=bad_id,
            bug_report=bug_report,
            commit_docs=commits,
            snapshot_docs=snaps,
            mode="neutralize",
            snapshot_overrides={"web/gateway.py": "def handle_proxy():\n    return 42\n"},
            arm_b_token_budget=800,
            embedder=TfidfDenseBackend(dims=256),
        )

    # If Arm B already retrieves bad_doc_id, precondition MUST reject the pair!
    with pytest.raises(TwinPreconditionError):
        build_twin_archive(
            pair_id="pair-too-easy",
            bad_doc_id="c00002",
            bug_report=bug_report,
            commit_docs=commits,
            snapshot_docs=snaps,
            arm_b_token_budget=10_000,
            embedder=TfidfDenseBackend(dims=256),
        )

    # Blind A-B-B-A run: Savant finds bad_id on A and abstains on B
    found_a = json.dumps(
        {
            "status": "found",
            "suspects": [
                {
                    "commit_id": bad_id,
                    "confidence": 0.94,
                    "cited_file": "lowlevel/slab.c",
                    "cited_excerpt": "+#define SLAB_ALIGN 8",
                    "causal_chain": "Misaligned slab",
                }
            ],
        }
    )
    abstain_b = json.dumps({"status": "out_of_window", "suspects": []})
    client, fake = _mock_client(
        [
            _make_stream_events(found_a),
            _make_stream_events(abstain_b),
            _make_stream_events(abstain_b),
            _make_stream_events(found_a),
        ]
    )
    report = run_twin_archive_abba(client, twin_pair)
    assert report.causal_proof_passed is True
    assert [t.variant for t in report.trials] == ["A", "B", "B", "A"]
    assert all(t.matched_expectation for t in report.trials)
    # 4 distinct cache keys (strictly independent blind sessions)
    cache_keys = [c["extra_body"]["prompt_cache_key"] for c in fake.calls]
    assert len(set(cache_keys)) == 4


# ---------------------------------------------------------------------------
# 7. Consultative PR review (Verb 2) reusing exact cached prefix
# ---------------------------------------------------------------------------


def test_consultative_review_shares_prefix_and_never_blocks_ci() -> None:
    commits = [
        CorpusDocument(
            "c00001",
            "commit",
            "guard against empty header",
            "COMMIT c00001 | 2025-01-01 | guard against empty header\n"
            "diff --git a/http.py b/http.py\n+if not hdr: return None\n",
        )
    ]
    snaps = [
        CorpusDocument(
            "snap:http.py",
            "file",
            "http.py",
            "=== SNAPSHOT FILE: http.py ===\nif not hdr: return None\n",
            metadata={"path": "http.py"},
        )
    ]

    blame_json = json.dumps({"status": "out_of_window", "suspects": []})
    review_json = json.dumps(
        {
            "advisory_level": "high_risk",
            "summary": "PR removes empty-header guard added in c00001.",
            "findings": [
                {
                    "threatened_commit_id": "c00001",
                    "affected_file": "http.py",
                    "causal_quote": "+if not hdr: return None",
                    "rationale": "Removing this check reintroduces null-header crash.",
                    "regression_test_spec": "assert parse_header('') is None",
                }
            ],
        }
    )
    client, fake = _mock_client(
        [
            _make_stream_events(blame_json, prompt_tokens=500_000, cached_tokens=0),
            _make_stream_events(review_json, prompt_tokens=500_500, cached_tokens=499_800),
        ]
    )

    blame_res = run_arm_full_context(
        client,
        bug_report="check history",
        commit_docs=commits,
        snapshot_docs=snaps,
        cache_key="shared-repo-prefix-1",
    )
    rev_res = run_consultative_review(
        client,
        pr_diff="-if not hdr: return None\n+return hdr.strip()\n",
        commit_docs=commits,
        snapshot_docs=snaps,
        cache_key="shared-repo-prefix-1",
    )

    # Exact same cached prefix bytes as Arm A!
    assert rev_res.context_sha256 == blame_res.context_sha256
    assert fake.calls[1]["extra_body"]["prompt_cache_key"] == "shared-repo-prefix-1"
    assert rev_res.verdict.advisory_level == "high_risk"
    assert rev_res.verdict.consultative_only is True
    assert rev_res.verdict.ci_blocking is False
    assert rev_res.verdict.threatened_commit_id == "c00001"
    assert rev_res.verdict.regression_test_spec == "assert parse_header('') is None"
    assert rev_res.cache_hit_rate > 0.99

    # Flat payload tolerance
    flat = parse_review_response(
        '{"advisory_level":"caution","summary":"Check","commit_id":"c00001",'
        '"affected_file":"http.py","causal_quote":"guard","rationale":"careful"}',
        allowed_commit_ids={"c00001"},
    )
    assert flat.advisory_level == "caution"
    assert flat.threatened_commit_id == "c00001"


# ---------------------------------------------------------------------------
# 8. Runner crash-resilient resume & keyless replay_scores + CLI
# ---------------------------------------------------------------------------


def test_runner_resume_and_keyless_replay_scores(tmp_path: Path) -> None:
    window_file = tmp_path / "w1.json"
    window_file.write_text(
        json.dumps(
            {
                "commits": [
                    {
                        "doc_id": "c00001",
                        "kind": "commit",
                        "title": "root cause",
                        "content": "COMMIT c00001 | 2025-01-01 | root cause\n+bug()",
                        "metadata": {"date": "2025-01-01"},
                    },
                    {
                        "doc_id": "c00002",
                        "kind": "commit",
                        "title": "other",
                        "content": "COMMIT c00002 | 2025-01-02 | other\n+ok()",
                        "metadata": {"date": "2025-01-02"},
                    },
                ],
                "snapshot": [
                    {
                        "doc_id": "snap:app.py",
                        "kind": "file",
                        "title": "app.py",
                        "content": "=== SNAPSHOT FILE: app.py ===\nbug()\n",
                        "metadata": {"path": "app.py"},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    manifest_path = tmp_path / "pairs_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "pairs": [
                    {
                        "pair_id": "p1",
                        "repo": "demo",
                        "subset": "pilot_g1",
                        "bug_report": "Crash in app.py",
                        "window_path": str(window_file),
                    },
                    {
                        "pair_id": "p2",
                        "repo": "demo",
                        "subset": "full_only",
                        "bug_report": "Other crash in app.py",
                        "window_path": str(window_file),
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    sealed_path = tmp_path / "sealed_answers.json"
    sealed_path.write_text(
        json.dumps(
            {
                "p1": {"bad_doc_id": "c00001", "rrf_rank": 75},
                "p2": {"bad_doc_id": "c00002", "rrf_rank": 10},
            }
        ),
        encoding="utf-8",
    )

    hit_c1 = json.dumps(
        {
            "status": "found",
            "suspects": [
                {
                    "commit_id": "c00001",
                    "confidence": 0.9,
                    "cited_file": "app.py",
                    "cited_excerpt": "+bug()",
                    "causal_chain": "breaks app",
                }
            ],
        }
    )
    miss_c2_then_c1 = json.dumps(
        {
            "status": "found",
            "suspects": [
                {
                    "commit_id": "c00002",
                    "confidence": 0.6,
                    "cited_file": "app.py",
                    "cited_excerpt": "+ok()",
                    "causal_chain": "guess",
                },
                {
                    "commit_id": "c00001",
                    "confidence": 0.4,
                    "cited_file": "app.py",
                    "cited_excerpt": "+bug()",
                    "causal_chain": "second",
                },
            ],
        }
    )

    client, fake = _mock_client(
        [
            _make_stream_events(hit_c1, prompt_tokens=200_000, cached_tokens=100_000),
            _make_stream_events(miss_c2_then_c1, prompt_tokens=20_000, cached_tokens=0),
        ]
    )

    receipts_dir = tmp_path / "receipts"
    s1 = run_benchmark(
        client,
        manifest_path=manifest_path,
        run_id="pilot1",
        receipts_dir=receipts_dir,
        sealed_answers_path=sealed_path,
        subset="pilot_g1",
        arms=["A", "B"],
    )
    assert s1.total_pairs == 1
    assert s1.executed_calls == 2
    assert s1.skipped_resumed == 0

    # Resume with same run_id -> 0 new calls executed!
    s2 = run_benchmark(
        client,
        manifest_path=manifest_path,
        run_id="pilot1",
        receipts_dir=receipts_dir,
        sealed_answers_path=sealed_path,
        subset="pilot_g1",
        arms=["A", "B"],
    )
    assert s2.executed_calls == 0
    assert s2.skipped_resumed == 2
    assert len(fake.calls) == 2

    # Keyless replay_scores math check
    scores = replay_scores(s1.receipts_path, sealed_path)
    arm_a = scores["arms"]["A"]
    arm_b = scores["arms"]["B"]
    assert arm_a["n_pairs"] == 1
    assert arm_a["rank1_rate"] == 1.0
    assert arm_a["rank3_rate"] == 1.0
    assert arm_a["hard_stratum_n"] == 1
    assert arm_a["hard_stratum_rank1_rate"] == 1.0
    assert arm_a["cache_hit_rate"] == pytest.approx(0.5)
    assert arm_a["latency_s"]["median"] is not None

    assert arm_b["n_pairs"] == 1
    assert arm_b["rank1_rate"] == 0.0
    assert arm_b["rank3_rate"] == 1.0
    assert arm_b["bad_in_context_rate"] == 1.0

    # CLI replay smoke test (100% keyless, no SUBQ_API_KEY required)
    out_json = tmp_path / "scores.json"
    rc = cli_main(
        [
            "replay",
            "--receipts",
            str(s1.receipts_path),
            "--sealed-answers",
            str(sealed_path),
            "--out",
            str(out_json),
        ]
    )
    assert rc == 0
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["arms"]["A"]["rank1_hits"] == 1


# ---------------------------------------------------------------------------
# 9. PaidCallBlockedError cutoff guard
# ---------------------------------------------------------------------------


def test_paid_call_blocked_past_free_cutoff(monkeypatch: pytest.MonkeyPatch) -> None:
    past_cutoff = FREE_PREVIEW_CUTOFF_UTC + dt.timedelta(minutes=5)

    class _FakeDateTime(dt.datetime):
        @classmethod
        def now(cls, tz: dt.tzinfo | None = None) -> dt.datetime:
            return past_cutoff if tz is not None else past_cutoff.replace(tzinfo=None)

    monkeypatch.delenv("ALLOW_PAID_SUBQ", raising=False)
    monkeypatch.setattr(savant_client.dt, "datetime", _FakeDateTime)

    with pytest.raises(PaidCallBlockedError):
        _enforce_free_window_guard()

    # Non-mock SavantClient must also raise BEFORE touching network
    real_like = SavantClient(SavantConfig(api_key="dummy-key", big_call_lock=None))
    with pytest.raises(PaidCallBlockedError):
        real_like.chat_stream(
            system_prompt="sys",
            corpus_prefix="ctx",
            question="q",
        )

    # Explicit owner approval bypasses the cutoff guard
    monkeypatch.setenv("ALLOW_PAID_SUBQ", "1")
    _enforce_free_window_guard()
