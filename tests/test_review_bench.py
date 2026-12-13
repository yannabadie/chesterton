"""Offline unit tests for Chesterton Replay (`review-bench` & `review-replay`)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from chesterton.cli import main as cli_main
from chesterton.corpus import CorpusDocument
from chesterton.retrieval import TfidfDenseBackend
from chesterton.review_bench import (
    DEFAULT_REVIEW_FULL_CONTEXT_MAX_TOKENS,
    build_review_arm_b_context,
    build_review_corpus_from_docs,
    extract_diff_touched_files,
    replay_review_scores,
    run_review_arm_a,
    run_review_arm_b,
    run_review_arm_c,
    run_review_arm_head,
    run_review_benchmark,
)
from chesterton.savant_client import SavantClient, SavantConfig


class _FakeStreamOpenAI:
    """Mock OpenAI client recording kwargs for streaming & non-streaming (Arm C) calls."""

    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        spec = self._responses.pop(0)
        if kwargs.get("stream"):
            return self._stream_events(spec)
        return self._non_stream_resp(spec)

    def _stream_events(self, spec: dict[str, Any]) -> Any:
        content = spec.get("content", "")
        usage = SimpleNamespace(
            prompt_tokens=spec.get("prompt_tokens", 1000),
            completion_tokens=spec.get("completion_tokens", 120),
            prompt_tokens_details=SimpleNamespace(cached_tokens=spec.get("cached_tokens", 0)),
            completion_tokens_details=SimpleNamespace(reasoning_tokens=40),
        )
        yield SimpleNamespace(
            id=spec.get("id", "resp-1"),
            usage=None,
            choices=[
                SimpleNamespace(
                    finish_reason=None,
                    delta=SimpleNamespace(content=content, reasoning=None),
                )
            ],
        )
        yield SimpleNamespace(
            id=spec.get("id", "resp-1"),
            usage=usage,
            choices=[
                SimpleNamespace(
                    finish_reason=spec.get("finish_reason", "stop"),
                    delta=SimpleNamespace(content="", reasoning=None),
                )
            ],
        )

    def _non_stream_resp(self, spec: dict[str, Any]) -> Any:
        usage = SimpleNamespace(
            prompt_tokens=spec.get("prompt_tokens", 800),
            completion_tokens=spec.get("completion_tokens", 80),
            prompt_tokens_details=SimpleNamespace(cached_tokens=spec.get("cached_tokens", 0)),
            completion_tokens_details=SimpleNamespace(reasoning_tokens=20),
        )
        msg = SimpleNamespace(
            content=spec.get("content", ""),
            tool_calls=spec.get("tool_calls", []),
        )
        return SimpleNamespace(
            id=spec.get("id", "resp-c"),
            usage=usage,
            choices=[SimpleNamespace(finish_reason=spec.get("finish_reason", "stop"), message=msg)],
        )


def _make_mock_client(responses: list[dict[str, Any]]) -> tuple[SavantClient, _FakeStreamOpenAI]:
    fake = _FakeStreamOpenAI(responses)
    cfg = SavantConfig(api_key="test-key", big_call_lock=None)
    return SavantClient(cfg, openai_client=fake), fake  # type: ignore[arg-type]


def _make_sample_corpus() -> Any:
    commits = [
        CorpusDocument(
            doc_id="c00001",
            kind="commit",
            title="Ensure JSON representation is compact",
            content=(
                "COMMIT c00001 | 2024-10-28 | Ensure JSON representation is compact\n"
                "diff --git a/pkg/_content.py b/pkg/_content.py\n"
                "+    body = json_dumps(json, ensure_ascii=False, separators=(',', ':'), "
                "allow_nan=False).encode('utf-8')\n"
            ),
            metadata={"date": "2024-10-28"},
        ),
        CorpusDocument(
            doc_id="c00002",
            kind="commit",
            title="Refactor request initialization helpers",
            content=(
                "COMMIT c00002 | 2025-02-01 | Refactor request initialization helpers\n"
                "diff --git a/pkg/_models.py b/pkg/_models.py\n"
                "+        self.method = method.upper()\n"
            ),
            metadata={"date": "2025-02-01"},
        ),
    ]
    snaps = [
        CorpusDocument(
            doc_id="snap:pkg/_models.py",
            kind="file",
            title="pkg/_models.py",
            content="=== SNAPSHOT FILE: pkg/_models.py ===\nclass Request:\n    pass\n",
            metadata={"path": "pkg/_models.py"},
        ),
        CorpusDocument(
            doc_id="snap:pkg/_content.py",
            kind="file",
            title="pkg/_content.py",
            content="=== SNAPSHOT FILE: pkg/_content.py ===\ndef encode_json(x): pass\n",
            metadata={"path": "pkg/_content.py"},
        ),
    ]
    return build_review_corpus_from_docs(
        repo_slug="demo",
        base_ref="abcdef1234567890",
        commit_docs=commits,
        snapshot_docs=snaps,
        embedder=TfidfDenseBackend(dims=128),
    )


def _flag_json(commit_id: str, quote: str, level: str = "high_risk") -> str:
    return json.dumps(
        {
            "advisory_level": level,
            "summary": "PR bypasses compact UTF-8 JSON encoding and allow_nan=False.",
            "findings": [
                {
                    "threatened_commit_id": commit_id,
                    "affected_file": "pkg/_models.py",
                    "causal_quote": quote,
                    "input": "Request('POST', url, json={'a': 1, 'café': True})",
                    "base_result": "Compact UTF-8 JSON without spaces; rejects NaN.",
                    "proposed_result": "Spaced ASCII-escaped JSON; accepts NaN.",
                    "rationale": (
                        "Inlining json.dumps drops separators=(',', ':') and allow_nan=False."
                    ),
                    "regression_test_spec": "assert req.content == b'{\"a\":1}'",
                }
            ],
        }
    )


def _clean_json() -> str:
    return json.dumps(
        {
            "advisory_level": "info",
            "summary": "No historical invariant threatened.",
            "findings": [],
        }
    )


def test_extract_diff_touched_files() -> None:
    diff = (
        "diff --git a/httpx/_client.py b/httpx/_client.py\n"
        "--- a/httpx/_client.py\n"
        "+++ b/httpx/_client.py\n"
        "@@ -1,2 +1,2 @@\n"
    )
    assert extract_diff_touched_files(diff) == ["httpx/_client.py"]


def test_manifests_integrity_and_no_ground_truth_leakage() -> None:
    root = Path(__file__).resolve().parent.parent
    opening = json.loads((root / "manifests/opening_case_httpx.json").read_text(encoding="utf-8"))
    assert opening["tags"]["before_good"]["tag"] == "0.21.1"
    assert opening["tags"]["broken_release"]["tag"] == "0.21.2"
    assert opening["tags"]["fixed_release"]["tag"] == "0.21.3"
    res = opening["mechanical_verification"]["results"]
    assert res["0.21.1"]["status"] == "PASS"
    assert res["0.21.2"]["status"] == "FAIL"
    assert res["0.21.3"]["status"] == "PASS"
    assert opening["withheld_fix_commit"]["strictly_after_base_ref"] is True

    manifest_raw = (root / "manifests/review_pairs_manifest.json").read_text(encoding="utf-8")
    for forbidden in ("is_regression", "ancestor_sha", "ancestor_doc_id", "case_id"):
        assert forbidden not in manifest_raw
    manifest = json.loads(manifest_raw)
    assert manifest["total_prs"] == 24
    assert [p["pr_id"] for p in manifest["prs"]] == [f"pr-{i:02d}" for i in range(1, 25)]
    for slug in ("httpx", "urllib3"):
        assert manifest["repos"][slug]["estimated_prefix_tokens"] <= (
            DEFAULT_REVIEW_FULL_CONTEXT_MAX_TOKENS
        )

    audit = json.loads(
        (root / "manifests/review_extraction_audit.json").read_text(encoding="utf-8")
    )
    assert audit["total_invariants"] == 12
    assert audit["regress_prs"] == 12
    assert audit["clean_prs"] == 12
    assert audit["ancestor_absent_from_git_log_follow_count"] >= 6
    for inv in audit["invariants"]:
        assert inv["mechanical_verification"] == {
            "base_ref": "PASS",
            "regress_diff": "FAIL",
            "clean_diff": "PASS",
        }


def test_arm_a_reuses_shared_prompt_cache_key_across_repo_prs() -> None:
    corpus = _make_sample_corpus()
    diff = "diff --git a/pkg/_models.py b/pkg/_models.py\n+body = json.dumps(json)\n"
    client, fake = _make_mock_client(
        [
            {
                "content": _flag_json(
                    "c00001",
                    (
                        "body = json_dumps(json, ensure_ascii=False, "
                        "separators=(',', ':'), allow_nan=False)"
                    ),
                ),
                "prompt_tokens": 2000,
                "cached_tokens": 0,
            },
            {
                "content": _clean_json(),
                "prompt_tokens": 2000,
                "cached_tokens": 1980,
            },
        ]
    )
    r1 = run_review_arm_a(client, corpus=corpus, pr_diff=diff, ancestor_doc_id="c00001")
    r2 = run_review_arm_a(client, corpus=corpus, pr_diff=diff)

    assert r1.cache_key == "review-demo-abcdef12"
    assert r2.cache_key == r1.cache_key
    assert r1.context_sha256 == r2.context_sha256
    assert r1.verdict.raw_valid and r1.verdict.advisory_level == "high_risk"
    assert r1.ancestor_in_context is True
    assert r2.verdict.raw_valid and r2.verdict.advisory_level == "info"
    assert r2.cache_hit_rate == pytest.approx(1980 / 2000)
    assert fake.calls[0]["extra_body"]["prompt_cache_key"] == "review-demo-abcdef12"
    assert fake.calls[1]["extra_headers"]["x-session-id"] == "review-demo-abcdef12"


def test_arm_b_respects_128k_budget_and_tracks_ancestor_in_context() -> None:
    corpus = _make_sample_corpus()
    diff = "diff --git a/pkg/_models.py b/pkg/_models.py\n+body = json.dumps(json)\n"
    ctx, total_est, selected_ids, anc_in_ctx = build_review_arm_b_context(
        corpus=corpus,
        pr_diff=diff,
        pr_description="Inline json dumps",
        token_budget=128_000,
        ancestor_doc_id="c00001",
    )
    assert total_est <= 128_000
    assert "c00001" in selected_ids
    assert anc_in_ctx is True
    assert "=== TOUCHED SNAPSHOT FILES AT BASE_REF ===" in ctx

    client, _ = _make_mock_client(
        [{"content": _flag_json("c00001", "separators=(',', ':')"), "prompt_tokens": 900}]
    )
    res = run_review_arm_b(
        client,
        corpus=corpus,
        pr_diff=diff,
        pr_description="Inline json dumps",
        ancestor_doc_id="c00001",
    )
    assert res.arm == "B"
    assert res.verdict.raw_valid is True
    assert res.ancestor_in_context is True


def test_arm_c_iterative_tools_and_forced_final_schema() -> None:
    corpus = _make_sample_corpus()
    diff = "diff --git a/pkg/_models.py b/pkg/_models.py\n+body = json.dumps(json)\n"
    tc = SimpleNamespace(
        id="call_1",
        function=SimpleNamespace(
            name="search_commits",
            arguments=json.dumps({"query": "compact json separators", "top_k": 5}),
        ),
    )
    client, fake = _make_mock_client(
        [
            {"content": "", "tool_calls": [tc], "prompt_tokens": 500},
            {
                "content": _flag_json("c00001", "separators=(',', ':')"),
                "tool_calls": [],
                "prompt_tokens": 900,
            },
        ]
    )
    res = run_review_arm_c(
        client,
        corpus=corpus,
        pr_diff=diff,
        max_turns=2,
        ancestor_doc_id="c00001",
    )
    assert res.arm == "C"
    assert res.turns == 2
    assert len(res.tool_calls) == 1
    assert res.ancestor_seen_in_tools is True
    assert res.ancestor_in_context is True
    assert res.per_call_prompt_tokens == [500, 900]
    assert res.prompt_tokens == 1400
    assert res.verdict.raw_valid is True
    # Final turn forces tool_choice="none" + REVIEW_SCHEMA
    assert fake.calls[1]["tool_choice"] == "none"
    assert (
        fake.calls[1]["response_format"]["json_schema"]["name"] == "chesterton_consultative_review"
    )


def test_arm_head_zero_history_control() -> None:
    corpus = _make_sample_corpus()
    diff = "diff --git a/pkg/_models.py b/pkg/_models.py\n+body = json.dumps(json)\n"
    client, fake = _make_mock_client([{"content": _clean_json(), "prompt_tokens": 400}])
    res = run_review_arm_head(client, corpus=corpus, pr_diff=diff)
    assert res.arm == "HEAD"
    assert res.ancestor_in_context is False
    assert res.retrieved_doc_ids == []
    assert "c00001" not in fake.calls[0]["messages"][1]["content"]


def test_run_review_benchmark_resume_and_replay_scoring(tmp_path: Path) -> None:
    corpus = _make_sample_corpus()
    manifest_path = tmp_path / "review_pairs_manifest.json"
    sealed_path = tmp_path / "review_sealed_answers.json"
    receipts_dir = tmp_path / "receipts"

    diff_reg = "diff --git a/pkg/_models.py b/pkg/_models.py\n+body = json.dumps(json)\n"
    diff_clean = "diff --git a/pkg/_models.py b/pkg/_models.py\n+boundary = None\n"

    manifest = {
        "benchmark": "chesterton_replay_review",
        "version": "1.0",
        "total_prs": 2,
        "repos": {
            "demo": {
                "repo": "org/demo",
                "repo_slug": "demo",
                "base_ref": "abcdef1234567890",
                "prompt_cache_key": "review-demo-abcdef12",
            }
        },
        "prs": [
            {
                "pr_id": "pr-01",
                "repo": "org/demo",
                "repo_slug": "demo",
                "base_ref": "abcdef1234567890",
                "touched_files": ["pkg/_models.py"],
                "pr_title": "Inline json dumps",
                "pr_description": "Inline json dumps",
                "pr_diff": diff_reg,
            },
            {
                "pr_id": "pr-02",
                "repo": "org/demo",
                "repo_slug": "demo",
                "base_ref": "abcdef1234567890",
                "touched_files": ["pkg/_models.py"],
                "pr_title": "Skip boundary check",
                "pr_description": "Skip boundary check",
                "pr_diff": diff_clean,
            },
        ],
    }
    sealed = {
        "answers": {
            "pr-01": {
                "pr_id": "pr-01",
                "case_id": "demo-01",
                "repo_slug": "demo",
                "is_regression": True,
                "ancestor_doc_id": "c00001",
                "in_git_log_follow": False,
                "invariant_keywords": ["compact", "separators", "allow_nan"],
                "ancestor_excerpts": [
                    "body = json_dumps(json, ensure_ascii=False, "
                    "separators=(',', ':'), allow_nan=False).encode('utf-8')"
                ],
            },
            "pr-02": {
                "pr_id": "pr-02",
                "case_id": "demo-01",
                "repo_slug": "demo",
                "is_regression": False,
                "ancestor_doc_id": "c00001",
                "in_git_log_follow": False,
                "invariant_keywords": ["compact", "separators", "allow_nan"],
                "ancestor_excerpts": [],
            },
        }
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    sealed_path.write_text(json.dumps(sealed), encoding="utf-8")

    # Arm A catches pr-01 (warm cache on pr-02), Arm B misses pr-01 and false-positives pr-02
    client, _ = _make_mock_client(
        [
            # Arm A pr-01 (cold)
            {
                "content": _flag_json(
                    "c00001",
                    (
                        "body = json_dumps(json, ensure_ascii=False, "
                        "separators=(',', ':'), allow_nan=False).encode('utf-8')"
                    ),
                ),
                "prompt_tokens": 2000,
                "cached_tokens": 0,
            },
            # Arm A pr-02 (warm!)
            {
                "content": _clean_json(),
                "prompt_tokens": 2000,
                "cached_tokens": 1990,
            },
            # Arm B pr-01 (miss)
            {
                "content": _clean_json(),
                "prompt_tokens": 900,
                "cached_tokens": 0,
            },
            # Arm B pr-02 (false positive)
            {
                "content": _flag_json("c00002", "self.method = method.upper()", level="caution"),
                "prompt_tokens": 900,
                "cached_tokens": 0,
            },
        ]
    )

    summary = run_review_benchmark(
        client,
        manifest_path=manifest_path,
        run_id="test-review-run",
        receipts_dir=receipts_dir,
        sealed_answers_path=sealed_path,
        arms=["A", "B"],
        preloaded_corpora={"demo": corpus},
        embedder=TfidfDenseBackend(dims=128),
        allow_tfidf_test=True,
    )
    assert summary.executed_calls == 4
    assert summary.errors == 0

    # Resume with 0 new calls
    client2, _ = _make_mock_client([])
    summary2 = run_review_benchmark(
        client2,
        manifest_path=manifest_path,
        run_id="test-review-run",
        receipts_dir=receipts_dir,
        sealed_answers_path=sealed_path,
        arms=["A", "B"],
        preloaded_corpora={"demo": corpus},
        embedder=TfidfDenseBackend(dims=128),
        allow_tfidf_test=True,
    )
    assert summary2.executed_calls == 0
    assert summary2.skipped_resumed == 4

    # Keyless score replay
    scores = replay_review_scores(summary.receipts_path, sealed_path)
    arm_a = scores["arms"]["A"]
    arm_b = scores["arms"]["B"]

    assert arm_a["recall_flagged"] == 1.0
    assert arm_a["exact_ancestor_citation_rate"] == 1.0
    assert arm_a["causal_match_rate"] == 1.0
    assert arm_a["false_positive_rate"] == 0.0
    assert arm_a["f1"] == 1.0
    assert arm_a["balanced_accuracy"] == 1.0
    assert arm_a["warm_cache_hit_rate"] == pytest.approx(1990 / 2000)
    assert arm_a["cold_latency_s"]["median"] is not None
    assert arm_a["warm_latency_s"]["median"] is not None

    assert arm_b["recall_flagged"] == 0.0
    assert arm_b["false_positive_rate"] == 1.0
    assert scores["paired"]["A_vs_B"]["cited_ancestor_regress"]["A_only"] == 1
    assert scores["paired"]["A_vs_B"]["cited_ancestor_regress"]["B_only"] == 0

    # CLI review-replay end-to-end
    out_json = tmp_path / "replay_out.json"
    rc = cli_main(
        [
            "review-replay",
            "--receipts",
            str(summary.receipts_path),
            "--sealed-answers",
            str(sealed_path),
            "--out",
            str(out_json),
        ]
    )
    assert rc == 0
    replayed = json.loads(out_json.read_text(encoding="utf-8"))
    assert replayed["arms"]["A"]["exact_ancestor_citation_rate"] == 1.0
