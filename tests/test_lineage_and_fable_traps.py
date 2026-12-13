"""Mocked unit tests for 12-question lineage benchmark and Fable Pass 2 Traps 1, 2, 3."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from chesterton.corpus import CorpusDocument
from chesterton.lineage import (
    LINEAGE_SCHEMA,
    parse_lineage_response,
    replay_lineage_scores,
    run_lineage_arm_a,
    run_lineage_arm_b,
    run_lineage_arm_c,
    run_lineage_benchmark,
)
from chesterton.retrieval import TfidfDenseBackend, tokenize_code
from chesterton.review_bench import (
    TestLeakageError,
    assert_no_test_code_in_prompt,
    build_review_corpus_from_docs,
    compute_fable_verdict,
    replay_review_scores,
    run_review_arm_a,
    run_review_arm_b,
    run_review_arm_c,
    run_review_arm_head,
)
from chesterton.savant_client import SavantClient, SavantConfig
from chesterton.twins import (
    build_multiset_constant_twin,
    run_twin_with_arm_c,
    swap_two_tokens_in_commit_message,
)


class _FakeOpenAI:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        spec = self._responses.pop(0)
        if kwargs.get("stream"):
            return self._stream_events(spec)
        return self._non_stream(spec)

    def _stream_events(self, spec: dict[str, Any]) -> Any:
        usage = SimpleNamespace(
            prompt_tokens=spec.get("prompt_tokens", 1200),
            completion_tokens=spec.get("completion_tokens", 90),
            prompt_tokens_details=SimpleNamespace(cached_tokens=spec.get("cached_tokens", 0)),
            completion_tokens_details=SimpleNamespace(reasoning_tokens=30),
        )
        yield SimpleNamespace(
            id=spec.get("id", "resp-lin"),
            usage=None,
            choices=[
                SimpleNamespace(
                    finish_reason=None,
                    delta=SimpleNamespace(content=spec.get("content", ""), reasoning=None),
                )
            ],
        )
        yield SimpleNamespace(
            id=spec.get("id", "resp-lin"),
            usage=usage,
            choices=[
                SimpleNamespace(
                    finish_reason=spec.get("finish_reason", "stop"),
                    delta=SimpleNamespace(content="", reasoning=None),
                )
            ],
        )

    def _non_stream(self, spec: dict[str, Any]) -> Any:
        usage = SimpleNamespace(
            prompt_tokens=spec.get("prompt_tokens", 700),
            completion_tokens=spec.get("completion_tokens", 60),
            prompt_tokens_details=SimpleNamespace(cached_tokens=spec.get("cached_tokens", 0)),
            completion_tokens_details=SimpleNamespace(reasoning_tokens=15),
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


def _mock_client(responses: list[dict[str, Any]]) -> tuple[SavantClient, _FakeOpenAI]:
    fake = _FakeOpenAI(responses)
    cfg = SavantConfig(api_key="test-key", big_call_lock=None)
    return SavantClient(cfg, openai_client=fake), fake  # type: ignore[arg-type]


def _sample_lineage_corpus() -> Any:
    commits = [
        CorpusDocument(
            "c00001",
            "commit",
            "Introduce NetRCAuth helper",
            "COMMIT c00001 | 2022-01-01 | Introduce NetRCAuth helper\n"
            "diff --git a/pkg/_auth.py b/pkg/_auth.py\n+class NetRCAuth:\n+    pass\n",
            metadata={"date": "2022-01-01"},
        ),
        CorpusDocument(
            "c00002",
            "commit",
            "Unrelated transport cleanup",
            "COMMIT c00002 | 2022-06-01 | Unrelated transport cleanup\n"
            "diff --git a/pkg/_transport.py b/pkg/_transport.py\n+TIMEOUT = 10\n",
            metadata={"date": "2022-06-01"},
        ),
        CorpusDocument(
            "c00003",
            "commit",
            "Lazy load netrc inside NetRCAuth",
            "COMMIT c00003 | 2023-03-15 | Lazy load netrc inside NetRCAuth\n"
            "diff --git a/pkg/_auth.py b/pkg/_auth.py\n+# lazy NetRCAuth load\n",
            metadata={"date": "2023-03-15"},
        ),
        CorpusDocument(
            "c00004",
            "commit",
            "Export NetRCAuth in package init",
            "COMMIT c00004 | 2024-02-20 | Export NetRCAuth in package init\n"
            "diff --git a/pkg/__init__.py b/pkg/__init__.py\n+from ._auth import NetRCAuth\n",
            metadata={"date": "2024-02-20"},
        ),
    ]
    snaps = [
        CorpusDocument(
            "snap:pkg/_auth.py",
            "file",
            "pkg/_auth.py",
            "=== SNAPSHOT FILE: pkg/_auth.py ===\nclass NetRCAuth:\n    pass\n",
            metadata={"path": "pkg/_auth.py"},
        ),
        CorpusDocument(
            "snap:pkg/__init__.py",
            "file",
            "pkg/__init__.py",
            "=== SNAPSHOT FILE: pkg/__init__.py ===\nfrom ._auth import NetRCAuth\n",
            metadata={"path": "pkg/__init__.py"},
        ),
    ]
    return build_review_corpus_from_docs(
        repo_slug="demo",
        base_ref="1122334455667788",
        commit_docs=commits,
        snapshot_docs=snaps,
        prompt_cache_key="review-demo-11223344",
        embedder=TfidfDenseBackend(dims=128),
    )


# ---------------------------------------------------------------------------
# 1. Lineage parser, arms A/B/C, manifest integrity & exact-set replay
# ---------------------------------------------------------------------------


def test_lineage_manifest_and_protocol_sealed_integrity() -> None:
    root = Path(__file__).resolve().parent.parent
    lin_manifest_path = root / "manifests" / "lineage_manifest.json"
    rev_manifest_path = root / "manifests" / "review_pairs_manifest.json"
    opening_path = root / "manifests" / "opening_case_httpx.json"
    protocol_path = root / "manifests" / "PROTOCOL_REVIEW_SEALED.md"

    lin_raw = lin_manifest_path.read_text(encoding="utf-8")
    lin = json.loads(lin_raw)
    rev = json.loads(rev_manifest_path.read_text(encoding="utf-8"))

    assert lin["total_questions"] == 12
    assert len(lin["questions"]) == 12
    assert sum(1 for q in lin["questions"] if q["repo_slug"] == "httpx") == 6
    assert sum(1 for q in lin["questions"] if q["repo_slug"] == "urllib3") == 6

    # Must reuse EXACT same two repos & prefix digests as review_pairs_manifest.json
    for slug in ("httpx", "urllib3"):
        assert lin["repos"][slug]["base_ref"] == rev["repos"][slug]["base_ref"]
        assert lin["repos"][slug]["prompt_cache_key"] == rev["repos"][slug]["prompt_cache_key"]
        assert lin["repos"][slug]["prefix_sha256"] == rev["repos"][slug]["prefix_sha256"]

    # Zero answer commit IDs, URLs, or PR numbers leaked in question prompts
    for q in lin["questions"]:
        assert "http://" not in q["question"]
        assert "https://" not in q["question"]
        assert "c00" not in q["question"]

    # PROTOCOL_REVIEW_SEALED.md must embed exact SHA-256 digests of all 3 manifests
    proto_text = protocol_path.read_text(encoding="utf-8")
    for p in (rev_manifest_path, opening_path, lin_manifest_path):
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        assert digest in proto_text, f"Missing SHA-256 of {p.name} in PROTOCOL_REVIEW_SEALED.md"
    assert "On this bench, a tool-using 128k agent could not match one full read." in proto_text
    assert "A tool-using agent matched the full read" in proto_text


def test_parse_lineage_response_strict_validation() -> None:
    ok = parse_lineage_response(
        json.dumps({"commit_ids": ["c00003", "c00001"], "summary": "Found 2 commits."}),
        allowed_commit_ids={"c00001", "c00002", "c00003"},
    )
    assert ok.raw_valid is True
    assert ok.commit_ids == ["c00003", "c00001"]

    # Extra unknown key rejected
    bad_extra = parse_lineage_response(
        json.dumps({"commit_ids": ["c00001"], "summary": "x", "extra": 1})
    )
    assert bad_extra.raw_valid is False

    # Fabricated ID outside allowed_commit_ids rejected
    bad_fab = parse_lineage_response(
        json.dumps({"commit_ids": ["c00001", "c99999"], "summary": "x"}),
        allowed_commit_ids={"c00001", "c00002"},
    )
    assert bad_fab.raw_valid is False
    assert bad_fab.dropped_commit_ids == ["c99999"]


def test_lineage_arms_and_replay_exact_set_scoring(tmp_path: Path) -> None:
    corpus = _sample_lineage_corpus()
    q_text = "List every commit touching NetRCAuth in pkg/."

    # Arm A warm-cached reuse of exact review prompt_cache_key
    client_a, fake_a = _mock_client(
        [
            {
                "content": json.dumps(
                    {"commit_ids": ["c00004", "c00001", "c00003"], "summary": "All 3"}
                ),
                "prompt_tokens": 2000,
                "cached_tokens": 1990,
            }
        ]
    )
    res_a = run_lineage_arm_a(
        client_a,
        corpus=corpus,
        question_text=q_text,
        gt_commit_ids=["c00001", "c00003", "c00004"],
    )
    assert res_a.cache_key == "review-demo-11223344"
    assert res_a.prediction.raw_valid is True
    assert set(res_a.prediction.commit_ids) == {"c00001", "c00003", "c00004"}
    assert fake_a.calls[0]["response_format"] == LINEAGE_SCHEMA

    # Arm B short-context 128k
    client_b, _ = _mock_client(
        [
            {
                "content": json.dumps({"commit_ids": ["c00001", "c00003"], "summary": "Missed 1"}),
                "prompt_tokens": 900,
            }
        ]
    )
    res_b = run_lineage_arm_b(
        client_b,
        corpus=corpus,
        question_text=q_text,
        symbol_hints=["NetRCAuth", "pkg/_auth.py"],
        gt_commit_ids=["c00001", "c00003", "c00004"],
    )
    assert res_b.arm == "B"
    assert res_b.gt_in_context_count == 3

    # Arm C 2-turn tool agent with forced LINEAGE_SCHEMA on final turn
    tc = SimpleNamespace(
        id="call_1",
        function=SimpleNamespace(
            name="search_commits",
            arguments=json.dumps({"query": "NetRCAuth", "top_k": 5}),
        ),
    )
    client_c, fake_c = _mock_client(
        [
            {"content": "", "tool_calls": [tc], "prompt_tokens": 500},
            {
                "content": json.dumps(
                    {"commit_ids": ["c00001", "c00003", "c00004"], "summary": "All 3"}
                ),
                "tool_calls": [],
                "prompt_tokens": 800,
            },
        ]
    )
    res_c = run_lineage_arm_c(
        client_c,
        corpus=corpus,
        question_text=q_text,
        max_turns=2,
        gt_commit_ids=["c00001", "c00003", "c00004"],
    )
    assert res_c.turns == 2
    assert res_c.prediction.raw_valid is True
    assert fake_c.calls[1]["tool_choice"] == "none"
    assert fake_c.calls[1]["response_format"] == LINEAGE_SCHEMA

    # Replay 12-question synthetic lineage receipts: Arm A wins 6-0 over Arm C -> NECESSITY!
    sealed_answers: dict[str, Any] = {"answers": {}}
    receipts_path = tmp_path / "lineage_test.jsonl"
    lines: list[str] = []
    for i in range(1, 13):
        qid = f"q-{i:02d}"
        gt = [f"c0000{i}", f"c0001{i}", f"c0002{i}"]
        sealed_answers["answers"][qid] = {"question_id": qid, "commit_ids": gt}
        # Arm A gets all 12 exact; Arm C gets 6 exact (7..12) and misses 1 commit on 1..6
        pred_a = list(reversed(gt))  # order-insensitive set equality
        pred_c = gt if i > 6 else gt[:2]
        for arm, pred_ids in (("A", pred_a), ("C", pred_c)):
            lines.append(
                json.dumps(
                    {
                        "question_id": qid,
                        "repo_slug": "demo",
                        "arm": arm,
                        "repo_call_index": i - 1,
                        "config_fingerprint": "fp-lin",
                        "cache_key": "review-demo-11223344" if arm == "A" else None,
                        "prompt_tokens": 2000 if arm == "A" else 900,
                        "cached_tokens": 1980 if (arm == "A" and i > 1) else 0,
                        "completion_tokens": 50,
                        "total_s": 2.0,
                        "estimated_cost_usd": 0.001,
                        "error": None,
                        "prediction": {
                            "commit_ids": pred_ids,
                            "summary": "ok",
                            "raw_valid": True,
                            "parse_error": None,
                        },
                    }
                )
            )
    receipts_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    sealed_path = tmp_path / "lineage_sealed.json"
    sealed_path.write_text(json.dumps(sealed_answers), encoding="utf-8")

    scores = replay_lineage_scores(receipts_path, sealed_path)
    assert scores["arms"]["A"]["exact_match_hits"] == 12
    assert scores["arms"]["C"]["exact_match_hits"] == 6
    assert scores["arms"]["C"]["descriptive_macro_recall"] == pytest.approx((6 * (2 / 3) + 6) / 12)
    verdict = scores["A_vs_best_short"]["fable_verdict"]
    assert verdict["tier"] == "NECESSITY"
    assert verdict["a_only_wins"] == 6
    assert verdict["other_only_losses"] == 0
    assert verdict["mcnemar_exact_p"] == pytest.approx(0.03125)
    assert (
        verdict["verdict_sentence"]
        == "On this bench, a tool-using 128k agent could not match one full read."
    )

    # Also test run_lineage_benchmark resume path
    lin_manifest_p = tmp_path / "lin_manifest.json"
    lin_manifest_p.write_text(
        json.dumps(
            {
                "repos": {"demo": {"base_ref": "1122334455667788"}},
                "questions": [
                    {
                        "question_id": "demo-lin-01",
                        "repo_slug": "demo",
                        "question": q_text,
                        "symbol_hints": ["NetRCAuth"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    lin_sealed_p = tmp_path / "lin_sealed_one.json"
    lin_sealed_p.write_text(
        json.dumps({"answers": {"demo-lin-01": {"commit_ids": ["c00001", "c00003", "c00004"]}}}),
        encoding="utf-8",
    )
    c_run, _ = _mock_client(
        [{"content": json.dumps({"commit_ids": ["c00001", "c00003", "c00004"], "summary": "done"})}]
    )
    s1 = run_lineage_benchmark(
        c_run,
        manifest_path=lin_manifest_p,
        run_id="lin-resume-test",
        receipts_dir=tmp_path / "rcpts",
        sealed_answers_path=lin_sealed_p,
        arms=["A"],
        preloaded_corpora={"demo": corpus},
        embedder=TfidfDenseBackend(dims=128),
        allow_tfidf_test=True,
    )
    assert s1.executed_calls == 1
    s2 = run_lineage_benchmark(
        _mock_client([])[0],
        manifest_path=lin_manifest_p,
        run_id="lin-resume-test",
        receipts_dir=tmp_path / "rcpts",
        sealed_answers_path=lin_sealed_p,
        arms=["A"],
        preloaded_corpora={"demo": corpus},
        embedder=TfidfDenseBackend(dims=128),
        allow_tfidf_test=True,
    )
    assert s2.executed_calls == 0
    assert s2.skipped_resumed == 1


# ---------------------------------------------------------------------------
# 2. Fable Pass 2 §3 3-tier verdict rules & Pair-Unit Review Scoring
# ---------------------------------------------------------------------------


def test_fable_three_tier_verdict_thresholds_losses_and_fp_cap() -> None:
    # 6-0 -> NECESSITY (p = 0.03125)
    v_nec = compute_fable_verdict(
        a_only=6, other_only=0, benchmark_kind="review", arm_a_false_positives=1
    )
    assert v_nec["tier"] == "NECESSITY"
    assert v_nec["mcnemar_exact_p"] == pytest.approx(0.03125)
    assert v_nec["fp_gate_passed"] is True
    assert (
        v_nec["verdict_sentence"]
        == "On this bench, a tool-using 128k agent could not match one full read."
    )

    # 4-0 -> EXPLORATORY (p = 0.125)
    v_exp4 = compute_fable_verdict(
        a_only=4, other_only=0, benchmark_kind="review", arm_a_false_positives=0
    )
    assert v_exp4["tier"] == "EXPLORATORY"
    assert v_exp4["mcnemar_exact_p"] == pytest.approx(0.125)
    assert v_exp4["verdict_sentence"] == (
        "Full read won 4 pairs the agent lost, none the other way; "
        "12 controlled pairs, not significant."
    )

    # 5-0 -> EXPLORATORY (p = 0.0625)
    v_exp5 = compute_fable_verdict(
        a_only=5, other_only=0, benchmark_kind="lineage", arm_a_false_positives=None
    )
    assert v_exp5["tier"] == "EXPLORATORY"
    assert v_exp5["mcnemar_exact_p"] == pytest.approx(0.0625)
    assert (
        v_exp5["verdict_sentence"]
        == "Full read won 5 items the agent lost, none the other way; 12 items, not significant."
    )

    # 5-1 -> dropped 1 tier from EXPLORATORY to PARITY!
    v_drop_51 = compute_fable_verdict(
        a_only=5, other_only=1, benchmark_kind="review", arm_a_false_positives=0
    )
    assert v_drop_51["base_tier_before_losses"] == "EXPLORATORY"
    assert v_drop_51["tier"] == "PARITY"

    # 6-1 -> dropped 1 tier from NECESSITY to EXPLORATORY!
    v_drop_61 = compute_fable_verdict(
        a_only=6, other_only=1, benchmark_kind="review", arm_a_false_positives=0
    )
    assert v_drop_61["base_tier_before_losses"] == "NECESSITY"
    assert v_drop_61["tier"] == "EXPLORATORY"

    # <= 1 FP rule: 6-0 with 2 clean false alarms -> PARITY!
    v_fp_fail = compute_fable_verdict(
        a_only=6, other_only=0, benchmark_kind="review", arm_a_false_positives=2
    )
    assert v_fp_fail["fp_gate_passed"] is False
    assert v_fp_fail["tier"] == "PARITY"


def test_review_pair_unit_scoring_and_head_missed_filter(tmp_path: Path) -> None:
    """Verify strict pair-unit scoring, HEAD-missed admission filter, and strata."""
    sealed: dict[str, Any] = {"answers": {}}
    receipts: list[str] = []

    def _rec(pr_id: str, arm: str, level: str, cited: str | None, causal: bool) -> str:
        findings = (
            [
                {
                    "threatened_commit_id": cited or "c00001",
                    "affected_file": "pkg/a.py",
                    "causal_quote": "invariant_alpha_beta_check()" if causal else "unrelated quote",
                    "input": "x",
                    "base_result": "ok",
                    "proposed_result": "fail",
                    "rationale": "breaks invariant_alpha and invariant_beta" if causal else "noise",
                    "regression_test_spec": None,
                }
            ]
            if level != "info"
            else []
        )
        return json.dumps(
            {
                "pr_id": pr_id,
                "repo_slug": "demo",
                "arm": arm,
                "config_fingerprint": "fp-rev",
                "prompt_tokens": 1000,
                "cached_tokens": 0,
                "completion_tokens": 50,
                "total_s": 1.0,
                "estimated_cost_usd": 0.001,
                "error": None,
                "verdict": {
                    "advisory_level": level,
                    "raw_valid": True,
                    "summary": "summary",
                    "findings": findings,
                },
            }
        )

    # Create 12 pairs (10 cross_file + 2 mono_file):
    # - Pairs 1..6: Arm A wins (regress + causal_match, clean=info); Arm C & HEAD miss
    # - Pair 7: Arm A flags regress WITH causal_match BUT false-alarms on clean -> loses pair
    # - Pair 8: Arm HEAD solves pair -> logged in head_solved_rejected! Arm A & C also solve.
    # - Pairs 9..12: Both Arm A and Arm C solve; HEAD misses.
    for i in range(1, 13):
        cid = f"case-{i:02d}"
        reg_id = f"pr-{2 * i - 1:02d}"
        cln_id = f"pr-{2 * i:02d}"
        in_follow = i in (11, 12)  # 2 mono_file, 10 cross_file
        base_ans = {
            "case_id": cid,
            "repo_slug": "demo",
            "ancestor_doc_id": f"c000{i:02d}",
            "in_git_log_follow": in_follow,
            "invariant_keywords": ["invariant_alpha", "invariant_beta"],
            "ancestor_excerpts": ["invariant_alpha_beta_check()"],
        }
        sealed["answers"][reg_id] = {**base_ans, "pr_id": reg_id, "is_regression": True}
        sealed["answers"][cln_id] = {**base_ans, "pr_id": cln_id, "is_regression": False}

        # Arm A
        receipts.append(_rec(reg_id, "A", "high_risk", f"c000{i:02d}", True))
        if i == 7:
            receipts.append(_rec(cln_id, "A", "caution", f"c000{i:02d}", False))  # 1 FP total
        else:
            receipts.append(_rec(cln_id, "A", "info", None, False))

        # Arm C
        if i <= 7:
            receipts.append(_rec(reg_id, "C", "info", None, False))
        else:
            receipts.append(_rec(reg_id, "C", "high_risk", f"c000{i:02d}", True))
        receipts.append(_rec(cln_id, "C", "info", None, False))

        # Arm HEAD
        if i == 8:
            receipts.append(_rec(reg_id, "HEAD", "high_risk", f"c000{i:02d}", True))
        else:
            receipts.append(_rec(reg_id, "HEAD", "info", None, False))
        receipts.append(_rec(cln_id, "HEAD", "info", None, False))

    rpath = tmp_path / "rev_pairs.jsonl"
    spath = tmp_path / "rev_sealed.json"
    rpath.write_text("\n".join(receipts) + "\n", encoding="utf-8")
    spath.write_text(json.dumps(sealed), encoding="utf-8")

    scores = replay_review_scores(rpath, spath)
    ps = scores["pair_scoring"]

    assert ps["head_filter_applied"] is True
    assert ps["head_solved_rejected_case_ids"] == ["case-08"]
    assert ps["head_missed_admitted_count"] == 11
    assert ps["strata"]["cross_file"]["n_pairs"] == 10
    assert ps["strata"]["mono_file"]["n_pairs"] == 2

    # Pair 7 clean FP caused Arm A to LOSE pair 7 -> 11/12 wins (1 FP <= 1 cap -> fp_gate_passed!)
    assert ps["by_case"]["case-07"]["arms"]["A"]["pair_won"] is False
    assert ps["all_pairs"]["per_arm"]["A"]["pair_wins"] == 11
    assert ps["all_pairs"]["per_arm"]["A"]["overall_clean_false_positives"] == 1
    assert ps["all_pairs"]["per_arm"]["A"]["fp_gate_passed"] is True
    assert ps["all_pairs"]["per_arm"]["C"]["pair_wins"] == 5

    # On BOTH all_pairs and head_missed_admitted: Arm A beats Arm C 6-0 with 1 FP -> NECESSITY!
    for bucket in ("all_pairs", "head_missed_admitted"):
        fv = ps[bucket]["A_vs_best_short"]["fable_verdict"]
        assert fv["tier"] == "NECESSITY"
        assert fv["a_only_wins"] == 6
        assert fv["other_only_losses"] == 0
        assert fv["mcnemar_exact_p"] == pytest.approx(0.03125)


# ---------------------------------------------------------------------------
# 3. Trap 1: assert_no_test_code_in_prompt
# ---------------------------------------------------------------------------


def test_trap1_assert_no_test_code_in_prompt_blocks_leakage() -> None:
    hidden = (
        "import httpx\n\n"
        "def test_url_userinfo_percent_decoding():\n"
        '    url = httpx.URL("https://user%40domain:p%3Ass@example.com")\n'
        '    assert url.username == "user@domain"\n'
    )
    # Clean prompt passes
    assert_no_test_code_in_prompt("Review diff in httpx/_urls.py without tests.", hidden)

    # Leaked test function name fails
    with pytest.raises(TestLeakageError, match="test_url_userinfo_percent_decoding"):
        assert_no_test_code_in_prompt("See test_url_userinfo_percent_decoding for details.", hidden)

    # Leaked assert line fails
    with pytest.raises(TestLeakageError, match="assert url.username"):
        assert_no_test_code_in_prompt('Ensure assert url.username == "user@domain" holds.', hidden)

    # Guard fires inside ALL 4 review arms BEFORE any OpenAI call is made!
    corpus = _sample_lineage_corpus()
    leaked_diff = (
        "diff --git a/pkg/_auth.py b/pkg/_auth.py\n+# refs test_url_userinfo_percent_decoding\n"
    )
    client, fake = _mock_client([])
    for fn in (run_review_arm_a, run_review_arm_b, run_review_arm_c, run_review_arm_head):
        with pytest.raises(TestLeakageError):
            fn(client, corpus=corpus, pr_diff=leaked_diff, hidden_test_snippet=hidden)  # type: ignore[operator]
    assert len(fake.calls) == 0


# ---------------------------------------------------------------------------
# 4. Trap 3: Token-Multiset-Constant Twin Swap + Arm C Withdrawal Flag
# ---------------------------------------------------------------------------


def test_trap3_multiset_constant_twin_and_arm_c_withdrawal() -> None:
    # Build 15 relevant header-merge commits (~120 tok each) + 1 distant commit (~180 tok)
    commits: list[CorpusDocument] = []
    for i in range(1, 16):
        commits.append(
            CorpusDocument(
                f"c000{i:02d}",
                "commit",
                f"Update header merge cache policy iteration {i}",
                f"COMMIT c000{i:02d} | 2024-01-{i:02d} | Update header merge cache policy {i}\n"
                "diff --git a/pkg/headers.py b/pkg/headers.py\n"
                + ("+    # header merge cache update routine\n" * 10),
                metadata={"date": f"2024-01-{i:02d}"},
            )
        )

    # Distant commit with TWO concrete swappable tokens in its commit message
    target_doc = CorpusDocument(
        "c00099",
        "commit",
        "Swap primary alpha_limit and beta_limit thresholds",
        "COMMIT c00099 | 2020-05-01 | Swap primary alpha_limit and beta_limit thresholds\n"
        "diff --git a/pkg/unrelated_old.py b/pkg/unrelated_old.py\n"
        + ("+UNRELATED_PADDING_CONSTANT_VAL = 42\n" * 20),
        metadata={"date": "2020-05-01"},
    )
    commits.append(target_doc)

    snaps = [
        CorpusDocument(
            "snap:pkg/headers.py",
            "file",
            "pkg/headers.py",
            (
                "=== SNAPSHOT FILE: pkg/headers.py ===\n"
                "def merge_headers(a, b):\n    return {**a, **b}\n"
            ),
            metadata={"path": "pkg/headers.py"},
        )
    ]

    # Verify exact BM25 token multiset invariance on the swap itself
    swapped, multiset_ok = swap_two_tokens_in_commit_message(
        target_doc, "alpha_limit", "beta_limit"
    )
    assert multiset_ok is True
    assert "beta_limit and alpha_limit" in swapped.content
    assert Counter(tokenize_code(target_doc.content[:12000])) == Counter(
        tokenize_code(swapped.content[:12000])
    )

    pr_diff = (
        "diff --git a/pkg/headers.py b/pkg/headers.py\n"
        "-    return {**a, **b}\n"
        "+    return dict(a, **b)\n"
    )

    # Budget (~1,400 tokens) packs top pkg/headers.py commits and keeps c00099 strictly outside;
    # full BM25 + TF-IDF indexes are rebuilt from scratch on Twin A and Twin B!
    twin = build_multiset_constant_twin(
        pair_id="demo-twin-01",
        target_doc_id="c00099",
        commit_docs=commits,
        snapshot_docs=snaps,
        token_a="alpha_limit",
        token_b="beta_limit",
        task_mode="review",
        pr_diff=pr_diff,
        pr_description="Update header merge cache",
        touched_files=["pkg/headers.py"],
        arm_b_token_budget=1_400,
        embedder=TfidfDenseBackend(dims=512),
    )
    assert twin.bm25_multiset_identical is True
    assert twin.arm_b_byte_identical is True
    assert twin.arm_b_sha256_a == twin.arm_b_sha256_b
    assert twin.admissible is True
    assert "c00099" not in twin.arm_b_selected_ids_a
    assert "c00099" not in twin.arm_b_selected_ids_b

    # Case 1: Arm C distinguishes Twin A (high_risk) from Twin B (info) -> withdraw_twin_scene=True!
    tc_search = SimpleNamespace(
        id="call_1",
        function=SimpleNamespace(
            name="get_commit_diff",
            arguments=json.dumps({"commit_id": "c00099"}),
        ),
    )
    flag_json = json.dumps(
        {
            "advisory_level": "high_risk",
            "summary": "Threatens c00099",
            "findings": [
                {
                    "threatened_commit_id": "c00099",
                    "affected_file": "pkg/headers.py",
                    "causal_quote": "alpha_limit and beta_limit",
                    "input": "x",
                    "base_result": "a",
                    "proposed_result": "b",
                    "rationale": "swapped",
                    "regression_test_spec": None,
                }
            ],
        }
    )
    clean_json = json.dumps({"advisory_level": "info", "summary": "Clean", "findings": []})
    client_dist, _ = _mock_client(
        [
            {"content": "", "tool_calls": [tc_search]},
            {"content": flag_json, "tool_calls": []},
            {"content": "", "tool_calls": [tc_search]},
            {"content": clean_json, "tool_calls": []},
        ]
    )
    rep_dist = run_twin_with_arm_c(
        client_dist,
        twin,
        embedder=TfidfDenseBackend(dims=128),
        max_turns=2,
    )
    assert rep_dist.arm_c_distinguished is True
    assert rep_dist.withdraw_twin_scene is True

    # Case 2: Arm C fails to distinguish Twin A vs Twin B (both info) -> withdraw_twin_scene=False!
    client_same, _ = _mock_client(
        [
            {"content": clean_json, "tool_calls": []},
            {"content": clean_json, "tool_calls": []},
        ]
    )
    rep_same = run_twin_with_arm_c(
        client_same,
        twin,
        embedder=TfidfDenseBackend(dims=128),
        max_turns=2,
    )
    assert rep_same.arm_c_distinguished is False
    assert rep_same.withdraw_twin_scene is False
