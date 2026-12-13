"""Unit tests for SavantClient (Chat Completions caching, Responses API, truncation guard)."""

from __future__ import annotations

import contextlib
import datetime as dt
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from chesterton import savant_client
from chesterton.savant_client import (
    FREE_PREVIEW_CUTOFF_UTC,
    IncompleteResponseError,
    PaidCallBlockedError,
    SavantClient,
    SavantConfig,
)


class _FakeCompletions:
    def __init__(self, events: list[Any]) -> None:
        self._events = events
        self.last_kwargs: dict[str, Any] = {}

    def create(self, **kwargs: Any) -> Any:
        self.last_kwargs = kwargs
        return iter(self._events)


class _FakeOpenAI:
    def __init__(self, events: list[Any]) -> None:
        self.completions = _FakeCompletions(events)
        self.chat = SimpleNamespace(completions=self.completions)


def _stream_events(
    *,
    content: str = "OK",
    reasoning: str = "thinking",
    finish_reason: str = "stop",
    prompt_tokens: int = 3_000_000,
    cached_tokens: int = 2_999_000,
    completion_tokens: int = 200,
    reasoning_tokens: int = 120,
) -> list[Any]:
    return [
        SimpleNamespace(
            id="chatcmpl-1",
            usage=None,
            choices=[
                SimpleNamespace(
                    finish_reason=None,
                    delta=SimpleNamespace(reasoning=reasoning, content=None),
                )
            ],
        ),
        SimpleNamespace(
            id="chatcmpl-1",
            usage=None,
            choices=[
                SimpleNamespace(
                    finish_reason=finish_reason,
                    delta=SimpleNamespace(reasoning=None, content=content),
                )
            ],
        ),
        SimpleNamespace(
            id="chatcmpl-1",
            usage=SimpleNamespace(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                prompt_tokens_details=SimpleNamespace(cached_tokens=cached_tokens),
                completion_tokens_details=SimpleNamespace(reasoning_tokens=reasoning_tokens),
            ),
            choices=[],
        ),
    ]


def test_chat_stream_tracks_cache_key_and_metrics() -> None:
    fake = _FakeOpenAI(_stream_events())
    client = SavantClient(SavantConfig(api_key="test-key"), openai_client=fake)  # type: ignore[arg-type]

    res = client.chat_stream(
        system_prompt="sys",
        corpus_prefix="LARGE_PREFIX",
        question="Find link",
        cache_key="sess-42",
        reasoning_effort="high",
    )

    assert res.content == "OK"
    assert res.reasoning == "thinking"
    assert res.prompt_tokens == 3_000_000
    assert res.cached_tokens == 2_999_000
    assert res.cache_hit_rate == pytest.approx(2_999_000 / 3_000_000)
    assert res.estimated_standard_cost_usd == pytest.approx(0.03019, rel=1e-3)
    assert fake.completions.last_kwargs["extra_body"]["prompt_cache_key"] == "sess-42"
    assert fake.completions.last_kwargs["extra_headers"]["x-session-id"] == "sess-42"


def test_chat_stream_raises_on_length_truncation() -> None:
    fake = _FakeOpenAI(_stream_events(content="", finish_reason="length"))
    client = SavantClient(SavantConfig(api_key="test-key"), openai_client=fake)  # type: ignore[arg-type]

    with pytest.raises(IncompleteResponseError):
        client.chat_stream(
            system_prompt="sys",
            corpus_prefix="PREFIX",
            question="Q",
        )


def test_responses_create_parses_stateful_turn() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["headers"] = dict(request.headers)
        return httpx.Response(
            200,
            json={
                "id": "resp_abc123",
                "status": "completed",
                "output": [
                    {"type": "reasoning", "summary": [{"text": "step 1"}]},
                    {"type": "message", "content": [{"type": "output_text", "text": "Answer"}]},
                ],
                "usage": {
                    "input_tokens": 2_500_000,
                    "output_tokens": 150,
                    "input_tokens_details": {"cached_tokens": 2_490_000},
                    "output_tokens_details": {"reasoning_tokens": 90},
                },
            },
        )

    http = httpx.Client(base_url="https://api.subq.ai/v1", transport=httpx.MockTransport(handler))
    client = SavantClient(SavantConfig(api_key="test-key"), http_client=http)

    res = client.responses_create(
        input_text="Follow up",
        previous_response_id="resp_prev",
        cache_key="sess-99",
    )

    assert captured["path"] == "/v1/responses"
    assert captured["headers"]["x-session-id"] == "sess-99"
    assert res.response_id == "resp_abc123"
    assert res.content == "Answer"
    assert res.cache_hit_rate == pytest.approx(2_490_000 / 2_500_000)


def test_savant_config_defaults_to_zero_retries() -> None:
    cfg = SavantConfig(api_key="test-key")
    assert cfg.max_retries == 0


def test_chat_stream_enforces_cutoff_after_acquiring_lock(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """If the clock crosses FREE_PREVIEW_CUTOFF_UTC while waiting for the lock, block the call."""
    before_cutoff = FREE_PREVIEW_CUTOFF_UTC - dt.timedelta(seconds=30)
    after_cutoff = FREE_PREVIEW_CUTOFF_UTC + dt.timedelta(seconds=5)
    state = {"now": before_cutoff, "lock_entered": False, "api_called": False}

    class _StepDateTime(dt.datetime):
        @classmethod
        def now(cls, tz: dt.tzinfo | None = None) -> dt.datetime:
            cur = state["now"]
            return cur if tz is not None else cur.replace(tzinfo=None)

    @contextlib.contextmanager
    def _advancing_lock(lock_path: Path | None, payload_chars: int) -> Iterator[None]:
        assert lock_path is not None
        assert payload_chars > 0
        state["lock_entered"] = True
        # Simulate waiting on the lock until after the free-window cutoff
        state["now"] = after_cutoff
        yield

    class _NeverCalledCompletions:
        def create(self, **kwargs: Any) -> Any:
            state["api_called"] = True
            raise AssertionError("OpenAI completions.create must NOT be called past cutoff!")

    fake = SimpleNamespace(chat=SimpleNamespace(completions=_NeverCalledCompletions()))
    monkeypatch.delenv("ALLOW_PAID_SUBQ", raising=False)
    monkeypatch.setattr(savant_client.dt, "datetime", _StepDateTime)
    monkeypatch.setattr(savant_client, "_maybe_serialize", _advancing_lock)

    client = SavantClient(
        SavantConfig(api_key="test-key", big_call_lock=tmp_path / "big.lock"),
        openai_client=fake,  # type: ignore[arg-type]
    )
    client._is_mock_openai = False

    with pytest.raises(PaidCallBlockedError):
        client.chat_stream(
            system_prompt="sys",
            corpus_prefix="PREFIX",
            question="Q",
        )

    assert state["lock_entered"] is True
    assert state["api_called"] is False


def test_responses_create_enforces_cutoff_before_http_post(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before_cutoff = FREE_PREVIEW_CUTOFF_UTC - dt.timedelta(seconds=10)
    after_cutoff = FREE_PREVIEW_CUTOFF_UTC + dt.timedelta(seconds=10)
    calls = {"n": 0, "http_called": False}

    class _StepDateTime(dt.datetime):
        @classmethod
        def now(cls, tz: dt.tzinfo | None = None) -> dt.datetime:
            calls["n"] += 1
            cur = before_cutoff if calls["n"] == 1 else after_cutoff
            return cur if tz is not None else cur.replace(tzinfo=None)

    def handler(request: httpx.Request) -> httpx.Response:
        calls["http_called"] = True
        raise AssertionError("HTTP post must NOT be called past cutoff!")

    monkeypatch.delenv("ALLOW_PAID_SUBQ", raising=False)
    monkeypatch.setattr(savant_client.dt, "datetime", _StepDateTime)

    http = httpx.Client(base_url="https://api.subq.ai/v1", transport=httpx.MockTransport(handler))
    client = SavantClient(SavantConfig(api_key="test-key"), http_client=http)
    client._is_mock_http = False

    with pytest.raises(PaidCallBlockedError):
        client.responses_create(input_text="Follow up")

    assert calls["n"] >= 2
    assert calls["http_called"] is False


def test_tpm_pacer_waits_when_exceeding_org_limit_and_updates_actual_tokens(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    window_path = tmp_path / "tpm_window.json"
    clock = {"t": 1000.0}
    sleeps: list[float] = []

    monkeypatch.setattr(savant_client.time, "time", lambda: clock["t"])

    def _fake_sleep(secs: float) -> None:
        sleeps.append(secs)
        clock["t"] += secs

    monkeypatch.setattr(savant_client.time, "sleep", _fake_sleep)

    # First 9.5M-char call (~3.39M est, 2.88M actual) proceeds without sleeping
    r1 = savant_client._pace_big_call_tpm(window_path, 9_500_000, enforce_cutoff=False)
    assert r1 is not None
    assert sleeps == []

    # Simulate 20s call duration, then finalize with actual 2.88M tokens
    clock["t"] += 20.0
    savant_client._finalize_tpm_entry(window_path, r1, 2_880_000)

    # Second 9.5M-char call (2.88M + 3.39M > 4.4M) must sleep ~66s from r1 completion
    r2 = savant_client._pace_big_call_tpm(window_path, 9_500_000, enforce_cutoff=False)
    assert r2 is not None
    assert len(sleeps) == 1
    assert sleeps[0] == pytest.approx(savant_client.TPM_WINDOW_SECONDS, abs=0.5)


def test_tpm_pacer_allows_two_medium_calls_then_paces_third(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    window_path = tmp_path / "tpm_window.json"
    clock = {"t": 2000.0}
    sleeps: list[float] = []

    monkeypatch.setattr(savant_client.time, "time", lambda: clock["t"])

    def _fake_sleep(secs: float) -> None:
        sleeps.append(secs)
        clock["t"] += secs

    monkeypatch.setattr(savant_client.time, "sleep", _fake_sleep)

    # httpx-sized call (~6.2M chars -> 2.21M est, 1.76M actual)
    r1 = savant_client._pace_big_call_tpm(window_path, 6_200_000, enforce_cutoff=False)
    clock["t"] += 15.0
    savant_client._finalize_tpm_entry(window_path, r1, 1_760_000)

    # Second call: 1.76M actual + 2.21M est = 3.97M <= 4.4M -> no sleep!
    r2 = savant_client._pace_big_call_tpm(window_path, 6_200_000, enforce_cutoff=False)
    assert sleeps == []
    clock["t"] += 15.0
    savant_client._finalize_tpm_entry(window_path, r2, 1_760_000)

    # Third call: 3.52M actual + 2.21M est = 5.73M > 4.4M -> waits until r1 expires
    r3 = savant_client._pace_big_call_tpm(window_path, 6_200_000, enforce_cutoff=False)
    assert r3 is not None
    assert len(sleeps) == 1
    assert sleeps[0] == pytest.approx(savant_client.TPM_WINDOW_SECONDS - 15.0, abs=0.5)
