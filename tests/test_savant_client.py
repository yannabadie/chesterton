"""Unit tests for SavantClient (Chat Completions caching, Responses API, truncation guard)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from contextmax_kit.savant_client import (
    IncompleteResponseError,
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
