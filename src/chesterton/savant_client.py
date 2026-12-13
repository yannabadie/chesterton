"""SubQ Savant 1.4 client with 2M-4M cold/warm prefix caching and Responses API support."""

from __future__ import annotations

import contextlib
import datetime as dt
import fcntl
import json
import os
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx
from openai import OpenAI

DEFAULT_BASE_URL = "https://api.subq.ai/v1"
DEFAULT_MODEL = "subq-savant-1.4"
DEFAULT_BIG_CALL_LOCK = Path("/tmp/subq_savant_big_call.lock")
DEFAULT_TPM_WINDOW_PATH = Path("/tmp/subq_savant_tpm_window.json")
BIG_CALL_CHAR_THRESHOLD = 3_000_000  # ~850k+ tokens: serialize to stay under 5M concurrent cap
ORG_SAFE_INPUT_TPM = 4_400_000  # headroom under SubQ's 5,000,000 input tokens/min org limit
TPM_WINDOW_SECONDS = 66.0  # 60s rolling window + 6s clock/gateway skew margin
CONSERVATIVE_CHARS_PER_TOKEN = 2.8  # conservative upper bound for pre-call token reservation


def _load_tpm_entries(window_path: Path, now_s: float) -> list[dict[str, float | int]]:
    if not window_path.exists():
        return []
    try:
        raw = json.loads(window_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(raw, list):
        return []
    cutoff = now_s - TPM_WINDOW_SECONDS
    entries: list[dict[str, float | int]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        ts = item.get("ts")
        toks = item.get("tokens")
        if isinstance(ts, (int, float)) and isinstance(toks, (int, float)) and ts > cutoff:
            entries.append({"ts": float(ts), "tokens": int(toks)})
    entries.sort(key=lambda e: float(e["ts"]))
    return entries


def _save_tpm_entries(window_path: Path, entries: list[dict[str, float | int]]) -> None:
    window_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = window_path.with_suffix(window_path.suffix + ".tmp")
    tmp.write_text(json.dumps(entries), encoding="utf-8")
    tmp.replace(window_path)


def _pace_big_call_tpm(
    window_path: Path | None,
    payload_chars: int,
    *,
    enforce_cutoff: bool = True,
) -> tuple[float, int] | None:
    """Wait until a large (>~850k token) request fits safely inside SubQ's 5M input-TPM limit.

    Must be called while holding `_maybe_serialize`'s exclusive flock so concurrent local
    processes share the rolling window file atomically.
    """
    if window_path is None or payload_chars < BIG_CALL_CHAR_THRESHOLD:
        return None
    est_tokens = max(1, int(payload_chars / CONSERVATIVE_CHARS_PER_TOKEN))
    while True:
        now_s = time.time()
        entries = _load_tpm_entries(window_path, now_s)
        used = sum(int(e["tokens"]) for e in entries)
        if not entries or used + est_tokens <= ORG_SAFE_INPUT_TPM:
            entries.append({"ts": now_s, "tokens": est_tokens})
            _save_tpm_entries(window_path, entries)
            return (now_s, est_tokens)
        oldest_ts = float(entries[0]["ts"])
        wait_s = max(1.0, (oldest_ts + TPM_WINDOW_SECONDS) - now_s)
        time.sleep(wait_s)
        if enforce_cutoff:
            _enforce_free_window_guard()


def _finalize_tpm_entry(
    window_path: Path | None,
    reservation: tuple[float, int] | None,
    actual_prompt_tokens: int,
) -> None:
    """Replace the pre-call estimate with actual prompt_tokens anchored at completion time."""
    if window_path is None or reservation is None:
        return
    reserved_ts, reserved_tokens = reservation
    now_s = time.time()
    entries = _load_tpm_entries(window_path, now_s)
    replaced = False
    for entry in entries:
        if float(entry["ts"]) == reserved_ts and int(entry["tokens"]) == reserved_tokens:
            entry["ts"] = now_s
            entry["tokens"] = actual_prompt_tokens if actual_prompt_tokens > 0 else reserved_tokens
            replaced = True
            break
    if not replaced:
        entries.append(
            {
                "ts": now_s,
                "tokens": actual_prompt_tokens if actual_prompt_tokens > 0 else reserved_tokens,
            }
        )
    entries.sort(key=lambda e: float(e["ts"]))
    _save_tpm_entries(window_path, entries)


@contextlib.contextmanager
def _maybe_serialize(lock_path: Path | None, payload_chars: int) -> Iterator[None]:
    """Serialize large (>~850k token) Savant requests across local workers to avoid 429s."""
    if lock_path is None or payload_chars < BIG_CALL_CHAR_THRESHOLD:
        yield
        return
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


# Standard post-preview pricing (USD per 1M tokens) from docs.subq.ai
PRICE_INPUT_PER_MTOK = 0.10
PRICE_CACHED_PER_MTOK = 0.01
PRICE_OUTPUT_PER_MTOK = 0.50

ReasoningEffort = Literal["low", "high", "max"]


# Hard cutoff 14 minutes before free-preview expiry (2026-12-14T07:59:00Z = 08:59 Paris).
# After this timestamp, live API calls require explicit ALLOW_PAID_SUBQ=1.
FREE_PREVIEW_CUTOFF_UTC = dt.datetime(2026, 12, 14, 7, 45, 0, tzinfo=dt.UTC)


class PaidCallBlockedError(RuntimeError):
    """Raised when a live SubQ API call is attempted past the free cutoff without approval."""


class IncompleteResponseError(RuntimeError):
    """Raised when Savant stops on max_tokens or returns empty visible content."""


def _enforce_free_window_guard() -> None:
    if os.environ.get("ALLOW_PAID_SUBQ") == "1":
        return
    now = dt.datetime.now(dt.UTC)
    if now >= FREE_PREVIEW_CUTOFF_UTC:
        raise PaidCallBlockedError(
            f"Refused SubQ API call at {now.isoformat()} (past free cutoff "
            f"{FREE_PREVIEW_CUTOFF_UTC.isoformat()}). Set ALLOW_PAID_SUBQ=1 after owner approval."
        )


@dataclass(frozen=True)
class SavantConfig:
    api_key: str
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    timeout_s: float = 900.0
    max_retries: int = 0
    big_call_lock: Path | None = DEFAULT_BIG_CALL_LOCK
    tpm_window_path: Path | None = DEFAULT_TPM_WINDOW_PATH

    @classmethod
    def from_env(cls, *, model: str = DEFAULT_MODEL, timeout_s: float = 900.0) -> SavantConfig:
        api_key = os.environ.get("SUBQ_API_KEY", "").strip()
        if not api_key:
            raise ValueError("SUBQ_API_KEY environment variable is required.")
        base_url = os.environ.get("SUBQ_BASE_URL", DEFAULT_BASE_URL).strip().rstrip("/")
        return cls(api_key=api_key, base_url=base_url, model=model, timeout_s=timeout_s)


@dataclass(frozen=True)
class SavantResult:
    endpoint: Literal["chat_completions", "responses"]
    model: str
    content: str
    reasoning: str
    finish_reason: str
    response_id: str | None
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    ttft_s: float | None
    total_s: float

    @property
    def cache_hit_rate(self) -> float:
        if self.prompt_tokens <= 0:
            return 0.0
        return self.cached_tokens / self.prompt_tokens

    @property
    def estimated_standard_cost_usd(self) -> float:
        uncached = max(0, self.prompt_tokens - self.cached_tokens)
        return (
            (uncached / 1_000_000) * PRICE_INPUT_PER_MTOK
            + (self.cached_tokens / 1_000_000) * PRICE_CACHED_PER_MTOK
            + (self.completion_tokens / 1_000_000) * PRICE_OUTPUT_PER_MTOK
        )


class SavantClient:
    """Client for SubQ Savant 1.4 supporting both Chat Completions and Responses API."""

    def __init__(
        self,
        config: SavantConfig,
        *,
        openai_client: OpenAI | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.config = config
        self._openai = openai_client or OpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=config.timeout_s,
            max_retries=config.max_retries,
        )
        self._is_mock_openai = openai_client is not None
        self._is_mock_http = http_client is not None
        self._http = http_client or httpx.Client(
            base_url=config.base_url,
            headers={"Authorization": f"Bearer {config.api_key}"},
            timeout=httpx.Timeout(config.timeout_s, connect=30.0),
        )

    def chat_stream(
        self,
        *,
        system_prompt: str,
        corpus_prefix: str,
        question: str,
        cache_key: str | None = None,
        reasoning_effort: ReasoningEffort = "high",
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
        fail_on_truncation: bool = True,
    ) -> SavantResult:
        """Send a streaming Chat Completions request with deterministic prefix placement.

        Placing `corpus_prefix` strictly ahead of `question` with a shared `cache_key`
        (sent via both `prompt_cache_key` and `x-session-id`) enables ~99.9% cache hits
        on subsequent turns over a 2M-4M token context.
        """
        if not self._is_mock_openai:
            _enforce_free_window_guard()
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"{corpus_prefix}\n\n---\nQUESTION:\n{question}"},
        ]
        extra_body: dict[str, Any] = {"reasoning_effort": reasoning_effort}
        extra_headers: dict[str, str] = {}
        if cache_key:
            extra_body["prompt_cache_key"] = cache_key
            extra_headers["x-session-id"] = cache_key

        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            "extra_body": extra_body,
        }
        if extra_headers:
            kwargs["extra_headers"] = extra_headers
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if response_format is not None:
            kwargs["response_format"] = response_format

        payload_chars = len(corpus_prefix) + len(question)
        ttft_s: float | None = None
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        finish_reason = "unknown"
        response_id: str | None = None
        usage: Any = None

        with _maybe_serialize(self.config.big_call_lock, payload_chars):
            tpm_reservation: tuple[float, int] | None = None
            if not self._is_mock_openai:
                _enforce_free_window_guard()
                tpm_reservation = _pace_big_call_tpm(
                    self.config.tpm_window_path,
                    payload_chars,
                    enforce_cutoff=True,
                )
            t0 = time.perf_counter()
            try:
                stream = self._openai.chat.completions.create(**kwargs)
                for event in stream:
                    if getattr(event, "id", None) and response_id is None:
                        response_id = event.id
                    if getattr(event, "usage", None) is not None:
                        usage = event.usage
                    choices = getattr(event, "choices", None) or []
                    if not choices:
                        continue
                    choice = choices[0]
                    if getattr(choice, "finish_reason", None):
                        finish_reason = choice.finish_reason
                    delta = getattr(choice, "delta", None)
                    if delta is None:
                        continue
                    r_chunk = getattr(delta, "reasoning", None) or getattr(
                        delta, "reasoning_content", None
                    )
                    if r_chunk:
                        if ttft_s is None:
                            ttft_s = time.perf_counter() - t0
                        reasoning_parts.append(r_chunk)
                    c_chunk = getattr(delta, "content", None)
                    if c_chunk:
                        if ttft_s is None:
                            ttft_s = time.perf_counter() - t0
                        content_parts.append(c_chunk)
            finally:
                if tpm_reservation is not None:
                    actual_toks = int(getattr(usage, "prompt_tokens", 0) or 0)
                    _finalize_tpm_entry(self.config.tpm_window_path, tpm_reservation, actual_toks)

        total_s = time.perf_counter() - t0
        content = "".join(content_parts)
        reasoning = "".join(reasoning_parts)

        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        p_details = getattr(usage, "prompt_tokens_details", None)
        c_details = getattr(usage, "completion_tokens_details", None)
        cached_tokens = int(getattr(p_details, "cached_tokens", 0) or 0)
        reasoning_tokens = int(getattr(c_details, "reasoning_tokens", 0) or 0)

        if fail_on_truncation and (finish_reason == "length" or not content.strip()):
            raise IncompleteResponseError(
                f"Savant chat response incomplete: finish_reason={finish_reason!r}, "
                f"content_len={len(content)}, reasoning_tokens={reasoning_tokens}"
            )

        return SavantResult(
            endpoint="chat_completions",
            model=self.config.model,
            content=content,
            reasoning=reasoning,
            finish_reason=finish_reason,
            response_id=response_id,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            reasoning_tokens=reasoning_tokens,
            ttft_s=ttft_s,
            total_s=total_s,
        )

    def responses_create(
        self,
        *,
        input_text: str,
        instructions: str | None = None,
        previous_response_id: str | None = None,
        cache_key: str | None = None,
        reasoning_effort: ReasoningEffort = "high",
        max_output_tokens: int | None = None,
        fail_on_truncation: bool = True,
    ) -> SavantResult:
        """Call SubQ's stateful POST /v1/responses endpoint for server-managed history."""
        if not self._is_mock_http:
            _enforce_free_window_guard()
        payload: dict[str, Any] = {
            "model": self.config.model,
            "input": input_text,
            "reasoning": {"effort": reasoning_effort},
        }
        if instructions is not None:
            payload["instructions"] = instructions
        if previous_response_id is not None:
            payload["previous_response_id"] = previous_response_id
        if cache_key is not None:
            payload["prompt_cache_key"] = cache_key
        if max_output_tokens is not None:
            payload["max_output_tokens"] = max_output_tokens

        headers = {"x-session-id": cache_key} if cache_key else {}
        t0 = time.perf_counter()
        if not self._is_mock_http:
            _enforce_free_window_guard()
        resp = self._http.post("/responses", json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()
        total_s = time.perf_counter() - t0

        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        for item in data.get("output") or []:
            item_type = item.get("type")
            if item_type == "reasoning":
                for s in item.get("summary") or []:
                    if isinstance(s, dict) and s.get("text"):
                        reasoning_parts.append(s["text"])
                if isinstance(item.get("content"), str):
                    reasoning_parts.append(item["content"])
            elif item_type == "message":
                for part in item.get("content") or []:
                    if isinstance(part, dict) and part.get("text"):
                        content_parts.append(part["text"])

        content = "".join(content_parts)
        reasoning = "".join(reasoning_parts)
        status = str(data.get("status") or "unknown")
        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("input_tokens") or 0)
        completion_tokens = int(usage.get("output_tokens") or 0)
        cached_tokens = int((usage.get("input_tokens_details") or {}).get("cached_tokens") or 0)
        reasoning_tokens = int(
            (usage.get("output_tokens_details") or {}).get("reasoning_tokens") or 0
        )

        if fail_on_truncation and (status == "incomplete" or not content.strip()):
            raise IncompleteResponseError(
                f"Savant responses API incomplete: status={status!r}, "
                f"details={data.get('incomplete_details')}, content_len={len(content)}"
            )

        return SavantResult(
            endpoint="responses",
            model=self.config.model,
            content=content,
            reasoning=reasoning,
            finish_reason=status,
            response_id=data.get("id"),
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            reasoning_tokens=reasoning_tokens,
            ttft_s=None,
            total_s=total_s,
        )
