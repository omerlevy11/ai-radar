import io
import json
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest

from ai_radar.classify import (
    Classifier,
    Label,
    LLMResponse,
    ProviderError,
    RateLimitPolicy,
    TokenBudget,
)
from ai_radar.evaluate import compute_metrics
from ai_radar.gemini import GeminiProvider
from ai_radar.items import NewsItem, read_items

VALID = json.dumps(
    {"label": "risk", "importance": 5, "reason": "r", "sector": None, "company": None}
)


def _item(item_id: str) -> NewsItem:
    data: dict[str, object] = {
        "id": item_id,
        "title": "t",
        "url": f"https://example.com/{item_id}",
        "source": "s",
        "category": None,
        "published_at": None,
        "summary": "s",
        "also_reported_by": [],
    }
    return read_items(io.StringIO(json.dumps(data))).items[0]


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


@dataclass
class ScriptedProvider:
    replies: list[str | Exception]
    calls: int = 0
    call_times: list[float] = field(default_factory=list)
    clock: FakeClock | None = None

    def complete(self, system: str, user: str, schema: dict[str, object]) -> LLMResponse:
        self.calls += 1
        if self.clock:
            self.call_times.append(self.clock.now)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return LLMResponse(text=reply, input_tokens=1, output_tokens=1)


def _limited() -> ProviderError:
    return ProviderError("Gemini API error 429", retryable=True)


def _classifier(provider: ScriptedProvider, clock: FakeClock, **policy: Any) -> Classifier:
    return Classifier(
        provider,
        TokenBudget(max_tokens=10_000),
        rate_limit=RateLimitPolicy(**policy),
        sleep=clock.sleep,
        clock=clock.time,
    )


def test_retryable_error_is_retried_with_backoff_then_succeeds() -> None:
    clock = FakeClock()
    provider = ScriptedProvider([_limited(), _limited(), VALID])

    run = _classifier(provider, clock, max_retries=3, backoff_seconds=2.0).classify([_item("a")])

    assert run.results[0].classification is not None
    assert provider.calls == 3
    assert clock.sleeps == [2.0, 4.0]


def test_non_retryable_error_is_not_retried() -> None:
    clock = FakeClock()
    provider = ScriptedProvider([ProviderError("Gemini API error 400"), VALID])

    run = _classifier(provider, clock).classify([_item("a"), _item("b")])

    assert provider.calls == 2
    assert run.results[0].error == "provider error: Gemini API error 400"
    assert clock.sleeps == []


def test_calls_are_spaced_to_the_requests_per_minute_limit() -> None:
    clock = FakeClock()
    provider = ScriptedProvider([VALID, VALID, VALID], clock=clock)

    _classifier(provider, clock, requests_per_minute=10).classify(
        [_item("a"), _item("b"), _item("c")]
    )

    assert provider.call_times == [0.0, 6.0, 12.0]


def test_run_stops_after_persistent_rate_limiting() -> None:
    clock = FakeClock()
    provider = ScriptedProvider([_limited()] * 20 + [VALID] * 5)

    run = _classifier(provider, clock, max_retries=1, backoff_seconds=1.0, stop_after=2).classify(
        [_item(str(i)) for i in range(5)]
    )

    assert run.rate_limited is True
    assert provider.calls == 4
    errors = [r.error for r in run.results]
    assert errors[:2] == ["provider error: Gemini API error 429"] * 2
    assert errors[2:] == ["skipped: rate limited"] * 3


def test_gemini_marks_429_and_5xx_as_retryable() -> None:
    from google.genai import errors

    for code, retryable in [(429, True), (503, True), (400, False)]:

        class Models:
            def generate_content(self, **kwargs: Any) -> Any:
                raise errors.APIError(code, {"error": {"message": "x"}})  # noqa: B023

        provider = GeminiProvider(client=SimpleNamespace(models=Models()))
        with pytest.raises(ProviderError) as info:
            provider.complete("s", "u", {})
        assert info.value.retryable is retryable


def test_metrics_score_only_classified_items_and_count_failures_separately() -> None:
    gold = [Label.RISK, Label.RISK, Label.IRRELEVANT, Label.NEW_RELEASE]
    predicted: list[Label | None] = [Label.RISK, None, None, Label.RISK]

    metrics = compute_metrics(gold, predicted)

    assert metrics.failed == 2
    assert metrics.scored == 2
    assert metrics.accuracy == pytest.approx(0.5)
    assert metrics.per_label[Label.IRRELEVANT].support == 0
    assert metrics.per_label[Label.RISK].recall == pytest.approx(1.0)
