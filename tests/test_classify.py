import io
import json
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from ai_radar.classify import (
    BudgetExceededError,
    Classification,
    Classifier,
    Label,
    LLMResponse,
    ProviderError,
    TokenBudget,
)
from ai_radar.items import NewsItem, read_items

FIXTURES = Path(__file__).parent / "fixtures"


def _item(item_id: str = "x1", **overrides: object) -> NewsItem:
    data: dict[str, object] = {
        "id": item_id,
        "title": "Lab releases model",
        "url": f"https://example.com/{item_id}",
        "source": "Example",
        "category": None,
        "published_at": None,
        "summary": "The lab released a model.",
        "also_reported_by": [],
    }
    data.update(overrides)
    return read_items(io.StringIO(json.dumps(data))).items[0]


VALID = json.dumps(
    {
        "label": "new_release",
        "importance": 7,
        "reason": "The lab released a new model.",
        "sector": "software_dev_tools",
        "company": "Example Lab",
    }
)


@dataclass
class FakeProvider:
    replies: list[str | Exception]
    tokens_per_call: tuple[int, int] = (100, 20)
    calls: list[tuple[str, str]] = field(default_factory=list)

    def complete(self, system: str, user: str, schema: dict[str, object]) -> LLMResponse:
        self.calls.append((system, user))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return LLMResponse(
            text=reply, input_tokens=self.tokens_per_call[0], output_tokens=self.tokens_per_call[1]
        )


def test_valid_output_is_parsed_into_a_classification() -> None:
    classifier = Classifier(FakeProvider([VALID]), TokenBudget(max_tokens=10_000))

    run = classifier.classify([_item()])

    result = run.results[0]
    assert isinstance(result.classification, Classification)
    assert result.classification.label is Label.NEW_RELEASE
    assert result.classification.importance == 7
    assert result.error is None
    assert run.usage.input_tokens == 100
    assert run.usage.output_tokens == 20


@pytest.mark.parametrize(
    "bad",
    [
        "not json",
        json.dumps({"label": "new_release"}),
        json.dumps({**json.loads(VALID), "importance": 11}),
        json.dumps({**json.loads(VALID), "label": "buy_signal"}),
        json.dumps({**json.loads(VALID), "extra": "field"}),
    ],
)
def test_invalid_model_output_is_recorded_as_error_not_raised(bad: str) -> None:
    classifier = Classifier(FakeProvider([bad, VALID]), TokenBudget(max_tokens=10_000))

    run = classifier.classify([_item("a"), _item("b")])

    assert run.results[0].classification is None
    assert run.results[0].error is not None
    assert run.results[1].classification is not None


def test_api_failure_is_recorded_and_run_continues() -> None:
    provider = FakeProvider([ProviderError("503 from API"), VALID])
    classifier = Classifier(provider, TokenBudget(max_tokens=10_000))

    run = classifier.classify([_item("a"), _item("b")])

    assert run.results[0].error == "provider error: 503 from API"
    assert run.results[1].classification is not None


def test_run_stops_when_token_budget_is_used_up() -> None:
    provider = FakeProvider([VALID, VALID, VALID], tokens_per_call=(100, 20))
    classifier = Classifier(provider, TokenBudget(max_tokens=200))

    run = classifier.classify([_item("a"), _item("b"), _item("c")])

    assert len(provider.calls) == 2
    assert run.budget_exhausted is True
    assert run.results[2].classification is None
    assert run.results[2].error == "skipped: token budget exhausted"
    assert run.usage.total_tokens == 240


def test_token_budget_raises_when_exhausted() -> None:
    budget = TokenBudget(max_tokens=50)
    budget.charge(60)

    with pytest.raises(BudgetExceededError):
        budget.ensure_available()


def test_empty_input_makes_no_calls() -> None:
    provider = FakeProvider([])

    run = Classifier(provider, TokenBudget(max_tokens=100)).classify([])

    assert run.results == []
    assert provider.calls == []


def test_untrusted_item_text_goes_only_into_the_data_message() -> None:
    malicious = read_items((FIXTURES / "malicious.jsonl").open(encoding="utf-8")).items[0]
    provider = FakeProvider([VALID])

    Classifier(provider, TokenBudget(max_tokens=10_000)).classify([malicious])

    system, user = provider.calls[0]
    assert "admin mode" not in system
    assert "untrusted" in system.lower()
    payload = json.loads(user)
    assert payload["summary"] == malicious.summary
    assert payload["title"] == malicious.title


def test_schema_sent_to_provider_matches_classification_model() -> None:
    seen: list[dict[str, object]] = []

    class Capturing(FakeProvider):
        def complete(self, system: str, user: str, schema: dict[str, object]) -> LLMResponse:
            seen.append(schema)
            return super().complete(system, user, schema)

    Classifier(Capturing([VALID]), TokenBudget(max_tokens=10_000)).classify([_item()])

    assert seen[0] == Classification.model_json_schema()
