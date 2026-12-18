import io
import json

from ai_radar.classify import SYSTEM_PROMPT, Classifier, LLMResponse, TokenBudget
from ai_radar.items import NewsItem, read_items


def _item(title: str, summary: str) -> NewsItem:
    data: dict[str, object] = {
        "id": "x",
        "title": title,
        "url": "https://example.com/x",
        "source": "Example News",
        "category": None,
        "published_at": None,
        "summary": summary,
        "also_reported_by": [],
    }
    return read_items(io.StringIO(json.dumps(data))).items[0]


class CompanyProvider:
    def __init__(self, company: str | None) -> None:
        self.company = company

    def complete(self, system: str, user: str, schema: dict[str, object]) -> LLMResponse:
        reply = {
            "label": "company",
            "importance": 5,
            "reason": "r",
            "sector": None,
            "company": self.company,
        }
        return LLMResponse(text=json.dumps(reply), input_tokens=1, output_tokens=1)


def _company(item: NewsItem, model_company: str | None) -> str | None:
    run = Classifier(CompanyProvider(model_company), TokenBudget(1000)).classify([item])
    classification = run.results[0].classification
    assert classification is not None
    return classification.company


def test_company_not_named_in_the_item_is_dropped() -> None:
    item = _item("Chatbot gave harmful advice, lawsuit says", "A lawsuit alleges harm.")

    assert _company(item, "Parent Corp") is None


def test_company_named_in_title_is_kept_case_insensitively() -> None:
    item = _item("Acme raises $50M", "The startup will hire engineers.")

    assert _company(item, "ACME") == "ACME"


def test_company_named_only_in_summary_is_kept() -> None:
    item = _item("Startup raises $50M", "Acme said the round was led by Big Fund.")

    assert _company(item, "Acme") == "Acme"


def test_null_company_stays_null() -> None:
    assert _company(_item("Funding falls across the region", "Fewer rounds."), None) is None


def test_prompt_says_company_must_be_the_subject_not_an_example() -> None:
    prompt = SYSTEM_PROMPT.lower()
    assert "named in the item" in prompt
    assert "only as an example" in prompt
    assert "industry-wide" in prompt
