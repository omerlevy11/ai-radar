import io
import json

import pytest

from ai_radar.classify import (
    SYSTEM_PROMPT,
    Classifier,
    Label,
    LLMResponse,
    TokenBudget,
    item_payload,
)
from ai_radar.items import NewsItem, read_items


def _item(url: str) -> NewsItem:
    data: dict[str, object] = {
        "id": "x",
        "title": "How Northwind cut support time with AI",
        "url": url,
        "source": "Vendor Blog",
        "category": None,
        "published_at": None,
        "summary": "Northwind rolled out an assistant across its support team.",
        "also_reported_by": [],
    }
    return read_items(io.StringIO(json.dumps(data))).items[0]


class SectorProvider:
    def complete(self, system: str, user: str, schema: dict[str, object]) -> LLMResponse:
        reply = {
            "label": "sector_news",
            "importance": 6,
            "reason": "r",
            "sector": "software_dev_tools",
            "company": None,
        }
        return LLMResponse(text=json.dumps(reply), input_tokens=1, output_tokens=1)


def _label(url: str) -> Label:
    run = Classifier(SectorProvider(), TokenBudget(1000)).classify([_item(url)])
    classification = run.results[0].classification
    assert classification is not None
    return classification.label


@pytest.mark.parametrize(
    "url",
    [
        "https://vendor.example/business/customer-stories/northwind",
        "https://vendor.example/customers/northwind",
        "https://vendor.example/en/case-studies/northwind/",
        "https://vendor.example/blog/case-study-northwind",
        "https://vendor.example/success-stories/northwind",
    ],
)
def test_vendor_customer_story_urls_are_forced_irrelevant(url: str) -> None:
    assert _label(url) is Label.IRRELEVANT


@pytest.mark.parametrize(
    "url",
    [
        "https://news.example.org/2026/12/17/northwind-rolls-out-ai",
        "https://news.example.org/customer-service-ai-trends",
    ],
)
def test_ordinary_news_urls_keep_the_model_label(url: str) -> None:
    assert _label(url) is Label.SECTOR_NEWS


def test_payload_includes_url_so_the_model_can_see_the_post_type() -> None:
    payload = json.loads(item_payload(_item("https://vendor.example/customers/northwind")))

    assert payload["url"] == "https://vendor.example/customers/northwind"


def test_prompt_says_vendor_posts_about_own_customers_are_irrelevant() -> None:
    assert "about its own customers" in SYSTEM_PROMPT
