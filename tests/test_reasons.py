import io
import json
from datetime import date

from ai_radar.briefing import BriefingEntry, build_briefing, render_html
from ai_radar.classify import SYSTEM_PROMPT, Classification, Label
from ai_radar.history import StoryStatus
from ai_radar.items import read_items

TITLE = "Acme launches Atlas 3 model for developers"


def _html(reason: str) -> str:
    data: dict[str, object] = {
        "id": "x",
        "title": TITLE,
        "url": "https://example.com/x",
        "source": "Example",
        "category": None,
        "published_at": None,
        "summary": "s",
        "also_reported_by": [],
    }
    item = read_items(io.StringIO(json.dumps(data))).items[0]
    cls = Classification(
        label=Label.NEW_RELEASE, importance=5, reason=reason, sector=None, company=None
    )
    entry = BriefingEntry(item=item, classification=cls, status=StoryStatus.NEW)
    return render_html(build_briefing([entry], date(2026, 12, 18)))


def test_reason_that_adds_a_detail_is_shown() -> None:
    reason = "It is free for open-source projects and runs on a single GPU."

    assert reason in _html(reason)


def test_empty_reason_is_hidden() -> None:
    assert 'class="reason"' not in _html("")


def test_reason_that_restates_the_title_is_hidden() -> None:
    assert 'class="reason"' not in _html("Acme has launched the Atlas 3 model for developers.")


def test_model_may_return_an_empty_reason() -> None:
    reply = {"label": "risk", "importance": 3, "reason": "", "sector": None, "company": None}

    assert Classification.model_validate_json(json.dumps(reply)).reason == ""


def test_prompt_asks_for_a_detail_the_title_does_not_give() -> None:
    assert "the title does not already say" in SYSTEM_PROMPT
