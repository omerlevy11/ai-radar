import json
from pathlib import Path

from ai_radar.classify import SYSTEM_PROMPT, Label

ROOT = Path(__file__).parent.parent


def test_prompt_defines_every_label() -> None:
    for label in Label:
        assert f"- {label.value}:" in SYSTEM_PROMPT


def test_prompt_has_few_shot_examples_for_irrelevant_items() -> None:
    examples = SYSTEM_PROMPT.split("Examples:", 1)[1]
    assert examples.count("-> irrelevant") >= 5
    for label in Label:
        assert f"-> {label.value}" in examples


def test_prompt_contains_no_eval_items() -> None:
    """Examples must not come from the eval set, or the score is no longer honest."""
    prompt = SYSTEM_PROMPT.lower()
    for line in (ROOT / "eval" / "items.jsonl").read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        assert item["title"].lower() not in prompt
        assert item["source"].lower() not in prompt


def _label_definition(label: str) -> str:
    labels = SYSTEM_PROMPT.split("Labels:", 1)[1].split("Examples:", 1)[0]
    return labels.split(f"- {label}:", 1)[1].split("\n- ", 1)[0]


def test_sector_news_covers_news_by_sector_not_only_deployments() -> None:
    """The brief asks for 'news by sector': policy, infrastructure and applied research count."""
    definition = _label_definition("sector_news").lower()
    for phrase in ("policy", "research", "infrastructure"):
        assert phrase in definition


def test_prompt_does_not_push_sector_stories_to_irrelevant() -> None:
    header = SYSTEM_PROMPT.split("Labels:", 1)[0].lower()
    assert "not irrelevant" in header and "sector" in header


def test_prompt_has_sector_news_examples_for_several_sectors() -> None:
    examples = SYSTEM_PROMPT.split("Examples:", 1)[1]
    assert examples.count("-> sector_news") >= 4
