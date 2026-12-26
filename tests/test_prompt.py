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


def _normalized(text: str) -> str:
    return " ".join(text.split())


def test_prompt_defines_every_sector_for_the_tag() -> None:
    from ai_radar.classify import Sector

    for sector in Sector:
        assert f"- {sector.value}:" in SYSTEM_PROMPT


def test_prompt_says_the_sector_tag_is_independent_of_the_label() -> None:
    prompt = _normalized(SYSTEM_PROMPT)
    assert "whatever its label" in prompt
    assert "null for general AI news" in prompt


def test_prompt_has_sector_tag_examples_on_other_labels() -> None:
    examples = SYSTEM_PROMPT.split("Sector tag examples:", 1)[1]
    assert "risk, healthcare_biotech" in examples
    assert "new_release, null" in examples
