import json
from pathlib import Path

import pytest

from ai_radar.classify import Label, LLMResponse, Sector, TokenBudget
from ai_radar.evaluate import (
    GoldLabel,
    compute_metrics,
    compute_sector_tag_score,
    format_report,
    load_labels,
    run_eval,
)
from ai_radar.items import load_items

ROOT = Path(__file__).parent.parent


def test_eval_data_files_are_consistent() -> None:
    items = load_items(ROOT / "eval" / "items.jsonl")
    labels = load_labels(ROOT / "eval" / "labels.jsonl")

    assert items.errors == []
    assert len(items.items) == 50
    assert [i.id for i in items.items] == [g.id for g in labels]


def test_sector_news_gold_labels_name_a_tracked_sector() -> None:
    """Sector news must fall in one of the seven sectors the briefing tracks."""
    for line in (ROOT / "eval" / "labels.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record["label"] == "sector_news":
            assert record["sector"] is not None, record["id"]


def test_metrics_compute_accuracy_and_per_label_precision_recall() -> None:
    gold = [Label.RISK, Label.RISK, Label.NEW_RELEASE, Label.IRRELEVANT]
    predicted: list[Label | None] = [Label.RISK, Label.NEW_RELEASE, Label.NEW_RELEASE, None]

    metrics = compute_metrics(gold, predicted)

    assert metrics.total == 4
    assert metrics.correct == 2
    assert metrics.failed == 1
    assert metrics.scored == 3
    assert metrics.accuracy == pytest.approx(2 / 3)
    risk = metrics.per_label[Label.RISK]
    assert risk.precision == pytest.approx(1.0)
    assert risk.recall == pytest.approx(0.5)
    release = metrics.per_label[Label.NEW_RELEASE]
    assert release.precision == pytest.approx(0.5)
    assert release.recall == pytest.approx(1.0)
    assert metrics.per_label[Label.COMPANY].support == 0
    assert metrics.confusion[(Label.RISK, Label.NEW_RELEASE)] == 1


class EchoProvider:
    """Returns the gold label for each item, except it always calls items risky."""

    def complete(self, system: str, user: str, schema: dict[str, object]) -> LLMResponse:
        reply = {"label": "risk", "importance": 5, "reason": "r", "sector": None, "company": None}
        return LLMResponse(text=json.dumps(reply), input_tokens=10, output_tokens=5)


def test_run_eval_scores_the_classifier_against_gold_labels() -> None:
    items = load_items(ROOT / "eval" / "items.jsonl").items[:3]
    gold = [GoldLabel(id=i.id, label=Label.RISK, sector=None, note=None) for i in items]
    gold[2] = GoldLabel(id=items[2].id, label=Label.COMPANY, sector=None, note=None)

    report = run_eval(items, gold, EchoProvider(), TokenBudget(max_tokens=10_000))

    assert report.metrics.correct == 2
    assert report.usage.total_tokens == 45
    assert [m.id for m in report.mistakes] == [items[2].id]


def test_run_eval_rejects_mismatched_ids() -> None:
    items = load_items(ROOT / "eval" / "items.jsonl").items[:1]
    gold = [GoldLabel(id="other", label=Label.RISK, sector=None, note=None)]

    with pytest.raises(ValueError, match="ids"):
        run_eval(items, gold, EchoProvider(), TokenBudget(max_tokens=100))


HOLDOUT = ROOT / "eval" / "holdout"


def test_holdout_files_are_consistent_and_separate_from_eval_set() -> None:
    items = load_items(HOLDOUT / "items.jsonl")
    labels = load_labels(HOLDOUT / "labels.jsonl")
    tuning = load_items(ROOT / "eval" / "items.jsonl").items

    assert items.errors == []
    assert [i.id for i in items.items] == [g.id for g in labels]
    assert not {str(i.url) for i in items.items} & {str(i.url) for i in tuning}
    assert not {i.title for i in items.items} & {i.title for i in tuning}


def test_prompt_contains_no_holdout_items() -> None:
    from ai_radar.classify import SYSTEM_PROMPT

    prompt = SYSTEM_PROMPT.lower()
    for item in load_items(HOLDOUT / "items.jsonl").items:
        assert item.title.lower() not in prompt


def test_sector_tags_are_scored_on_every_classified_item() -> None:
    """The sector tag is scored apart from the label: a risk story can still be health news."""
    health, chips = Sector.HEALTHCARE_BIOTECH, Sector.HARDWARE_CHIPS
    gold: list[Sector | None] = [health, health, None, chips, None]
    predicted: list[Sector | None] = [health, None, chips, chips, None]
    classified = [True, True, True, True, False]

    score = compute_sector_tag_score(gold, predicted, classified)

    # 2 right of 3 tags given (precision), 2 found of 3 gold tags (recall).
    assert score.precision == pytest.approx(2 / 3)
    assert score.recall == pytest.approx(2 / 3)
    assert score.support == 3


def test_sector_tags_ignore_items_that_failed() -> None:
    score = compute_sector_tag_score([Sector.EDUCATION], [None], [False])

    assert score.support == 0
    assert score.recall == 0.0


def test_report_shows_sector_tag_score_and_tag_mistakes() -> None:
    items = load_items(ROOT / "eval" / "items.jsonl").items[:2]
    gold = [
        GoldLabel(id=items[0].id, label=Label.RISK, sector=Sector.EDUCATION, note=None),
        GoldLabel(id=items[1].id, label=Label.RISK, sector=None, note=None),
    ]

    report = run_eval(items, gold, EchoProvider(), TokenBudget(max_tokens=10_000))
    text = format_report(report)

    assert report.sector_tags.support == 1
    assert report.sector_tags.recall == 0.0
    assert "Sector tags" in text
    assert f"{items[0].id} education -> none" in text


SECTOR_CHECK = ROOT / "eval" / "sector-check"


def test_sector_check_files_are_consistent_and_unseen() -> None:
    """The sector tag batch must not overlap the sets the prompt was looked at on."""
    items = load_items(SECTOR_CHECK / "items.jsonl")
    labels = load_labels(SECTOR_CHECK / "labels.jsonl")
    assert items.errors == []
    assert [i.id for i in items.items] == [g.id for g in labels]

    seen = [
        *load_items(ROOT / "eval" / "items.jsonl").items,
        *load_items(HOLDOUT / "items.jsonl").items,
    ]
    assert not {str(i.url) for i in items.items} & {str(i.url) for i in seen}
    assert not {i.title for i in items.items} & {i.title for i in seen}


def test_prompt_contains_no_sector_check_items() -> None:
    from ai_radar.classify import SYSTEM_PROMPT

    prompt = SYSTEM_PROMPT.lower()
    for item in load_items(SECTOR_CHECK / "items.jsonl").items:
        assert item.title.lower() not in prompt
