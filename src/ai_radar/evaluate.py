"""Measure classification quality against a hand-labeled set."""

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from ai_radar.classify import (
    Classifier,
    Label,
    LLMProvider,
    RateLimitPolicy,
    Sector,
    TokenBudget,
    TokenUsage,
)
from ai_radar.items import NewsItem


class GoldLabel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    label: Label
    sector: Sector | None
    note: str | None


@dataclass(frozen=True)
class LabelScore:
    precision: float
    recall: float
    support: int


@dataclass
class Metrics:
    total: int
    correct: int
    failed: int
    per_label: dict[Label, LabelScore]
    confusion: Counter[tuple[Label, Label | None]]

    @property
    def scored(self) -> int:
        return self.total - self.failed

    @property
    def accuracy(self) -> float:
        """Share of correct labels among items the model actually classified."""
        return self.correct / self.scored if self.scored else 0.0

    @property
    def macro_f1(self) -> float:
        scores = [s for s in self.per_label.values() if s.support]
        f1s = [
            2 * s.precision * s.recall / (s.precision + s.recall) if s.precision + s.recall else 0.0
            for s in scores
        ]
        return sum(f1s) / len(f1s) if f1s else 0.0


@dataclass(frozen=True)
class SectorMistake:
    id: str
    title: str
    gold: Sector | None
    predicted: Sector | None


@dataclass(frozen=True)
class Mistake:
    id: str
    title: str
    gold: Label
    predicted: Label | None


@dataclass
class EvalReport:
    metrics: Metrics
    usage: TokenUsage
    mistakes: list[Mistake] = field(default_factory=list)
    failures: Counter[str] = field(default_factory=Counter)
    sector_tags: LabelScore = field(default_factory=lambda: LabelScore(0.0, 0.0, 0))
    sector_mistakes: list[SectorMistake] = field(default_factory=list)


def load_labels(path: str | Path) -> list[GoldLabel]:
    with Path(path).open(encoding="utf-8") as stream:
        return [GoldLabel.model_validate_json(line) for line in stream if line.strip()]


def compute_metrics(gold: list[Label], predicted: list[Label | None]) -> Metrics:
    """Score classified items only; failed items (None) are counted, not scored."""
    confusion: Counter[tuple[Label, Label | None]] = Counter(zip(gold, predicted, strict=True))
    scored = [(g, p) for g, p in zip(gold, predicted, strict=True) if p is not None]
    per_label: dict[Label, LabelScore] = {}
    for label in Label:
        true_pos = confusion[(label, label)]
        predicted_count = sum(1 for _, p in scored if p is label)
        support = sum(1 for g, _ in scored if g is label)
        per_label[label] = LabelScore(
            precision=true_pos / predicted_count if predicted_count else 0.0,
            recall=true_pos / support if support else 0.0,
            support=support,
        )
    return Metrics(
        total=len(gold),
        correct=sum(1 for g, p in zip(gold, predicted, strict=True) if g is p),
        failed=sum(1 for p in predicted if p is None),
        per_label=per_label,
        confusion=confusion,
    )


def compute_sector_tag_score(
    gold: list[Sector | None], predicted: list[Sector | None], classified: list[bool]
) -> LabelScore:
    """Score the sector tag on every classified item, whatever its label.

    Precision: share of given tags that match the gold sector. Recall: share
    of gold sector tags the model gave. Items that failed are left out.
    """
    pairs = [(g, p) for g, p, ok in zip(gold, predicted, classified, strict=True) if ok]
    hits = sum(1 for g, p in pairs if g is not None and g is p)
    given = sum(1 for _, p in pairs if p is not None)
    support = sum(1 for g, _ in pairs if g is not None)
    return LabelScore(
        precision=hits / given if given else 0.0,
        recall=hits / support if support else 0.0,
        support=support,
    )


def run_eval(
    items: list[NewsItem],
    gold: list[GoldLabel],
    provider: LLMProvider,
    budget: TokenBudget,
    rate_limit: RateLimitPolicy | None = None,
) -> EvalReport:
    if [i.id for i in items] != [g.id for g in gold]:
        raise ValueError("item ids and label ids do not match")
    run = Classifier(provider, budget, rate_limit=rate_limit).classify(items)
    predicted = [r.classification.label if r.classification else None for r in run.results]
    gold_labels = [g.label for g in gold]
    mistakes = [
        Mistake(id=item.id, title=item.title, gold=g, predicted=p)
        for item, g, p in zip(items, gold_labels, predicted, strict=True)
        if p is not None and g is not p
    ]
    failures = Counter(r.error for r in run.results if r.error is not None)
    classified = [r.classification is not None for r in run.results]
    gold_sectors = [g.sector for g in gold]
    tags = [r.classification.sector if r.classification else None for r in run.results]
    sector_mistakes = [
        SectorMistake(id=item.id, title=item.title, gold=g, predicted=p)
        for item, g, p, ok in zip(items, gold_sectors, tags, classified, strict=True)
        if ok and g is not p
    ]
    return EvalReport(
        compute_metrics(gold_labels, predicted),
        run.usage,
        mistakes,
        failures,
        compute_sector_tag_score(gold_sectors, tags, classified),
        sector_mistakes,
    )


def format_report(report: EvalReport) -> str:
    m = report.metrics
    lines = [
        f"Items: {m.total}  Scored: {m.scored}  Correct: {m.correct}  Failed: {m.failed}",
        f"Accuracy (scored items): {m.accuracy:.1%}  Macro F1: {m.macro_f1:.2f}",
        "",
        f"{'label':<13}{'precision':>10}{'recall':>8}{'support':>9}",
    ]
    for label, score in m.per_label.items():
        lines.append(
            f"{label.value:<13}{score.precision:>10.2f}{score.recall:>8.2f}{score.support:>9}"
        )
    if report.failures:
        lines += ["", "Failed, not scored (rerun to score them):"]
        lines += [f"  {count} x {reason}" for reason, count in report.failures.most_common()]
    lines += ["", "Wrong labels (gold -> predicted):"]
    for x in report.mistakes:
        predicted = x.predicted.value if x.predicted else "failed"
        lines.append(f"  {x.id} {x.gold.value} -> {predicted}: {x.title}")
    tags = report.sector_tags
    lines += [
        "",
        f"Sector tags (any label): precision {tags.precision:.2f}  recall {tags.recall:.2f}"
        f"  gold tags {tags.support}",
        "Wrong sector tags (gold -> predicted):",
    ]
    for t in report.sector_mistakes:
        gold_tag = t.gold.value if t.gold else "none"
        predicted_tag = t.predicted.value if t.predicted else "none"
        lines.append(f"  {t.id} {gold_tag} -> {predicted_tag}: {t.title}")
    lines.append(
        f"\nTokens: {report.usage.input_tokens} in, {report.usage.output_tokens} out "
        f"({report.usage.calls} calls)"
    )
    return "\n".join(lines)
