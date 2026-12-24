"""Build the daily briefing and render it as a self-contained HTML page.

All item text and model output is escaped. Links come only from validated
http(s) item URLs. A strict Content-Security-Policy blocks scripts and
remote loads as a second line of defense.
"""

import re
from dataclasses import dataclass, field
from datetime import date
from html import escape

from ai_radar.classify import Classification, Label, Sector
from ai_radar.history import StoryStatus
from ai_radar.items import NewsItem

TOP_COUNT = 3
DEFAULT_PER_SECTION = 5

SECTOR_NAMES: dict[Sector | None, str] = {
    Sector.HEALTHCARE_BIOTECH: "Healthcare and biotech",
    Sector.FINANCE_FINTECH: "Finance and fintech",
    Sector.CYBERSECURITY: "Cybersecurity",
    Sector.SOFTWARE_DEV_TOOLS: "Software and developer tools",
    Sector.EDUCATION: "Education",
    Sector.HARDWARE_CHIPS: "Hardware and chips",
    Sector.ROBOTICS_AUTONOMOUS: "Robotics and autonomous vehicles",
    None: "Other",
}


@dataclass(frozen=True)
class BriefingEntry:
    item: NewsItem
    classification: Classification
    status: StoryStatus


@dataclass
class Briefing:
    day: date
    top: list[BriefingEntry] = field(default_factory=list)
    new_releases: list[BriefingEntry] = field(default_factory=list)
    risks: list[BriefingEntry] = field(default_factory=list)
    companies: list[BriefingEntry] = field(default_factory=list)
    sectors: dict[Sector | None, list[BriefingEntry]] = field(default_factory=dict)
    # Relevant stories over a section's cap, most important first.
    more: list[BriefingEntry] = field(default_factory=list)

    @property
    def quiet(self) -> bool:
        return not self.top


@dataclass(frozen=True)
class RunNotes:
    """What went wrong in a run that still produced a briefing."""

    failed_feeds: list[str] = field(default_factory=list)
    unclassified: int = 0


def build_briefing(
    entries: list[BriefingEntry], day: date, per_section: int = DEFAULT_PER_SECTION
) -> Briefing:
    relevant = [e for e in entries if e.classification.label is not Label.IRRELEVANT]
    ranked = sorted(relevant, key=lambda e: e.classification.importance, reverse=True)
    briefing = Briefing(day=day, top=ranked[:TOP_COUNT])
    for entry in ranked[TOP_COUNT:]:
        label = entry.classification.label
        if label is Label.NEW_RELEASE:
            bucket = briefing.new_releases
        elif label is Label.RISK:
            bucket = briefing.risks
        elif label is Label.COMPANY:
            bucket = briefing.companies
        else:
            bucket = briefing.sectors.setdefault(entry.classification.sector, [])
        (bucket if len(bucket) < per_section else briefing.more).append(entry)
    return briefing


_STYLE = """
body { font-family: system-ui, sans-serif; max-width: 46rem; margin: 2rem auto;
       padding: 0 1rem; line-height: 1.5; color: #1a1a1a; }
h1 { margin-bottom: 0; } .date { color: #555; margin-top: 0; }
li { margin-bottom: 0.75rem; } .reason { color: #444; }
.update { font-weight: bold; color: #8a4b00; } .sources { font-size: 0.9em; }
"""


_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "the",
        "of",
        "to",
        "for",
        "in",
        "on",
        "with",
        "by",
        "at",
        "from",
        "has",
        "have",
        "had",
        "is",
        "are",
        "was",
        "were",
        "it",
        "its",
        "this",
        "that",
        "as",
        "be",
        "been",
        "new",
    }
)


def _content_words(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.casefold())
    return {w for w in words if w not in _STOPWORDS}


def adds_to_title(reason: str, title: str, threshold: float = 0.8) -> bool:
    """False when the reason is empty or mostly repeats the title's words."""
    reason_words = _content_words(reason)
    if not reason_words:
        return False
    overlap = len(reason_words & _content_words(title)) / len(reason_words)
    return overlap < threshold


def _update_mark(entry: BriefingEntry) -> str:
    if entry.status is not StoryStatus.UPDATE:
        return ""
    return '<span class="update">Update:</span> '


def _entry_html(entry: BriefingEntry) -> str:
    item, cls = entry.item, entry.classification
    update = _update_mark(entry)
    company = f"<strong>{escape(cls.company)}</strong>: " if cls.company else ""
    reason = (
        f'<div class="reason">{escape(cls.reason)}</div>'
        if adds_to_title(cls.reason, item.title)
        else ""
    )
    links = [f'<a href="{escape(str(item.url))}">{escape(item.source)}</a>']
    links += [
        f'<a href="{escape(str(other.url))}">{escape(other.source)}</a>'
        for other in item.also_reported_by
    ]
    return (
        f"<li>{update}{company}{escape(item.title)}"
        f"{reason}"
        f'<div class="sources">Sources: {", ".join(links)}</div></li>'
    )


def _more_section(entries: list[BriefingEntry]) -> str:
    """One line per story, so the section stays quick to scan."""
    if not entries:
        return ""
    lines = "".join(
        f"<li>{_update_mark(entry)}"
        f'<a href="{escape(str(entry.item.url))}">{escape(entry.item.title)}</a>'
        f" ({escape(entry.item.source)})</li>"
        for entry in entries
    )
    return f'<h2>More stories</h2><ul class="more">{lines}</ul>'


def _section(title: str, entries: list[BriefingEntry]) -> str:
    if not entries:
        return ""
    items = "".join(_entry_html(e) for e in entries)
    return f"<h2>{escape(title)}</h2><ul>{items}</ul>"


def render_html(briefing: Briefing, notes: RunNotes | None = None) -> str:
    day = briefing.day.isoformat()
    if briefing.quiet:
        body = "<p>Quiet day: nothing important to report.</p>"
    else:
        parts = [
            _section("Top three things to know today", briefing.top),
            _section("New releases", briefing.new_releases),
            _section("Risks", briefing.risks),
            _section("Companies to watch", briefing.companies),
        ]
        for sector, name in SECTOR_NAMES.items():
            parts.append(_section(f"Sector: {name}", briefing.sectors.get(sector, [])))
        parts.append(_more_section(briefing.more))
        body = "".join(parts)
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en"><head><meta charset="utf-8">'
        '<meta http-equiv="Content-Security-Policy" '
        "content=\"default-src 'none'; style-src 'unsafe-inline'\">"
        f"<title>AI Radar {day}</title><style>{_STYLE}</style></head>"
        f'<body><h1>AI Radar</h1><p class="date">{day}</p>{body}'
        f"{_run_notes_footer(notes or RunNotes())}</body></html>\n"
    )


def _run_notes_footer(notes: RunNotes) -> str:
    lines = []
    if notes.failed_feeds:
        count = len(notes.failed_feeds)
        noun = "feed" if count == 1 else "feeds"
        lines.append(f"{count} {noun} could not be read: {', '.join(notes.failed_feeds)}.")
    if notes.unclassified:
        noun = "story" if notes.unclassified == 1 else "stories"
        lines.append(
            f"{notes.unclassified} {noun} could not be classified and will be retried next run."
        )
    if not lines:
        return ""
    items = "".join(f"<li>{escape(line)}</li>" for line in lines)
    return f'<footer class="run-notes"><ul>{items}</ul></footer>'
