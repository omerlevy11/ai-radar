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
# Gmail clips an email at about 102 KB; the rest is room for styles, header and markup.
MAX_BODY_BYTES = 90_000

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

    @property
    def story_count(self) -> int:
        sections = [self.top, self.new_releases, self.risks, self.companies, self.more]
        return sum(len(s) for s in [*sections, *self.sectors.values()])


@dataclass(frozen=True)
class RunNotes:
    """What went wrong in a run that still produced a briefing."""

    failed_feeds: list[str] = field(default_factory=list)
    unclassified: int = 0


def _outlet_count(item: NewsItem) -> int:
    """Distinct sites that report the story; two feeds of one site count once."""
    urls = [item.url, *(other.url for other in item.also_reported_by)]
    return len({(url.host or "").removeprefix("www.") for url in urls})


def build_briefing(
    entries: list[BriefingEntry], day: date, per_section: int = DEFAULT_PER_SECTION
) -> Briefing:
    relevant = [e for e in entries if e.classification.label is not Label.IRRELEVANT]
    ranked = sorted(
        relevant,
        key=lambda e: (e.classification.importance, _outlet_count(e.item)),
        reverse=True,
    )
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


# Sent as email too, so it keeps to what Gmail supports: classes in one style
# block under 8192 characters, no url(), flexbox, grid or positioning. Colors
# avoid pure black and white, which phone dark modes invert most harshly.
_STYLE = """
body { margin: 0; padding: 0; background-color: #dfe8ea; }
.page { background-color: #dfe8ea; color: #1d2b31; padding: 20px 8px;
  font-family: "Avenir Next", "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  font-size: 16px; line-height: 1.5; }
.sheet { max-width: 640px; margin: 0 auto; background-color: #fbfdfd;
  border-radius: 14px; overflow: hidden; }
.page a { color: #0b5c70; }
.head { background-color: #0f4a59; color: #eef6f7; padding: 24px 28px; }
.head table { width: 100%; border-collapse: collapse; }
.head td { padding: 0; vertical-align: middle; }
.head h1 { margin: 0; font-size: 32px; line-height: 1.15; font-weight: 700; }
.head p { margin: 6px 0 0; font-size: 15px; color: #c3dce1; }
.scope { width: 80px; }
.ring1, .ring2, .ring3 { border: 1px solid #5c97a5; border-radius: 50%; }
.ring1 { width: 76px; height: 76px; }
.ring2 { width: 48px; height: 48px; margin: 13px; }
.ring3 { width: 20px; height: 20px; margin: 13px; }
.blip { float: left; width: 10px; height: 10px; margin: 12px 0 0 50px;
  border-radius: 50%; background-color: #ffc24a; }
.section { padding: 26px 28px 6px; }
.top { background-color: #e9f2f3; }
.section h2 { margin: 0 0 16px; font-size: 20px; line-height: 1.3; }
.section h3 { margin: 26px 0 8px; font-size: 15px; color: #52646b; }
.dot { display: inline-block; width: 10px; height: 10px; margin-right: 10px;
  border-radius: 50%; background-color: #0f7f96; }
.dot-top { background-color: #e5a11c; }
.dot-risks { background-color: #c8402f; }
.dot-companies { background-color: #7a5bb5; }
.dot-sectors { background-color: #3d8b57; }
.dot-leftovers { background-color: #8a9aa0; }
.section ul { list-style: none; margin: 0; padding: 0; }
.section li { margin: 0 0 20px; padding: 0; }
.title { font-size: 17px; line-height: 1.35; font-weight: 600; }
.top .title { font-size: 20px; line-height: 1.3; }
.page .title a { color: #1d2b31; text-decoration: none; }
.company { font-size: 14px; font-weight: 600; color: #0b5c70; }
.sector { font-size: 13px; font-weight: 600; color: #24603a;
  background-color: #dcefe2; border-radius: 4px; padding: 1px 7px; margin-right: 6px; }
.by-sector { padding: 16px 28px; background-color: #f1f7f3; font-size: 15px; }
.by-sector p { margin: 0 0 6px; }
.by-sector p:last-child { margin-bottom: 0; }
.update { font-size: 13px; font-weight: 600; color: #6b4300;
  background-color: #ffe3a6; border-radius: 4px; padding: 1px 7px; margin-right: 6px; }
.reason { margin-top: 4px; color: #3c4d54; }
.sources { margin-top: 4px; font-size: 14px; color: #52646b; }
.quiet { margin: 0; padding: 36px 28px; font-size: 18px; }
.section .more li { margin-bottom: 10px; font-size: 15px; }
.run-notes { padding: 18px 28px; background-color: #e9f2f3; color: #52646b;
  font-size: 14px; }
.run-notes ul { margin: 0; padding-left: 18px; }
@media (max-width: 480px) {
  .page { padding: 0; }
  .sheet { border-radius: 0; }
  .head { padding: 20px 18px; }
  .section { padding: 24px 18px 4px; }
  .by-sector { padding: 14px 18px; }
  .quiet { padding: 32px 18px; }
  .run-notes { padding: 18px; }
}
"""

_RADAR = (
    '<div class="ring1"><div class="blip"></div>'
    '<div class="ring2"><div class="ring3"></div></div></div>'
)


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
    return '<span class="update">Update</span>' if entry.status is StoryStatus.UPDATE else ""


def _entry_html(entry: BriefingEntry, show_sector: bool = True) -> str:
    item, cls = entry.item, entry.classification
    url = escape(str(item.url))
    update = _update_mark(entry)
    sector = (
        f'<span class="sector">{escape(SECTOR_NAMES[cls.sector])}</span>'
        if show_sector and cls.sector is not None
        else ""
    )
    company = f'<span class="company">{escape(cls.company)}</span>' if cls.company else ""
    about = f"<div>{update}{sector}{company}</div>" if update or sector or company else ""
    reason = (
        f'<div class="reason">{escape(cls.reason)}</div>'
        if adds_to_title(cls.reason, item.title)
        else ""
    )
    links = [f'<a href="{url}">{escape(item.source)}</a>']
    links += [
        f'<a href="{escape(str(other.url))}">{escape(other.source)}</a>'
        for other in item.also_reported_by
    ]
    return (
        f'<li>{about}<div class="title"><a href="{url}">{escape(item.title)}</a></div>'
        f"{reason}"
        f'<div class="sources">Read at {", ".join(links)}</div></li>'
    )


def _entries_html(entries: list[BriefingEntry], show_sector: bool = True) -> str:
    return f"<ul>{''.join(_entry_html(e, show_sector) for e in entries)}</ul>"


def _section_html(title: str, kind: str, content: str) -> str:
    if not content:
        return ""
    return (
        f'<div class="section {kind}"><h2><span class="dot dot-{kind}"></span>{escape(title)}</h2>'
        f"{content}</div>"
    )


def _section(title: str, kind: str, entries: list[BriefingEntry]) -> str:
    return _section_html(title, kind, _entries_html(entries) if entries else "")


def _sectors_section(sectors: dict[Sector | None, list[BriefingEntry]]) -> str:
    content = "".join(
        # The heading already names the sector, so entries skip the tag.
        f"<h3>{escape(name)}</h3>{_entries_html(sectors[sector], show_sector=False)}"
        for sector, name in SECTOR_NAMES.items()
        if sectors.get(sector)
    )
    return _section_html("Sectors", "sectors", content)


def _by_sector_list(briefing: Briefing) -> str:
    """One line per sector linking every tagged story, whatever its section."""
    shown = [
        *briefing.top,
        *briefing.new_releases,
        *briefing.risks,
        *briefing.companies,
        *(e for entries in briefing.sectors.values() for e in entries),
        *briefing.more,
    ]
    lines = []
    for sector, name in SECTOR_NAMES.items():
        if sector is None:
            continue
        links = [
            f'<a href="{escape(str(e.item.url))}">{escape(e.item.title)}</a>'
            for e in shown
            if e.classification.sector is sector
        ]
        if links:
            lines.append(f"<p><strong>{escape(name)}:</strong> {' &middot; '.join(links)}</p>")
    if not lines:
        return ""
    return f'<div class="by-sector">{"".join(lines)}</div>'


def _more_section(entries: list[BriefingEntry], room: int) -> str:
    """One line per story, so the section stays quick to scan.

    Lists stories until `room` bytes are used, then counts the rest.
    """
    if not entries:
        return ""
    lines: list[str] = []
    for entry in entries:
        line = (
            f"<li>{_update_mark(entry)}"
            f'<a href="{escape(str(entry.item.url))}">{escape(entry.item.title)}</a>'
            f" ({escape(entry.item.source)})</li>"
        )
        room -= len(line.encode())
        if room < 0:
            break
        lines.append(line)
    left_out = len(entries) - len(lines)
    if left_out:
        noun = "story" if left_out == 1 else "stories"
        lines.append(f"<li>{left_out} more {noun} did not fit in this email.</li>")
    return _section_html("More stories", "leftovers", f'<ul class="more">{"".join(lines)}</ul>')


def _header(briefing: Briefing) -> str:
    day = f"{briefing.day:%A, %B} {briefing.day.day}, {briefing.day.year}"
    count = briefing.story_count
    stories = "" if briefing.quiet else f"<br>{count} {'story' if count == 1 else 'stories'}"
    return (
        '<div class="head"><table role="presentation"><tr>'
        f"<td><h1>AI Radar</h1><p>{day}{stories}</p></td>"
        f'<td class="scope">{_RADAR}</td></tr></table></div>'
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


def render_html(briefing: Briefing, notes: RunNotes | None = None) -> str:
    footer = _run_notes_footer(notes or RunNotes())
    if briefing.quiet:
        body = '<p class="quiet">Quiet day: nothing important to report.</p>'
    else:
        parts = [
            _by_sector_list(briefing),
            _section("Top three things to know today", "top", briefing.top),
            _section("New releases", "releases", briefing.new_releases),
            _section("Risks", "risks", briefing.risks),
            _section("Companies to watch", "companies", briefing.companies),
            _sectors_section(briefing.sectors),
        ]
        body = "".join(parts)
        room = MAX_BODY_BYTES - len((body + footer).encode())
        body += _more_section(briefing.more, room)
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width">'
        '<meta http-equiv="Content-Security-Policy" '
        "content=\"default-src 'none'; style-src 'unsafe-inline'\">"
        f"<title>AI Radar {briefing.day.isoformat()}</title><style>{_STYLE}</style></head>"
        f'<body><div class="page"><div class="sheet">{_header(briefing)}{body}'
        f"{footer}</div></div>"
        "</body></html>\n"
    )
