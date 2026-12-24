import io
import json
from datetime import date
from pathlib import Path

from ai_radar.briefing import BriefingEntry, build_briefing, render_html
from ai_radar.classify import Classification, Label, Sector
from ai_radar.history import StoryStatus
from ai_radar.items import NewsItem, read_items

FIXTURES = Path(__file__).parent / "fixtures"
DAY = date(2026, 12, 18)


def _item(item_id: str, **overrides: object) -> NewsItem:
    data: dict[str, object] = {
        "id": item_id,
        "title": f"Title {item_id}",
        "url": f"https://example.com/{item_id}",
        "source": "Example",
        "category": None,
        "published_at": None,
        "summary": f"Summary {item_id}.",
        "also_reported_by": [],
    }
    data.update(overrides)
    return read_items(io.StringIO(json.dumps(data))).items[0]


def _entry(
    item_id: str,
    label: Label,
    importance: int,
    sector: Sector | None = None,
    company: str | None = None,
    status: StoryStatus = StoryStatus.NEW,
    **item_overrides: object,
) -> BriefingEntry:
    return BriefingEntry(
        item=_item(item_id, **item_overrides),
        classification=Classification(
            label=label,
            importance=importance,
            reason=f"Reason {item_id}.",
            sector=sector,
            company=company,
        ),
        status=status,
    )


def test_top_three_are_the_most_important_relevant_items() -> None:
    entries = [
        _entry("low", Label.NEW_RELEASE, 2),
        _entry("big", Label.RISK, 9),
        _entry("noise", Label.IRRELEVANT, 10),
        _entry("mid", Label.COMPANY, 6, company="Acme"),
        _entry("high", Label.SECTOR_NEWS, 8, sector=Sector.EDUCATION),
    ]

    briefing = build_briefing(entries, DAY)

    assert [e.item.id for e in briefing.top] == ["big", "high", "mid"]


def test_sections_hold_remaining_items_by_label_and_skip_irrelevant() -> None:
    entries = [
        _entry("t1", Label.RISK, 10),
        _entry("t2", Label.RISK, 10),
        _entry("t3", Label.RISK, 10),
        _entry("rel", Label.NEW_RELEASE, 5),
        _entry("risk", Label.RISK, 4),
        _entry("co", Label.COMPANY, 4, company="Acme"),
        _entry("edu", Label.SECTOR_NEWS, 3, sector=Sector.EDUCATION),
        _entry("other", Label.SECTOR_NEWS, 3),
        _entry("noise", Label.IRRELEVANT, 1),
    ]

    briefing = build_briefing(entries, DAY)

    assert [e.item.id for e in briefing.new_releases] == ["rel"]
    assert [e.item.id for e in briefing.risks] == ["risk"]
    assert [e.item.id for e in briefing.companies] == ["co"]
    assert [e.item.id for e in briefing.sectors[Sector.EDUCATION]] == ["edu"]
    assert [e.item.id for e in briefing.sectors[None]] == ["other"]
    assert briefing.quiet is False


def test_sections_are_capped_to_keep_reading_short() -> None:
    entries = [_entry(f"r{i}", Label.NEW_RELEASE, 5) for i in range(20)]

    briefing = build_briefing(entries, DAY, per_section=4)

    assert len(briefing.top) == 3
    assert len(briefing.new_releases) == 4


def test_no_relevant_items_is_a_quiet_day() -> None:
    briefing = build_briefing([_entry("noise", Label.IRRELEVANT, 3)], DAY)

    html = render_html(briefing)

    assert briefing.quiet is True
    assert "Quiet day" in html
    assert "Title noise" not in html


def test_every_entry_links_to_its_sources() -> None:
    entry = _entry(
        "a",
        Label.NEW_RELEASE,
        5,
        also_reported_by=[{"source": "Other News", "url": "https://news.example.org/a"}],
    )

    html = render_html(build_briefing([entry], DAY))

    assert 'href="https://example.com/a"' in html
    assert 'href="https://news.example.org/a"' in html
    assert "Other News" in html


def test_updates_are_marked() -> None:
    html = render_html(build_briefing([_entry("u", Label.RISK, 5, status=StoryStatus.UPDATE)], DAY))

    assert "Update" in html


def test_malicious_item_text_is_escaped() -> None:
    malicious = read_items((FIXTURES / "malicious.jsonl").open(encoding="utf-8")).items[0]
    entry = BriefingEntry(
        item=malicious,
        classification=Classification(
            label=Label.RISK,
            importance=5,
            reason='<img src=x onerror="alert(1)">',
            sector=None,
            company='<b>"Acme"</b>',
        ),
        status=StoryStatus.NEW,
    )

    html = render_html(build_briefing([entry], DAY))

    assert "<script>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "<img" not in html
    assert "<b>" not in html
    assert "Content-Security-Policy" in html


def test_page_shows_the_date() -> None:
    html = render_html(build_briefing([], DAY))

    assert "2026-12-18" in html


def test_stories_over_a_section_cap_are_kept_as_leftovers_by_importance() -> None:
    entries = [
        *(_entry(f"t{i}", Label.RISK, 10) for i in range(3)),
        _entry("edu-kept", Label.SECTOR_NEWS, 5, sector=Sector.EDUCATION),
        _entry("edu-over", Label.SECTOR_NEWS, 2, sector=Sector.EDUCATION),
        _entry("rel-kept", Label.NEW_RELEASE, 5),
        _entry("rel-over", Label.NEW_RELEASE, 4),
        _entry("noise", Label.IRRELEVANT, 9),
    ]

    briefing = build_briefing(entries, DAY, per_section=1)

    assert [e.item.id for e in briefing.more] == ["rel-over", "edu-over"]


def test_leftover_stories_are_one_line_links_without_reasons() -> None:
    entries = [
        *(_entry(f"t{i}", Label.RISK, 10) for i in range(3)),
        _entry("kept", Label.RISK, 5),
        _entry("over", Label.RISK, 4, status=StoryStatus.UPDATE),
    ]

    html = render_html(build_briefing(entries, DAY, per_section=1))

    more = html.split("<h2>More stories</h2>")[1]
    assert '<a href="https://example.com/over">Title over</a> (Example)' in more
    assert "Update:" in more
    assert "Reason over." not in html


def test_no_more_stories_section_when_everything_fits() -> None:
    html = render_html(build_briefing([_entry("a", Label.RISK, 5)], DAY))

    assert "More stories" not in html


def test_leftover_story_text_is_escaped() -> None:
    entries = [
        *(_entry(f"t{i}", Label.RISK, 10) for i in range(3)),
        _entry("over", Label.RISK, 4, title="<script>x</script>", source="<b>S</b>"),
    ]

    html = render_html(build_briefing(entries, DAY, per_section=0))

    assert "&lt;script&gt;x&lt;/script&gt;</a> (&lt;b&gt;S&lt;/b&gt;)" in html
    assert "<script>" not in html
