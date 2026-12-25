import io
import json
from datetime import date
from pathlib import Path
from typing import Any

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


def test_header_shows_a_readable_date_and_story_count() -> None:
    entries = [_entry(f"r{i}", Label.NEW_RELEASE, 5) for i in range(4)]

    html = render_html(build_briefing(entries, DAY))

    assert "Friday, December 18, 2026" in html
    assert "4 stories" in html


def test_header_counts_a_single_story_in_the_singular() -> None:
    html = render_html(build_briefing([_entry("a", Label.RISK, 5)], DAY))

    assert "1 story" in html


def test_story_title_links_to_the_article() -> None:
    html = render_html(build_briefing([_entry("a", Label.RISK, 5)], DAY))

    assert '<a href="https://example.com/a">Title a</a>' in html


def test_sectors_are_grouped_under_one_heading() -> None:
    entries = [_entry(f"t{i}", Label.RISK, 10) for i in range(3)] + [
        _entry("edu", Label.SECTOR_NEWS, 3, sector=Sector.EDUCATION),
        _entry("chip", Label.SECTOR_NEWS, 3, sector=Sector.HARDWARE_CHIPS),
    ]

    html = render_html(build_briefing(entries, DAY))

    assert html.count("Sectors</h2>") == 1
    assert "<h3>Education</h3>" in html
    assert "<h3>Hardware and chips</h3>" in html


def test_no_sector_heading_without_sector_news() -> None:
    html = render_html(build_briefing([_entry("a", Label.RISK, 5)], DAY))

    assert "Sectors</h2>" not in html


def test_styles_survive_gmail() -> None:
    html = render_html(build_briefing([_entry("a", Label.RISK, 5)], DAY))
    style = html.split("<style>")[1].split("</style>")[0]

    # Gmail drops a whole style block that is over 8192 characters or uses url().
    assert len(style) < 8192
    assert "url(" not in style
    assert "@import" not in style


def test_fullest_briefing_stays_under_gmail_clipping_limit() -> None:
    long: dict[str, Any] = {
        "title": "A long headline about artificial intelligence " * 3,
        "url": "https://example.com/" + "a-long-article-path-" * 8,
        "also_reported_by": [
            {"source": f"Outlet {n}", "url": "https://example.org/" + "another-path-" * 10}
            for n in range(2)
        ],
    }
    labels = [Label.NEW_RELEASE, Label.RISK, Label.COMPANY]
    entries = [_entry(f"{label}{i}", label, 5, **long) for label in labels for i in range(8)]
    for sector in [*Sector, None]:
        entries += [_entry(f"{sector}{i}", Label.SECTOR_NEWS, 3, sector, **long) for i in range(5)]

    html = render_html(build_briefing(entries, DAY))

    # Gmail hides everything past about 102 KB behind a "Message clipped" link.
    assert len(html.encode()) < 100_000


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

    more = html.split("More stories</h2>")[1]
    assert '<a href="https://example.com/over">Title over</a> (Example)' in more
    assert 'class="update"' in more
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


def test_header_count_includes_leftover_stories() -> None:
    entries = [_entry(f"r{i}", Label.NEW_RELEASE, 5) for i in range(12)]

    html = render_html(build_briefing(entries, DAY))

    assert "12 stories" in html


def _many_leftovers(count: int) -> str:
    title = "A long headline about artificial intelligence " * 3
    entries = [_entry(f"r{i}", Label.NEW_RELEASE, 5, title=title) for i in range(count)]
    return render_html(build_briefing(entries, DAY))


def test_leftovers_that_would_make_gmail_clip_the_email_are_counted_instead() -> None:
    html = _many_leftovers(1000)

    more = html.split("More stories</h2>")[1]
    listed = more.count("<a href=")
    assert len(html.encode()) < 100_000
    assert listed > 0
    assert f"{1000 - 8 - listed} more stories did not fit in this email." in more


def test_no_cut_note_when_every_leftover_fits() -> None:
    html = _many_leftovers(20)

    assert html.split("More stories</h2>")[1].count("<a href=") == 12
    assert "did not fit" not in html


def test_equally_important_stories_are_ranked_by_how_many_outlets_report_them() -> None:
    def also(*urls: str) -> list[dict[str, str]]:
        return [{"source": url, "url": url} for url in urls]

    entries = [
        _entry("one-outlet", Label.RISK, 5),
        _entry(
            "same-site-twice",
            Label.RISK,
            5,
            also_reported_by=also("https://www.example.com/x", "https://example.com/y"),
        ),
        _entry("two-outlets", Label.RISK, 5, also_reported_by=also("https://b.example.org/x")),
        _entry("important", Label.RISK, 6),
    ]

    briefing = build_briefing(entries, DAY)

    ranked = [e.item.id for e in briefing.top + briefing.risks]
    assert ranked == ["important", "two-outlets", "one-outlet", "same-site-twice"]


def _filler(count: int) -> list[BriefingEntry]:
    """Low-importance stories that fill the top three."""
    return [_entry(f"fill{n}", Label.NEW_RELEASE, 9) for n in range(count)]


def test_stories_in_other_sections_show_their_sector_tag() -> None:
    entries = [*_filler(3), _entry("fda", Label.RISK, 5, sector=Sector.HEALTHCARE_BIOTECH)]

    html = render_html(build_briefing(entries, DAY))

    risks = html.split("Risks", 1)[1]
    assert '<span class="sector">Healthcare and biotech</span>' in risks


def test_stories_under_a_sector_heading_have_no_repeated_tag() -> None:
    entries = [*_filler(3), _entry("school", Label.SECTOR_NEWS, 5, sector=Sector.EDUCATION)]

    html = render_html(build_briefing(entries, DAY))

    assert 'class="sector"' not in html


def test_by_sector_list_links_every_tagged_story_near_the_top() -> None:
    entries = [
        *_filler(3),
        _entry("fda", Label.RISK, 5, sector=Sector.HEALTHCARE_BIOTECH),
        _entry("chip", Label.NEW_RELEASE, 4, sector=Sector.HARDWARE_CHIPS),
        _entry("clinic", Label.SECTOR_NEWS, 3, sector=Sector.HEALTHCARE_BIOTECH),
        _entry("plain", Label.COMPANY, 6),
    ]

    html = render_html(build_briefing(entries, DAY))

    by_sector = html.split('class="by-sector"', 1)[1].split("</div>", 1)[0]
    assert html.index('class="by-sector"') < html.index("Top three things")
    health = by_sector.split("Healthcare and biotech", 1)[1].split("Hardware", 1)[0]
    assert '<a href="https://example.com/fda">Title fda</a>' in health
    assert '<a href="https://example.com/clinic">Title clinic</a>' in health
    assert "Title chip" in by_sector
    assert "Title plain" not in by_sector


def test_no_by_sector_list_without_sector_tags() -> None:
    html = render_html(build_briefing(_filler(4), DAY))

    assert "by-sector" not in html.split("<style>", 1)[0] + html.split("</style>", 1)[1]


def test_by_sector_list_text_is_escaped() -> None:
    entries = [_entry("x", Label.RISK, 5, sector=Sector.EDUCATION, title="<script>bad()</script>")]

    html = render_html(build_briefing(entries, DAY))

    assert "<script>bad()" not in html
