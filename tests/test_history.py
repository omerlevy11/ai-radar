import io
import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

from ai_radar.history import History, StoryStatus, canonical_url
from ai_radar.items import NewsItem, read_items

NOW = datetime(2026, 12, 18, 6, 0, tzinfo=UTC)


def _item(**overrides: object) -> NewsItem:
    data: dict[str, object] = {
        "id": "x1",
        "title": "Lab releases model",
        "url": "https://example.com/post",
        "source": "Example",
        "category": None,
        "published_at": None,
        "summary": "The lab released a model.",
        "also_reported_by": [],
    }
    data.update(overrides)
    return read_items(io.StringIO(json.dumps(data))).items[0]


def test_unseen_story_is_new() -> None:
    history = History(":memory:")

    assert history.status(_item()) is StoryStatus.NEW


def test_same_story_seen_again_is_repeat() -> None:
    history = History(":memory:")
    history.record(_item(), seen_at=NOW)

    assert history.status(_item(id="other-id")) is StoryStatus.REPEAT


def test_changed_content_for_known_story_is_update() -> None:
    history = History(":memory:")
    history.record(_item(), seen_at=NOW)

    changed = _item(summary="The lab released a model and published its weights.")

    assert history.status(changed) is StoryStatus.UPDATE


def test_whitespace_and_case_changes_are_not_updates() -> None:
    history = History(":memory:")
    history.record(_item(), seen_at=NOW)

    assert history.status(_item(title="  lab RELEASES   model ")) is StoryStatus.REPEAT


def test_story_matched_through_also_reported_by() -> None:
    history = History(":memory:")
    history.record(_item(url="https://news.example.org/story"), seen_at=NOW)

    item = _item(
        url="https://example.com/post",
        also_reported_by=[{"source": "News", "url": "https://news.example.org/story"}],
    )

    assert history.status(item) is StoryStatus.REPEAT


def test_recording_an_update_makes_it_a_repeat_next_time() -> None:
    history = History(":memory:")
    history.record(_item(), seen_at=NOW)
    changed = _item(summary="New details.")
    history.record(changed, seen_at=NOW + timedelta(days=1))

    assert history.status(changed) is StoryStatus.REPEAT


def test_history_persists_across_connections(tmp_path: Path) -> None:
    path = tmp_path / "history.sqlite"
    first = History(path)
    first.record(_item(), seen_at=NOW)
    first.close()

    second = History(path)

    assert second.status(_item()) is StoryStatus.REPEAT


def test_canonical_url_ignores_tracking_fragment_case_and_trailing_slash() -> None:
    a = canonical_url("https://Example.com/Post/?utm_source=x&ref=feed&id=3#top")
    b = canonical_url("https://example.com/Post?id=3")

    assert a == b


def test_reported_stories_are_remembered_by_title_most_recent_first() -> None:
    history = History(":memory:")
    history.record(_item(url="https://example.com/1", title="Old"), NOW - timedelta(days=9))
    history.record(_item(url="https://example.com/2", title="First"), NOW - timedelta(days=2))
    history.record(_item(url="https://example.com/3", title="Second"), NOW - timedelta(days=1))

    recent = history.reported_since(NOW - timedelta(days=7))

    assert [(s.title, s.reported_at) for s in recent] == [
        ("Second", NOW - timedelta(days=1)),
        ("First", NOW - timedelta(days=2)),
    ]


def test_stories_the_reader_never_saw_are_not_listed_as_reported() -> None:
    history = History(":memory:")
    history.record(_item(), NOW, reported=False)

    assert history.reported_since(NOW - timedelta(days=1)) == []
    assert history.status(_item()) is StoryStatus.REPEAT


def test_a_reported_story_stays_reported_after_an_irrelevant_update() -> None:
    history = History(":memory:")
    history.record(_item(title="Launch"), NOW - timedelta(days=1))
    history.record(_item(title="Launch, typo fixed"), NOW, reported=False)

    (story,) = history.reported_since(NOW - timedelta(days=7))

    assert story.title == "Launch"


def test_history_file_without_titles_is_upgraded(tmp_path: Path) -> None:
    db = tmp_path / "old.sqlite"
    old = History(db)
    old.record(_item(), NOW)
    old.close()
    conn = sqlite3.connect(db)
    conn.execute("ALTER TABLE stories DROP COLUMN title")
    conn.execute("ALTER TABLE stories DROP COLUMN reported_at")
    conn.commit()
    conn.close()

    history = History(db)

    assert history.status(_item()) is StoryStatus.REPEAT
    assert history.reported_since(NOW - timedelta(days=7)) == []
    history.record(_item(url="https://example.com/new", title="New"), NOW)
    assert [s.title for s in history.reported_since(NOW - timedelta(days=7))] == ["New"]
