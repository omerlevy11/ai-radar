"""Local SQLite history of reported stories.

A story is identified by the canonical form of its URL and of every URL in
also_reported_by. A known story whose normalized title or summary changed is
an update; otherwise it is a repeat and should not be reported again. Text is
compared per URL where known, because merged reports of one story differ.
"""

import hashlib
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from ai_radar.items import NewsItem

_TRACKING_PARAMS = {"ref", "fbclid", "gclid", "mc_cid", "mc_eid"}

# Columns added after the first release: (table, column).
_ADDED_COLUMNS = (
    ("story_urls", "content_hash"),
    ("stories", "title"),
    ("stories", "reported_at"),
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS story_urls (
    url TEXT PRIMARY KEY,
    story_id INTEGER NOT NULL REFERENCES stories(id),
    content_hash TEXT
);
CREATE TABLE IF NOT EXISTS stories (
    id INTEGER PRIMARY KEY,
    content_hash TEXT NOT NULL,
    first_seen TEXT NOT NULL,
    last_seen TEXT NOT NULL,
    title TEXT,
    reported_at TEXT
);
"""


class StoryStatus(Enum):
    NEW = "new"
    REPEAT = "repeat"
    UPDATE = "update"


@dataclass(frozen=True)
class ReportedStory:
    title: str
    reported_at: datetime


def canonical_url(url: str) -> str:
    """Normalize a URL so trivial variants of the same link compare equal."""
    parts = urlsplit(url)
    query = sorted(
        (key, value)
        for key, value in parse_qsl(parts.query, keep_blank_values=True)
        if not key.lower().startswith("utm_") and key.lower() not in _TRACKING_PARAMS
    )
    path = parts.path.rstrip("/") or "/"
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, urlencode(query), ""))


def _content_hash(item: NewsItem) -> str:
    normalized = "\n".join(" ".join(text.lower().split()) for text in (item.title, item.summary))
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _urls(item: NewsItem) -> list[str]:
    urls = [str(item.url), *(str(other.url) for other in item.also_reported_by)]
    return list(dict.fromkeys(canonical_url(url) for url in urls))


class History:
    def __init__(self, path: str | Path) -> None:
        self._conn = sqlite3.connect(path)
        self._conn.executescript(_SCHEMA)
        for table, column in _ADDED_COLUMNS:
            existing = {row[1] for row in self._conn.execute(f"PRAGMA table_info({table})")}
            if column not in existing:
                with self._conn:
                    self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} TEXT")

    def close(self) -> None:
        self._conn.close()

    def status(self, item: NewsItem) -> StoryStatus:
        row = self._find(item)
        if row is None:
            return StoryStatus.NEW
        report = self._conn.execute(
            "SELECT content_hash FROM story_urls WHERE url = ?", (canonical_url(str(item.url)),)
        ).fetchone()
        stored_hash = report[0] if report is not None and report[0] else row[1]
        return StoryStatus.REPEAT if stored_hash == _content_hash(item) else StoryStatus.UPDATE

    def reported_since(self, since: datetime) -> list[ReportedStory]:
        """Stories shown to the reader since then, most recent first."""
        rows = self._conn.execute(
            "SELECT title, reported_at FROM stories WHERE reported_at IS NOT NULL"
        )
        stories = [ReportedStory(str(t), datetime.fromisoformat(at)) for t, at in rows]
        recent = [story for story in stories if story.reported_at >= since]
        return sorted(recent, key=lambda story: story.reported_at, reverse=True)

    def record(
        self,
        item: NewsItem,
        seen_at: datetime,
        reports: Sequence[NewsItem] = (),
        reported: bool = True,
    ) -> None:
        """Store the item's latest content and link all its URLs to one story.

        reports are the input items merged into this one, so that each is
        recognized later by its own text. reported says whether the reader
        got to see the story; only then is its title remembered.
        """
        seen = seen_at.isoformat()
        content_hash = _content_hash(item)
        with self._conn:
            row = self._find(item)
            if row is None:
                cursor = self._conn.execute(
                    "INSERT INTO stories (content_hash, first_seen, last_seen) VALUES (?, ?, ?)",
                    (content_hash, seen, seen),
                )
                story_id = cursor.lastrowid
            else:
                story_id = row[0]
                self._conn.execute(
                    "UPDATE stories SET content_hash = ?, last_seen = ? WHERE id = ?",
                    (content_hash, seen, story_id),
                )
            if reported:
                self._conn.execute(
                    "UPDATE stories SET title = ?, reported_at = ? WHERE id = ?",
                    (item.title, seen, story_id),
                )
            self._conn.executemany(
                "INSERT OR IGNORE INTO story_urls (url, story_id) VALUES (?, ?)",
                [(url, story_id) for url in _urls(item)],
            )
            self._conn.executemany(
                "UPDATE story_urls SET content_hash = ? WHERE url = ?",
                [(_content_hash(r), canonical_url(str(r.url))) for r in (item, *reports)],
            )

    def _find(self, item: NewsItem) -> tuple[int, str] | None:
        urls = _urls(item)
        placeholders = ", ".join("?" for _ in urls)
        row = self._conn.execute(
            f"SELECT s.id, s.content_hash FROM story_urls u JOIN stories s ON s.id = u.story_id "  # noqa: S608
            f"WHERE u.url IN ({placeholders}) ORDER BY s.first_seen LIMIT 1",
            urls,
        ).fetchone()
        return None if row is None else (int(row[0]), str(row[1]))
