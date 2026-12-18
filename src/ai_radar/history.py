"""Local SQLite history of reported stories.

A story is identified by the canonical form of its URL and of every URL in
also_reported_by. A known story whose normalized title or summary changed is
an update; otherwise it is a repeat and should not be reported again.
"""

import hashlib
import sqlite3
from datetime import datetime
from enum import Enum
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from ai_radar.items import NewsItem

_TRACKING_PARAMS = {"ref", "fbclid", "gclid", "mc_cid", "mc_eid"}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS story_urls (
    url TEXT PRIMARY KEY,
    story_id INTEGER NOT NULL REFERENCES stories(id)
);
CREATE TABLE IF NOT EXISTS stories (
    id INTEGER PRIMARY KEY,
    content_hash TEXT NOT NULL,
    first_seen TEXT NOT NULL,
    last_seen TEXT NOT NULL
);
"""


class StoryStatus(Enum):
    NEW = "new"
    REPEAT = "repeat"
    UPDATE = "update"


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

    def close(self) -> None:
        self._conn.close()

    def status(self, item: NewsItem) -> StoryStatus:
        row = self._find(item)
        if row is None:
            return StoryStatus.NEW
        _, stored_hash = row
        return StoryStatus.REPEAT if stored_hash == _content_hash(item) else StoryStatus.UPDATE

    def record(self, item: NewsItem, seen_at: datetime) -> None:
        """Store the item's latest content and link all its URLs to one story."""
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
            self._conn.executemany(
                "INSERT OR IGNORE INTO story_urls (url, story_id) VALUES (?, ?)",
                [(url, story_id) for url in _urls(item)],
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
