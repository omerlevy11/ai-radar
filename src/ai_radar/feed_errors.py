"""Read which feeds failed from feedbrief's error output."""

import json
import re

# feedbrief prints one line per failed feed: feedbrief: feed "Name": reason
_FAILED_FEED = re.compile(r'^feedbrief: feed ("(?:[^"\\]|\\.)*"): ', re.MULTILINE)


def failed_feeds(log: str) -> list[str]:
    """Names of the feeds that failed, in order and without duplicates."""
    return list(dict.fromkeys(_unquote(quoted) for quoted in _FAILED_FEED.findall(log)))


def _unquote(quoted: str) -> str:
    # The name is a Go quoted string. JSON covers the common escapes (\" \\ \uXXXX);
    # for Go-only ones such as \x00, the escaped form is still readable.
    try:
        return str(json.loads(quoted))
    except json.JSONDecodeError:
        return quoted[1:-1]
