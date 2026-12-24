"""News items read as JSON Lines from the news digest CLI.

Item text is untrusted. It is validated for shape here and kept verbatim;
later stages must treat it as data, never as instructions or markup.
"""

import sys
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, HttpUrl, ValidationError


class _Strict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class AlsoReported(_Strict):
    source: str
    url: HttpUrl


class NewsItem(_Strict):
    id: str
    title: str
    url: HttpUrl
    source: str
    category: str | None
    published_at: AwareDatetime | None
    summary: str
    also_reported_by: list[AlsoReported]
    # feedbrief: how many independent trusted outlets reported the story.
    confirmed_by: int | None = Field(default=None, ge=0)


@dataclass(frozen=True)
class LineError:
    line: int
    message: str


@dataclass(frozen=True)
class ReadResult:
    items: list[NewsItem] = field(default_factory=list)
    errors: list[LineError] = field(default_factory=list)


def read_items(lines: Iterable[str]) -> ReadResult:
    """Parse JSON Lines, skipping blank lines and collecting invalid ones as errors."""
    result = ReadResult()
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            result.items.append(NewsItem.model_validate_json(line))
        except ValidationError as exc:
            result.errors.append(LineError(line=number, message=_summarize(exc)))
    return result


def load_items(source: str | Path) -> ReadResult:
    """Read items from a file path, or from stdin when source is "-"."""
    if str(source) == "-":
        return read_items(sys.stdin)
    with Path(source).open(encoding="utf-8") as stream:
        return read_items(stream)


def _summarize(exc: ValidationError) -> str:
    # Report field locations and error types only, never the untrusted input values.
    return "; ".join(
        f"{'.'.join(str(part) for part in err['loc']) or '<line>'}: {err['type']}"
        for err in exc.errors(include_input=False)
    )
