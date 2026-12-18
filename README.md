# AI Radar

A short daily briefing on the AI industry: what is new, emerging risks, companies to watch, and news by sector.

AI Radar reads news items as JSON Lines, classifies them with an LLM, keeps a local SQLite history so stories are not repeated, and writes a briefing that takes under five minutes to read. Every claim links to its source.

Status: early development, not usable yet.

## Development

Requires Python 3.12 or later.

```sh
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
ruff check . && ruff format --check .
mypy
pytest
```

## License

MIT. See [LICENSE](LICENSE).
