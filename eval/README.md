# Classification eval set

50 real public news items from the project's feeds (published 4 to 18
December 2026), with hand-assigned labels.

- `items.jsonl`: items in the normal input format. The summary is the
  feed's short description; where a feed has none, it repeats the title.
- `labels.jsonl`: one gold label per item (`label`, `sector`), plus a
  `note` on items where another label is also defensible.

Label rules used:

- `new_release`: a product, model or tool launch.
- `risk`: safety, security, misuse, legal or societal harm.
- `company`: funding, deals, valuations, leadership or strategy of a company.
- `sector_news`: AI applied in an industry (sector set when it is one of
  the seven tracked sectors).
- `irrelevant`: not about AI, or not news (customer stories, tutorials,
  opinion, year-in-review, sponsored explainers).

Distribution: 28 irrelevant, 10 new_release, 6 sector_news, 4 risk,
2 company. Risk and company are thin, so their scores are noisy.
On 2026-12-24 four disputed items (e34, e36, e40, e49) were relabeled
from sector_news to irrelevant, so scores before and after that date are
not directly comparable.

Run it (uses the real model and your `GEMINI_API_KEY`):

```sh
ai-radar eval
```

Calls are paced to 10 requests per minute by default, and rate-limit (429)
and server errors are retried with backoff. Check your model's free-tier
limits in Google AI Studio and adjust with `--requests-per-minute`. If the
daily quota runs out, the run stops early and the remaining items are
listed as failed.

The report prints accuracy on the items the model actually classified, macro F1, per-label precision and recall,
every mistake, and the tokens used. Only `label` is scored; `sector` is
recorded for a later check.

## Sector tags

`ai-radar eval` also scores the `sector` tag on every classified item,
whatever its label, since a risk or company story can still be news for one
industry. In this 50-item set only `sector_news` items carry a gold sector,
so tags on other items count as wrong here; use the held-out set, whose
labels give a sector to any story that fits one, for tag scores.
