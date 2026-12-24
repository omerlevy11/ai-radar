# Held-out eval set

70 real public news items with hand-assigned labels, none in the main
eval set: h01 to h30 (published 21 to 24 December 2026, newest posts from
the main set's feeds) and s01 to s40 (September to December 2026: 20 picked
by hand as likely sector news, 20 as they came, so this batch is tilted
toward sector news). Use it
to check prompt changes: the main 50-item set has been used to tune the
prompt, so its scores are optimistic.

Rules:

- Never tune the prompt on these items or add them as examples. A test
  checks that no held-out title appears in the prompt.
- Labels follow the same rules as [../README.md](../README.md). `note`
  marks items where another label is also defensible (43 of 70).

Run it:

```sh
ai-radar eval --items eval/holdout/items.jsonl --labels eval/holdout/labels.jsonl
```

Distribution: 38 irrelevant, 17 sector_news, 7 new_release, 5 risk,
3 company.

Limits:

- **Not a normal day.** The s-batch was partly picked for sector news,
  so the label mix is not what a daily run sees.
- **Few lab blog posts.** Company blogs posted little after 18 December:
  OpenAI 6, Hugging Face 2, Google Research 2, DeepMind 1, NVIDIA 0. Most
  misses on the main set were lab blog posts, so this set under-tests them.
- **Trimmed summaries.** 13 long summaries were cut to 166 characters (the
  longest in the main set). 14 items repeat the title as the summary.

## Comparing two prompts

Fixed before any results are seen, so the comparison stays fair:

1. Labels for any new held-out items are written and committed before
   either prompt is run on them. The set needs at least 5 `sector_news`
   items before it can judge a sector change.
2. Run `ai-radar eval` on the held-out set for `main` and for the
   candidate branch, with the same model, the same `--requests-per-minute`
   and on the same day. Run each twice and use the mean, since model
   output varies between runs.
3. Adopt the candidate only if its mean macro F1 is at least 0.03 higher
   than `main`'s, its accuracy is not lower, and its `sector_news` recall
   is not lower.
4. No prompt edits in response to held-out results. A new attempt needs a
   fresh batch of held-out items.

The main 50-item set is reported too, for information only.
