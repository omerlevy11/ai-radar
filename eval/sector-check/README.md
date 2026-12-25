# Sector tag check set

40 stories (t01-t40) used once, to judge the sector tag prompt (#32) by the
rule in `eval/holdout/README.md` ("Sector tag check"). They are in neither
the 50-item set nor the held-out set, and were labeled and tagged before any
model run on them.

- Collected 2026-12-25 on Omer's computer from the project's feeds plus a
  few sector outlets: about half picked by hand as sector stories, half
  general AI news as they came. The feeds had no health-regulator story and
  no bank buying an AI startup.
- Labels: 14 irrelevant, 9 new_release, 7 company, 5 risk, 5 sector_news.
  17 stories carry a sector tag, on any label; irrelevant stories never do.
- 27 labels have a note where another label or tag is defensible.

Once results are seen, this set is no longer unseen: a changed prompt needs
another new batch.
