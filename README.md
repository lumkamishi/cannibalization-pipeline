# cannibalization-pipeline

Finds keyword cannibalization on large sites in three layers, then lets live Google results settle the cases where the layers disagree.

Method write-up: [Finding and fixing keyword cannibalization](https://lumkamishi.com/blog/fix-keyword-cannibalization/)

## Why three layers

1. **Embeddings** (`all-MiniLM-L6-v2`, local). Title weighted 2x plus meta description, cosine similarity across every pair on the site. Cheap and fast, but it measures how alike two pages *sound*, not whether they compete. "Bathroom remodel cost" and "bathroom remodel timeline" score 0.84 and get flagged High.
2. **LLM intent check** (Claude Haiku, `--verify`). Labels each pair's topic and intent. Fixes many embedding false positives, but it's still a model guessing.
3. **SERP referee** (`--serp`). Pulls the live top 10 for the query each URL targets and counts shared ranking URLs. If Google serves the same pages for both queries, it treats them as one intent.

On a 2,072-URL ecommerce catalog the first two layers disagreed badly: embeddings flagged 2,921 pairs High, the LLM flagged 978, and they agreed on only 506. Nothing in the pipeline said which one was right. Layer 3 is that tiebreaker.

The LLM layer has a second problem: it labels pairs one at a time, so the same URL gets different "topics" in different pairs. On that run 98% of URLs got more than one label (4.65 on average). The SERP layer uses one query per URL: the top GSC query if you pass `--gsc`, otherwise the LLM's most frequent label for that URL.

## Install

```bash
pip install -r requirements.txt
cp .env.example .env   # then fill in the keys you need
```

## Run

```bash
# Layer 1 only
python cannibalize.py examples/sample_input.csv

# Layers 1 + 2
python cannibalize.py site.csv --verify

# All three, with real queries from Search Console
python cannibalize.py site.csv --verify --serp --gsc gsc.csv --gl uk

# Add the SERP layer to an output you already have (no re-embedding, no LLM cost)
python cannibalize.py --pairs site_cannibalization.csv --serp --gsc gsc.csv --gl uk

# Count queries and cost first
python cannibalize.py --pairs site_cannibalization.csv --serp --serp-dry-run
```

Input: CSV with `URL`, `Text` (page title) and optional `Description`. `prep_sf.py` converts a Screaming Frog Internal export. `cannibalize_cross.py` compares two lists against each other only (e.g. service pages vs blog posts); its output also works with `--pairs`.

GSC file: one row per page and query, with `page`, `query` and ideally `clicks`, `impressions` (Search Console API export). Use `--exclude-queries "brand|brand name"` so branded queries don't become a page's target.

## SERP referee

| Shared URLs in top 10 | Verdict | Risk | Action |
|---|---|---|---|
| 7 or more | Single intent | High | Consolidate, 301 the loser |
| 4 to 6 | Contested | Medium | Differentiate titles, H1s, angle |
| 0 to 3 | Distinct | Low | Keep both live |

Overlap is shared URLs divided by the shorter of the two result lists (max 10), after stripping `www`, tracking parameters and trailing slashes. Thresholds are flags (`--serp-single`, `--serp-contested`).

`Final Risk` takes the SERP verdict when there is one, then the LLM, then embeddings. `Decided By` tells you which.

Scope (`--serp-scope`): `flagged` (default) checks pairs any layer called High or Medium, `disputed` only pairs where embeddings and the LLM disagree, `all` everything.

Providers: `prismcrawl` (default, `PRISMCRAWL_API_KEY`) or `dataforseo` (`DATAFORSEO_LOGIN`, `DATAFORSEO_PASSWORD`). Every SERP is cached in `.serp_cache/`, so re-runs are free. On the 2,072-URL catalog the default scope needed about 1,750 unique queries.

Extra output columns: `Query A/B` and their source (GSC, LLM topic, Title, Slug), `SERP Shared`, `SERP Overlap`, `SERP Verdict`, `A/B In Own SERP` (does the page rank for its own target query), `Shared URLs`, `Final Risk`, `Decided By`.

## Checking the layers

Don't assume the newest layer is right. Label a sample by hand and score all three:

```bash
python eval_layers.py sample site_cannibalization_serp.csv -n 30   # writes eval_sheet.csv
# fill 'Human Label' with High / Medium / Low
python eval_layers.py score eval_sheet.csv                          # writes eval_summary.md
```

The sample is split evenly across disagreement types (SERP + embeddings vs LLM, SERP + LLM vs embeddings, all three differ), so one type can't dominate the score.

## Tests

```bash
pytest -q
```

## License

MIT. Built by [Lum Kamishi](https://lumkamishi.com).
