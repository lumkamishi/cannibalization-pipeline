# cannibalization-pipeline

Finds keyword cannibalization on large sites in two layers.

Method write-up: [Finding and fixing keyword cannibalization](https://lumkamishi.com/blog/fix-keyword-cannibalization/)

1. **Embeddings** (`all-MiniLM-L6-v2`, local). Title weighted 2x plus meta description, cosine similarity across every pair on the site, keyword overlap and a risk label.
2. **LLM intent check** (Claude Haiku, `--verify`). Labels each pair's topic and intent, because two pages can sound alike and still answer different questions ("bathroom remodel cost" vs "bathroom remodel timeline" scores 0.84 cosine).

## Install

```bash
pip install -r requirements.txt
```

## Run

```bash
python cannibalize.py examples/sample_input.csv
python cannibalize.py site.csv --verify            # needs ANTHROPIC_API_KEY
python cannibalize.py site.csv --verify --graph    # interactive HTML graph
```

Input: CSV with `URL`, `Text` (page title) and optional `Description`. `prep_sf.py` converts a Screaming Frog Internal export. `cannibalize_cross.py` compares two lists against each other only (e.g. service pages vs blog posts).

## License

MIT. Built by [Lum Kamishi](https://lumkamishi.com).
