# Scraped Content

Output directory of the optional web scraper (Markdown files with YAML front matter).
It is generated, not tracked. To produce content:

```bash
uv sync --python 3.11 --extra dev --extra scraper --locked
.venv/bin/crawl4ai-setup
.venv/bin/python scripts/scrape.py --source <name>   # sources come from data/raw/web/sources.yaml
```

See `data/README.md` for the full scraper workflow.
