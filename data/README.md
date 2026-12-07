# Data Directory

This directory contains all data for the RAG knowledge base.

## Structure

```
data/
├── raw/                      # Unprocessed input files
│   ├── documents/            # Source documents (PDF, DOCX, etc.; any sub-folders)
│   ├── notes/                # Custom markdown notes
│   └── web/                  # Web scraper configuration
│       ├── sources.yaml.example
│       └── sources.yaml      # Your copy (git-ignored)
├── processed/                # Generated/processed content
│   └── scraped/              # Web scraper output
├── evaluation/               # Ground truth + evaluation results (see its README)
└── examples/                 # Tutorial scripts + fictional demo corpus (tracked in git)
    └── output/               # Demo corpus: Markdown, ready to ingest

Note: Prompts and NLP config are in /config/ at project root.
```

## Data Flow

```
                    ┌─────────────────┐
                    │   Raw Input     │
                    │  (data/raw/)    │
                    └────────┬────────┘
                             │
         ┌───────────────────┼───────────────────┐
         │                   │                   │
         ▼                   ▼                   ▼
   ┌──────────┐       ┌──────────┐       ┌──────────┐
   │Documents │       │  Scraper │       │  Notes   │
   │(PDF,DOCX)│       │  (auto)  │       │   (md)   │
   └────┬─────┘       └────┬─────┘       └────┬─────┘
        │                  │                  │
        ▼                  ▼                  ▼
   ┌─────────────────────────────────────────────┐
   │            Ingestion Pipeline               │
   │  (chunking → embedding → vector storage)    │
   └─────────────────────────────────────────────┘
                         │
                         ▼
                 ┌──────────────┐
                 │   Supabase   │
                 │   pgvector   │
                 └──────────────┘
```

## Usage

### Adding Documents

Place documents in `data/raw/documents/` (sub-folders are fine):

```bash
cp my-document.pdf data/raw/documents/
```

The document viewer in the UI looks files up by name under `data/raw/` and
`data/processed/`, so keep the files you ingest there.

### Adding Notes

Place markdown notes in `data/raw/notes/`:

```bash
cp my-notes.md data/raw/notes/
```

### Running the Scraper

The scraper is optional (Crawl4AI is the `scraper` extra). It writes Markdown to
`data/processed/scraped/`:

```bash
uv sync --python 3.11 --extra dev --extra scraper --locked
.venv/bin/crawl4ai-setup                                   # one-time browser install
cp data/raw/web/sources.yaml.example data/raw/web/sources.yaml   # then edit it
.venv/bin/python scripts/scrape.py --list                  # configured sources
.venv/bin/python scripts/scrape.py --source example_docs   # crawl one source
.venv/bin/python scripts/scrape.py --url https://example.com/page   # or a single URL
```

### Ingestion

Ingest all data into the vector database:

```bash
make ingest  # Interactive: asks whether to clean the DB, then ingests documents → notes → scraped
```

Or ingest one folder directly (this **deletes existing documents first** unless you pass `--no-clean`):

```bash
.venv/bin/python -m packages.ingestion.ingest --documents data/raw/documents/ --no-clean
```

## Supported Formats

**Documents:**
- PDF (.pdf)
- Word (.docx, .doc)
- PowerPoint (.pptx, .ppt)
- Excel (.xlsx, .xls)
- HTML (.html, .htm)
- Markdown (.md)
- Text (.txt)
- Audio (.mp3, .wav, .m4a, .flac) - transcribed with Whisper

**Scraped Output:**
- Markdown with YAML frontmatter

## Git Status

| Path | Status | Notes |
|------|--------|-------|
| `data/raw/documents/`, `data/raw/notes/` | git-ignored | Local content; their README files are tracked |
| `data/raw/web/sources.yaml` | git-ignored | Your scraper config (`sources.yaml.example` is tracked) |
| `data/processed/` | git-ignored | Generated output (`scraped/README.md` is tracked) |
| `data/examples/` | tracked | Tutorial scripts and demo corpus |
| `config/prompts/*.txt` | git-ignored | Your prompts (`*.txt.example` templates are tracked) |
| `config/stopwords.json` | tracked | Keyword filtering config |
