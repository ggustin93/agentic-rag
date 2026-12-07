# Custom Notes

Markdown notes that you want in the knowledge base alongside your documents.
File contents are git-ignored; this README is tracked.

`make ingest` ingests this folder after `data/raw/documents/`. To ingest only the notes:

```bash
.venv/bin/python -m packages.ingestion.ingest --documents data/raw/notes/ --no-clean
```
