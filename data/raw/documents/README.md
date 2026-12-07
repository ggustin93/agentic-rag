# Source Documents

Place documents here for ingestion into the knowledge base. Sub-folders are fine.
File contents are git-ignored; this README is tracked.

**Supported formats:** PDF, DOCX/DOC, PPTX/PPT, XLSX/XLS, HTML, MD, TXT (and audio: MP3, WAV, M4A, FLAC)

To try the project with the fictional demo corpus:

```bash
cp data/examples/output/*.md data/raw/documents/
.venv/bin/python -m packages.ingestion.ingest --documents data/raw/documents/
```

The ingestion command deletes existing documents first; add `--no-clean` to append instead.
