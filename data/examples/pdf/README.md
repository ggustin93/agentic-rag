# PDF example

`incident-response-runbook.pdf` is a fictional two-page document, kept outside the benchmark corpus
(`../output/`), so `make demo-db` and the published evaluation numbers do not include it. It exists
to try the PDF path of the document viewer:

```bash
.venv/bin/python -m packages.ingestion.ingest --documents data/examples/pdf/ --no-clean
```

Then ask, for example, "What is the response time for a SEV1 incident?" and open the cited source.
