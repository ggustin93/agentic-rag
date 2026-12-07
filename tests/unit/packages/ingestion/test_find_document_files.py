"""The examples/web/archived filter applies below the documents folder, not to its own path."""

from packages.ingestion.ingest import DocumentIngestionPipeline


def _find(folder) -> list[str]:
    pipeline = object.__new__(DocumentIngestionPipeline)
    pipeline.documents_folder = str(folder)
    return [f.removeprefix(str(folder)).lstrip("/") for f in pipeline._find_document_files()]


def test_folder_itself_may_be_named_examples(tmp_path):
    folder = tmp_path / "data" / "examples" / "output"
    folder.mkdir(parents=True)
    (folder / "a.md").write_text("a")

    assert _find(folder) == ["a.md"]


def test_excluded_subfolders_are_still_skipped(tmp_path):
    for sub in ("keep", "examples", "web", "archived"):
        (tmp_path / sub).mkdir()
        (tmp_path / sub / "a.md").write_text("a")

    assert _find(tmp_path) == ["keep/a.md"]


def test_folder_with_glob_metacharacters(tmp_path):
    folder = tmp_path / "docs [v2]"
    folder.mkdir()
    (folder / "a.md").write_text("a")

    assert _find(folder) == ["a.md"]
