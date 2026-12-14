from datetime import UTC, datetime

from app.domain.extraction import DatasetRow, JobExtractionV1, Usage
from app.infra.dataset import JsonlDataset, row_key
from tests.fakes import VALID_EXTRACTION


def _row(posting_id="lever:x:1", model="m", sha="a" * 64):
    return DatasetRow(
        posting_id=posting_id,
        board="lever",
        company="x",
        url="https://x",
        input_text="Title: Ingegnere — ML",
        input_sha256=sha,
        output=JobExtractionV1.model_validate(VALID_EXTRACTION),
        prompt_version="extract.v1",
        model=model,
        usage=Usage(calls=1),
        created_at=datetime(2026, 12, 13, tzinfo=UTC),
    )


def test_append_creates_the_folder_and_dedups(tmp_path):
    ds = JsonlDataset(tmp_path / "datasets" / "x.jsonl")

    assert ds.rows() == []
    assert ds.append(_row()) is True
    assert ds.append(_row()) is False
    assert ds.append(_row(model="other")) is True
    assert len(ds.rows()) == 2


def test_rows_survive_a_reopen_and_get_finds_them(tmp_path):
    path = tmp_path / "x.jsonl"
    JsonlDataset(path).append(_row())

    reopened = JsonlDataset(path)

    assert reopened.get("lever:x:1", "a" * 64, "m", "extract.v1").output.role_title == "ML Engineer"
    assert reopened.get("lever:x:1", "b" * 64, "m", "extract.v1") is None
    assert reopened.append(_row()) is False


def test_file_is_utf8_one_json_object_per_line_and_bad_lines_are_skipped(tmp_path):
    path = tmp_path / "x.jsonl"
    JsonlDataset(path).append(_row())
    with path.open("a", encoding="utf-8") as f:
        f.write("{truncated\n\n")

    text = path.read_text(encoding="utf-8")
    assert "Ingegnere — ML" in text and text.count("\n") == 3
    assert len(JsonlDataset(path).rows()) == 1


def test_row_key():
    assert row_key("p", "s", "m", "v") == "p|s|m|v"
