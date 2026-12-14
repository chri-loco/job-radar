"""JSONL dataset of extractions (``data/datasets/*.jsonl``), reused by distill-extract."""

import json
from pathlib import Path

from app.domain.extraction import DatasetRow


def row_key(posting_id: str, input_sha256: str, model: str, prompt_version: str) -> str:
    """Dedup key of a dataset row: same posting text, model and prompt means same example.

    Args:
        posting_id: Global posting id.
        input_sha256: Hash of the exact model input.
        model: Model id.
        prompt_version: Prompt version.

    Returns:
        The key.
    """
    return f"{posting_id}|{input_sha256}|{model}|{prompt_version}"


class JsonlDataset:
    """Append-only JSONL file of ``DatasetRow``; doubles as the extraction cache.

    One row per line, UTF-8, keys in schema order, so the file can be streamed by training tools.
    """

    def __init__(self, path: Path) -> None:
        """Bind the file (created with its folder on first write).

        Args:
            path: JSONL path.
        """
        self.path = path
        self._index: dict[str, DatasetRow] | None = None

    def rows(self) -> list[DatasetRow]:
        """Read every row; malformed lines are skipped (a crash mid-write leaves one at most).

        Returns:
            The rows in file order.
        """
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                out.append(DatasetRow.model_validate_json(line))
            except ValueError:
                continue
        return out

    def _keys(self) -> dict[str, DatasetRow]:
        """Lazily build the dedup index from the file.

        Returns:
            Key → row.
        """
        if self._index is None:
            self._index = {
                row_key(r.posting_id, r.input_sha256, r.model, r.prompt_version): r
                for r in self.rows()
            }
        return self._index

    def get(
        self, posting_id: str, input_sha256: str, model: str, prompt_version: str
    ) -> DatasetRow | None:
        """Find an existing row for the same input, model and prompt.

        Args:
            posting_id: Global posting id.
            input_sha256: Hash of the exact model input.
            model: Model id.
            prompt_version: Prompt version.

        Returns:
            The row, or None.
        """
        return self._keys().get(row_key(posting_id, input_sha256, model, prompt_version))

    def append(self, row: DatasetRow) -> bool:
        """Append a row unless an identical example is already stored.

        Args:
            row: The row.

        Returns:
            True if written, False if it was a duplicate.
        """
        key = row_key(row.posting_id, row.input_sha256, row.model, row.prompt_version)
        index = self._keys()
        if key in index:
            return False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(row.model_dump(mode="json"), ensure_ascii=False) + "\n")
        index[key] = row
        return True
