"""JSONL trace of agent runs: one file per run under ``data/agent/traces``."""

import re
from pathlib import Path

from app.domain.agent import TraceEvent

_RUN_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class JsonlTrace:
    """``TraceSink`` port: append-only JSONL, one line per step."""

    def __init__(self, directory: Path) -> None:
        """Remember the directory.

        Args:
            directory: Where trace files live.
        """
        self._dir = directory

    def path(self, run_id: str) -> Path:
        """Trace file of a run.

        Args:
            run_id: Run id (letters, digits, ``_`` and ``-`` only).

        Returns:
            The path.

        Raises:
            ValueError: If the run id could escape the directory.
        """
        if not _RUN_ID.match(run_id):
            raise ValueError(f"invalid run id {run_id!r}")
        return self._dir / f"{run_id}.jsonl"

    def append(self, event: TraceEvent) -> None:
        """Record one step.

        Args:
            event: The step.
        """
        path = self.path(event.run_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(event.model_dump_json() + "\n")

    def read(self, run_id: str) -> list[TraceEvent]:
        """Every recorded step of a run.

        Args:
            run_id: Run id.

        Returns:
            The steps in order (empty when the run has no trace).
        """
        path = self.path(run_id)
        if not path.exists():
            return []
        with path.open(encoding="utf-8") as handle:
            return [TraceEvent.model_validate_json(line) for line in handle if line.strip()]
