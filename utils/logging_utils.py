"""Structured CSV logging utilities for training and evaluation runs."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Mapping, Sequence


class CSVLogger:
    """Append-friendly structured CSV logger with consistent headers."""

    def __init__(self, path: str | Path, fieldnames: Sequence[str] | None = None) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fieldnames: list[str] | None = list(fieldnames) if fieldnames is not None else None
        self._header_written = self.path.exists() and self.path.stat().st_size > 0

        if self._header_written and self.fieldnames is None:
            with self.path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.reader(handle)
                first_row = next(reader, None)
                if first_row:
                    self.fieldnames = list(first_row)

    def log(self, row: Mapping[str, Any]) -> None:
        """Write a single structured record to the CSV file."""
        if self.fieldnames is None:
            self.fieldnames = list(row.keys())

        write_header = not self._header_written
        mode = "w" if write_header else "a"
        with self.path.open(mode, encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.fieldnames, extrasaction="ignore")
            if write_header:
                writer.writeheader()
                self._header_written = True
            writer.writerow({k: row.get(k, "") for k in self.fieldnames})

    def log_many(self, rows: Sequence[Mapping[str, Any]]) -> None:
        """Write multiple records in a single file open."""
        if not rows:
            return
        if self.fieldnames is None:
            self.fieldnames = list(rows[0].keys())

        write_header = not self._header_written
        mode = "w" if write_header else "a"
        with self.path.open(mode, encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.fieldnames, extrasaction="ignore")
            if write_header:
                writer.writeheader()
                self._header_written = True
            for row in rows:
                writer.writerow({k: row.get(k, "") for k in self.fieldnames})
