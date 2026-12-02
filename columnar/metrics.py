"""Query metrics, including the random-read accounting used to compare the
two late-materialisation schemes.

``late_fetch_ops`` is a modeled I/O round-trip count, not wall-clock I/O:

* ``sorted_batch``: one batch read per payload column per emitted page, then
  row order is restored in memory.  Access inside a page is scattered (the
  page is ordered by the query's sort keys, not by physical position), hence
  one seek per column batch.
* ``lookup``: one point lookup per surviving row, columns fetched in lookup
  order.

Both schemes touch exactly the same payload cells; only the access pattern
differs, so the comparison is meaningful even though cells read are equal.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class ReadMetrics:
    """Immutable snapshot for comparing selector/scheme combinations."""

    label: str
    selector: str
    late_fetch: str
    rows_selected: int
    rows_materialised: int
    payload_columns: tuple[str, ...]
    payload_cells: int
    late_fetch_ops: int
    narrow_cells: int
    spool_bytes_written: int
    spool_bytes_read: int
    spool_records_written: int
    spool_records_read: int
    runs_created: int
    peak_buffer_rows: int
    peak_runs: int
    scan_seconds: float
    sort_seconds: float
    fetch_seconds: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class QueryMetrics:
    label: str = ""
    selector: str = ""
    late_fetch: str = ""
    page_rows: int = 0
    chunk_rows: int = 0
    payload_columns: tuple[str, ...] = ()

    positions_seen: int = 0
    duplicates_dropped: int = 0
    stale_positions: int = 0
    invalid_positions: int = 0
    rows_selected: int = 0
    rows_emitted: int = 0

    narrow_cells: dict[str, int] = field(default_factory=dict)
    payload_cells: dict[str, int] = field(default_factory=dict)

    late_fetch_rows: int = 0
    late_fetch_ops: int = 0

    spool_bytes_written: int = 0
    spool_bytes_read: int = 0
    spool_records_written: int = 0
    spool_records_read: int = 0
    runs_created: int = 0
    peak_buffer_rows: int = 0
    peak_runs: int = 0

    scan_seconds: float = 0.0
    sort_seconds: float = 0.0
    fetch_seconds: float = 0.0

    # ------------------------------------------------------------- counters

    def add_seen(self, n: int = 1) -> None:
        self.positions_seen += n

    def add_duplicate(self, n: int = 1) -> None:
        self.duplicates_dropped += n

    def narrow(self, column: str, cells: int) -> None:
        self.narrow_cells[column] = self.narrow_cells.get(column, 0) + cells

    def payload(self, column: str, cells: int) -> None:
        self.payload_cells[column] = self.payload_cells.get(column, 0) + cells

    def spool_write(self, nbytes: int) -> None:
        self.spool_bytes_written += nbytes
        self.spool_records_written += 1

    def spool_read(self, nbytes: int, records: int) -> None:
        self.spool_bytes_read += nbytes
        self.spool_records_read += records

    # ---------------------------------------------------------------- views

    @property
    def narrow_cells_total(self) -> int:
        return sum(self.narrow_cells.values())

    @property
    def payload_cells_total(self) -> int:
        return sum(self.payload_cells.values())

    def read_metrics(self) -> ReadMetrics:
        return ReadMetrics(
            label=self.label,
            selector=self.selector,
            late_fetch=self.late_fetch,
            rows_selected=self.rows_selected,
            rows_materialised=self.late_fetch_rows,
            payload_columns=self.payload_columns,
            payload_cells=self.payload_cells_total,
            late_fetch_ops=self.late_fetch_ops,
            narrow_cells=self.narrow_cells_total,
            spool_bytes_written=self.spool_bytes_written,
            spool_bytes_read=self.spool_bytes_read,
            spool_records_written=self.spool_records_written,
            spool_records_read=self.spool_records_read,
            runs_created=self.runs_created,
            peak_buffer_rows=self.peak_buffer_rows,
            peak_runs=self.peak_runs,
            scan_seconds=round(self.scan_seconds, 6),
            sort_seconds=round(self.sort_seconds, 6),
            fetch_seconds=round(self.fetch_seconds, 6),
        )

    def as_dict(self) -> dict[str, Any]:
        data = {
            "label": self.label,
            "selector": self.selector,
            "late_fetch": self.late_fetch,
            "page_rows": self.page_rows,
            "chunk_rows": self.chunk_rows,
            "positions_seen": self.positions_seen,
            "duplicates_dropped": self.duplicates_dropped,
            "stale_positions": self.stale_positions,
            "invalid_positions": self.invalid_positions,
            "rows_selected": self.rows_selected,
            "rows_emitted": self.rows_emitted,
            "narrow_cells": dict(self.narrow_cells),
            "payload_cells": dict(self.payload_cells),
            "late_fetch_rows": self.late_fetch_rows,
            "late_fetch_ops": self.late_fetch_ops,
            "spool_bytes_written": self.spool_bytes_written,
            "spool_bytes_read": self.spool_bytes_read,
            "spool_records_written": self.spool_records_written,
            "spool_records_read": self.spool_records_read,
            "runs_created": self.runs_created,
            "peak_buffer_rows": self.peak_buffer_rows,
            "peak_runs": self.peak_runs,
            "scan_seconds": round(self.scan_seconds, 6),
            "sort_seconds": round(self.sort_seconds, 6),
            "fetch_seconds": round(self.fetch_seconds, 6),
        }
        return data


class timer:
    """Accumulate elapsed time into ``metrics.<attribute>``."""

    def __init__(self, metrics: QueryMetrics, attribute: str):
        self._metrics = metrics
        self._attribute = attribute
        self._start = 0.0

    def __enter__(self) -> "timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc: object) -> None:
        setattr(
            self._metrics,
            self._attribute,
            getattr(self._metrics, self._attribute) + (time.perf_counter() - self._start),
        )
