"""Late materialisation: fetch "big" payload columns only after paging.

Two schemes share all handle validation, so they return identical rows; only
the access pattern differs:

``sorted_batch``
    Each emitted page is materialised as one batch read per payload column and
    row order is restored afterwards.  Random-read model: one batch op per
    payload column per page.

``lookup``
    Payload is fetched row by row in lookup (query) order, columns in lookup
    order.  Random-read model: one point lookup per surviving row.

Neither scheme keeps more than one page of payload alive, and both revalidate
every handle immediately before reading a cell.  A handle that became stale
between sorting and paging is skipped (never fetched) and counted.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

from .errors import ColumnarConfigError, InvalidPositionError, StalePositionError
from .metrics import QueryMetrics, timer
from .model import RowPos, ScoredPos
from .schema import Schema
from .storage import ColumnStore, Snapshot

Validate = Callable[[RowPos], None]


class LateFetcher:
    """Payload access for both schemes.  Deliberately has no payload cache."""

    def __init__(
        self,
        store: ColumnStore,
        snapshot: Snapshot,
        schema: Schema,
        metrics: QueryMetrics,
        validate: Validate,
        columns: Sequence[str],
    ):
        self._store = store
        self._snapshot = snapshot
        self._schema = schema
        self._metrics = metrics
        self._validate = validate
        payload = tuple(columns)
        if not payload:
            raise ColumnarConfigError("late materialisation needs payload columns")
        for name in payload:
            schema.require_payload(name)
        self._payload = payload

    def _bump(self, column: str):
        return lambda name, cells: self._metrics.payload(name, cells)

    def _live(self, batch: list[ScoredPos]) -> list[ScoredPos]:
        """Revalidate a whole page; drop (never fetch) stale handles."""
        live: list[ScoredPos] = []
        for scored in batch:
            try:
                self._validate(scored.pos)
            except (StalePositionError, InvalidPositionError):
                self._metrics.stale_positions += 1
                continue
            live.append(scored)
        return live

    def fetch_page_batch(
        self, batch: list[ScoredPos]
    ) -> list[tuple[ScoredPos, dict[str, Any]]]:
        """``sorted_batch``: column-at-a-time batch reads, restore row order."""
        live = self._live(batch)
        if not live:
            return []
        rows: list[dict[str, Any]] = [{} for _ in live]
        with timer(self._metrics, "fetch_seconds"):
            for column in self._payload:
                publish = self._bump(column)
                # Read a whole column for the page, then scatter back into
                # query order; this is the "unordered batch, restore order"
                # half of the scheme.
                for index, scored in enumerate(live):
                    rows[index][column] = self._store.read_cell(
                        self._snapshot, scored.pos, column, publish
                    )
        self._metrics.late_fetch_rows += len(live)
        # One random batch read per payload column for this page.
        self._metrics.late_fetch_ops += len(self._payload)
        return list(zip(live, rows))

    def fetch_page_lookup(
        self, batch: list[ScoredPos]
    ) -> list[tuple[ScoredPos, dict[str, Any]]]:
        """``lookup``: row-at-a-time point lookups, columns in lookup order."""
        live = self._live(batch)
        if not live:
            return []
        out: list[tuple[ScoredPos, dict[str, Any]]] = []
        with timer(self._metrics, "fetch_seconds"):
            for scored in live:
                row: dict[str, Any] = {}
                for column in self._payload:
                    row[column] = self._store.read_cell(
                        self._snapshot, scored.pos, column, self._bump(column)
                    )
                out.append((scored, row))
        self._metrics.late_fetch_rows += len(live)
        # One point lookup per surviving row, fetching all columns for it.
        self._metrics.late_fetch_ops += len(live)
        return out
