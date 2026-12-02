"""The query engine: filter and sort on positions, page, fetch payload late.

Execution outline
-----------------
1. ``open()`` pins the store's *current* generations into a snapshot.  Every
   later read resolves against that snapshot; it never re-resolves "current".
2. Scan units (segments/chunks or caller lists) yield ``RowPos`` handles.
3. Each handle is validated *before* any of its cells are read.  Invalid or
   stale handles are dropped; this is why an arbitrary caller list that mixes
   live rows, deleted rows and handles for a recycled slot cannot read the
   wrong occupant's data.
4. Duplicates are dropped on the full handle ``(segment, generation, row,
   version)`` and counted.
5. Only filter and ORDER BY columns are read during the scan.  Survivors are
   reduced to ``ScoredPos`` = handle + narrow sort keys.
6. A sorter orders handles, either fully in memory or via external runs in a
   private temp directory.  It revalidates at commit time too, so a row
   compacted after the scan is skipped, never fetched.
7. Rows are emitted page by page.  Payload is fetched only for the current
   page, using either batched column reads (``sorted_batch``) or point
   lookups (``lookup``), after a final per-page revalidation.
8. ``close()`` (also run on cancellation, faults and ``SimulatedCrash``)
   releases the snapshot pin, closes run readers and removes spool files.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Any, Iterator, Sequence

from .errors import (
    ColumnarConfigError,
    InvalidPositionError,
    QueryCancelled,
    StalePositionError,
)
from .faults import FaultPlan, SimulatedCrash
from .fetch import LateFetcher
from .metrics import QueryMetrics, timer
from .model import OrderKey, RowPos, ScoredPos
from .predicate import And
from .schema import Schema
from .sources import ListSource, PhysicalSource
from .sorters import ExternalSorter, InMemorySorter
from .spool import SpoolArea
from .storage import ColumnStore

FETCH_SCHEMES = ("sorted_batch", "lookup")
SELECTORS = ("auto", "in_memory", "external")


@dataclass(frozen=True)
class Page:
    """One materialised page; rows are dicts keyed by column plus ``_pos``."""

    number: int
    rows: list[dict[str, Any]]

    def __len__(self) -> int:
        return len(self.rows)


class Query:
    """A declarative query definition.  A definition has no state; each
    ``open()`` is an independent execution over a fresh snapshot and may use a
    different snapshot generation than the previous one."""

    def __init__(
        self,
        schema: Schema,
        source: PhysicalSource | ListSource,
        filters: And | None = None,
        order_by: Sequence[OrderKey] = (),
        requested_columns: Sequence[str] = (),
        *,
        page_rows: int = 64,
        max_buffer_rows: int = 10_000,
        selector: str = "auto",
        fetch: str = "sorted_batch",
        chunks: int = 8,
        spool_dir: str | None = None,
        fsync_runs: bool = False,
        label: str = "",
    ):
        if page_rows < 1:
            raise ColumnarConfigError("page_rows must be >= 1")
        if max_buffer_rows < 1:
            raise ColumnarConfigError("max_buffer_rows must be >= 1")
        if selector not in SELECTORS:
            raise ColumnarConfigError(f"selector must be one of {SELECTORS}")
        if fetch not in FETCH_SCHEMES:
            raise ColumnarConfigError(f"fetch must be one of {FETCH_SCHEMES}")
        if chunks < 1:
            raise ColumnarConfigError("chunks must be >= 1")

        self.schema = schema
        self.source = source
        self.filters = filters or And()
        self.order_by = tuple(order_by)
        self.requested_columns = tuple(dict.fromkeys(requested_columns))
        self.page_rows = page_rows
        self.max_buffer_rows = max_buffer_rows
        self.selector = selector
        self.fetch = fetch
        self.chunks = chunks
        self.spool_dir = spool_dir
        self.fsync_runs = fsync_runs
        self.label = label

        self.filters.validate(schema)
        for key in self.order_by:
            schema.require_narrow(key.column, "ORDER BY")
        for name in self.requested_columns:
            schema.require_payload(name)
        if not self.requested_columns:
            # Default payload set is every payload column in the schema.
            self.requested_columns = schema.payload_columns
        if not self.requested_columns:
            raise ColumnarConfigError("query has no payload columns to fetch late")

    # ------------------------------------------------------------------ open

    def open(self, faults: FaultPlan | None = None) -> "QuerySession":
        snapshot = self.source.store.snapshot(label=self.label)
        return QuerySession(self, snapshot, faults or FaultPlan())

    def run(self, faults: FaultPlan | None = None) -> "QuerySession":
        return self.open(faults)

    # --------------------------------------------------------------- explain

    def explain(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "scan": self.source.kind,
            "chunks": self.chunks,
            "filter_columns": sorted(self.filters.columns()),
            "order_columns": [key.column for key in self.order_by],
            "payload_columns": list(self.requested_columns),
            "selector": self.selector,
            "fetch": self.fetch,
            "page_rows": self.page_rows,
            "max_buffer_rows": self.max_buffer_rows,
            "spool_dir": self.spool_dir,
        }


class QuerySession:
    """One execution: iterator over pages, plus cleanup and metrics."""

    def __init__(self, query: Query, snapshot, faults: FaultPlan):
        self.query = query
        self.snapshot = snapshot
        self.faults = faults
        self.store: ColumnStore = query.source.store
        self.schema: Schema = query.schema
        self.metrics = QueryMetrics(
            label=query.label,
            selector="in_memory" if query.selector == "in_memory" else "external",
            late_fetch=query.fetch,
            page_rows=query.page_rows,
            chunk_rows=0,
            payload_columns=tuple(query.requested_columns),
        )
        self.spool = SpoolArea(query.spool_dir)
        self._sorter = None
        self._fetcher: LateFetcher | None = None
        self._gen: Iterator[Page] | None = None
        self._page_number = 0
        self._closed = False
        self._released = False
        self._cancel_requested = False
        self._seen: set[tuple[int, int, int, int]] = set()
        self.exhausted = False
        self.cancelled = False
        self.error: BaseException | None = None
        self.release_report: dict[str, Any] = {}

    # -------------------------------------------------------------- lifecycle

    def _resolve_selector(self) -> str:
        if self.query.selector != "auto":
            return self.query.selector
        # Auto: use the in-memory path only when *every* row of every pinned
        # segment fits; otherwise spill.  This is an upper bound on positions
        # seen, so the buffer can never overflow.
        estimate = sum(self.store.nrows_for(self.snapshot, seg) for seg in self.snapshot.segment_ids())
        return "in_memory" if estimate <= self.query.max_buffer_rows else "external"

    def _make_sorter(self):
        order_keys = list(self.query.order_by)

        def commit(scored: ScoredPos) -> RowPos | None:
            if self._cancel_requested:
                raise QueryCancelled("query cancelled by caller")
            self.faults.fire("materialise", self.metrics.rows_selected)
            try:
                self.store.check_position(self.snapshot, scored.pos)
            except (StalePositionError, InvalidPositionError):
                self.metrics.stale_positions += 1
                return None
            return scored.pos

        if self._resolve_selector() == "in_memory":
            return InMemorySorter(
                order_keys=order_keys,
                batch_rows=self.query.page_rows,
                max_buffer_rows=self.query.max_buffer_rows,
                commit=commit,
                metrics=self.metrics,
            )
        return ExternalSorter(
            order_keys=order_keys,
            batch_rows=self.query.page_rows,
            max_buffer_rows=self.query.max_buffer_rows,
            commit=commit,
            metrics=self.metrics,
            area=self.spool,
            fsync_runs=self.query.fsync_runs,
        )

    def __iter__(self) -> "QuerySession":
        return self

    def __next__(self) -> Page:
        if self._gen is None:
            if self._closed:
                raise StopIteration
            self._gen = self._produce()
        try:
            return next(self._gen)
        except StopIteration:
            self.exhausted = True
            raise
        except BaseException as exc:
            self.error = exc
            if isinstance(exc, (QueryCancelled, SimulatedCrash)):
                self.cancelled = True
            raise

    def pages(self) -> Iterator[Page]:
        return iter(self)

    def cancel(self) -> None:
        """Request cancellation; takes effect at the next scan/revalidation."""
        self._cancel_requested = True

    def close(self) -> None:
        """Stop the query if running and release every handle exactly once."""
        if self._closed:
            return
        self._closed = True
        if self._sorter is not None and hasattr(self._sorter, "abort"):
            with contextlib.suppress(Exception):
                self._sorter.abort()
        if self._gen is not None:
            with contextlib.suppress(BaseException):
                self._gen.close()
        self._cleanup()

    def _cleanup(self) -> None:
        if self._released:
            return
        self._released = True
        self.release_report = {
            "spool_files_before": self.spool.file_count(),
            "snapshot_open_before": not self.snapshot.closed,
            "pins_before": len(self.store.pinned_generations()),
        }
        self.spool.cleanup()
        if not self.snapshot.closed:
            self.snapshot.close()
        self.release_report.update(
            {
                "snapshot_closed": self.snapshot.closed,
                "spool_files_after": self.spool.file_count(),
                "spool_dir_removed": self.spool.removed,
                "pins_after": len(self.store.pinned_generations()),
            }
        )

    def __enter__(self) -> "QuerySession":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @property
    def released(self) -> bool:
        return self._released and self.snapshot.closed and self.spool.removed

    @property
    def spool_files(self) -> list[str]:
        return self.spool.files()

    # ------------------------------------------------------------- execution

    def _produce(self) -> Iterator[Page]:
        try:
            with timer(self.metrics, "scan_seconds"):
                self._scan()
            yield from self._emit()
            self.faults.fire("query_end", self.metrics.rows_emitted)
        except (QueryCancelled, SimulatedCrash):
            self.cancelled = True
            raise
        finally:
            if self._sorter is not None and hasattr(self._sorter, "abort"):
                with contextlib.suppress(Exception):
                    self._sorter.abort()
            self._cleanup()

    # ------------------------------------------------------------------ scan

    def _needed_columns(self) -> list[str]:
        columns = set(self.query.filters.columns())
        columns.update(key.column for key in self.query.order_by)
        return sorted(columns)

    def _scan(self) -> None:
        self._sorter = self._make_sorter()
        self.metrics.selector = self._resolve_selector()
        self.faults.fire("scan_start", 0)
        needed = self._needed_columns()
        bump = self.metrics.narrow
        self._dedupe = self.query.source.kind == "list"
        for unit in self.query.source.enumerate_units(
            self.snapshot, self.query.chunks
        ):
            if self._cancel_requested:
                raise QueryCancelled("query cancelled before scan unit")
            self.faults.fire("scan_unit", self.metrics.positions_seen)
            self.metrics.add_seen(len(unit))
            self.metrics.chunk_rows = max(self.metrics.chunk_rows, len(unit))
            for pos in unit:
                if self._cancel_requested:
                    raise QueryCancelled("query cancelled during scan")
                try:
                    # Validate the handle before touching any column: a stale
                    # handle must never read the recycled row's cells.
                    self.store.check_position(self.snapshot, pos)
                    version = self.store.position_version(
                        self.snapshot, pos.segment_id, pos.row
                    )
                    values = {
                        column: self.store.read_cell(self.snapshot, pos, column, bump)
                        for column in needed
                    }
                except StalePositionError:
                    self.metrics.stale_positions += 1
                    continue
                except InvalidPositionError:
                    self.metrics.invalid_positions += 1
                    continue
                if self._dedupe:
                    # Physical scans enumerate each row once; only caller
                    # lists can repeat a handle, so the set is skipped there.
                    key = (pos.segment_id, pos.generation, pos.row, version)
                    if key in self._seen:
                        self.metrics.add_duplicate()
                        continue
                    self._seen.add(key)
                if not self.query.filters.test(values.__getitem__):
                    continue
                keys = tuple(values[key.column] for key in self.query.order_by)
                self._sorter.add(ScoredPos(pos, keys))
                self.metrics.rows_selected += 1
                self.faults.fire("sort_add", self.metrics.rows_selected)
        self.faults.fire("scan_finish", self.metrics.positions_seen)

    # ------------------------------------------------------------------ emit

    def _emit(self) -> Iterator[Page]:
        assert self._sorter is not None
        self._fetcher = LateFetcher(
            self.store,
            self.snapshot,
            self.schema,
            self.metrics,
            self._validate,
            columns=self.query.requested_columns,
        )
        self.faults.fire("sort_start", self.metrics.rows_selected)
        batches = self._sorter.finish()
        while True:
            # Time only the work between page boundaries: everything inside
            # ``next`` is sorting/merging, never payload I/O.
            with timer(self.metrics, "sort_seconds"):
                try:
                    batch = next(batches)
                except StopIteration:
                    break
            if self._cancel_requested:
                raise QueryCancelled("query cancelled before page")
            if not batch:
                continue
            self.faults.fire("fetch_page", self.metrics.rows_emitted)
            if self.query.fetch == "lookup":
                materialised = self._fetcher.fetch_page_lookup(batch)
            else:
                materialised = self._fetcher.fetch_page_batch(batch)
            rows = []
            for scored, extra in materialised:
                row: dict[str, Any] = {
                    "_pos": (
                        scored.pos.segment_id,
                        scored.pos.generation,
                        scored.pos.row,
                        scored.pos.version,
                    )
                }
                row.update(extra)
                rows.append(row)
            if not rows:
                continue
            self._page_number += 1
            self.metrics.rows_emitted += len(rows)
            self.faults.fire("page", self.metrics.rows_emitted)
            yield Page(self._page_number, rows)

    def _validate(self, pos: RowPos) -> None:
        if not self.snapshot.contains_segment(pos.segment_id):
            raise StalePositionError(f"segment {pos.segment_id} is not pinned")
        self.store.check_position(self.snapshot, pos)

    # ------------------------------------------------------------------ misc

    def read_metrics(self):
        return self.metrics.read_metrics()

    def explain(self) -> dict[str, Any]:
        data = self.query.explain()
        data.update(
            {
                "snapshot": repr(self.snapshot),
                "spool_dir": self.spool.dir,
                "released": self.released,
            }
        )
        return data
