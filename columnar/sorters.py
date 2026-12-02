"""Sorting of scored positions: bounded in-memory, or external merge sort the
spills to temporary run files.

Both sorters hand elements to ``commit(scored)`` before emitting them.  The
commit callback revalidates the physical handle at emit time:

* a ``RowPos`` return means "keep this row, use this position" (the engine
  returns a position identical to the input, so the common path allocates
  nothing);
* a ``None`` return means "this row went stale while the query ran; skip it"
  (compaction, deletion or row rewrite happened after the scan);
* an exception (``QueryCancelled``, ``SimulatedCrash``) aborts the sort.

Only ``ScoredPos`` (handle + narrow keys) is ever buffered or spooled, so
``max_buffer_rows`` bounds memory independent of payload width.  The sorters
never materialise payload and always close/remove their run files.
"""

from __future__ import annotations

import heapq
import os
from typing import Callable, Iterator

from .errors import ColumnarConfigError, QueryCancelled
from .metrics import QueryMetrics
from .model import OrderKey, RowPos, ScoredPos, compare_scored, scored_sort_key
from .spool import RunReader, RunWriter, SpoolArea

Commit = Callable[[ScoredPos], RowPos | None]


class _HeapItem:
    """Ordering wrapper so a heap can compare records with SQL semantics."""

    __slots__ = ("record", "index", "order_keys")

    def __init__(self, record: ScoredPos, index: int, order_keys: tuple[OrderKey, ...]):
        self.record = record
        self.index = index
        self.order_keys = order_keys

    def __lt__(self, other: "_HeapItem") -> bool:
        cmp = compare_scored(self.record, other.record, self.order_keys)
        if cmp:
            return cmp < 0
        return self.index < other.index


class InMemorySorter:
    """Buffer every surviving position, sort once, emit.  No spooling."""

    def __init__(
        self,
        order_keys: list[OrderKey],
        batch_rows: int,
        max_buffer_rows: int,
        commit: Commit,
        metrics: QueryMetrics,
    ):
        if batch_rows < 1:
            raise ColumnarConfigError("batch_rows must be >= 1")
        self._order_keys = tuple(order_keys)
        self._batch_rows = batch_rows
        self._max = max_buffer_rows
        self._commit = commit
        self._metrics = metrics
        self._buffer: list[ScoredPos] = []
        self.peak_buffer_rows = 0
        self.peak_runs = 0
        self.runs_created = 0
        self._finished = False
        self._aborted = False

    def add(self, scored: ScoredPos) -> None:
        if self._finished:
            raise ColumnarConfigError("sorter already finished")
        self._buffer.append(scored)
        if len(self._buffer) > self.peak_buffer_rows:
            self.peak_buffer_rows = len(self._buffer)
        self._metrics.peak_buffer_rows = max(self._metrics.peak_buffer_rows, len(self._buffer))
        if len(self._buffer) > self._max:
            raise ColumnarConfigError(
                f"in-memory sorter holds at most {self._max} rows; "
                "use selector='external'"
            )

    def finish(self) -> Iterator[list[ScoredPos]]:
        self._finished = True
        self._buffer.sort(key=scored_sort_key(list(self._order_keys)))
        batch: list[ScoredPos] = []
        try:
            for scored in self._buffer:
                pos = self._commit(scored)
                if pos is None:
                    continue  # stale by emit time; never fetch it
                batch.append(
                    scored if pos is scored.pos else ScoredPos(pos, scored.keys)
                )
                if len(batch) >= self._batch_rows:
                    yield batch
                    batch = []
            if batch:
                yield batch
        finally:
            self._buffer.clear()

    def abort(self) -> None:
        self._aborted = True
        self._buffer.clear()


class ExternalSorter:
    """Bounded buffer, spill sorted runs to temp files, k-way merge them."""

    def __init__(
        self,
        order_keys: list[OrderKey],
        batch_rows: int,
        max_buffer_rows: int,
        commit: Commit,
        metrics: QueryMetrics,
        area: SpoolArea,
        fsync_runs: bool = False,
    ):
        if batch_rows < 1 or max_buffer_rows < 1:
            raise ColumnarConfigError("batch_rows and max_buffer_rows must be >= 1")
        self._order_keys = tuple(order_keys)
        self._batch_rows = batch_rows
        self._max = max_buffer_rows
        self._commit = commit
        self._metrics = metrics
        self._area = area
        self._fsync = fsync_runs
        self._buffer: list[ScoredPos] = []
        self._writers: list[RunWriter] = []
        self.peak_buffer_rows = 0
        self.peak_runs = 0
        self.runs_created = 0
        self._finished = False

    # ----------------------------------------------------------- ingestion

    def add(self, scored: ScoredPos) -> None:
        if self._finished:
            raise ColumnarConfigError("sorter already finished")
        self._buffer.append(scored)
        if len(self._buffer) > self.peak_buffer_rows:
            self.peak_buffer_rows = len(self._buffer)
        self._metrics.peak_buffer_rows = max(
            self._metrics.peak_buffer_rows, len(self._buffer)
        )
        if len(self._buffer) >= self._max:
            self._spill()

    def _spill(self) -> None:
        self._buffer.sort(key=scored_sort_key(list(self._order_keys)))
        writer = self._area.new_run(on_write=self._metrics.spool_write)
        for scored in self._buffer:
            writer.write(scored)
        writer.finalize(fsync=self._fsync)  # closes the file; path stays readable
        self._writers.append(writer)
        self._buffer.clear()
        self.runs_created = len(self._writers)
        self._metrics.runs_created = self.runs_created

    # ------------------------------------------------------------- draining

    def finish(self) -> Iterator[list[ScoredPos]]:
        self._finished = True
        if not self._writers:
            # Whole input fit in one buffer: a single sorted batch stream.
            self._buffer.sort(key=scored_sort_key(list(self._order_keys)))
            yield from self._emit_from_buffer()
            return
        if self._buffer:
            self._spill()
        yield from self._merge_runs()

    def _emit_from_buffer(self) -> Iterator[list[ScoredPos]]:
        batch: list[ScoredPos] = []
        try:
            for scored in self._buffer:
                pos = self._commit(scored)
                if pos is None:
                    continue  # stale by emit time; never fetch it
                batch.append(
                    scored if pos is scored.pos else ScoredPos(pos, scored.keys)
                )
                if len(batch) >= self._batch_rows:
                    yield batch
                    batch = []
            if batch:
                yield batch
        finally:
            self._buffer.clear()

    def _merge_runs(self) -> Iterator[list[ScoredPos]]:
        readers: list[RunReader] = []
        heap: list[_HeapItem] = []
        reported_bytes = 0
        reported_records = 0

        def account_reads() -> None:
            nonlocal reported_bytes, reported_records
            total_bytes = sum(reader.bytes_read for reader in readers)
            total_records = sum(reader.records_read for reader in readers)
            self._metrics.spool_bytes_read += total_bytes - reported_bytes
            self._metrics.spool_records_read += total_records - reported_records
            reported_bytes, reported_records = total_bytes, total_records

        try:
            for writer in self._writers:
                # A run that no longer matches the number of bytes we wrote was
                # truncated (disk full / crash).  Detect it before emitting a
                # single row rather than silently returning a short result.
                try:
                    size = os.path.getsize(writer.path)
                except OSError as exc:
                    raise QueryCancelled(f"spool run {writer.path} is unreadable: {exc}")
                if size != writer.bytes_written:
                    raise QueryCancelled(
                        f"spool run {writer.path} is truncated "
                        f"({size} of {writer.bytes_written} bytes)"
                    )
            for index, writer in enumerate(self._writers):
                # Runs were written at spill time; this reopens deterministically.
                reader = RunReader(writer.path, records_written=writer.records)
                readers.append(reader)
                if reader.has_more:
                    record = reader.read_next()
                    assert record is not None
                    heapq.heappush(
                        heap, _HeapItem(record, index, self._order_keys)
                    )
            self.peak_runs = len(readers)
            self._metrics.peak_runs = max(self._metrics.peak_runs, len(readers))

            batch: list[ScoredPos] = []
            while heap:
                item = heapq.heappop(heap)
                pos = self._commit(item.record)
                if pos is not None:
                    batch.append(
                        item.record
                        if pos is item.record.pos
                        else ScoredPos(pos, item.record.keys)
                    )
                if len(batch) >= self._batch_rows:
                    yield batch
                    batch = []
                following = readers[item.index].read_next()
                if following is not None:
                    heapq.heappush(
                        heap, _HeapItem(following, item.index, self._order_keys)
                    )
            if batch:
                yield batch
            # Every heap item was emitted, so all runs are at EOF now.
            for reader in readers:
                reader.read_next()
            account_reads()
            truncations = [reader.path for reader in readers if reader.truncated]
            if truncations:
                raise QueryCancelled(
                    "spool run truncated before sort finished: "
                    + ", ".join(sorted(truncations))
                )
        finally:
            account_reads()
            for reader in readers:
                reader.close()
            for writer in self._writers:
                if not writer.closed:
                    writer.abort()

    def abort(self) -> None:
        """Remove every run file this sorter created, open or closed."""
        self._aborted = True
        for writer in self._writers:
            if not writer.closed:
                writer.abort()
            else:
                try:
                    os.unlink(writer.path)
                except FileNotFoundError:
                    pass
        self._buffer.clear()
