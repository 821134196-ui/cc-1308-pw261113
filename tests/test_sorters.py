"""Sorters: in-memory vs external merge sort over scored positions."""

from __future__ import annotations

import os
import unittest

from columnar import ColumnarConfigError, OrderKey, RowPos, ScoredPos, desc
from columnar.metrics import QueryMetrics
from columnar.model import scored_sort_key
from columnar.sorters import ExternalSorter, InMemorySorter
from columnar.spool import SpoolArea


def scored(row: int, *keys) -> ScoredPos:
    return ScoredPos(RowPos(0, 1, row, 0), tuple(keys))


def make_metrics() -> QueryMetrics:
    return QueryMetrics()


def commit_all(item: ScoredPos):
    return item.pos


def drain(sorter) -> list[ScoredPos]:
    return [item for batch in sorter.finish() for item in batch]


def expected_order(items: list[ScoredPos], keys: list[OrderKey]) -> list[ScoredPos]:
    return sorted(items, key=scored_sort_key(keys))


class InMemorySorterTestCase(unittest.TestCase):
    def test_sorts_by_keys_then_position(self):
        items = [scored(1, 5), scored(2, 1), scored(3, 5), scored(0, 9)]
        sorter = InMemorySorter([OrderKey("k")], batch_rows=2, max_buffer_rows=10, commit=commit_all, metrics=make_metrics())
        for item in items:
            sorter.add(item)
        self.assertEqual(drain(sorter), expected_order(items, [OrderKey("k")]))
        self.assertEqual(sorter.runs_created, 0)

    def test_batches_respect_page_size(self):
        items = [scored(i, i) for i in range(10)]
        sorter = InMemorySorter([OrderKey("k")], batch_rows=3, max_buffer_rows=20, commit=commit_all, metrics=make_metrics())
        for item in items:
            sorter.add(item)
        sizes = [len(batch) for batch in sorter.finish()]
        self.assertEqual(sizes, [3, 3, 3, 1])

    def test_overflow_raises_without_spill_path(self):
        sorter = InMemorySorter([OrderKey("k")], batch_rows=1, max_buffer_rows=2, commit=commit_all, metrics=make_metrics())
        sorter.add(scored(0, 0))
        sorter.add(scored(1, 0))
        with self.assertRaises(ColumnarConfigError):
            sorter.add(scored(2, 0))

    def test_commit_returning_none_skips_only_that_row(self):
        items = [scored(i, i) for i in range(6)]
        dropped = {1, 4}

        def commit(item):
            if item.pos.row in dropped:
                return None  # row went stale while the query ran
            return item.pos

        sorter = InMemorySorter([OrderKey("k")], batch_rows=2, max_buffer_rows=10, commit=commit, metrics=make_metrics())
        for item in items:
            sorter.add(item)
        emitted = [entry for batch in sorter.finish() for entry in batch]
        self.assertEqual([entry.pos.row for entry in emitted], [0, 2, 3, 5])

    def test_commit_raising_stops_emission(self):
        items = [scored(i, i) for i in range(6)]

        def commit(item):
            if item.pos.row == 2:
                raise RuntimeError("cancelled")
            return item.pos

        sorter = InMemorySorter([OrderKey("k")], batch_rows=1, max_buffer_rows=10, commit=commit, metrics=make_metrics())
        for item in items:
            sorter.add(item)
        with self.assertRaises(RuntimeError):
            list(sorter.finish())

    def test_duplicate_sort_keys_are_stable_by_position(self):
        items = [scored(5, 1), scored(1, 1), scored(3, 1)]
        sorter = InMemorySorter([OrderKey("k")], batch_rows=10, max_buffer_rows=10, commit=commit_all, metrics=make_metrics())
        for item in items:
            sorter.add(item)
        rows = [entry.pos.row for batch in sorter.finish() for entry in batch]
        self.assertEqual(rows, [1, 3, 5])


class ExternalSorterTestCase(unittest.TestCase):
    def setUp(self):
        self.area = SpoolArea()

    def tearDown(self):
        self.area.cleanup()

    def build(self, items, max_buffer_rows=3, batch_rows=2, metrics=None):
        sorter = ExternalSorter(
            [OrderKey("k"), desc("second")],
            batch_rows=batch_rows,
            max_buffer_rows=max_buffer_rows,
            commit=commit_all,
            metrics=metrics or make_metrics(),
            area=self.area,
        )
        for item in items:
            sorter.add(item)
        return sorter

    def test_multi_run_merge(self):
        items = [scored(i, (i * 7) % 11, i % 3) for i in range(25)]
        keys = [OrderKey("k"), desc("second")]
        sorter = self.build(items, max_buffer_rows=4)
        result = drain(sorter)
        self.assertGreater(sorter.runs_created, 1)
        self.assertEqual(result, expected_order(items, keys))
        self.assertEqual(self.area.file_count(), sorter.runs_created)

    def test_single_run_and_no_spill(self):
        items = [scored(i, i) for i in range(2)]
        sorter = self.build(items, max_buffer_rows=10)
        self.assertEqual(sorter.runs_created, 0)
        self.assertEqual(drain(sorter), expected_order(items, [OrderKey("k"), desc("second")]))

    def test_metrics_account_all_spool_bytes(self):
        metrics = make_metrics()
        items = [scored(i, i) for i in range(20)]
        sorter = self.build(items, max_buffer_rows=3, metrics=metrics)
        result = drain(sorter)
        self.assertEqual(len(result), 20)
        self.assertGreater(metrics.spool_bytes_written, 0)
        self.assertEqual(metrics.spool_bytes_written, metrics.spool_bytes_read)
        self.assertEqual(metrics.spool_records_written, metrics.spool_records_read)
        self.assertEqual(metrics.spool_records_written, 20)

    def test_truncated_run_fails_loudly(self):
        items = [scored(i, i) for i in range(10)]
        sorter = self.build(items, max_buffer_rows=3)
        # Truncate the first run after it was written.
        first = sorter._writers[0].path
        os.truncate(first, os.path.getsize(first) - 4)
        with self.assertRaises(Exception) as ctx:
            drain(sorter)
        self.assertIn("truncated", str(ctx.exception))
        # Failure still closes every handle.
        for writer in sorter._writers:
            self.assertTrue(writer.closed)

    def test_abort_removes_open_runs(self):
        items = [scored(i, i) for i in range(5)]
        sorter = self.build(items, max_buffer_rows=2)
        self.assertGreater(sorter.runs_created, 0)
        sorter.abort()
        self.assertEqual(self.area.file_count(), 0)

    def test_missing_run_fails_loudly(self):
        items = [scored(i, i) for i in range(10)]
        sorter = self.build(items, max_buffer_rows=3)
        os.unlink(sorter._writers[0].path)
        with self.assertRaises(Exception):
            drain(sorter)


if __name__ == "__main__":
    unittest.main()
