"""End-to-end query behaviour: paging, duplicates/NULLs, snapshot lifetime,
cancellation, temp-file cleanup, late-fetch comparison."""

from __future__ import annotations

import os
import unittest

from columnar import (
    ColumnStore,
    FaultPlan,
    ListSource,
    PhysicalSource,
    Query,
    QueryCancelled,
    RowPos,
    Schema,
    SimulatedCrash,
    StalePositionError,
    asc,
    desc,
    eq,
    gt,
    is_not_null,
    ne,
)
from columnar.predicate import And, combine
from tests.helpers import PAYLOAD, CellRecorder, Fixture, build_fixture, oracle


def score_not_null(row):
    return row["score"] is not None


def make_query(fixture: Fixture, **overrides) -> Query:
    options = dict(
        page_rows=7,
        selector="external",
        max_buffer_rows=5,
        fetch="sorted_batch",
        chunks=3,
        spool_dir=None,
    )
    options.update(overrides)
    source = options.pop("source", None) or PhysicalSource(fixture.store)
    return Query(
        fixture.schema,
        source,
        filters=options.pop("filters", And()),
        order_by=options.pop("order_by", ()),
        requested_columns=options.pop("requested_columns", PAYLOAD),
        **options,
    )


def run_query(query: Query) -> list[dict]:
    with query.open() as session:
        return [row for page in session for row in page.rows]


class QueryExactnessTestCase(unittest.TestCase):
    """Row-for-row comparison against a brute-force oracle across schemes."""

    @classmethod
    def setUpClass(cls):
        cls.fixture = build_fixture(n_segments=5, rows_per_segment=17, seed=11)

    def test_all_scheme_combinations_match_oracle(self):
        order_by = [desc("score", nulls="last"), asc("grp"), asc("id")]
        expected = oracle(
            self.fixture,
            predicate=score_not_null,
            order_by=order_by,
        )
        filters = combine(is_not_null("score"))
        for selector, buffer_rows in (("external", 4), ("in_memory", 500), ("auto", 6)):
            for fetch in ("sorted_batch", "lookup"):
                with self.subTest(selector=selector, fetch=fetch):
                    rows = run_query(
                        make_query(
                            self.fixture,
                            filters=filters,
                            order_by=order_by,
                            selector=selector,
                            max_buffer_rows=buffer_rows,
                            fetch=fetch,
                            page_rows=9,
                        )
                    )
                    self.assertEqual(rows, expected)

    def test_filters_reference_only_narrow_columns(self):
        order_by = [asc("score")]
        filters = combine(gt("score", 10), eq("grp", "b"))
        expected = oracle(
            self.fixture,
            predicate=lambda row: row["score"] is not None and row["score"] > 10 and row["grp"] == "b",
            order_by=order_by,
        )
        rows = run_query(make_query(self.fixture, filters=filters, order_by=order_by))
        self.assertEqual(rows, expected)

    def test_null_ordering_matches_sql(self):
        for order_by in (
            [asc("score", nulls="first"), asc("id")],
            [desc("score", nulls="last"), asc("id")],
            [desc("score", nulls="first"), asc("id")],
        ):
            with self.subTest(order_by=order_by):
                expected = oracle(self.fixture, predicate=None, order_by=order_by)
                rows = run_query(make_query(self.fixture, order_by=order_by, page_rows=5))
                self.assertEqual(rows, expected)

    def test_no_order_by_is_deterministic(self):
        rows_a = run_query(make_query(self.fixture))
        rows_b = run_query(make_query(self.fixture))
        self.assertEqual(rows_a, rows_b)
        self.assertEqual([r["_pos"] for r in rows_a], sorted(r["_pos"] for r in rows_a))


class PagingTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = build_fixture(n_segments=2, rows_per_segment=10, seed=3)

    def test_page_size_and_offsets(self):
        order_by = [asc("id")]
        for page_rows in (1, 3, 7, 20):
            with self.subTest(page_rows=page_rows):
                query = make_query(self.fixture, order_by=order_by, page_rows=page_rows)
                pages = []
                with query.open() as session:
                    for page in session:
                        pages.append(page)
                self.assertTrue(all(len(p) <= page_rows for p in pages))
                self.assertEqual(sum(len(p) for p in pages), 20)
                self.assertEqual([p.number for p in pages], list(range(1, len(pages) + 1)))
                rows = [row for page in pages for row in page.rows]
                # ORDER BY id must hold across page boundaries.
                ids = [
                    self.fixture.narrow_by_pos[(row["_pos"][0], row["_pos"][2])]["id"]
                    for row in rows
                ]
                self.assertEqual(ids, sorted(ids))

    def test_early_stop_mid_iteration_still_cleans_up(self):
        query = make_query(
            self.fixture,
            order_by=[asc("id")],
            page_rows=2,
            spool_dir=None,
        )
        with query.open() as session:
            first = next(iter(session))
            self.assertEqual(len(first), 2)
        self.assertTrue(session.released)
        self.assertEqual(session.release_report["spool_files_after"], 0)
        self.assertTrue(session.release_report["spool_dir_removed"])
        self.assertEqual(session.release_report["pins_after"], 0)

    def test_exhaustion_reports_released(self):
        query = make_query(self.fixture, order_by=[asc("id")])
        session = query.open()
        list(session)
        self.assertTrue(session.exhausted)
        self.assertTrue(session.released)
        self.assertFalse(session.snapshot.closed is False)
        # Iterating after exhaustion yields nothing further.
        self.assertEqual(list(session), [])

    def test_empty_result_has_no_pages(self):
        query = make_query(self.fixture, filters=combine(gt("score", 10_000)))
        with query.open() as session:
            self.assertEqual(list(session), [])
        self.assertEqual(session.metrics.rows_selected, 0)
        self.assertTrue(session.released)


class InputMessinessTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = build_fixture(n_segments=3, rows_per_segment=8, seed=5)

    def test_duplicates_none_and_unsorted_list(self):
        gen = self.fixture.store.current_generation(self.fixture.segments[0])
        positions = [
            RowPos(self.fixture.segments[0], gen, 3, 0),
            None,
            RowPos(self.fixture.segments[0], gen, 1, 0),
            RowPos(self.fixture.segments[0], gen, 3, 0),
            RowPos(self.fixture.segments[0], gen, 1, 0),
            None,
        ]
        source = ListSource(self.fixture.store, positions)
        query = make_query(self.fixture, source=source, order_by=[asc("id")])
        with query.open() as session:
            rows = [row for page in session for row in page.rows]
            metrics = session.metrics
        self.assertEqual(len(rows), 2)
        self.assertEqual(metrics.duplicates_dropped, 2)
        self.assertEqual(metrics.positions_seen, 4)
        self.assertEqual([r["_pos"][2] for r in rows], [1, 3])

    def test_duplicates_with_different_versions_are_distinct(self):
        seg = self.fixture.segments[0]
        gen = self.fixture.store.current_generation(seg)
        self.fixture.store.update(seg, 2, {"score": 123})
        fresh_version = self.fixture.store.position_version(
            self.fixture.store.snapshot(), seg, 2
        )
        source = ListSource(
            self.fixture.store,
            [RowPos(seg, gen, 2, 0), RowPos(seg, gen, 2, fresh_version)],
        )
        query = make_query(self.fixture, source=source, selector="in_memory", max_buffer_rows=50)
        with query.open() as session:
            rows = [row for page in session for row in page.rows]
        # The stale version cannot be read; only the current handle survives.
        self.assertEqual(len(rows), 1)
        self.assertEqual(session.metrics.stale_positions, 1)

    def test_list_source_spanning_queries_can_change_snapshot(self):
        # Between two runs the store compacts/drops; the second run pins the
        # new generation and the old positions are rejected.
        store = self.fixture.store
        seg = self.fixture.segments[1]
        before_gen = store.current_generation(seg)
        old_positions = [RowPos(seg, before_gen, row, 0) for row in range(3)]
        source = ListSource(store, old_positions)
        # First run reads them fine.
        first = make_query(self.fixture, source=source, selector="in_memory", max_buffer_rows=50)
        with first.open() as session:
            self.assertEqual(len([r for p in session for r in p.rows]), 3)
        store.update(seg, 0, {"score": 999})
        # Second run pins the same generation, but row 0 was rewritten: it is
        # dropped as stale while the others still resolve.
        second = make_query(self.fixture, source=source, selector="in_memory", max_buffer_rows=50)
        with second.open() as session:
            rows = [r for p in session for r in p.rows]
        self.assertEqual(len(rows), 2)
        self.assertEqual(session.metrics.stale_positions, 1)


class SnapshotIsolationTestCase(unittest.TestCase):
    def setUp(self):
        self.fixture = build_fixture(n_segments=2, rows_per_segment=10, seed=2)

    def test_drop_and_reuse_does_not_retarget_handles(self):
        store = self.fixture.store
        seg = self.fixture.segments[0]
        gen = store.current_generation(seg)
        stale = RowPos(seg, gen, 0, 0)
        store.drop_segment(seg)
        new_slot = store.add_segment(
            {"id": [1000], "grp": ["z"], "score": [1], "flag": [True],
             "body": ["NEW"], "blob": [b"NEW"]}
        )
        self.assertEqual(new_slot, seg)  # slot id recycled
        source = ListSource(store, [stale, RowPos(new_slot, store.current_generation(new_slot), 0, 0)])
        query = make_query(self.fixture, source=source, selector="in_memory", max_buffer_rows=10)
        with query.open() as session:
            rows = [r for page in session for r in page.rows]
        self.assertEqual([r["body"] for r in rows], ["NEW"])
        self.assertEqual(session.metrics.stale_positions, 1)

    def test_mutation_after_scan_never_fetches_reclaimed_rows(self):
        # Compact the segment during the query (after the filter pass, before
        # paging).  Every previously collected handle becomes stale and is
        # dropped; no stale payload is ever read.
        store = self.fixture.store
        seg = self.fixture.segments[1]
        plan = FaultPlan(
            points={"sort_start": "mutate"},
            mutations={"sort_start": lambda: store.compact(seg)},
        )
        query = make_query(
            self.fixture,
            order_by=[asc("id")],
            selector="external",
            max_buffer_rows=4,
        )
        with query.open(plan) as session:
            rows = [row for page in session for row in page.rows]
            metrics = session.metrics
        # Rows from the compacted segment are dropped; the other segment's
        # rows survive untouched.
        self.assertTrue(rows)
        self.assertTrue(all(row["_pos"][0] != seg for row in rows))
        self.assertGreater(metrics.stale_positions, 0)
        self.assertEqual(metrics.rows_emitted, len(rows))

    def test_rows_after_a_stale_row_are_still_emitted(self):
        # Regression: a handle that goes stale at emit time must be skipped,
        # not treated as "stop the stream".  Compacting one segment after the
        # first page was emitted must not truncate the result set: every row
        # of the other segment must still come out in sorted order.
        store = ColumnStore(("id", "score", "body"))
        seg_a = store.add_segment({"id": [0, 1, 2, 3], "score": [9, 7, 5, 3], "body": ["a0", "a1", "a2", "a3"]})
        store.add_segment({"id": [10, 11, 12, 13], "score": [8, 6, 4, 2], "body": ["b0", "b1", "b2", "b3"]})
        schema = Schema.from_names(["id", "score", "body"], payload=["body"])
        query = Query(
            schema,
            PhysicalSource(store),
            order_by=[desc("score")],
            requested_columns=["body"],
            page_rows=2,
            selector="external",
            max_buffer_rows=10,
            chunks=1,
        )
        plan = FaultPlan(
            # Fires once, after the first page was fetched: page 1 is emitted,
            # then the segment is compacted behind the query's back.
            points={"page": "mutate"},
            mutations={"page": lambda: store.compact(seg_a)},
        )
        with query.open(plan) as session:
            rows = [row for page in session for row in page.rows]
        # Page 1 (a0, b0) was emitted before the compaction.  The remaining
        # a-rows are now stale and must be skipped -- and crucially every
        # b-row after them must still be emitted.  Before the fix the stale
        # row was treated as end-of-stream and b1..b3 were lost.
        self.assertEqual(
            [row["body"] for row in rows], ["a0", "b0", "b1", "b2", "b3"]
        )
        self.assertEqual(session.metrics.stale_positions, 3)
        self.assertTrue(session.released)

    def test_reclaim_after_snapshot_is_visible_to_handles(self):
        store = self.fixture.store
        seg = self.fixture.segments[0]
        snap = store.snapshot()
        gen = snap.generation_of(seg)
        store.drop_segment(seg)
        with self.assertRaises(StalePositionError):
            store.check_position(snap, RowPos(seg, gen, 0, 0))
        snap.close()


class CancellationTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = build_fixture(n_segments=3, rows_per_segment=20, seed=13)

    def _query(self, **overrides):
        options = dict(
            order_by=[asc("id")],
            page_rows=4,
            selector="external",
            max_buffer_rows=5,
        )
        options.update(overrides)
        return make_query(self.fixture, **options)

    def test_cancel_mid_scan(self):
        plan = FaultPlan(points={"scan_unit": "cancel"})
        query = self._query()
        session = query.open(plan)
        with self.assertRaises(QueryCancelled):
            list(session)
        self.assertTrue(session.cancelled)
        self.assertTrue(session.released)
        report = session.release_report
        self.assertEqual(report["pins_after"], 0)
        self.assertEqual(report["spool_files_after"], 0)
        self.assertTrue(report["spool_dir_removed"])

    def test_cancel_before_first_page_with_spooled_handles(self):
        plan = FaultPlan(points={"fetch_page": "cancel"})
        query = self._query()
        session = query.open(plan)
        with self.assertRaises(QueryCancelled):
            next(iter(session))
        self.assertTrue(session.released)
        self.assertEqual(session.release_report["spool_files_after"], 0)

    def test_cancel_between_pages(self):
        query = self._query(page_rows=3)
        session = query.open()
        pages = []
        with self.assertRaises(QueryCancelled):
            for page in session:
                pages.append(page)
                if len(pages) == 2:
                    session.cancel()
        self.assertEqual(len(pages), 2)
        self.assertTrue(session.cancelled)
        self.assertTrue(session.released)
        self.assertEqual(session.release_report["pins_after"], 0)

    def test_caller_stops_and_closes(self):
        query = self._query()
        session = query.open()
        next(iter(session))
        session.close()
        self.assertTrue(session.released)
        # Closing twice is safe.
        session.close()
        self.assertEqual(list(session), [])

    def test_simulated_crash_after_scan_still_releases(self):
        plan = FaultPlan(points={"sort_start": "crash"})
        query = self._query()
        session = query.open(plan)
        with self.assertRaises(SimulatedCrash):
            list(session)
        self.assertTrue(session.released)
        self.assertEqual(session.release_report["pins_after"], 0)
        self.assertEqual(session.release_report["spool_files_after"], 0)

    def test_lookup_fetch_cancel(self):
        plan = FaultPlan(points={"page": "cancel"})
        query = self._query(fetch="lookup")
        session = query.open(plan)
        with self.assertRaises(QueryCancelled):
            list(session)
        self.assertTrue(session.released)


class SpoolLifecycleTestCase(unittest.TestCase):
    def setUp(self):
        import tempfile

        self.spool_dir = tempfile.mkdtemp(prefix="columnar-test-")
        self.fixture = build_fixture(n_segments=3, rows_per_segment=15, seed=17)

    def tearDown(self):
        import shutil

        shutil.rmtree(self.spool_dir, ignore_errors=True)

    def test_runs_written_and_removed_on_success(self):
        query = make_query(
            self.fixture,
            order_by=[asc("id")],
            selector="external",
            max_buffer_rows=4,
            spool_dir=self.spool_dir,
        )
        with query.open() as session:
            seen_dirs = []
            for page in session:
                seen_dirs.append(session.spool.dir)
                self.assertTrue(os.path.isdir(session.spool.dir))
            spool_dir = session.spool.dir
            files = session.metrics.runs_created
        self.assertTrue(all(d == seen_dirs[0] for d in seen_dirs))
        self.assertGreater(files, 1)
        self.assertTrue(session.released)
        self.assertFalse(os.path.exists(spool_dir))
        self.assertEqual(os.listdir(self.spool_dir), [])

    def test_runs_removed_on_cancel(self):
        plan = FaultPlan(points={"fetch_page": "cancel"})
        query = make_query(
            self.fixture,
            order_by=[asc("id")],
            selector="external",
            max_buffer_rows=4,
            spool_dir=self.spool_dir,
        )
        session = query.open(plan)
        with self.assertRaises(QueryCancelled):
            list(session)
        self.assertEqual(os.listdir(self.spool_dir), [])
        self.assertTrue(session.released)

    def test_spool_records_contain_no_payload(self):
        # The run format only stores handles + narrow keys, so a wide payload
        # must never appear in a temp file.  We check while the query is held
        # open half-way through emission.
        query = make_query(
            self.fixture,
            order_by=[asc("id")],
            selector="external",
            max_buffer_rows=3,
            spool_dir=self.spool_dir,
        )
        with query.open() as session:
            next(iter(session))
            files = session.spool_files
            self.assertTrue(files)
            for path in files:
                with open(path, "rb") as handle:
                    data = handle.read()
                self.assertNotIn(b"xxxxx", data)
                self.assertNotIn(b"blob-", data)
                self.assertNotIn(b"body", data)


class LateFetchComparisonTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = build_fixture(n_segments=4, rows_per_segment=25, seed=19)

    def test_both_schemes_return_identical_rows(self):
        order_by = [desc("score"), asc("id")]
        common = dict(
            order_by=order_by,
            selector="external",
            max_buffer_rows=6,
            page_rows=5,
        )
        batch_rows = run_query(make_query(self.fixture, fetch="sorted_batch", **common))
        lookup_rows = run_query(make_query(self.fixture, fetch="lookup", **common))
        self.assertEqual(batch_rows, lookup_rows)

    def _metrics(self, fetch):
        query = make_query(
            self.fixture,
            order_by=[desc("score"), asc("id")],
            selector="external",
            max_buffer_rows=6,
            page_rows=5,
            fetch=fetch,
        )
        with query.open() as session:
            list(session)
            return session.read_metrics()

    def test_random_read_accounting(self):
        batch = self._metrics("sorted_batch")
        lookup = self._metrics("lookup")
        # Same payload cells either way; only the access pattern differs.
        self.assertEqual(batch.payload_cells, lookup.payload_cells)
        self.assertEqual(batch.payload_cells, batch.rows_selected * len(PAYLOAD))
        # Batched: one op per payload column per page.
        self.assertEqual(
            batch.late_fetch_ops,
            len(PAYLOAD) * ((batch.rows_selected + 4) // 5),
        )
        # Lookup: one op per row.
        self.assertEqual(lookup.late_fetch_ops, lookup.rows_selected)
        self.assertGreater(lookup.late_fetch_ops, batch.late_fetch_ops)

    def test_narrow_scan_never_reads_payload(self):
        recorder = CellRecorder()
        store = self.fixture.store
        # Wrap read_cell's bump to observe exactly which columns are touched.
        query = make_query(
            self.fixture,
            order_by=[asc("id")],
            selector="in_memory",
            max_buffer_rows=500,
            page_rows=4,
        )
        with query.open() as session:
            list(session)
            narrow = set(session.metrics.narrow_cells)
            payload = set(session.metrics.payload_cells)
        self.assertEqual(narrow & set(PAYLOAD), set())
        self.assertEqual(payload, set(PAYLOAD))

    def test_selector_auto_picks_external_when_input_exceeds_buffer(self):
        query = make_query(self.fixture, selector="auto", max_buffer_rows=3)
        with query.open() as session:
            list(session)
        self.assertEqual(session.metrics.selector, "external")
        query = make_query(self.fixture, selector="auto", max_buffer_rows=10_000)
        with query.open() as session:
            list(session)
        self.assertEqual(session.metrics.selector, "in_memory")


if __name__ == "__main__":
    unittest.main()
