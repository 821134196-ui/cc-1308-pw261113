"""Storage: versioned generations, snapshot pinning, recycling, compaction."""

from __future__ import annotations

import unittest

from columnar import (
    ColumnStore,
    InvalidPositionError,
    RowPos,
    SnapshotClosedError,
    StalePositionError,
)
from tests.helpers import CellRecorder

COLUMNS = ("id", "score")


def make_store() -> ColumnStore:
    store = ColumnStore(COLUMNS)
    store.add_segment({"id": [0, 1, 2], "score": [10, 20, 30]})
    return store


class SnapshotTestCase(unittest.TestCase):
    def test_snapshot_pins_and_closes(self):
        store = make_store()
        self.assertEqual(len(store.pinned_generations()), 0)
        snap = store.snapshot()
        self.assertEqual(len(store.pinned_generations()), 1)
        snap.close()
        self.assertEqual(len(store.pinned_generations()), 0)
        with self.assertRaises(SnapshotClosedError):
            snap.segment_ids()

    def test_each_snapshot_pins_independently(self):
        store = make_store()
        first = store.snapshot()
        second = store.snapshot()
        self.assertEqual(len(store.pinned_generations()), 1)
        self.assertEqual(store.pinned_generations(), {(0, 1): 2})
        first.close()
        self.assertEqual(len(store.pinned_generations()), 1)
        self.assertEqual(store.pinned_generations(), {(0, 1): 1})
        second.close()
        self.assertEqual(len(store.pinned_generations()), 0)

    def test_double_close_is_harmless(self):
        store = make_store()
        snap = store.snapshot()
        snap.close()
        snap.close()
        self.assertEqual(len(store.pinned_generations()), 0)

    def test_read_through_closed_snapshot_fails(self):
        store = make_store()
        snap = store.snapshot()
        snap.close()
        bump = CellRecorder()
        with self.assertRaises(SnapshotClosedError):
            store.read_cell(snap, RowPos(0, 1, 0, 0), "score", bump)


class HandleValidationTestCase(unittest.TestCase):
    def test_stale_generation_is_rejected(self):
        store = make_store()
        snap = store.snapshot()
        gen = snap.generation_of(0)
        store.compact(0)
        # The old generation was reclaimed: a handle naming it must never be
        # fetched again, not even through a pin that predates compaction.
        with self.assertRaises(StalePositionError):
            store.check_position(snap, RowPos(0, gen, 0, 0))
        fresh = store.snapshot()
        with self.assertRaises(StalePositionError):
            store.check_position(fresh, RowPos(0, gen, 0, 0))
        fresh.close()
        snap.close()

    def test_reclaimed_generation_rejected_even_when_pinned(self):
        # A generation reclaimed by a drop must not be usable through a pin
        # that predates the drop.
        store = make_store()
        snap = store.snapshot()
        store.drop_segment(0)
        with self.assertRaises(StalePositionError):
            store.check_position(snap, RowPos(0, 1, 0, 0))
        snap.close()

    def test_generation_zero_or_future_is_rejected(self):
        store = make_store()
        snap = store.snapshot()
        for bad_gen in (0, 2, 99):
            with self.assertRaises(StalePositionError):
                store.check_position(snap, RowPos(0, bad_gen, 0, 0))
        snap.close()

    def test_row_version_bumped_by_update(self):
        store = make_store()
        snap = store.snapshot()
        pos = RowPos(0, 1, 0, 0)
        store.check_position(snap, pos)
        store.update(0, 0, {"score": 11})
        with self.assertRaises(StalePositionError):
            store.check_position(snap, pos)
        self.assertEqual(store.position_version(snap, 0, 0), 1)
        snap.close()

    def test_deleted_row_is_rejected(self):
        store = make_store()
        snap = store.snapshot()
        store.delete_rows(0, [1])
        with self.assertRaises(StalePositionError):
            store.check_position(snap, RowPos(0, 1, 1, 0))
        # Deletion keeps indices stable; other rows still resolve.
        store.check_position(snap, RowPos(0, 1, 2, 0))
        snap.close()

    def test_out_of_range_row_is_invalid_not_stale(self):
        store = make_store()
        snap = store.snapshot()
        with self.assertRaises(InvalidPositionError):
            store.check_position(snap, RowPos(0, 1, 99, 0))
        with self.assertRaises(InvalidPositionError):
            store.check_position(snap, RowPos(0, 1, -1, 0))
        snap.close()

    def test_dropped_segment_is_stale(self):
        store = make_store()
        snap = store.snapshot()
        store.drop_segment(0)
        with self.assertRaises(StalePositionError):
            store.check_position(snap, RowPos(0, 1, 0, 0))
        snap.close()

    def test_compaction_reclaims_old_positions(self):
        # Compaction physically rewrites the segment.  Every handle that
        # pointed into the old generation must be rejected afterwards, even
        # though a snapshot taken before compaction still pins the image: the
        # query must not fetch from a reclaimed location.
        store = make_store()
        snap = store.snapshot()
        gen = snap.generation_of(0)
        store.delete_rows(0, [1])
        new_gen = store.compact(0)
        self.assertEqual(new_gen, gen + 1)
        with self.assertRaises(StalePositionError):
            store.check_position(snap, RowPos(0, gen, 0, 0))
        # The compacted generation has different physical rows: row 1 (the
        # deleted one) is gone, so it has 2 rows.
        fresh = store.snapshot()
        self.assertEqual(store.nrows_for(fresh, 0), 2)
        store.check_position(fresh, RowPos(0, new_gen, 1, 0))
        fresh.close()
        snap.close()


class SlotReuseTestCase(unittest.TestCase):
    def test_slot_id_is_reused_with_new_generation(self):
        store = make_store()
        store.drop_segment(0)
        slot = store.add_segment({"id": [99], "score": [0]})
        self.assertEqual(slot, 0)
        self.assertEqual(store.current_generation(0), 2)

    def test_stale_handle_cannot_address_new_occupant(self):
        store = make_store()
        snap = store.snapshot()  # pins (0, gen=1)
        old = RowPos(0, 1, 0, 0)
        store.drop_segment(0)
        new_slot = store.add_segment({"id": [99], "score": [0]})
        new_gen = store.current_generation(new_slot)
        # Even though row 0/version 0 exists in the new occupant, the stale
        # handle is rejected against the old pinned snapshot...
        with self.assertRaises(StalePositionError):
            store.check_position(snap, old)
        snap.close()
        # ...and against a fresh snapshot too, because its generation is old.
        fresh = store.snapshot()
        with self.assertRaises(StalePositionError):
            store.check_position(fresh, old)
        # The new occupant is addressable with its own handle.
        store.check_position(fresh, RowPos(new_slot, new_gen, 0, 0))
        fresh.close()

    def test_add_after_drop_generation_monotonic_even_many_cycles(self):
        store = make_store()
        generations = []
        for _ in range(5):
            store.drop_segment(0)
            store.add_segment({"id": [0], "score": [0]})
            generations.append(store.current_generation(0))
        self.assertEqual(generations, [2, 3, 4, 5, 6])


if __name__ == "__main__":
    unittest.main()
