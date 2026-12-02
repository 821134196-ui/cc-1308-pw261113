"""Randomized differential testing against the oracle.

Each case builds a random store, applies random deletes/updates/compactions,
then runs the same logical query through both late-fetch schemes and every
selector, comparing every emitted row (and the page boundaries' monotonicity)
with a brute-force computation.
"""

from __future__ import annotations

import random
import unittest

from columnar import (
    PhysicalSource,
    Query,
    asc,
    desc,
    gt,
    is_not_null,
    le,
    ne,
)
from columnar.predicate import And, combine
from tests.helpers import (
    PAYLOAD,
    Fixture,
    all_positions,
    build_fixture,
    oracle,
)


PREDICATES = [
    (And(), lambda row: True),
    (combine(is_not_null("score")), lambda row: row["score"] is not None),
    (
        combine(gt("score", 0), ne("grp", "c")),
        lambda row: row["score"] is not None and row["score"] > 0 and row["grp"] != "c",
    ),
    (
        combine(le("id", 40), is_not_null("score")),
        lambda row: row["id"] <= 40 and row["score"] is not None,
    ),
]

ORDERS = [
    [],
    [asc("id")],
    [desc("score")],
    [desc("score", nulls="last"), asc("grp"), asc("id")],
    [asc("score", nulls="first"), desc("id")],
]


class RandomizedDifferentialTest(unittest.TestCase):
    def test_randomized_cases_match_oracle(self):
        rng = random.Random(20261203)
        for case in range(40):
            with self.subTest(case=case):
                n_segments = rng.randint(1, 5)
                rows = rng.randint(0, 30)
                fixture = build_fixture(
                    n_segments=n_segments,
                    rows_per_segment=rows,
                    seed=1000 + case,
                    null_every=rng.choice([2, 3, 5, 7]),
                    payload_size=rng.randint(0, 30),
                )
                self._apply_random_mutation(fixture, rng)
                filter_obj, predicate = rng.choice(PREDICATES)
                order_by = rng.choice(ORDERS)
                expected = oracle(fixture, predicate=predicate, order_by=order_by)

                selector = rng.choice(["in_memory", "external", "auto"])
                max_buffer = rng.choice([1, 2, 3, 8, 1000])
                total_positions = sum(
                    fixture.store.nrows(seg) for seg in fixture.store._slots
                )
                if selector == "in_memory" and max_buffer < total_positions:
                    max_buffer = total_positions  # explicit selector must fit
                page_rows = rng.choice([1, 2, 5, 1000])
                fetch = rng.choice(["sorted_batch", "lookup"])
                source = PhysicalSource(fixture.store)
                query = Query(
                    fixture.schema,
                    source,
                    filters=filter_obj,
                    order_by=order_by,
                    page_rows=page_rows,
                    selector=selector,
                    max_buffer_rows=max_buffer,
                    fetch=fetch,
                    chunks=rng.randint(1, 4),
                )
                try:
                    with query.open() as session:
                        pages = list(session)
                except Exception as exc:  # pragma: no cover - failure detail
                    self.fail(f"case {case} raised {exc!r}")
                rows = [row for page in pages for row in page.rows]
                self.assertEqual(
                    rows,
                    expected,
                    msg=f"case {case}: selector={selector} fetch={fetch} "
                    f"buffer={max_buffer} page={page_rows} order={order_by}",
                )
                self.assertTrue(all(len(page) <= page_rows for page in pages))
                # Source of a physical scan may legitimately return fewer due
                # to concurrent mutation; here nothing mutates concurrently.
                self.assertTrue(session.released)

    def _apply_random_mutation(self, fixture: Fixture, rng: random.Random):
        store = fixture.store
        roll = rng.random()
        if roll < 0.4:
            seg = rng.choice(fixture.segments)
            if store.nrows(seg):
                row = rng.randrange(store.nrows(seg))
                store.update(seg, row, {"score": rng.randint(-100, 100)})
                # The oracle reads through the same store, so keep its map in
                # sync with the small in-place update.
                fixture.narrow_by_pos[(seg, row)]["score"] = store._slots[seg].columns["score"][row]
                fixture.payload_by_pos[(seg, row)]["body"] = store._slots[seg].columns["body"][row]
                fixture.payload_by_pos[(seg, row)]["blob"] = store._slots[seg].columns["blob"][row]
        elif roll < 0.6:
            seg = rng.choice(fixture.segments)
            count = store.nrows(seg)
            if count:
                victim = rng.randrange(count)
                store.delete_rows(seg, [victim])
                store.compact(seg)
                self._rebuild_fixture_maps(fixture, seg)
        elif roll < 0.75:
            seg = rng.choice(fixture.segments)
            store.compact(seg)
            self._rebuild_fixture_maps(fixture, seg)
        # Remaining cases: no mutation at all.

    def _rebuild_fixture_maps(self, fixture: Fixture, seg: int):
        gen = fixture.store.current_generation(seg)
        fixture.snapshot_gens[seg] = gen
        seg_obj = fixture.store._slots[seg]
        for row in range(seg_obj.nrows):
            fixture.narrow_by_pos[(seg, row)] = {
                name: seg_obj.columns[name][row] for name in ("id", "grp", "score", "flag")
            }
            fixture.payload_by_pos[(seg, row)] = {
                name: seg_obj.columns[name][row] for name in PAYLOAD
            }


class OraclePositionsTestCase(unittest.TestCase):
    def test_all_positions_uses_current_generations(self):
        fixture = build_fixture(n_segments=2, rows_per_segment=4, seed=1)
        fixture.store.compact(fixture.segments[0])
        positions = all_positions(fixture)
        self.assertTrue(all(p.generation >= 1 for p in positions))
        self.assertEqual(len(positions), 8)


if __name__ == "__main__":
    unittest.main()
