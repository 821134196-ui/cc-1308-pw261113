"""Shared test helpers: a deterministic data warehouse and brute-force oracle."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Iterable

from columnar import ColumnStore, OrderKey, RowPos, Schema
from columnar.model import compare_values
from columnar.schema import ColumnSpec

NARROW = ("id", "grp", "score", "flag")
PAYLOAD = ("body", "blob")


def make_schema() -> Schema:
    return Schema(
        tuple(
            [ColumnSpec(name) for name in NARROW]
            + [ColumnSpec(name, payload=True) for name in PAYLOAD]
        )
    )


@dataclass
class Fixture:
    store: ColumnStore
    schema: Schema
    segments: list[int]
    payload_by_pos: dict[tuple[int, int], dict[str, Any]]
    narrow_by_pos: dict[tuple[int, int], dict[str, Any]]
    snapshot_gens: dict[int, int]


def build_fixture(
    *,
    n_segments: int = 4,
    rows_per_segment: int = 25,
    seed: int = 7,
    null_every: int = 5,
    payload_size: int = 40,
) -> Fixture:
    """Build a store where narrow columns carry occasional NULLs and payloads
    are wide enough that 'late fetch' is meaningfully cheaper than eagerly
    reading them."""
    rng = random.Random(seed)
    schema = make_schema()
    store = ColumnStore(schema.names)
    segments: list[int] = []
    payload_by_pos: dict[tuple[int, int], dict[str, Any]] = {}
    narrow_by_pos: dict[tuple[int, int], dict[str, Any]] = {}
    for seg_index in range(n_segments):
        base = seg_index * rows_per_segment
        ids = list(range(base, base + rows_per_segment))
        grp = [rng.choice(["a", "b", "c"]) for _ in ids]
        score = [
            None if (row % null_every == 0) else rng.randint(-50, 50)
            for row in range(rows_per_segment)
        ]
        flag = [rng.random() < 0.5 for _ in ids]
        body = [f"S{seg_index}-R{row}-" + "x" * payload_size for row in range(rows_per_segment)]
        blob = [f"blob-{seg_index}-{row}".encode() for row in range(rows_per_segment)]
        seg_id = store.add_segment(
            {"id": ids, "grp": grp, "score": score, "flag": flag, "body": body, "blob": blob}
        )
        segments.append(seg_id)
        gen = store.current_generation(seg_id)
        for row in range(rows_per_segment):
            payload_by_pos[(seg_id, row)] = {"body": body[row], "blob": blob[row]}
            narrow_by_pos[(seg_id, row)] = {
                "id": ids[row],
                "grp": grp[row],
                "score": score[row],
                "flag": flag[row],
            }
    return Fixture(
        store=store,
        schema=schema,
        segments=segments,
        payload_by_pos=payload_by_pos,
        narrow_by_pos=narrow_by_pos,
        snapshot_gens={seg: store.current_generation(seg) for seg in segments},
    )


def all_positions(fixture: Fixture) -> list[RowPos]:
    out = []
    for seg in fixture.segments:
        gen = fixture.store.current_generation(seg)
        for row in range(fixture.store.nrows(seg)):
            version = fixture.store.current_row_version(seg, row)
            out.append(RowPos(seg, gen, row, version))
    return out


def oracle(
    fixture: Fixture,
    *,
    predicate,
    order_by: Iterable[OrderKey] = (),
    payload_columns: Iterable[str] = PAYLOAD,
) -> list[dict[str, Any]]:
    """Brute-force expected result, derived only from the fixture's source
    data.  Uses the same NULL-ordering rules as the engine."""
    order_by = tuple(order_by)
    payload_columns = tuple(payload_columns)
    pos_rows = []
    for pos in all_positions(fixture):
        narrow = fixture.narrow_by_pos[(pos.segment_id, pos.row)]
        if predicate is not None and not predicate(narrow):
            continue
        pos_rows.append((pos, narrow))

    def cmp(a, b):
        for key in order_by:
            c = compare_values(
                fixture.narrow_by_pos[(a[0].segment_id, a[0].row)][key.column],
                fixture.narrow_by_pos[(b[0].segment_id, b[0].row)][key.column],
                key,
            )
            if c:
                return c
        ka, kb = a[0].key(), b[0].key()
        return (ka > kb) - (ka < kb)

    from functools import cmp_to_key

    pos_rows.sort(key=cmp_to_key(cmp))
    out = []
    for pos, _narrow in pos_rows:
        row = {"_pos": (pos.segment_id, pos.generation, pos.row, pos.version)}
        row.update(
            {name: fixture.payload_by_pos[(pos.segment_id, pos.row)][name] for name in payload_columns}
        )
        out.append(row)
    return out


class CellRecorder:
    """Count cells read per column, independent of query metrics."""

    def __init__(self):
        self.cells: dict[str, int] = {}

    def __call__(self, column: str, cells: int) -> None:
        self.cells[column] = self.cells.get(column, 0) + cells
