"""Column store with versioned segment generations.

Storage shape
-------------
The store owns a *current* generation number per segment slot.  A segment is
an append-only, column-oriented batch of rows: every column is its own list,
so reading one column never touches the bytes of another.  Scans bump a
generation version counter on every cell they touch; the pipeline uses those
counters as its "bytes read" metric.

Lifetimes
---------
* ``Snapshot`` pins per-segment generations.  Reads inside the pipeline always
  address the *pinned* copy, never "whatever is current", so a query never
  silently switches snapshot halfway through.
* ``compact()`` rewrites rows of a segment into a fresh generation and marks
  the old generation reclaimed.  New positions point at the new generation;
  old positions fail validation.  Reclaimed generations stay in a bounded
  tombstone deque so a stale handle produces ``StalePositionError`` rather
  than ``KeyError``.
* ``drop_segment()``/``add_segment()`` recycle the numeric slot id with a new
  generation, so a stale handle for the old occupant cannot address the new
  occupant's rows.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Iterable

from .errors import (
    ColumnarConfigError,
    InvalidPositionError,
    SnapshotClosedError,
    StalePositionError,
)

RECLAIMED_TOMBSTONES = 4096


@dataclass(slots=True)
class Segment:
    """One generation of one segment slot."""

    seg_id: int
    gen: int
    columns: dict[str, list[Any]]
    nrows: int = 0
    row_versions: list[int] = field(default_factory=list)
    valid: list[bool] | None = None
    reclaimed: bool = False

    def __post_init__(self) -> None:
        for name in self.columns:
            if len(self.columns[name]) != self.nrows:
                raise ColumnarConfigError(
                    f"column {name!r} has {len(self.columns[name])} values "
                    f"but nrows={self.nrows}"
                )
        if not self.row_versions:
            self.row_versions = [0] * self.nrows
        elif len(self.row_versions) != self.nrows:
            raise ColumnarConfigError("row_versions length mismatch")
        if self.valid is None:
            self.valid = [True] * self.nrows
        elif len(self.valid) != self.nrows:
            raise ColumnarConfigError("valid length mismatch")

    @property
    def ncols(self) -> int:
        return len(self.columns)


class Snapshot:
    """A pinned view over per-segment generations.

    The snapshot holds references to the exact ``Segment`` objects it pinned.
    Compaction or a drop replaces the slot's live entry but cannot mutate the
    pinned object, so a running query keeps reading a consistent image.
    """

    def __init__(
        self,
        store: "ColumnStore",
        generations: dict[int, int],
        segments: dict[int, Segment],
        label: str = "",
    ):
        self._store = store
        self._generations = dict(generations)
        self._segments = dict(segments)
        self.label = label
        self.closed = False
        store._pin_many(self._generations)

    def segment_ids(self) -> list[int]:
        if self.closed:
            raise SnapshotClosedError("snapshot is closed")
        return sorted(self._generations)

    def generation_of(self, seg_id: int) -> int | None:
        return self._generations.get(seg_id)

    def contains_segment(self, seg_id: int) -> bool:
        return seg_id in self._generations

    def __enter__(self) -> "Snapshot":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self._store._unpin(self, self._generations)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        state = "closed" if self.closed else "open"
        return f"<Snapshot {self.label!r} {state} gens={sorted(self._generations.items())}>"


class ColumnStore:
    """A collection of versioned, append-only columnar segments."""

    def __init__(self, column_names: Iterable[str] | None = None):
        self._columns: list[str] = list(column_names or [])
        self._slots: dict[int, Segment] = {}
        self._pins: dict[int, int] = {}
        self._retired: deque[tuple[int, int]] = deque(maxlen=RECLAIMED_TOMBSTONES)
        self._retired_set: set[tuple[int, int]] = set()
        self._epochs: dict[int, int] = {}
        self._audit_log: list[tuple[str, int, int]] = []
        if len(set(self._columns)) != len(self._columns):
            raise ColumnarConfigError("duplicate column name")

    # ------------------------------------------------------------------ setup

    def add_segment(
        self,
        values: dict[str, list[Any]] | None = None,
        nrows: int | None = None,
    ) -> int:
        """Add a new segment occupying a fresh (or recycled) slot id."""
        if values is not None:
            columns = {name: list(vals) for name, vals in values.items()}
            names = set(columns)
            if nrows is not None and any(len(v) != nrows for v in columns.values()):
                raise ColumnarConfigError("column lengths disagree with nrows")
        else:
            if nrows is None:
                raise ColumnarConfigError("provide values or nrows")
            columns = {name: [None] * nrows for name in self._columns}
            names = set(columns)
        unknown = names - set(self._columns)
        if unknown:
            raise ColumnarConfigError(f"unknown columns: {sorted(unknown)}")
        if not self._columns:
            self._columns = sorted(names)
        missing = set(self._columns) - names
        if missing:
            # Missing columns are dense NULLs; keeps segments schema-consistent.
            length = len(next(iter(columns.values()))) if columns else 0
            for name in missing:
                columns[name] = [None] * length

        slot = self._choose_slot()
        length = len(next(iter(columns.values()))) if columns else 0
        for vals in columns.values():
            if len(vals) != length:
                raise ColumnarConfigError("all columns must be the same length")
        gen = self._epochs.get(slot, 0) + 1
        self._epochs[slot] = gen
        seg = Segment(seg_id=slot, gen=gen, columns=columns, nrows=length)
        self._slots[slot] = seg
        self._audit_log.append(("add", slot, gen))
        return slot

    def _choose_slot(self) -> int:
        # Lowest unused slot id, so drop+add deterministically recycles a slot
        # (generation still protects stale handles).
        slot = 0
        while slot in self._slots:
            slot += 1
        return slot

    # --------------------------------------------------------------- snapshot

    def snapshot(self, label: str = "") -> Snapshot:
        return Snapshot(
            self,
            {sid: seg.gen for sid, seg in self._slots.items()},
            self._slots,
            label,
        )

    def _pin(self, seg_id: int, gen: int) -> None:
        self._pins[(seg_id, gen)] = self._pins.get((seg_id, gen), 0) + 1

    def _pin_many(self, generations: dict[int, int]) -> None:
        for seg_id, gen in generations.items():
            self._pin(seg_id, gen)

    def _unpin(self, snap: Snapshot, generations: dict[int, int]) -> None:
        for seg_id, gen in generations.items():
            key = (seg_id, gen)
            count = self._pins.get(key, 0) - 1
            if count <= 0:
                self._pins.pop(key, None)
            else:
                self._pins[key] = count

    def pinned_generations(self) -> dict[int, int]:
        """Return ``{(segment, generation): pin_count}`` for live snapshots."""
        return dict(self._pins)

    # --------------------------------------------------------------- mutation

    def append(self, seg_id: int, values: dict[str, Any]) -> int:
        """Append one row to the current generation of ``seg_id``."""
        seg = self._current(seg_id)
        for name in self._columns:
            seg.columns[name].append(values.get(name))
        seg.nrows += 1
        seg.row_versions.append(0)
        seg.valid.append(True)
        return seg.nrows - 1

    def update(self, seg_id: int, row: int, values: dict[str, Any]) -> None:
        """Rewrite the given cells in place, bumping each touched row version."""
        seg = self._current(seg_id)
        if not 0 <= row < seg.nrows:
            raise InvalidPositionError("row out of range")
        for name, value in values.items():
            if name not in seg.columns:
                raise ColumnarConfigError(f"unknown column {name!r}")
            seg.columns[name][row] = value
        seg.row_versions[row] += 1

    def delete_rows(self, seg_id: int, rows: Iterable[int]) -> None:
        """Mark rows deleted (physical position and version are preserved)."""
        seg = self._current(seg_id)
        for row in rows:
            if not 0 <= row < seg.nrows:
                raise InvalidPositionError("row out of range")
            seg.valid[row] = False

    def compact(self, seg_id: int) -> int:
        """Rewrite a segment into a fresh generation, reclaiming the old one.

        Deleted rows are physically removed.  Row order is preserved, so a
        position valid before compaction has a different version afterwards
        and fails ``StalePositionError`` even though its index may still be in
        range.  Returns the new generation number.
        """
        old = self._current(seg_id)
        keep = [i for i in range(old.nrows) if old.valid[i]]
        columns = {name: [vals[i] for i in keep] for name, vals in old.columns.items()}
        gen = old.gen + 1
        new = Segment(
            seg_id=seg_id,
            gen=gen,
            columns=columns,
            nrows=len(keep),
            row_versions=[0] * len(keep),
        )
        self._epochs[seg_id] = gen
        old.reclaimed = True
        self._retire(seg_id, old.gen)
        self._slots[seg_id] = new
        return new.gen

    def drop_segment(self, seg_id: int) -> None:
        if seg_id not in self._slots:
            raise InvalidPositionError(f"segment {seg_id} does not exist")
        old = self._slots.pop(seg_id)
        old.reclaimed = True
        self._retire(seg_id, old.gen)

    def _retire(self, seg_id: int, gen: int) -> None:
        if len(self._retired) == self._retired.maxlen:
            evicted = self._retired[0]
            self._retired_set.discard(evicted)
        self._retired.append((seg_id, gen))
        self._retired_set.add((seg_id, gen))
        self._audit_log.append(("retire", seg_id, gen))

    def is_reclaimed(self, seg_id: int, gen: int) -> bool:
        """True if this generation was explicitly retired (compaction/drop).

        Used by tests and operators to assert that a handle points at a
        location the store has given up on; it is not required for query
        correctness because ``check_position`` validates the pinned object.
        """
        return (seg_id, gen) in self._retired_set

    def was_slot_reused(self, seg_id: int, gen: int) -> bool:
        """True if a *newer* generation now occupies the slot."""
        return self._epochs.get(seg_id, 0) > gen

    def audit_log(self) -> list[tuple[str, int, int]]:
        """Append-only ``(event, segment, generation)`` history."""
        return list(self._audit_log)

    # ------------------------------------------------------------------ reads

    def _current(self, seg_id: int) -> Segment:
        seg = self._slots.get(seg_id)
        if seg is None:
            raise InvalidPositionError(f"segment {seg_id} does not exist")
        return seg

    def _require_pinned(self, snap: Snapshot, seg_id: int) -> Segment:
        """Return the segment generation ``snap`` pinned for ``seg_id``.

        The returned object is always the generation the snapshot addresses.
        A newer generation replacing the slot does not invalidate the pinned
        one: the old object is kept alive by the pin (this is what makes
        snapshot isolation work while new writes proceed).  What *does*
        invalidate it is the generation disappearing from the live slot map
        while not being pinned, which cannot happen for a snapshot read.
        """
        if snap.closed:
            raise SnapshotClosedError("snapshot is closed")
        gen = snap.generation_of(seg_id)
        if gen is None:
            raise StalePositionError(f"segment {seg_id} is not in snapshot {snap.label!r}")
        seg = snap._segments.get(seg_id)
        if seg is None:
            raise StalePositionError(
                f"segment {seg_id} generation {gen} is no longer retained"
            )
        return seg

    def current_generation(self, seg_id: int) -> int:
        return self._current(seg_id).gen

    def current_row_version(self, seg_id: int, row: int) -> int:
        """Version of a row in the *current* generation.

        This is a maintenance API for building handles; queries validate
        against the snapshot they pinned instead.
        """
        return self._current(seg_id).row_versions[row]

    def nrows(self, seg_id: int) -> int:
        return self._current(seg_id).nrows

    def nrows_for(self, snap: Snapshot, seg_id: int) -> int:
        return self._require_pinned(snap, seg_id).nrows

    def slot_count(self) -> int:
        return len(self._slots)

    def check_position(self, snap: Snapshot, pos) -> None:
        """Validate a handle against the pinned snapshot without reading data.

        A handle is only valid for the exact ``(segment, generation)`` pair the
        snapshot pinned.  A handle naming a retired generation is stale even
        if the slot now holds a new occupant whose row index and version
        happen to match; it must never be silently retargeted.
        """
        seg = self._require_pinned(snap, pos.segment_id)
        pinned = snap.generation_of(pos.segment_id)
        if pos.generation != pinned:
            raise StalePositionError(
                f"{pos} names generation {pos.generation}, "
                f"but snapshot {snap.label!r} pins {pinned}"
            )
        if seg.reclaimed:
            raise StalePositionError(f"{pos} addresses a reclaimed generation")
        if not 0 <= pos.row < seg.nrows:
            raise InvalidPositionError(f"row {pos.row} out of range in {pos}")
        if seg.row_versions[pos.row] != pos.version:
            raise StalePositionError(f"row {pos.row} was rewritten; {pos} is stale")
        if not seg.valid[pos.row]:
            raise StalePositionError(f"row {pos.row} was deleted; {pos} is stale")

    def read_cell(self, snap: Snapshot, pos, column: str, bump) -> Any:
        """Read one cell after validating the handle.  ``bump`` is a Counter."""
        self.check_position(snap, pos)
        seg = self._require_pinned(snap, pos.segment_id)
        if column not in seg.columns:
            raise ColumnarConfigError(f"unknown column {column!r}")
        bump(column, 1)
        return seg.columns[column][pos.row]

    def position_version(self, snap: Snapshot, seg_id: int, row: int) -> int:
        seg = self._require_pinned(snap, seg_id)
        return seg.row_versions[row]

