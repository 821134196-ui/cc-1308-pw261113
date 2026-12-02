"""Position sources: full physical scans, or caller-supplied position lists."""

from __future__ import annotations

from typing import Iterable, Iterator, Sequence

from .errors import ColumnarConfigError, InvalidPositionError
from .model import RowPos
from .storage import ColumnStore, Snapshot


class PhysicalSource:
    """Enumerate every live row of every pinned segment as physical handles.

    The query's ``chunks`` setting decides how many row ranges each segment is
    split into; chunking keeps a scan's working set bounded and makes faults /
    cancellation land at realistic points.  The source itself is stateless, so
    one source can feed several queries (possibly against different
    snapshots).
    """

    def __init__(self, store: ColumnStore):
        self.store = store
        self.kind = "physical"

    def enumerate_units(
        self, snapshot: Snapshot, chunks: int = 1
    ) -> Iterator[list[RowPos]]:
        if chunks < 1:
            raise ColumnarConfigError("chunks must be >= 1")
        for seg_id in snapshot.segment_ids():
            seg = self.store._require_pinned(snapshot, seg_id)
            if seg.nrows == 0:
                continue
            bounds = self._bounds(seg.nrows, chunks)
            for start, stop in bounds:
                unit = [
                    RowPos(seg_id, seg.gen, row, seg.row_versions[row])
                    for row in range(start, stop)
                    if seg.valid[row]
                ]
                if unit:
                    yield unit

    def _bounds(self, nrows: int, chunks: int) -> list[tuple[int, int]]:
        chunks = min(chunks, nrows)
        step = (nrows + chunks - 1) // chunks
        return [(start, min(start + step, nrows)) for start in range(0, nrows, step)]


class ListSource:
    """A caller-supplied, possibly messy list of physical positions.

    Duplicates are tolerated (the query de-duplicates).  Empty ``None`` entries
    are skipped.  The list is materialised client-side; the store is not asked
    to keep it alive.
    """

    def __init__(
        self,
        store: ColumnStore,
        positions: Iterable[RowPos | None],
    ):
        items = [pos for pos in positions if pos is not None]
        for item in items:
            if not isinstance(item, RowPos):
                raise InvalidPositionError(f"expected RowPos or None, got {type(item)!r}")
        self.store = store
        self._positions = items
        self.kind = "list"

    def enumerate_units(
        self, snapshot: Snapshot, chunks: int = 1
    ) -> Iterator[list[RowPos]]:
        if not self._positions:
            return
        if chunks < 1:
            raise ColumnarConfigError("chunks must be >= 1")
        size = max(1, (len(self._positions) + chunks - 1) // chunks)
        for start in range(0, len(self._positions), size):
            yield self._positions[start : start + size]

    @property
    def positions(self) -> Sequence[RowPos]:
        return self._positions
