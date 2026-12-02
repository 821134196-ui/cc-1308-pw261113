"""Small immutable value objects shared by the pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cmp_to_key
from typing import Any, Iterable


@dataclass(frozen=True, slots=True)
class RowPos:
    """Physical location of a row.

    The position is a *handle*, not a copy of the row.  ``generation`` guards
    against a segment slot being dropped and reused, and ``version`` guards
    against an individual row slot being rewritten/recycled.  A deferred
    (late materialisation) fetch must validate both before returning data.
    """

    segment_id: int
    generation: int
    row: int
    version: int

    def key(self) -> tuple[int, int, int, int]:
        return (self.segment_id, self.generation, self.row, self.version)

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"pos(seg={self.segment_id},gen={self.generation},"
            f"row={self.row},ver={self.version})"
        )


@dataclass(frozen=True, slots=True)
class OrderKey:
    """One ORDER BY term over a stored column."""

    column: str
    descending: bool = False
    nulls: str = "last"

    def __post_init__(self) -> None:
        if self.nulls not in ("first", "last"):
            raise ValueError("nulls must be 'first' or 'last'")


def asc(column: str, nulls: str = "last") -> OrderKey:
    return OrderKey(column, False, nulls)


def desc(column: str, nulls: str = "last") -> OrderKey:
    return OrderKey(column, True, nulls)


@dataclass(frozen=True, slots=True)
class ScoredPos:
    """A surviving physical position plus only its narrow sort-key values."""

    pos: RowPos
    keys: tuple[Any, ...]


def compare_values(a: Any, b: Any, key: OrderKey) -> int:
    """Three-way compare one key value with explicit NULL placement.

    NULL placement is absolute (``nulls='last'`` means last for both ASC and
    DESC), which is the common SQL ``NULLS LAST/FIRST`` interpretation.
    """
    if a is None and b is None:
        return 0
    if a is None:
        return 1 if key.nulls == "last" else -1
    if b is None:
        return -1 if key.nulls == "last" else 1
    if a == b:
        return 0
    result = -1 if a < b else 1
    return -result if key.descending else result


def compare_scored(a: ScoredPos, b: ScoredPos, order_keys: Iterable[OrderKey]) -> int:
    """Order by keys, then by physical position for deterministic pages."""
    for index, key in enumerate(order_keys):
        cmp = compare_values(a.keys[index], b.keys[index], key)
        if cmp:
            return cmp
    ka, kb = a.pos.key(), b.pos.key()
    return (ka > kb) - (ka < kb)


def scored_sort_key(order_keys: list[OrderKey]):
    """Return a ``sorted`` key function for :class:`ScoredPos` records."""
    keys = tuple(order_keys)
    return cmp_to_key(lambda a, b: compare_scored(a, b, keys))
