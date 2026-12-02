"""Filter predicates over narrow columns only.

Predicates are evaluated while rows are still just handles.  Only the columns
the predicate references are read, and only during the narrow scan.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable

from .schema import Schema

Predicate = Callable[[Any], bool]


@dataclass(frozen=True)
class Filter:
    """One predicate over one narrow column."""

    column: str
    predicate: Predicate

    def columns(self) -> frozenset[str]:
        return frozenset((self.column,))

    def validate(self, schema: Schema) -> None:
        schema.require_narrow(self.column, "filter")


@dataclass(frozen=True)
class And:
    """Conjunction of filters (an empty conjunction passes every row)."""

    filters: tuple[Filter, ...] = ()

    def columns(self) -> frozenset[str]:
        found: set[str] = set()
        for item in self.filters:
            found |= item.columns()
        return frozenset(found)

    def validate(self, schema: Schema) -> None:
        for item in self.filters:
            item.validate(schema)

    def test(self, getter: Callable[[str], Any]) -> bool:
        for item in self.filters:
            if not item.predicate(getter(item.column)):
                return False
        return True


def combine(*filters: Filter) -> And:
    return And(tuple(filters))


# Common predicates ---------------------------------------------------------


def eq(column: str, value: Any) -> Filter:
    return Filter(column, lambda cell: cell == value)


def ne(column: str, value: Any) -> Filter:
    return Filter(column, lambda cell: cell != value)


def lt(column: str, value: Any) -> Filter:
    return Filter(column, lambda cell: cell is not None and cell < value)


def le(column: str, value: Any) -> Filter:
    return Filter(column, lambda cell: cell is not None and cell <= value)


def gt(column: str, value: Any) -> Filter:
    return Filter(column, lambda cell: cell is not None and cell > value)


def ge(column: str, value: Any) -> Filter:
    return Filter(column, lambda cell: cell is not None and cell >= value)


def is_null(column: str) -> Filter:
    return Filter(column, lambda cell: cell is None)


def is_not_null(column: str) -> Filter:
    return Filter(column, lambda cell: cell is not None)


def any_of(column: str, values: Iterable[Any]) -> Filter:
    allowed = frozenset(values)
    return Filter(column, lambda cell: cell in allowed)
