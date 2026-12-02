"""Schema: which columns may be touched during filter/sort and which are
deferred payload fetched only after paging."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .errors import ColumnarConfigError


@dataclass(frozen=True, slots=True)
class ColumnSpec:
    name: str
    payload: bool = False


@dataclass(frozen=True)
class Schema:
    columns: tuple[ColumnSpec, ...]

    @classmethod
    def from_names(
        cls, names: Iterable[str], payload: Iterable[str] | None = None
    ) -> "Schema":
        payload_set = set(payload or ())
        names = list(dict.fromkeys(names))
        unknown = payload_set - set(names)
        if unknown:
            raise ColumnarConfigError(f"payload columns not in schema: {sorted(unknown)}")
        if not names:
            raise ColumnarConfigError("schema needs at least one column")
        return cls(tuple(ColumnSpec(name, name in payload_set) for name in names))

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(column.name for column in self.columns)

    @property
    def narrow_columns(self) -> tuple[str, ...]:
        return tuple(column.name for column in self.columns if not column.payload)

    @property
    def payload_columns(self) -> tuple[str, ...]:
        return tuple(column.name for column in self.columns if column.payload)

    def is_payload(self, name: str) -> bool:
        for column in self.columns:
            if column.name == name:
                return column.payload
        raise ColumnarConfigError(f"unknown column {name!r}")

    def require_narrow(self, name: str, purpose: str) -> None:
        self.is_payload(name)  # validates existence
        if self.is_payload(name):
            raise ColumnarConfigError(
                f"{purpose} may not reference payload column {name!r}; "
                "payload is only fetched late"
            )

    def require_payload(self, name: str) -> None:
        if name not in self.payload_columns:
            raise ColumnarConfigError(f"{name!r} is not a payload column")
