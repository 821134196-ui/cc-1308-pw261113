"""Exception hierarchy for the columnar query pipeline."""

from __future__ import annotations


class ColumnarError(Exception):
    """Base class for every error raised by the pipeline."""


class StalePositionError(ColumnarError):
    """A physical row position is no longer safe to fetch.

    Raised when its segment was dropped, its slot was reused by a new
    generation, its row was rewritten/recycled, or it does not belong to the
    snapshot that is being used for the fetch.
    """


class SnapshotClosedError(ColumnarError):
    """An operation was attempted on a snapshot whose pin was released."""


class InvalidPositionError(ColumnarError):
    """A position does not name a valid row in its segment."""


class QueryCancelled(ColumnarError):
    """The query was cancelled, either explicitly or by fault injection."""


class QueryStateError(ColumnarError):
    """The query session is closed, exhausted in an invalid way, or misused."""


class ColumnarConfigError(ColumnarError):
    """Invalid configuration or arguments."""
