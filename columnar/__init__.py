"""Columnar query pipeline with late materialisation."""

from .engine import FETCH_SCHEMES, SELECTORS, Page, Query, QuerySession
from .errors import (
    ColumnarConfigError,
    ColumnarError,
    InvalidPositionError,
    QueryCancelled,
    QueryStateError,
    SnapshotClosedError,
    StalePositionError,
)
from .faults import FaultPlan, SimulatedCrash
from .metrics import QueryMetrics, ReadMetrics
from .model import OrderKey, RowPos, ScoredPos, asc, desc
from .predicate import And, Filter, any_of, eq, ge, gt, is_not_null, is_null, le, lt, ne
from .schema import ColumnSpec, Schema
from .sources import ListSource, PhysicalSource
from .storage import ColumnStore, Snapshot

__all__ = [
    "And",
    "ColumnSpec",
    "ColumnStore",
    "ColumnarConfigError",
    "ColumnarError",
    "FETCH_SCHEMES",
    "FaultPlan",
    "Filter",
    "InvalidPositionError",
    "ListSource",
    "OrderKey",
    "Page",
    "PhysicalSource",
    "Query",
    "QueryCancelled",
    "QueryMetrics",
    "QuerySession",
    "QueryStateError",
    "ReadMetrics",
    "RowPos",
    "SELECTORS",
    "ScoredPos",
    "Schema",
    "SimulatedCrash",
    "Snapshot",
    "SnapshotClosedError",
    "StalePositionError",
    "any_of",
    "asc",
    "desc",
    "eq",
    "ge",
    "gt",
    "is_not_null",
    "is_null",
    "le",
    "lt",
    "ne",
]
