"""Comparison harness for the two late-materialisation schemes.

Runs an identical logical query through ``sorted_batch`` and ``lookup`` (each
several times) and reports, per scheme:

* rows returned and payload cells read (must be identical),
* modeled random-read operations,
* spill bytes/records and run count,
* peak buffered rows and peak concurrent runs,
* wall-clock breakdown (scan / sort / fetch).

The numbers are printed as a table and as JSON by ``python -m columnar.cli``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Iterable

from .engine import Query
from .metrics import ReadMetrics


@dataclass
class ComparisonRow:
    metrics: ReadMetrics

    def as_dict(self) -> dict[str, Any]:
        return self.metrics.as_dict()


def run_once(query: Query) -> tuple[ReadMetrics, dict[str, Any]]:
    with query.open() as session:
        row_count = 0
        for page in session:
            row_count += len(page)
        return session.read_metrics(), session.release_report


def compare(
    base_query: Query,
    schemes: Iterable[str] = ("sorted_batch", "lookup"),
    repeats: int = 1,
) -> list[ComparisonRow]:
    """Run the same query under each fetch scheme, checking row counts match."""
    results: list[ComparisonRow] = []
    row_counts: dict[str, int] = {}
    for scheme in schemes:
        per_run: list[ReadMetrics] = []
        for _ in range(repeats):
            query = replace_query(base_query, fetch=scheme, label=f"{base_query.label}:{scheme}")
            metrics, _release = run_once(query)
            per_run.append(metrics)
            row_counts.setdefault(scheme, metrics.rows_selected)
            if metrics.rows_selected != row_counts[scheme]:
                raise AssertionError(
                    f"row count changed between runs of {scheme!r}: "
                    f"{row_counts[scheme]} vs {metrics.rows_selected}"
                )
        # Report the median run by fetch time; all I/O metrics are
        # deterministic and identical across repeats.
        per_run.sort(key=lambda m: m.fetch_seconds)
        chosen = per_run[len(per_run) // 2]
        results.append(ComparisonRow(chosen))
    if len(results) == 2 and results[0].metrics.rows_selected != results[1].metrics.rows_selected:
        raise AssertionError("schemes emitted different row counts")
    return results


def replace_query(query: Query, **changes: Any) -> Query:
    """Clone a Query with some fields overridden (queries are immutable)."""
    values = {
        "schema": query.schema,
        "source": query.source,
        "filters": query.filters,
        "order_by": query.order_by,
        "requested_columns": query.requested_columns,
        "page_rows": query.page_rows,
        "max_buffer_rows": query.max_buffer_rows,
        "selector": query.selector,
        "fetch": query.fetch,
        "chunks": query.chunks,
        "spool_dir": query.spool_dir,
        "fsync_runs": query.fsync_runs,
        "label": query.label,
    }
    values.update(changes)
    return Query(
        values.pop("schema"),
        values.pop("source"),
        filters=values.pop("filters"),
        order_by=values.pop("order_by"),
        requested_columns=values.pop("requested_columns"),
        **values,
    )


def format_table(rows: list[ComparisonRow]) -> str:
    if not rows:
        return "(no results)"
    headers = [
        "scheme",
        "rows",
        "payload_cells",
        "random_read_ops",
        "spool_bytes",
        "spool_records",
        "runs",
        "peak_buffer",
        "peak_runs",
        "scan_ms",
        "sort_ms",
        "fetch_ms",
    ]
    table = [headers]
    for row in rows:
        m = row.metrics
        table.append(
            [
                m.late_fetch,
                str(m.rows_selected),
                str(m.payload_cells),
                str(m.late_fetch_ops),
                str(m.spool_bytes_written),
                str(m.spool_records_written),
                str(m.runs_created),
                str(m.peak_buffer_rows),
                str(m.peak_runs),
                f"{m.scan_seconds * 1000:.2f}",
                f"{m.sort_seconds * 1000:.2f}",
                f"{m.fetch_seconds * 1000:.2f}",
            ]
        )
    widths = [max(len(row[i]) for row in table) for i in range(len(headers))]
    lines = []
    for index, row in enumerate(table):
        lines.append("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)))
        if index == 0:
            lines.append("  ".join("-" * width for width in widths))
    return "\n".join(lines)


def dumps(rows: list[ComparisonRow]) -> str:
    return json.dumps([row.as_dict() for row in rows], indent=2, sort_keys=True, default=str)
