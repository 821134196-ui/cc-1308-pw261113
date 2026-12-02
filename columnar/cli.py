"""Command-line demo: run a synthetic workload and compare late-fetch schemes.

Usage::

    python -m columnar.cli demo            # comparison table for both schemes
    python -m columnar.cli demo --json     # machine-readable metrics
    python -m columnar.cli check           # run the invariant checks
    python -m columnar.cli faults          # cancellation / crash cleanup demo

The demo is self-contained: it builds an in-memory store, runs the same query
under both schemes, and prints random-read accounting plus a release report.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
import textwrap
from typing import Iterable

from .compare import compare, dumps, format_table
from .engine import Query
from .errors import QueryCancelled
from .faults import FaultPlan
from .model import RowPos, asc, desc
from .predicate import combine, ge, is_not_null, ne
from .schema import ColumnSpec, Schema
from .sources import ListSource, PhysicalSource
from .storage import ColumnStore

NARROW = ("id", "user", "region", "ts", "score")
PAYLOAD = ("body", "blob")


def build_demo_store(
    segments: int = 6,
    rows: int = 400,
    payload_size: int = 512,
    seed: int = 42,
) -> tuple[ColumnStore, Schema, list[int]]:
    schema = Schema(
        tuple([ColumnSpec(name) for name in NARROW] + [ColumnSpec(name, payload=True) for name in PAYLOAD])
    )
    store = ColumnStore(schema.names)
    rng = random.Random(seed)
    ids = []
    next_id = 0
    for seg in range(segments):
        user = [f"u{rng.randrange(500):03d}" for _ in range(rows)]
        region = [rng.choice(["eu", "us", "apac", "latam"]) for _ in range(rows)]
        ts = [rng.randrange(1_700_000_000, 1_800_000_000) for _ in range(rows)]
        score = [None if rng.random() < 0.08 else rng.uniform(0, 100) for _ in range(rows)]
        body = [
            f"row {next_id + i} " + ("lorem ipsum " * (payload_size // 12))
            for i in range(rows)
        ]
        blob = [f"blob-{next_id + i}".encode() * (payload_size // 8) for i in range(rows)]
        seg_id = store.add_segment(
            {"id": list(range(next_id, next_id + rows)), "user": user,
             "region": region, "ts": ts, "score": score, "body": body, "blob": blob}
        )
        ids.append(seg_id)
        next_id += rows
    return store, schema, ids


def make_demo_query(
    store: ColumnStore,
    schema: Schema,
    *,
    page_rows: int = 64,
    max_buffer_rows: int = 500,
    selector: str = "auto",
    fetch: str = "sorted_batch",
    spool_dir: str | None = None,
) -> Query:
    return Query(
        schema,
        PhysicalSource(store),
        filters=combine(ge("ts", 1_720_000_000), ne("region", "latam"), is_not_null("score")),
        order_by=[desc("score"), asc("id")],
        requested_columns=PAYLOAD,
        page_rows=page_rows,
        max_buffer_rows=max_buffer_rows,
        selector=selector,
        fetch=fetch,
        spool_dir=spool_dir,
        label="demo",
    )


def cmd_demo(args: argparse.Namespace) -> int:
    store, schema, _segments = build_demo_store(
        segments=args.segments, rows=args.rows, payload_size=args.payload_size
    )
    with tempfile.TemporaryDirectory(prefix="columnar-cli-") as spool_dir:
        query = make_demo_query(
            store,
            schema,
            page_rows=args.page_rows,
            max_buffer_rows=args.max_buffer_rows,
            selector=args.selector,
            spool_dir=spool_dir,
        )
        rows = compare(query, repeats=args.repeats)
        if args.json:
            print(dumps(rows))
        else:
            print(
                f"rows scanned: {rows[0].metrics.rows_selected}, "
                f"pages: {-(-rows[0].metrics.rows_selected // args.page_rows)}, "
                f"page_rows: {args.page_rows}, buffer: {args.max_buffer_rows}"
            )
            print()
            print(format_table(rows))
            print()
            batch = rows[0].metrics
            lookup = rows[1].metrics if len(rows) > 1 else batch
            print(
                textwrap.dedent(
                    f"""\
                    Both schemes read the same payload cells: {batch.payload_cells}.
                    Random-read operations (modeled, one round trip each):
                      sorted_batch: {batch.late_fetch_ops:>8}  (payload columns per page)
                      lookup:       {lookup.late_fetch_ops:>8}  (one per row)
                      ratio:        {lookup.late_fetch_ops / batch.late_fetch_ops:.2f}x
                    """
                )
            )
            if args.verify:
                print("Verifying both schemes return identical rows...")
                from .compare import replace_query

                collected = {}
                for scheme in ("sorted_batch", "lookup"):
                    q = replace_query(query, fetch=scheme)
                    rows_out = []
                    with q.open() as session:
                        for page in session:
                            rows_out.extend(page.rows)
                    collected[scheme] = rows_out
                    assert session.released, "query did not release its handles"
                assert collected["sorted_batch"] == collected["lookup"]
                print(f"OK: {len(collected['sorted_batch'])} identical rows, handles released")
    return 0


def cmd_faults(args: argparse.Namespace) -> int:
    store, schema, _segments = build_demo_store(segments=2, rows=60, payload_size=64)
    scenarios = [
        ("cancel during scan", FaultPlan(points={"scan_unit": "cancel"})),
        ("cancel before first page", FaultPlan(points={"fetch_page": "cancel"})),
        ("simulated crash after sort", FaultPlan(points={"sort_start": "crash"})),
        ("cancel in lookup fetch", FaultPlan(points={"page": "cancel"})),
    ]
    failed = 0
    for name, plan in scenarios:
        fetch = "lookup" if "lookup" in name else "sorted_batch"
        query = make_demo_query(
            store, schema, max_buffer_rows=32, selector="external", fetch=fetch
        )
        session = query.open(plan)
        try:
            for _page in session:
                pass
            raised = None
        except BaseException as exc:  # noqa: BLE001 - we report every terminal state
            raised = exc
        finally:
            session.close()
        report = session.release_report
        clean = (
            report.get("pins_after") == 0
            and report.get("spool_files_after") == 0
            and report.get("spool_dir_removed")
        )
        status = "OK" if clean else "LEAK"
        if not clean:
            failed += 1
        print(
            f"{name:28s} -> {type(raised).__name__ if raised else 'completed'}; "
            f"released={session.released} pins={report.get('pins_after')} "
            f"spool_files={report.get('spool_files_after')} [{status}]"
        )
    return 1 if failed else 0


def cmd_check(args: argparse.Namespace) -> int:
    """Single-process invariant check used by CI and ``make check``."""
    store, schema, segments = build_demo_store(segments=3, rows=50, payload_size=32)
    problems = []

    # 1. Identical rows across schemes and release on success.
    outputs = {}
    for scheme in ("sorted_batch", "lookup"):
        query = make_demo_query(store, schema, page_rows=7, max_buffer_rows=17, selector="external", fetch=scheme)
        with query.open() as session:
            outputs[scheme] = [row for page in session for row in page.rows]
            if not session.released:
                problems.append(f"{scheme}: handles not released")
    if outputs["sorted_batch"] != outputs["lookup"]:
        problems.append("schemes disagree")

    # 2. Duplicates and nulls in list input.
    gen = store.current_generation(segments[0])
    positions = [RowPos(segments[0], gen, 1, 0), None, RowPos(segments[0], gen, 1, 0)]
    query = Query(
        schema,
        ListSource(store, positions),
        page_rows=3,
        selector="in_memory",
        max_buffer_rows=10,
    )
    with query.open() as session:
        rows = [row for page in session for row in page.rows]
    if len(rows) != 1 or session.metrics.duplicates_dropped != 1:
        problems.append("duplicate handling wrong")

    # 3. Slot reuse cannot be retargeted.
    from columnar.errors import StalePositionError

    old = RowPos(segments[0], gen, 0, 0)
    store.drop_segment(segments[0])
    new_slot = store.add_segment(
        {"id": [0], "user": ["u"], "region": ["eu"], "ts": [1], "score": [1.0],
         "body": ["fresh"], "blob": [b"fresh"]}
    )
    snap = store.snapshot()
    rejected = False
    try:
        store.check_position(snap, old)
    except StalePositionError:
        rejected = True
    snap.close()
    if not rejected:
        problems.append("stale handle was retargeted")
    if new_slot != segments[0]:
        problems.append("slot reuse not exercised")

    # 4. Cancellation cleanup.
    query = make_demo_query(store, schema, max_buffer_rows=5, selector="external")
    session = query.open(FaultPlan(points={"fetch_page": "cancel"}))
    try:
        for _page in session:
            break
    except QueryCancelled:
        pass
    finally:
        session.close()
    if not session.released:
        problems.append("cancelled query leaked handles")

    if problems:
        for problem in problems:
            print(f"FAIL: {problem}")
        return 1
    print("all invariants hold")
    return 0


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="columnar", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="compare late-fetch schemes")
    demo.add_argument("--segments", type=int, default=6)
    demo.add_argument("--rows", type=int, default=400)
    demo.add_argument("--payload-size", type=int, default=512)
    demo.add_argument("--page-rows", type=int, default=64)
    demo.add_argument("--max-buffer-rows", type=int, default=500)
    demo.add_argument("--selector", choices=("auto", "in_memory", "external"), default="auto")
    demo.add_argument("--repeats", type=int, default=3)
    demo.add_argument("--json", action="store_true")
    demo.add_argument("--verify", action="store_true", help="assert both schemes return identical rows")
    demo.set_defaults(func=cmd_demo)

    faults = sub.add_parser("faults", help="cancellation/crash cleanup demo")
    faults.set_defaults(func=cmd_faults)

    check = sub.add_parser("check", help="run invariant checks")
    check.set_defaults(func=cmd_check)

    args = parser.parse_args(list(argv) if argv is not None else None)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
