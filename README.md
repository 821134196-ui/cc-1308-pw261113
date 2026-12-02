# Late-materialising columnar query pipeline

A small, dependency-free Python implementation of a columnar query engine
whose central rule is: **filter and sort carry physical row positions; wide
"payload" columns are fetched as late as possible, page by page.**

It is deliberately built around the failure modes that make late
materialisation hard:

* input positions may be duplicated, contain `None`s, or be unsorted (they can
  even span a snapshot change between two queries),
* a page must never be fetched from a position that has been deleted,
  rewritten, compacted away or whose segment slot was recycled,
* a query can be paged, cancelled halfway, or crash — and must release its
  snapshot pins and temp files every time,
* the two late-fetch strategies have very different random-read profiles, so
  both are implemented and instrumented.

```
python3 -m columnar.cli check     # invariants: schemes agree, handles released
python3 -m columnar.cli demo --verify
python3 -m columnar.cli faults    # cancellation/crash cleanup
python3 -m unittest discover -s tests
```

Requires Python 3.11+ and nothing outside the standard library; no network,
no build step. Run everything from the repository root (imports are rooted at
`columnar/`, tests at `tests/`).

## Pipeline

```
          positions only                  handles + narrow keys
source ──────────────▶ scan/filter ──────────────▶ sort ──────────▶ page ─▶ late fetch
 (segments,            (reads filter &             (in-memory or     (n rows)  (payload columns
  caller list)          ORDER BY columns)           external runs)              only, this page)
                                                          │
                                                          └── handles + keys spooled
                                                              to private temp files
```

1. **Snapshot.** `Query.open()` pins the store's current `(segment, generation)`
   pairs. Every read resolves against that pinned snapshot, never against
   "whatever is current now". Two queries for the same `Query` object may pin
   different generations if the store changed in between.
2. **Scan.** Segments are split into chunks; each unit yields `RowPos`
   handles. Each handle is validated *before* any cell is read, so a stale
   handle can never read the recycled occupant's data.
3. **Filter.** Only columns referenced by the filter are read. Duplicates are
   detected on the full handle `(segment, generation, row, version)` and
   counted.
4. **Score.** Survivors become `ScoredPos` = handle + just the ORDER BY key
   values. Payload columns are never touched here.
5. **Sort.** `InMemorySorter` sorts one buffer; `ExternalSorter` sorts bounded
   buffers, spills runs of `ScoredPos` (never payload) to a private temp
   directory, and k-way merges them. Both re-validate each handle at commit
   time: a row compacted after the scan is dropped, not fetched.
6. **Page.** Pages are emitted lazily from the sorted stream. Before a page's
   payload is fetched, every handle in it is validated once more.
7. **Late fetch.** Two schemes (below).
8. **Release.** Success, exhaustion, cancellation, caller abandonment and
   simulated crash all funnel into one idempotent `close()` that closes run
   readers, removes the spool directory and drops the snapshot pin.

## The two late-fetch schemes

Both are implemented in `columnar/fetch.py`; they share the same handle
validation and return byte-identical rows (tested).

| | `sorted_batch` | `lookup` |
|---|---|---|
| payload access | one batch read per payload column per **page** | one point lookup per **row** |
| row order | page restored from unordered batch | already in lookup order |
| modelled random reads | `payload_columns × pages` | `rows` |
| best when | wide rows, many payload columns, few pages | narrow result sets / very selective scans |

`sorted_batch` reads a whole column batch for the page and then scatters the
values back into query order; `lookup` walks the sorted handles in lookup
order and fetches columns per row. Both read exactly the same number of payload
cells, so the comparison is about access pattern, not volume. The modeled
random-read counters are produced by the engine's own metrics:
`late_fetch_ops` in `ReadMetrics`.

A representative run (`python3 -m columnar.cli demo`, 1305 rows, 2 payload
columns, 64-row pages):

```
scheme        rows  payload_cells  random_read_ops
sorted_batch  1305  2610           42        (= 2 columns × 21 pages)
lookup        1305  2610           1305      (= 1 per row)
```

## Positions, versions and reclamation

A handle is `RowPos(segment_id, generation, row, version)`.

* `generation` identifies a segment *occupant*. Dropping a segment and adding a
  new one recycles the numeric slot id but assigns a strictly larger
  generation, so an old handle can never address the new occupant.
* `version` identifies a row slot. `update()` bumps it; a handle with an older
  version is rejected instead of reading rewritten data.
* `delete_rows()` only marks rows; `compact()` rewrites the segment into a new
  generation and retires the old one. Handles into a reclaimed generation fail
  `StalePositionError` even though their row indices may still exist.
* Retired `(segment, generation)` pairs are kept in a bounded tombstone deque
  so stale handles produce a typed error rather than a bare `KeyError`.

Caller-supplied lists (`ListSource`) are validated the same way: duplicates and
`None`s are tolerated, stale handles are counted and skipped, and the result
only contains rows that resolve in the query's snapshot.

## Cleanup and paging guarantees

* `QuerySession` is an iterator of `Page`s and a context manager.
* Stopping early (`break`) and calling `close()`, exhausting the iterator,
  cancelling (`session.cancel()` or an armed fault), or raising
  `SimulatedCrash` all produce the same `release_report`:
  `pins_after == 0`, `spool_files_after == 0`, `spool_dir_removed == True`.
* Spool files live in a per-query `mkdtemp` directory, so two concurrent
  queries cannot see each other's runs. They are removed even on
  `BaseException`.
* Run files are checked against their expected byte size before merging; a
  truncated run (disk full, crash) fails loudly instead of returning a short
  result.

## Fault injection

`columnar.faults.FaultPlan` arms actions at named pipeline points
(`scan_start`, `scan_unit`, `sort_add`, `sort_start`, `materialise`,
`fetch_page`, `page`, `query_end`):

```python
plan = FaultPlan(
    points={"sort_start": "mutate"},
    mutations={"sort_start": lambda: store.compact(seg)},
)
with query.open(plan) as session:
    rows = list(session)   # rows from the compacted segment are dropped as stale
```

Actions: `"cancel"`, `"crash"`, `"mutate"`, or any callable. `SimulatedCrash`
derives from `BaseException` so broad `except Exception` blocks cannot swallow
it; the engine's `finally` cleanup still runs.

## Layout

```
columnar/
  errors.py     typed exceptions (stale/invalid position, cancelled, ...)
  model.py      RowPos, OrderKey, ScoredPos, SQL NULL ordering
  storage.py    column store, segment generations, snapshots, compaction
  schema.py     narrow vs payload columns
  sources.py    PhysicalSource (segmented scan) / ListSource (messy input)
  predicate.py  narrow-column filters
  sorters.py    InMemorySorter / ExternalSorter (spills, merges, revalidates)
  spool.py      run-file format, readers/writers, temp-directory lifetime
  fetch.py      LateFetcher: sorted_batch and lookup schemes
  engine.py     Query / QuerySession: scan → sort → page → fetch → release
  metrics.py    read counters (payload cells, modeled random-read ops, spill)
  faults.py     fault plan for cancellation/crash/mutation tests
  compare.py    scheme comparison harness (table + JSON)
  cli.py        `python -m columnar.cli demo|check|faults`
tests/          unittest suite (oracle differential tests included)
```

## Testing

* Oracle differential tests: a brute-force reference implementation computes
  the expected rows (using the same SQL NULL-ordering rules) and every
  selector × scheme combination is compared row for row.
* Randomized property tests build random stores, mutate/compact them, and check
  both schemes against the oracle.
* Storage tests cover snapshot pin counting, slot recycling, row versioning,
  deletion, compaction and handle rejection.
* Spool tests cover codec round-trips and truncated run detection.
* Query tests cover paging, early stop, duplicates/NULLs, snapshot changes,
  cancellation at every pipeline stage, crash cleanup, temp-file lifetime, and
  the random-read accounting of both schemes.

## Limitations

* Single process, in-memory storage; the "random read" metric models I/O
  round trips rather than measuring disk seeks.
* Snapshot isolation for reads: each `Query.open()` pins the generations it
  started with and keeps reading that image. Writes are not transactional (no
  WAL). Compaction after the scan is detected at emit time: the affected
  handles are dropped (counted as `stale_positions`), so they are never fetched
  from a reclaimed row. Compaction after emission has begun only affects the
  rows not yet emitted. A run file truncated by a crash or full disk is
  detected by its byte size and fails loudly instead of yielding a short
  result. Pinned generations are retained only while a snapshot holds them;
  reclamation is by pin count, not by tracing references.
