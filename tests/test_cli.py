"""CLI and comparison harness smoke tests."""

from __future__ import annotations

import contextlib
import io
import json
import unittest

from columnar import cli
from columnar.compare import compare, format_table, replace_query
from columnar.metrics import ReadMetrics


def run_cli(*args: str) -> tuple[int, str]:
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        code = cli.main(list(args))
    return code, buffer.getvalue()


class CliTestCase(unittest.TestCase):
    def test_check_invariants(self):
        code, output = run_cli("check")
        self.assertEqual(code, 0)
        self.assertIn("all invariants hold", output)

    def test_faults_all_clean(self):
        code, output = run_cli("faults")
        self.assertEqual(code, 0)
        self.assertEqual(output.count("[OK]"), 4)

    def test_demo_json_has_both_schemes(self):
        code, output = run_cli(
            "demo", "--segments", "2", "--rows", "30", "--page-rows", "10",
            "--max-buffer-rows", "20", "--repeats", "1", "--json",
        )
        self.assertEqual(code, 0)
        data = json.loads(output)
        self.assertEqual([row["late_fetch"] for row in data], ["sorted_batch", "lookup"])
        self.assertEqual(data[0]["payload_cells"], data[1]["payload_cells"])
        self.assertNotEqual(data[0]["late_fetch_ops"], data[1]["late_fetch_ops"])

    def test_demo_verify_mode(self):
        code, output = run_cli(
            "demo", "--segments", "2", "--rows", "20", "--page-rows", "7",
            "--max-buffer-rows", "10", "--repeats", "1", "--verify",
        )
        self.assertEqual(code, 0)
        self.assertIn("identical rows, handles released", output)


class CompareHarnessTestCase(unittest.TestCase):
    def test_replace_query_keeps_definition(self):
        store, schema, _ = cli.build_demo_store(segments=1, rows=10, payload_size=8)
        query = cli.make_demo_query(store, schema, fetch="lookup", max_buffer_rows=5)
        clone = replace_query(query, fetch="sorted_batch")
        self.assertEqual(clone.fetch, "sorted_batch")
        self.assertEqual(query.fetch, "lookup")
        self.assertIs(clone.source, query.source)
        self.assertEqual(clone.order_by, query.order_by)

    def test_format_table_renders_columns(self):
        metrics = ReadMetrics(
            label="x", selector="external", late_fetch="lookup", rows_selected=1,
            rows_materialised=1, payload_columns=("p",), payload_cells=1,
            late_fetch_ops=1, narrow_cells=1, spool_bytes_written=0,
            spool_bytes_read=0, spool_records_written=0, spool_records_read=0,
            runs_created=0, peak_buffer_rows=1, peak_runs=0, scan_seconds=0.0,
            sort_seconds=0.0, fetch_seconds=0.0,
        )
        text = format_table([type("Row", (), {"metrics": metrics})()])
        self.assertIn("random_read_ops", text)
        self.assertIn("lookup", text)

    def test_compare_detects_row_count(self):
        store, schema, _ = cli.build_demo_store(segments=1, rows=20, payload_size=8)
        query = cli.make_demo_query(store, schema, max_buffer_rows=10)
        rows = compare(query, repeats=2)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0].metrics.rows_selected, rows[1].metrics.rows_selected)
        self.assertEqual(rows[0].metrics.payload_cells, rows[1].metrics.payload_cells)


if __name__ == "__main__":
    unittest.main()
